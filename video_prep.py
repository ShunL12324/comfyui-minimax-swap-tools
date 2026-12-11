"""Shrink a source video once to a maximum short side, keeping its aspect ratio, and cache the result on disk.

Used by the fast video loader (io_cache.FastTrim, registered as VHS_LoadVideoTrimSeek): with `max_short_side` > 0, a video
whose shorter side is larger is transcoded ONCE (whole file, so any trim window reuses it) and loaded from the cache from then
on; a video already small enough is returned untouched. The cache key is the file's content hash plus the settings, so a
renamed or re-uploaded copy hits, an edited file misses, and the cache survives a ComfyUI restart. Writes are atomic
(temporary file + os.replace), so an interrupted transcode never leaves a half file that would later be taken as a hit.

Encoding: h264_nvenc when the GPU encoder works, else libx264 veryfast crf 16; frames and timestamps pass through unchanged
(no frame-rate conversion), audio is copied (re-encoded to AAC only when the container refuses the copy).
No ComfyUI imports: the loader passes the ffmpeg path and the cache folder.
"""
import hashlib
import json
import logging
import os
import shutil
import subprocess
import time

VERSION = 1  # bump when the transcode settings change, so old cache entries are not reused
_hash_memo = {}  # (path, size, mtime_ns) -> sha256, so an unchanged file is hashed once per process

ENCODERS = (
    ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "16", "-b:v", "0"]),
    ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"]),
)
AUDIO = (["-c:a", "copy"], ["-c:a", "aac", "-b:a", "256k"])


def file_hash(path):
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _hash_memo:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        _hash_memo[key] = h.hexdigest()
    return _hash_memo[key]


def probe_size(path, ffprobe="ffprobe"):
    """(width, height) of the first video stream as stored (the short side does not change under a 90 degree rotation)."""
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"])


def target_size(width, height, max_short_side):
    """Aspect-preserving size with the shorter side = max_short_side, both sides even (yuv420p); None = keep as is."""
    short = min(width, height)
    if max_short_side <= 0 or short <= max_short_side:
        return None
    scale = max_short_side / short
    w, h = width * scale, height * scale
    w = max_short_side if width == short else int(round(w / 2)) * 2
    h = max_short_side if height == short else int(round(h / 2)) * 2
    return w + w % 2, h + h % 2


def _ffprobe_for(ffmpeg):
    """ffprobe next to the given ffmpeg, else the one on PATH (VHS may use imageio-ffmpeg's lone binary, no ffprobe beside it)."""
    d, name = os.path.split(ffmpeg)
    if d and "ffmpeg" in name:
        candidate = os.path.join(d, name.replace("ffmpeg", "ffprobe"))
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("ffprobe") or "ffprobe"


def prepare(path, max_short_side, cache_dir, ffmpeg="ffmpeg", ffprobe=None, run=subprocess.run):
    """Path of the video to load: `path` itself when no shrink is needed, else the cached shrunk copy (made if missing)."""
    if max_short_side <= 0:
        return path
    max_short_side += max_short_side % 2  # yuv420p needs even sides
    ffprobe = ffprobe or _ffprobe_for(ffmpeg)
    width, height = probe_size(path, ffprobe)
    size = target_size(width, height, max_short_side)
    if size is None:
        return path
    # the hash covers the content; the settings and the cache version are in the name
    dst = os.path.join(cache_dir, f"{file_hash(path)[:32]}_s{max_short_side}_v{VERSION}.mp4")
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        logging.info("[video_prep] cache hit %dx%d -> %dx%d", width, height, *size)
        return dst
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{dst}.{os.getpid()}.tmp.mp4"
    # scale after ffmpeg's autorotation, short side to the target, long side by aspect (even)
    s = max_short_side
    vf = f"scale='if(lte(iw,ih),{s},-2)':'if(lte(iw,ih),-2,{s})':flags=lanczos,format=yuv420p"
    t = time.perf_counter()
    errors = []
    try:
        for name, venc in ENCODERS:
            for aenc in AUDIO:
                cmd = [ffmpeg, "-y", "-v", "error", "-i", path, "-map", "0:v:0", "-map", "0:a:0?", "-vf", vf,
                       "-fps_mode", "passthrough", *venc, *aenc, "-movflags", "+faststart", tmp]
                r = run(cmd, capture_output=True, text=True)
                if r.returncode == 0 and os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
                    os.replace(tmp, dst)
                    logging.info("[video_prep] %dx%d -> %dx%d with %s in %.1f s", width, height, *size, name,
                                 time.perf_counter() - t)
                    return dst
                err = (r.stderr or "").replace(path, "<input>").replace(tmp, "<output>")  # no file names in logs
                errors.append(f"{name}/{aenc[1]}: {err.strip()[-300:]}")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    raise RuntimeError("video_prep: every encoder failed:\n" + "\n".join(errors))
