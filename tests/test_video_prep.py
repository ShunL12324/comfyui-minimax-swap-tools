"""video_prep: shrink-once cache for the fast video loader. Needs ffmpeg/ffprobe on PATH (synthetic clips only).

Run from this folder: python -m pytest test_video_prep.py --rootdir=. --import-mode=importlib -q
"""
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("video_prep", HERE.parent / "video_prep.py")
vp = importlib.util.module_from_spec(spec); spec.loader.exec_module(vp)

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")


def make_clip(path, w, h, seconds=2, fps=24, audio="aac", extra=()):
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}:sample_rate=48000"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", *extra]
    if audio:
        cmd += ["-c:a", audio, "-shortest"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)
    return str(path)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                          "stream=codec_type,width,height,r_frame_rate,nb_read_frames:stream_side_data=rotation",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    streams = json.loads(out)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    return v, [s for s in streams if s["codec_type"] == "audio"]


class Counter:
    """subprocess.run stand-in that counts ffmpeg transcodes (ffprobe calls pass through uncounted)."""
    def __init__(self, fail=()):
        self.calls, self.fail = [], fail

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if any(f in cmd for f in self.fail):
            return subprocess.CompletedProcess(cmd, 1, "", "forced failure for test")
        return subprocess.run(cmd, **kw)


@pytest.fixture
def cache(tmp_path):
    vp._hash_memo.clear()
    return str(tmp_path / "cache")


def test_target_size():
    assert vp.target_size(1080, 1920, 720) == (720, 1280)
    assert vp.target_size(1920, 1080, 720) == (1280, 720)
    assert vp.target_size(720, 1280, 720) is None
    assert vp.target_size(640, 360, 720) is None
    assert vp.target_size(1080, 1920, 0) is None
    w, h = vp.target_size(1081, 1921, 720)
    assert (w, h) == (720, 1280) and w % 2 == 0 and h % 2 == 0
    assert vp.target_size(1440, 1440, 720) == (720, 720)


@pytest.mark.parametrize("w,h,want", [(1080, 1920, (720, 1280)), (1920, 1080, (1280, 720))])
def test_shrinks_keeping_frames_rate_and_audio(tmp_path, cache, w, h, want):
    src = make_clip(tmp_path / f"src_{w}x{h}.mp4", w, h)
    run = Counter()
    out = vp.prepare(src, 720, cache, run=run)
    assert out != src and out.startswith(cache) and len(run.calls) == 1
    v, a = probe(out)
    v0, a0 = probe(src)
    assert (v["width"], v["height"]) == want
    assert v["r_frame_rate"] == v0["r_frame_rate"] == "24/1"
    assert v["nb_read_frames"] == v0["nb_read_frames"] == "48"
    assert len(a) == 1 and len(a0) == 1
    assert not [f for f in os.listdir(cache) if f.endswith(".tmp.mp4")]


def test_small_video_passes_through(tmp_path, cache):
    src = make_clip(tmp_path / "small.mp4", 640, 360)
    run = Counter()
    assert vp.prepare(src, 720, cache, run=run) == src
    assert vp.prepare(src, 0, cache, run=run) == src
    assert run.calls == [] and not os.path.exists(cache)


def test_second_call_and_restart_hit_cache(tmp_path, cache):
    src = make_clip(tmp_path / "a.mp4", 1080, 1920)
    first = vp.prepare(src, 720, cache, run=Counter())
    run = Counter()
    assert vp.prepare(src, 720, cache, run=run) == first
    vp._hash_memo.clear()  # a ComfyUI restart: only the disk cache is left
    assert vp.prepare(src, 720, cache, run=run) == first
    copy = shutil.copy(src, tmp_path / "renamed copy.mp4")  # same content, other name: still a hit
    assert vp.prepare(str(copy), 720, cache, run=run) == first
    assert run.calls == []


def test_changed_content_or_setting_misses(tmp_path, cache):
    src = make_clip(tmp_path / "a.mp4", 1080, 1920)
    first = vp.prepare(src, 720, cache, run=Counter())
    other = make_clip(tmp_path / "b.mp4", 1080, 1920, seconds=1)
    os.replace(other, src)  # same file name, new content
    run = Counter()
    second = vp.prepare(src, 720, cache, run=run)
    assert second != first and len(run.calls) == 1
    third = vp.prepare(src, 480, cache, run=run)
    assert third not in (first, second) and probe(third)[0]["width"] == 480


def test_failed_transcode_leaves_nothing(tmp_path, cache):
    src = make_clip(tmp_path / "a.mp4", 1080, 1920)
    run = Counter(fail=("h264_nvenc", "libx264"))
    with pytest.raises(RuntimeError) as e:
        vp.prepare(src, 720, cache, run=run)
    assert str(src) not in str(e.value)  # no file names in the error
    assert len(run.calls) == 4 and (not os.path.exists(cache) or os.listdir(cache) == [])


def test_nvenc_unavailable_falls_back_to_x264(tmp_path, cache):
    src = make_clip(tmp_path / "a.mp4", 1920, 1080)
    run = Counter(fail=("h264_nvenc",))
    out = vp.prepare(src, 720, cache, run=run)
    assert "libx264" in run.calls[-1] and probe(out)[0]["width"] == 1280


def test_audio_the_container_refuses_is_reencoded(tmp_path, cache):
    src = make_clip(tmp_path / "pcm.mov", 1080, 1920, audio="pcm_s16le")
    out = vp.prepare(src, 720, cache, run=Counter())
    v, a = probe(out)
    assert (v["width"], v["height"]) == (720, 1280) and len(a) == 1


def test_no_audio(tmp_path, cache):
    src = make_clip(tmp_path / "silent.mp4", 1080, 1920, audio=None)
    v, a = probe(vp.prepare(src, 720, cache, run=Counter()))
    assert (v["width"], v["height"]) == (720, 1280) and a == []


def test_rotated_phone_clip_is_shrunk_upright(tmp_path, cache):
    """Stored 1920x1080 with a 90 degree display rotation (a portrait phone clip): output 720x1280, no rotation left."""
    plain = make_clip(tmp_path / "plain.mp4", 1920, 1080)
    rot = str(tmp_path / "rot.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", plain, "-c", "copy", rot],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("this ffmpeg cannot write a display rotation")
    v, _ = probe(vp.prepare(rot, 720, cache, run=Counter()))
    assert (v["width"], v["height"]) == (720, 1280)
    assert not any(sd.get("rotation") for sd in v.get("side_data_list", []))


def test_ffprobe_lookup_falls_back_to_path(tmp_path):
    lone = tmp_path / "ffmpeg-linux64-v4.2.2"  # imageio-ffmpeg style: no ffprobe beside it
    lone.write_bytes(b"")
    assert vp._ffprobe_for(str(lone)) == (shutil.which("ffprobe") or "ffprobe")
    (tmp_path / "ffprobe-linux64-v4.2.2").write_bytes(b"")
    assert vp._ffprobe_for(str(lone)) == str(tmp_path / "ffprobe-linux64-v4.2.2")
    assert vp._ffprobe_for("ffmpeg") == (shutil.which("ffprobe") or "ffprobe")


def test_odd_setting_is_made_even(tmp_path, cache):
    src = make_clip(tmp_path / "a.mp4", 1080, 1920)
    v, _ = probe(vp.prepare(src, 719, cache, run=Counter()))
    assert (v["width"], v["height"]) == (720, 1280)
