"""Hard-cut detection on an IMAGE batch already in memory (2026-12-12, #card-127).

SAM tracking (temporal_mask.SAM3TemporalMask) and the subject crop plan (crop_parallel) treat a batch as one continuous
shot. Across a hard cut the tracker carries its memory into an unrelated picture and the crop path drags over the cut,
which flickered on fast-cut clips. Both nodes call `segments()` and work shot by shot when it finds cuts; a batch without
cuts takes their original path unchanged. No new node inputs, so saved workflows keep working; set MINIMAX_CUT_RESET=0
to switch it off.

Detection: a strided sample of each frame, area-pooled to 96x54 gray; per frame the mean absolute luminance difference
(0..255) and the 32-bin histogram L1 (0..2) against the previous frame. A cut needs BOTH above an absolute floor AND both
`ratio` x their local median (+-window frames, itself excluded): fast motion raises only the first, a light change only
the second. Measured on a 13-cut 24 fps clip: non-cut maxima 24.3 / 0.297, cut minima 27.5 / 0.320.
"""
import logging
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

MAD_MIN, HL1_MIN, RATIO, WINDOW = 20.0, 0.25, 4.0, 12
MIN_SHOT = 6  # shots shorter than this many frames join a neighbour (a flash frame is not a shot)
_memo = {}


def enabled():
    return os.environ.get("MINIMAX_CUT_RESET", "1").strip().lower() not in ("0", "off", "false", "no")


def frame_scores(images, height=54, width=96):
    """images: (N, H, W, C) float 0..1 -> (mad, hl1) numpy arrays, frame 0 = 0."""
    n, h, w = images.shape[0], images.shape[1], images.shape[2]
    sy, sx = max(1, h // (2 * height)), max(1, w // (2 * width))
    small = images[:, ::sy, ::sx, :3].to(torch.float32)  # touches only a fraction of the batch
    gray = (small[..., 0] * 0.299 + small[..., 1] * 0.587 + small[..., 2] * 0.114) * 255.0
    gray = F.interpolate(gray[:, None], size=(height, width), mode="area")[:, 0]
    mad = torch.zeros(n)
    hl1 = torch.zeros(n)
    if n > 1:
        mad[1:] = (gray[1:] - gray[:-1]).abs().mean(dim=(1, 2))
        bins = (gray.clamp(0, 255.999) / 8).long().view(n, -1)  # 32 bins
        hist = torch.zeros((n, 32)).scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.float32)) / bins.shape[1]
        hl1[1:] = (hist[1:] - hist[:-1]).abs().sum(dim=1)
    return mad.numpy(), hl1.numpy()


def find_cuts(mad, hl1, mad_min=MAD_MIN, hl1_min=HL1_MIN, ratio=RATIO, window=WINDOW):
    """Frame numbers that start a new shot (same rule as scene_split_run.find_cuts)."""
    n = len(mad)
    cuts = []
    for t in range(1, n):
        idx = [i for i in range(max(1, t - window), min(n, t + window + 1)) if i != t]
        m_med = float(np.median(mad[idx])) if idx else 0.0
        h_med = float(np.median(hl1[idx])) if idx else 0.0
        if (mad[t] >= mad_min and hl1[t] >= hl1_min
                and mad[t] >= ratio * max(m_med, 1.0) and hl1[t] >= ratio * max(h_med, 0.01)):
            cuts.append(t)
    return cuts


def to_segments(n, cuts, min_shot=MIN_SHOT):
    """[a, b) frame ranges between cuts; shots shorter than min_shot merge into the shorter neighbour."""
    bounds = [0] + sorted(c for c in set(cuts) if 0 < c < n) + [n]
    segs = [[a, b] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    while len(segs) > 1:
        k = next((i for i, (a, b) in enumerate(segs) if b - a < min_shot), None)
        if k is None:
            break
        if k == 0:
            j = 1
        elif k == len(segs) - 1:
            j = k - 1
        else:
            j = k - 1 if segs[k - 1][1] - segs[k - 1][0] <= segs[k + 1][1] - segs[k + 1][0] else k + 1
        lo, hi = min(k, j), max(k, j)
        segs[lo:hi + 1] = [[segs[lo][0], segs[hi][1]]]
    return [tuple(s) for s in segs]


def segments(images, label=""):
    """Shot ranges of an IMAGE batch: [(0, n)] when there is no cut (or the reset is switched off)."""
    n = int(images.shape[0])
    if n < 3 or not enabled():
        return [(0, n)]
    # several nodes often get the same batch; the sampled checksum keeps a reused address from returning stale cuts
    probe = images[::max(1, n // 16), ::32, ::32].to(torch.float64).sum().item()
    key = (images.data_ptr(), tuple(images.shape), images.dtype, probe)
    if key in _memo:
        return _memo[key]
    t = time.perf_counter()
    segs = to_segments(n, find_cuts(*frame_scores(images)))
    if len(_memo) > 16:
        _memo.clear()
    _memo[key] = segs
    logging.info("[scene_cuts] %s %d frames: %d shots %s (%.3f s)", label, n, len(segs),
                 [b - a for a, b in segs] if len(segs) > 1 else "", time.perf_counter() - t)
    return segs
