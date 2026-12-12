"""Hard-cut reset: detection on in-memory batches, SAM3TemporalMask tracking per shot, crop planning per shot.
ComfyUI modules are stubbed; the planner is the real one."""
import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(name, path, package=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    if package:
        mod.__package__ = package
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sc = load("scene_cuts_t", ROOT / "scene_cuts.py")
planner = load("planner_t", ROOT / "crop_parallel" / "planner.py")


def texture(seed, h=120, w=200):
    g = torch.Generator().manual_seed(seed)
    lo = torch.rand(1, generator=g).item() * 0.6           # shots differ in exposure and contrast, as real cuts do
    base = lo + torch.rand((3, h // 10, w // 10), generator=g) * (0.2 + 0.2 * torch.rand(1, generator=g).item())
    return torch.nn.functional.interpolate(base[None], size=(h, w), mode="bilinear")[0].permute(1, 2, 0)


def clip(lengths, motion=2):
    """Shots of different textures, each panning a little per frame."""
    frames = []
    for k, n in enumerate(lengths):
        tex = texture(k * 7 + 1, 120, 400)
        for i in range(n):
            x = (i * motion) % 200
            frames.append(tex[:, x:x + 200])
    return torch.stack(frames)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    sc._memo.clear()
    monkeypatch.delenv("MINIMAX_CUT_RESET", raising=False)


def test_cuts_found_exactly():
    imgs = clip([25, 14, 14, 24, 12, 30])
    assert sc.segments(imgs) == [(0, 25), (25, 39), (39, 53), (53, 77), (77, 89), (89, 119)]


def test_fast_motion_single_shot_is_one_segment():
    imgs = clip([60], motion=9)
    assert sc.segments(imgs) == [(0, 60)]


def test_flash_frame_and_short_bits_merge():
    imgs = clip([20, 2, 20])
    segs = sc.segments(imgs)
    assert all(b - a >= sc.MIN_SHOT for a, b in segs) and segs[0][0] == 0 and segs[-1][1] == 42


def test_switch_off(monkeypatch):
    monkeypatch.setenv("MINIMAX_CUT_RESET", "0")
    assert sc.segments(clip([20, 20])) == [(0, 40)]


def test_memo_does_not_return_stale_cuts():
    a = clip([20, 20])
    assert len(sc.segments(a)) == 2
    a.copy_(clip([40]))  # same storage, new content
    assert sc.segments(a) == [(0, 40)]


def test_speed_single_shot_720p():
    import time
    imgs = torch.rand((120, 720, 1280, 3))
    t = time.perf_counter()
    sc.segments(imgs)
    assert time.perf_counter() - t < 1.0


# ---- SAM3TemporalMask: one tracking call per shot, output stays frame-aligned

@pytest.fixture
def temporal_mask(monkeypatch):
    calls = []

    class Track:
        @staticmethod
        def execute(selected, model, **kw):
            calls.append(len(selected))
            return ({"packed_masks": None},)

    mm = types.SimpleNamespace(get_torch_device=lambda: torch.device("cpu"),
                               throw_exception_if_processing_interrupted=lambda: None)
    stubs = {"comfy_extras": types.ModuleType("comfy_extras"),
             "comfy_extras.nodes_sam3": types.SimpleNamespace(SAM3_VideoTrack=Track),
             "comfy": types.SimpleNamespace(model_management=mm), "comfy.ldm": types.ModuleType("comfy.ldm"),
             "comfy.ldm.sam3": types.ModuleType("comfy.ldm.sam3"),
             "comfy.ldm.sam3.tracker": types.SimpleNamespace(unpack_masks=lambda x: x),
             "comfy.model_management": mm}
    for k, v in stubs.items():
        monkeypatch.setitem(sys.modules, k, v)
    pkg = types.ModuleType("mst"); pkg.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, "mst", pkg)
    monkeypatch.setitem(sys.modules, "mst.scene_cuts", sc)
    tm = load("mst.temporal_mask", ROOT / "temporal_mask.py", "mst")
    tm.calls = calls
    return tm


def test_sam_tracks_each_shot(temporal_mask):
    imgs = clip([25, 14, 30])
    (out,) = temporal_mask.SAM3TemporalMask().run(imgs, None, None, 1, 4, 128, False)
    assert temporal_mask.calls == [25, 14, 30] and out.shape[0] == 69


def test_sam_single_shot_unchanged(temporal_mask):
    imgs = clip([40])
    (out,) = temporal_mask.SAM3TemporalMask().run(imgs, None, None, 4, 6, 128, False)
    assert temporal_mask.calls == [len(temporal_mask.sample_indices(40, 4))] and out.shape[0] == 40


# ---- crop planning per shot

P_TRACKED = {"crop_scale": 1.6, "min_padding_allowed": 0.7, "min_padding_allowed_window": 16, "pad_deficit_tol": 16.0,
             "pad_surplus_tol": 32.0, "resize_cost": 2.0, "movement_cost": 1.0, "center_pull": 1e-4,
             "end_tightening": 0.0, "end_tightening_window": 80, "zoom_step": 1.0, "max_zoom_rate": 0.0,
             "aspect_ratio": 0.0, "seamless_loop": False}


def two_shot_masks(n1=30, n2=30, h=360, w=640):
    m = np.zeros((n1 + n2, h, w), bool)
    m[:n1, 60:180, 60:140] = True        # shot 1: subject top-left, still
    m[n1:, 200:330, 470:580] = True      # shot 2: subject bottom-right, still
    return m


def test_plan_shots_holds_still_within_each_shot_and_keeps_aspect():
    m = two_shot_masks()
    boxes, info = planner.plan_shots(m, "tracked", P_TRACKED, [(0, 30), (30, 60)])
    for (a, b) in ((0, 30), (30, 60)):
        pos = {(bx["x"], bx["y"], bx["width"], bx["height"]) for bx in boxes[a:b]}
        assert len(pos) == 1  # no drift towards the other shot
    for i, bx in enumerate(boxes):  # every box holds its own frame's subject
        ys, xs = np.nonzero(m[i])
        assert bx["x"] <= xs.min() and bx["x"] + bx["width"] > xs.max()
        assert bx["y"] <= ys.min() and bx["y"] + bx["height"] > ys.max()
    a1 = boxes[0]["width"] / boxes[0]["height"]; a2 = boxes[-1]["width"] / boxes[-1]["height"]
    assert abs(a1 - a2) / a1 < 0.08 and info["shots"] == 2


def test_plan_shots_single_shot_is_plain_plan():
    m = two_shot_masks()
    assert planner.plan_shots(m, "tracked", P_TRACKED, [(0, 60)]) == planner.plan(m, "tracked", P_TRACKED)


def test_plan_shots_empty_shot_keeps_whole_clip_boxes():
    m = two_shot_masks(); m[30:40] = False
    boxes, _ = planner.plan_shots(m, "tracked", P_TRACKED, [(0, 30), (30, 40), (40, 60)])
    whole, _ = planner.plan(m, "tracked", P_TRACKED)
    assert boxes[30:40] == whole[30:40] and len(boxes) == 60
