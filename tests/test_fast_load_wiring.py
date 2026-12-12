"""io_cache wiring: FastTrim's max_short_side input and fast_load handing the cached copy to the decoder.

ComfyUI is not imported: `nodes`, `folder_paths` and `comfy_api.latest` are stubbed, the VHS module is a fake.
"""
import importlib.util
import pathlib
import shutil
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_video_prep import make_clip, probe  # noqa: E402


@pytest.fixture
def io_cache(tmp_path, monkeypatch):
    class Trim:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"video": (["a.mp4"],), "force_rate": ("FLOAT", {"default": 0})}, "optional": {"vae": ("VAE",)}}

        @classmethod
        def IS_CHANGED(cls, video, **kwargs):
            return video

    vhs = types.ModuleType("fake_vhs")
    vhs.ffmpeg_path = shutil.which("ffmpeg")
    vhs.strip_path = lambda p: p
    vhs.folder_paths = types.SimpleNamespace(get_annotated_filepath=lambda p: str(tmp_path / p))
    vhs._source_fps = lambda p: 24.0
    Trim.__module__ = "fake_vhs"
    stubs = {
        "fake_vhs": vhs,
        "nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS={"VHS_LoadVideoTrim": Trim}),
        "folder_paths": types.SimpleNamespace(get_user_directory=lambda: str(tmp_path / "user")),
        "comfy_api": types.ModuleType("comfy_api"),
        "comfy_api.latest": types.SimpleNamespace(ComfyExtension=object, io=types.SimpleNamespace(ComfyNode=object)),
    }
    for k, v in stubs.items():
        monkeypatch.setitem(sys.modules, k, v)
    pkg = types.ModuleType("mst"); pkg.__path__ = [str(ROOT)]
    monkeypatch.setitem(sys.modules, "mst", pkg)
    for name in ("video_prep", "io_cache"):
        spec = importlib.util.spec_from_file_location(f"mst.{name}", ROOT / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, f"mst.{name}", mod)
        spec.loader.exec_module(mod)
    mod.video_prep._hash_memo.clear()
    seen = {}
    monkeypatch.setattr(mod, "ffmpeg_direct_load", lambda module, **kw: seen.update(kw) or ("frames", kw["video"]))
    mod.seen = seen
    return mod


def test_input_added_and_vhs_types_untouched(io_cache):
    types_ = io_cache.FastTrim.INPUT_TYPES()
    spec = types_["optional"]["max_short_side"]
    assert spec[1]["default"] == "off" and spec[1]["default"] in spec[0] and "720" in spec[0]
    assert "max_short_side" not in io_cache.nodes.NODE_CLASS_MAPPINGS["VHS_LoadVideoTrim"].INPUT_TYPES()["optional"]
    assert "max_short_side" not in io_cache.ReadBenchmark.INPUT_TYPES().get("optional", {})


def test_fast_load_uses_cached_copy(io_cache, tmp_path):
    make_clip(tmp_path / "a.mp4", 1080, 1920)
    kw = dict(video="a.mp4", force_rate=24, start_time=0.5, duration=1.0, select_every_nth=1, max_short_side="720")
    io_cache.FastTrim().load_video(**kw)
    loaded = io_cache.seen["video"]
    assert loaded.startswith(str(tmp_path / "user" / "video_prep_cache"))
    v, _ = probe(loaded)
    assert (v["width"], v["height"]) == (720, 1280)
    assert io_cache.seen["skip_first_frames"] == 12 and io_cache.seen["frame_load_cap"] == 24
    assert "max_short_side" not in io_cache.seen


def test_fast_load_default_is_original_file(io_cache, tmp_path):
    make_clip(tmp_path / "a.mp4", 1080, 1920)
    io_cache.FastTrim().load_video(video="a.mp4", force_rate=24, start_time=0, duration=0, select_every_nth=1)
    assert io_cache.seen["video"] == str(tmp_path / "a.mp4")
    assert not (tmp_path / "user").exists()


@pytest.mark.parametrize("value,want", [(None, 0), ("off", 0), ("", 0), ("720", 720), (720, 720), ("1080", 1080),
                                        (720.0, 720), ("image", 0), (False, 0), (-5, 0)])
def test_parse_short_side_never_raises(io_cache, value, want):
    assert io_cache.parse_short_side(value) == want


def test_old_workflow_null_value_loads_original(io_cache, tmp_path):
    """A workflow saved before the input existed sends null: no validation error (VALIDATE_INPUTS lists it), no shrink."""
    make_clip(tmp_path / "a.mp4", 1080, 1920)
    assert io_cache.FastTrim.VALIDATE_INPUTS(max_short_side=None) is True
    io_cache.FastTrim().load_video(video="a.mp4", force_rate=24, start_time=0, duration=0, select_every_nth=1,
                                   max_short_side=None)
    assert io_cache.seen["video"] == str(tmp_path / "a.mp4")
