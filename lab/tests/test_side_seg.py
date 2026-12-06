"""Opt-in YOLO inspection cut-out (src/perception/side_seg.py): default unchanged, fallback to station_mask."""
import numpy as np
import pytest

from src.perception import side_seg
from src.perception.station_mask import station_mask


def _crop():
    """A red 'brick' on grey in the middle of a 256 crop, like side_crop gives."""
    img = np.full((256, 256, 3), 120, np.uint8)
    img[80:180, 70:190] = (20, 20, 200)            # BGR red
    return img


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    side_seg._SEG.clear()
    yield
    side_seg._SEG.clear()


def test_default_is_station_mask(monkeypatch):
    monkeypatch.delenv("SO101_INSPECT_CUTOUT", raising=False)
    info = {}
    m = side_seg.inspection_mask(_crop(), None, info)
    assert info["cutout"] == "station_mask"
    assert np.array_equal(m, station_mask(_crop(), None))


def test_yolo_missing_model_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("SO101_INSPECT_CUTOUT", "yolo")
    monkeypatch.setenv("SO101_SIDE_SEG", str(tmp_path / "nope_openvino_model"))
    info = {}
    m = side_seg.inspection_mask(_crop(), None, info)
    assert info["cutout"] == "station_mask (YOLO fallback)"
    assert np.array_equal(m, station_mask(_crop(), None))


class _Fake:
    def __init__(self, out):
        self.out = out

    def __call__(self, bgr):
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


@pytest.mark.parametrize("out", [None, RuntimeError("boom")])
def test_yolo_nothing_found_or_error_falls_back(monkeypatch, out):
    monkeypatch.setenv("SO101_INSPECT_CUTOUT", "yolo")
    side_seg._SEG["seg"] = _Fake(out)
    info = {}
    m = side_seg.inspection_mask(_crop(), None, info)
    assert info["cutout"] == "station_mask (YOLO fallback)"
    assert np.array_equal(m, station_mask(_crop(), None))


def test_yolo_mask_used_when_found(monkeypatch):
    monkeypatch.setenv("SO101_INSPECT_CUTOUT", "yolo")
    want = np.zeros((256, 256), bool)
    want[50:100, 50:100] = True
    side_seg._SEG["seg"] = _Fake(want)
    info = {}
    m = side_seg.inspection_mask(_crop(), None, info)
    assert info["cutout"] == "yolo" and np.array_equal(m, want)


def test_hull_fill_like_station_mask():
    m = np.zeros((100, 100), bool)
    m[20:80, 20:30] = True
    m[20:30, 20:80] = True                          # an L -> its hull is a triangle-ish polygon, filled
    h = side_seg.hull_fill(m, dilate=0)
    assert h[40, 40] and not h[75, 75] and h.sum() > m.sum()
    assert side_seg.hull_fill(m, dilate=7).sum() > h.sum()
    assert not side_seg.hull_fill(np.zeros((10, 10), bool)).any()


@pytest.mark.skipif(not side_seg.DEFAULT_MODEL.exists(), reason="side-seg model not installed on this machine")
def test_real_model_runs():
    seg = side_seg.SideSegmenter(device="ov-cpu")
    m = seg(_crop())
    assert m is None or (m.shape == (256, 256) and m.dtype == bool)


def test_explicit_mode_overrides_env(monkeypatch):
    """A model trained on YOLO cut-outs (calibration.json "mask": "yolo") passes mode="yolo": the env var no longer
    decides; mode="station" forces station_mask."""
    want = np.zeros((256, 256), bool)
    want[50:100, 50:100] = True
    side_seg._SEG["seg"] = _Fake(want)
    monkeypatch.delenv("SO101_INSPECT_CUTOUT", raising=False)
    info = {}
    assert np.array_equal(side_seg.inspection_mask(_crop(), None, info, mode="yolo"), want) and info["cutout"] == "yolo"
    monkeypatch.setenv("SO101_INSPECT_CUTOUT", "yolo")
    info = {}
    m = side_seg.inspection_mask(_crop(), None, info, mode="station")
    assert info["cutout"] == "station_mask" and np.array_equal(m, station_mask(_crop(), None))
