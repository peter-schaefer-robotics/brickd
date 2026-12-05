"""Tests for eval-side codec round-trip matching LeRobot's AV1/yuv420p training videos."""
import numpy as np
import pytest

from src.control.policy import PolicyRunner, roundtrip_codec


def test_roundtrip_codec_matches_yuv420p_crosshair_desaturation():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    # 1px green crosshair flanked by black (exact CanonicalView.annotate color).
    img[32, 22:42] = (30, 255, 65)
    img[22:42, 32] = (30, 255, 65)

    for codec in ('yuv420p', 'av1'):
        out = roundtrip_codec(img, codec)
        assert out.shape == img.shape and out.dtype == np.uint8
        # 2x2 chroma subsampling dilutes the 1px green bar flanked by black toward ~[114, 198, 130].
        bar = out[32, 26]
        assert 90 <= int(bar[0]) <= 145
        assert 175 <= int(bar[1]) <= 215
        assert 105 <= int(bar[2]) <= 155


def test_roundtrip_codec_rejects_unknown():
    with pytest.raises(ValueError, match='image_codec'):
        roundtrip_codec(np.zeros((16, 16, 3), dtype=np.uint8), 'bogus')
    with pytest.raises(ValueError, match='image_codec'):
        PolicyRunner('/nonexistent', image_codec='bogus')
