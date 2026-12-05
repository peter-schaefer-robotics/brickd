import base64

import cv2
import numpy as np

from src.chain.gemma_client import TERSE, FastChat


def png_url(seed=0):
    rgb = np.random.default_rng(seed).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", rgb)[1]).decode()


def conversation():
    return [{"role": "system", "content": "You plan."},
            {"role": "user", "content": [{"type": "text", "text": "scene"}, {"type": "image_url", "image_url": {"url": png_url()}}]}]


def test_shape_adds_the_terse_rule_once_and_leaves_the_original_untouched():
    chat, msgs = FastChat("http://x/v1"), conversation()
    sent = chat.shape(msgs)
    assert sent[0]["content"] == "You plan." + TERSE and msgs[0]["content"] == "You plan."
    assert chat.shape(sent)[0]["content"] == "You plan." + TERSE


def test_images_go_out_as_jpeg_and_identical_on_every_turn():
    chat, msgs = FastChat("http://x/v1"), conversation()
    first = chat.shape(msgs)[1]["content"][1]["image_url"]["url"]
    again = chat.shape(msgs + [{"role": "assistant", "content": "ok"}])[1]["content"][1]["image_url"]["url"]
    assert first.startswith("data:image/jpeg;base64,") and first == again       # same bytes -> the prompt cache still matches
    assert msgs[1]["content"][1]["image_url"]["url"].startswith("data:image/png")
    img = cv2.imdecode(np.frombuffer(base64.b64decode(first.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (48, 64, 3)


def test_image_px_downscales():
    chat = FastChat("http://x/v1", image_px=32)
    url = chat.shape(conversation())[1]["content"][1]["image_url"]["url"]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (24, 32)


def test_unreachable_server_is_reported_not_raised_as_a_crash():
    chat = FastChat("http://127.0.0.1:9/v1", timeout=1)
    assert chat.health() is False
    try:
        chat([{"role": "user", "content": "hi"}], [])
    except RuntimeError as exc:
        assert "Gemma endpoint" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")
