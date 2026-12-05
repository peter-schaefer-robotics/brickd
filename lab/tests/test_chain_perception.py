import numpy as np

from src.chain.perception import TopPerception, scene_from_world


class FakeGeom:
    source = "fake"
    cam = None

    def world(self, uv, z=0.0):
        return np.asarray(uv, float) / 1000.0        # "pixels" are millimetres


class FakeDetector:
    def __init__(self):
        self.frames, self.last_ms = [], 0.0

    def __call__(self, rgb):
        return [dict(d, conf=0.9, area_px=4000, mask=None) for d in self.frames.pop(0)]


def brick(x, y, color="red"):
    return {"kind": "brick", "color": color, "uv": [x, y]}


def plate(x, y, color="green"):
    return {"kind": "plate", "color": color, "uv": [x, y]}


def make(frames):
    det = FakeDetector()
    det.frames = frames
    per = TopPerception(FakeGeom(), det)
    per._assign_orig = per._assign
    per._assign = lambda tr, d, t: (tr.update(xy=list(d["xy"]), seen=t, conf=d["conf"], uv=d["uv"],
                                              view_xy=d["view_xy"], hits=tr.get("hits", 0) + 1, radius=0.09))
    return per


def test_scene_at_rest_is_trusted_new_blobs_need_confirmation():
    per = make([[brick(250, 0), plate(200, -150)], [brick(250, 0), brick(300, 50, "green")],
                [brick(250, 0)], [brick(250, 0)]])
    w = per.update(None, 0.0)
    assert [b["color_name"] for b in w["bricks"]] == ["red"] and len(w["bins"]) == 1
    w = per.update(None, 0.1)                       # a green blob for one frame (arm part, glare)
    assert len(w["bricks"]) == 1
    per.update(None, 0.2)
    w = per.update(None, 1.5)                       # the one-frame blob has expired
    assert len(w["bricks"]) == 1 and len(per.tracks) == 2


def test_released_brick_keeps_its_id_where_it_lands():
    per = make([[brick(250, 0), plate(200, -150)], [plate(200, -150)], [brick(205, -140), plate(200, -150)]])
    w = per.update(None, 0.0)
    bid = w["bricks"][0]["id"]
    per.hold(bid, (0.25, 0.0))
    per.update(None, 1.0)
    per.hold(bid, (0.20, -0.15))                   # carried over the plate
    per.hold(None)
    w = per.update(None, 2.0)
    assert [b["id"] for b in w["bricks"]] == [bid]
    ids = scene_from_world(w)
    assert ids.bricks[0].in_goal == ids.goals[0].id and ids.bricks[0].can_pick and not ids.bricks[0].pickable
