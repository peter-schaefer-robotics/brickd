"""Station inspection crop mask (owner 2026-12-06: "try adding masking"): only the held brick, so PatchCore and the
classifier do not learn the jaw, the arm and the clutter behind it. Used by scripts/train_defect_models.py --mask and
src/chain/inspect_auto.py for models whose calibration.json says "mask": "station"."""
import cv2, numpy as np

HUE_OF = {"red": 2, "orange": 13, "yellow": 27, "green": 62, "blue": 105, "cyan": 100, "purple": 145}
# Hue ranges (OpenCV 0..180) of what the sort script calls each colour (2026-12-06 09:50: its "green" is lime (~35-45)
# AND emerald (~70-85); one hue +-10 around 62 kept only the lime brick's dark underside, and for the emerald bricks
# fewer than 50 pixels matched, so the mask fell back to the whole crop: background and gripper went to the models).
FAMILY = {"red": ((168, 180), (0, 9)), "orange": ((7, 21),), "yellow": ((19, 34),), "green": ((30, 92),),
          "blue": ((95, 128),), "cyan": ((84, 106),), "purple": ((125, 168),)}


def _in_family(H, colour):
    m = np.zeros(H.shape, bool)
    for lo, hi in FAMILY[colour]:
        m |= (H >= lo) & (H < hi)
    return m


def station_mask(bgr: np.ndarray, colour: str | None = None) -> np.ndarray:
    """The held brick's silhouette in a station crop (side_crop centres the brick): its own hue from the crop's centre,
    saturated pixels of that hue (dark faces included), the component at the centre, filled to its convex hull (marks,
    tube openings and shadowed faces inside stay), dilated a little."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[..., i].astype(np.int32) for i in range(3))
    c = (slice(int(h * 0.3), int(h * 0.7)), slice(int(w * 0.3), int(w * 0.7)))
    sat = (S[c] >= 90) & (V[c] >= 30)
    fam = None
    if colour in FAMILY:
        # the brick's known colour (the chain knows it): the crop centre may show the jaw or a plate behind instead
        # (05:20: the held brick sat low in the chain's crops and the mask took the green plate behind it). Its own
        # pixels = saturated pixels in the colour's hue range; the reference hue = their dominant hue.
        fam = _in_family(H, colour)
        sat = (S >= 90) & (V >= 30) & fam
        c = (slice(None), slice(None))
        if sat.sum() < 50:
            return np.ones((h, w), bool)
        hist = np.bincount(H[sat], minlength=180).astype(float)
        hue = int(np.argmax(np.convolve(np.r_[hist[-8:], hist, hist[:8]], np.ones(9), "same")[8:-8]))
    else:
        if sat.sum() < 50:
            return np.ones((h, w), bool)
        # dominant hue in the centre (circular histogram, 180 bins)
        hist = np.bincount(H[c][sat], minlength=180).astype(float)
        hist = np.convolve(np.r_[hist[-8:], hist, hist[:8]], np.ones(9), "same")[8:-8]
        hue = int(np.argmax(hist))
    s_ref = float(np.median(S[c][sat & (np.minimum(abs(H[c] - hue), 180 - abs(H[c] - hue)) <= 10)]))
    dh = np.minimum(abs(H - hue), 180 - abs(H - hue))
    # a known colour: the whole hue range (lit and shaded faces of one brick differ by more than 12); else +-12
    near_hue = (fam | (dh <= 12)) if fam is not None else (dh <= 12)   # range + the brick's own hue (an orange
                                                                         # brick's shaded face is redder than "orange")
    m = (near_hue & (S >= max(70, 0.55 * s_ref)) & (V >= 20)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.ones((h, w), bool)
    centre = np.array([w / 2, h / 2])
    k = 1 + int(np.argmax([stats[i, 4] / (1 + (np.hypot(*(cent[i] - centre)) / (0.15 * w)) ** 2) for i in range(1, n)]))
    blob = (lab == k).astype(np.uint8)
    # pieces of the same brick cut apart by a jaw or a mark: join components whose bulk lies near the main blob
    near = cv2.dilate(blob, np.ones((15, 15), np.uint8))
    for i in range(1, n):
        if i != k and stats[i, 4] > 150 and (near & (lab == i)).sum() > 0.2 * stats[i, 4]:
            blob |= (lab == i).astype(np.uint8)
    hull = cv2.convexHull(cv2.findNonZero(blob))
    out = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(out, hull, 1)
    return cv2.dilate(out, np.ones((7, 7), np.uint8)) > 0
