"""Anomalib as the decision-maker, the YOLO classifier as stage 2, and a record of every view for a later UI.

The challenge rubric scores defect detection with Anomalib and asks for a structured defect signal that the rest of
the workflow consumes: {label, score, region}. Here:

- Stage 1, PatchCore (Anomalib, exported to OpenVINO) scores every station view of the brick (the camera it was
  fitted on; refitted on the real setup on that camera's views of plain bricks, src/sorter/refit.py). Its scores are
  normalized so the threshold chosen on validation crops sits at 0.5: at or above PC_SURE a view is surely
  anomalous, at or below PC_LOW clean, in between PatchCore is unsure.
- Stage 2, the classifier names the mark (a circle goes to the blue box, any other defect to the red one) and breaks
  the ties in PatchCore's unsure band.
- The brick: a surely anomalous view, or a view the classifier calls a defect with >= STRONG, makes it defective
  (unless the classifier calls every surely anomalous view good with >= CLS_SURE: the two disagree, unsure). Every
  station view clean: good. PatchCore unsure but no view above PC_HIGH: good when the classifier calls every view
  good (mean >= CLS_GOOD). A view above PC_HIGH that the classifier calls a defect too: that defect. Anything else
  is unsure; the sorter then looks again and, still unsure, rejects the brick. A render-trained classifier can only
  clear PatchCore's lower band: on real bricks it is the weaker of the two.
- The signal: label (good / a defect class / unsure), score (the highest station view score), region (the
  anomalous area's box in the image of that view), mark (stage 2's class) and decided_by (patchcore, classifier
  or both).

Face records (for a later UI that unfolds the six faces of a rejected brick, with the defect where it was seen):
every station view stores which faces of the held brick it shows and where their corners are in the image, from the
arm's pose and the grasp (the jaws close across the brick's short side, the tool points down).
"""
import numpy as np

PC_SURE, PC_HIGH, PC_LOW = 0.8, 0.6, 0.4   # PatchCore score (normalized, threshold 0.5): surely anomalous, leaning, clean
CLS_SURE = 0.9               # stage 2 calling every surely anomalous view good this surely: the two disagree
STRONG = 0.9                 # stage 2 calling a view a defect this surely: defective whatever PatchCore says
CLS_GOOD = 0.85              # mean good probability of stage 2 over all views that settles PatchCore's unsure band
CLS_CLEARS = 'high'          # up to which PatchCore score the classifier may clear a view: 'high' (PC_HIGH, the default:
                             # on real bricks the render-trained classifier is the weaker model) or 'sure' (PC_SURE; in
                             # the simulation 37 instead of 32 of 48 bricks right, 1 instead of 4 good bricks rejected)
CIRCLE_MIN = 0.65            # mean circle probability over the anomalous views for the blue box
FACES = ('top', 'bottom', '+x', '-x', '+y', '-y')


def station_view(v):
    """A view of the station camera (PatchCore's camera); others are wrist views, judged by the classifier."""
    return v is not None and len(v) > 5 and v[5] == 'inspect'


def vote(views, names):
    """(decision, signal) over judged views [(class, confidence, PatchCore score, class probabilities, region,
    camera)]; None entries are views that did not see the brick. PatchCore judges the station views, the camera it
    was fitted on; the classifier judges all views. Without any station view: (None, None), and the sorter keeps its
    classifier rule. The signal says what decided: patchcore, classifier or both."""
    seen = [v for v in views if v is not None]
    station = [v for v in seen if station_view(v)]
    if not station:
        return None, None
    good = names.index('good')
    best = max(station, key=lambda v: v[2])

    def mark_of(vs):
        probs = np.mean([v[3] for v in vs], axis=0)
        probs[good] = -1
        order = [names[i] for i in np.argsort(-probs)]
        return order[0] if order[0] != 'circle' or probs.max() >= CIRCLE_MIN else order[1]
    pc_sure = [v for v in station if v[2] >= PC_SURE]
    cls_sure = [v for v in seen if v[0] != 'good' and v[1] >= STRONG]
    mark = None
    if pc_sure or cls_sure:
        sure = pc_sure + cls_sure
        disagree = all(v[3][good] >= CLS_SURE for v in sure)  # stage 2 names no mark where PatchCore is sure
        mark = None if disagree else mark_of(sure)
        decision = 'unsure' if disagree else mark
        by = 'both' if pc_sure and (cls_sure or not disagree) else 'patchcore' if pc_sure else 'classifier'
    elif all(v[2] <= PC_LOW for v in station):
        decision, by = 'good', 'patchcore'
    elif (all(v[2] < (PC_SURE if CLS_CLEARS == 'sure' else PC_HIGH + 1e-9) for v in station)
          and all(v[0] == 'good' for v in seen) and np.mean([v[3][good] for v in seen]) >= CLS_GOOD):
        decision, by = 'good', 'both'  # PatchCore unsure but not leaning, the classifier sure it is plain
    else:
        leaning = [v for v in station if v[2] >= PC_HIGH and v[0] != 'good']
        mark = mark_of(leaning) if leaning else None
        decision, by = mark or 'unsure', 'both'  # both lean to a defect, or nothing settles it
    region = best[4] if len(best) > 4 and best[2] > PC_LOW else None
    return decision, {'label': decision, 'score': round(float(best[2]), 3), 'region': region, 'mark': mark,
                      'decided_by': by}


def doubtful(view):
    """A view worth a second look from a slightly different angle (station: PatchCore not clean; wrist: the
    classifier not calling it good)."""
    if view is None:
        return False
    return view[2] > PC_LOW if station_view(view) else view[0] != 'good'


def cleared(view, conf=0.8):
    """A second look that shows the first was a false alarm (a glint, a stud edge)."""
    if view is None:
        return False
    return view[2] <= PC_LOW if station_view(view) else view[0] == 'good' and view[1] >= conf


def most_anomalous(views, names):
    """Index of the view that leans most towards a defect: PatchCore's score on station views, one minus the good
    probability on wrist views (unseen views last)."""
    good = names.index('good')
    lean = [-1. if v is None else v[2] if station_view(v) else 1 - v[3][good] for v in views]
    return int(np.argmax(lean))


def region_of(mask, x0, y0, side, size):
    """Box (x0, y0, x1, y1) in image pixels of the anomalous pixels of a PatchCore mask over a square crop, or None."""
    ys, xs = np.nonzero(np.asarray(mask).reshape(size, size))
    if not len(xs):
        return None
    k = side / size
    return [int(x0 + xs.min() * k), int(y0 + ys.min() * k), int(x0 + (xs.max() + 1) * k), int(y0 + (ys.max() + 1) * k)]


def held_faces(site_pos, site_rot, size, held):
    """World corners of the six faces of the brick held in the jaws: (face -> (4x3 corners, outward normal)).
    size: the brick's measured (long, short, height); held: (height, distance from its top to the gripper frame).
    The tool axis (site x) points down, the jaws close along site z (across the short side), the long side runs
    along site y. Face names in the brick's own frame: top/bottom along the height, +x/-x the ends of the long side,
    +y/-y the long sides (under the jaw pads)."""
    tool, along, across = site_rot[:, 0], site_rot[:, 1], site_rot[:, 2]
    long, short, height = size
    centre = site_pos + tool * (height / 2 - held[1])
    half = {'t': (tool, height / 2), 'a': (along, long / 2), 'c': (across, short / 2)}
    spec = {'top': ('t', -1), 'bottom': ('t', 1), '+x': ('a', 1), '-x': ('a', -1), '+y': ('c', 1), '-y': ('c', -1)}
    out = {}
    for face, (key, sign) in spec.items():
        n, h = half[key]
        c = centre + sign * n * h
        (u, hu), (w, hw) = [half[k] for k in half if k != key]
        corners = np.array([c + su * u * hu + sw * w * hw for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        out[face] = (corners, sign * n)
    return out


def face_record(view, name, faces, camera_pos, K, T, project, crop_box):
    """One station view for the face UI: which faces it shows (corners in image pixels; None when the face looks
    away from the camera), the crop, the score, the region and stage 2's class."""
    shown = {}
    for face, (corners, normal) in faces.items():
        if np.dot(normal, camera_pos - corners.mean(axis=0)) <= 0:
            shown[face] = None
            continue
        uv = [project(K, T, c) for c in corners]
        shown[face] = None if any(p is None for p in uv) else [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in uv]
    return {'view': name, 'faces': shown, 'crop': crop_box, 'score': None if view is None else round(float(view[2]), 3),
            'region': None if view is None or len(view) < 5 else view[4], 'class': None if view is None else view[0]}
