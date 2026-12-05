"""Plain-language colour names for sim bricks (for natural-language prompts)."""
import numpy as np

COLORS = {"red": (0.8, 0.1, 0.1), "green": (0.1, 0.6, 0.2), "blue": (0.1, 0.3, 0.8), "yellow": (0.9, 0.8, 0.1),
          "orange": (0.95, 0.5, 0.1), "white": (0.9, 0.9, 0.9), "black": (0.1, 0.1, 0.1), "purple": (0.5, 0.2, 0.6),
          "pink": (0.95, 0.5, 0.7), "gray": (0.5, 0.5, 0.5), "brown": (0.45, 0.3, 0.15),
          "cyan": (0.1, 0.7, 0.85)}   # cyan added 2026-12-05 (the real rounded brick); far from every training colour


def color_name(model, body):
    bid = model.body(body).id
    rgbs = [model.geom_rgba[g][:3] for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_rgba[g][3] > 0.5]
    if model.geom_matid is not None:
        rgbs += [model.mat_rgba[model.geom_matid[g]][:3] for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_matid[g] >= 0]
    if not rgbs:
        return ""
    rgb = np.mean(rgbs, 0)
    return min(COLORS, key=lambda k: float(np.sum((np.array(COLORS[k]) - rgb) ** 2)))


def prompt_for(env, target):
    from src.sim.geometry import unsorted
    names = {b.name: (color_name(env.model, b.name), b.kind.split("_")[-1]) for b in unsorted(env)}
    color, size = names[target.name]
    others = [v for k, v in names.items() if k != target.name]
    if all(o[0] != color for o in others):
        return f"pick up the {color} brick"
    if all(o != (color, size) for o in others):
        return f"pick up the {color} {size} brick"
    return None
