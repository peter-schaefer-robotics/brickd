"""GraspProbe hold-mode classification from jaw contacts (brick frame: x long, y short/closing, z up)."""
import numpy as np

from src.eval.grasp_probe import GraspProbe


def contact(normal, on_stud=False, force=1.0):
    return (np.zeros(3), np.asarray(normal, float), on_stud, force)


def test_opposing_side_faces_are_a_clamp():
    assert GraspProbe._mode({"a": [contact([0, 1, 0])], "b": [contact([0, -1, 0])]}) == "clamp"


def test_one_jaw_and_no_jaw():
    assert GraspProbe._mode({}) == "no_jaw"
    assert GraspProbe._mode({"a": [contact([0, 1, 0])]}) == "one_jaw"


def test_jaw_on_top_face_or_stud_is_not_a_clamp():
    assert GraspProbe._mode({"a": [contact([0, 0, 1])], "b": [contact([0, -1, 0])]}) == "top"
    assert GraspProbe._mode({"a": [contact([0, 1, 0], on_stud=True)], "b": [contact([0, -1, 0])]}) == "stud"


def test_adjacent_faces_are_a_wedge():
    assert GraspProbe._mode({"a": [contact([1, 0, 0])], "b": [contact([0, -1, 0])]}) == "other"


def test_strongest_contact_decides_per_jaw():
    jaws = {"a": [contact([0, 0, 1], force=0.2), contact([0, 1, 0], force=3.0)], "b": [contact([0, -1, 0])]}
    assert GraspProbe._mode(jaws) == "clamp"
