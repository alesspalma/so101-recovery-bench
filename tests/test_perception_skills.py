from time import monotonic

import cv2
import numpy as np
import pytest

from tabletop.calibration import Calibration
from tabletop.kinematics import Kinematics
from tabletop.perception import Perception
from tabletop.robot import Frame, RobotError
from tabletop.sim import SimFixture
from tabletop.skills import GOAL, TRAY_ID, Skills


def _station(sim, xy=(0.263, -0.069)):
    SimFixture(sim).reset(xy)
    vision = Perception(Calibration.from_mujoco(sim.data, sim.camera), sim.station)
    return vision, Skills(sim, Kinematics(sim.model), vision, sim.station)


def test_ambiguous_occluded_and_tray_rim_are_unknown(sim):
    vision, _ = _station(sim)
    frame = sim.fresh_rgb(after=0, deadline=monotonic() + 3)
    ambiguous = frame.rgb.copy()
    cv2.rectangle(ambiguous, (105, 339), (125, 357), (255, 0, 0), -1)
    obs = vision.observe(Frame(frame.id + 1, frame.captured_at, ambiguous))
    assert obs.visibility == "unknown" and "multiple" in obs.reason
    obs = vision.observe(Frame(frame.id + 2, frame.captured_at, np.zeros_like(ambiguous)))
    assert obs.visibility == "unknown" and "occluded" in obs.reason
    assert obs.in_tray is None
    SimFixture(sim).reset((0.240, 0.062))
    obs = vision.observe(sim.fresh_rgb(after=0, deadline=monotonic() + 3))
    assert obs.in_tray is None and "tray rim" in obs.reason


def test_place_requires_grasp_and_verification_is_fresh(sim):
    _, skills = _station(sim)
    deadline = monotonic() + 8
    before = sim.joints()
    assert skills.place(TRAY_ID, deadline=deadline)["status"] == "precondition_failed"
    assert np.array_equal(before, sim.joints())
    result = skills.verify(GOAL, deadline=deadline)
    assert result["status"] == "not_in_tray"
    observation = skills.observe(deadline=deadline)["observation"]
    assert observation["frame_id"] > result["observation"]["frame_id"]
    assert observation["captured_at"] > result["observation"]["captured_at"]
    with pytest.raises(RobotError, match="outside actuator limits"):
        sim.move([np.array([2, 0, 0, 0, 0])], deadline=deadline)


def test_stale_camera_cannot_observe_twice(sim, monkeypatch):
    _, skills = _station(sim)
    frame = sim.fresh_rgb(after=0, deadline=monotonic() + 3)
    monkeypatch.setattr(sim, "fresh_rgb", lambda **_: frame)
    assert skills.observe(deadline=monotonic() + 3)["status"] == "visible"
    with pytest.raises(RobotError, match="old frame"):
        skills.verify(GOAL, deadline=monotonic() + 3)


def test_loss_of_red_after_lift_is_unknown(sim):
    vision, _ = _station(sim)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    kinematics = Kinematics(sim.model)
    samples = [(Frame(index, float(index), blank), *kinematics.fk(kinematics.solve(xyz, sim.station.park)))
               for index, xyz in enumerate(sim.station.inspection, start=1)]
    status, _, evidence = vision.assess_grasp(samples)
    assert status == "unknown"
    assert not any(item["near_gripper"] for item in evidence)
