from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
import pytest

from tabletop.calibration import Calibration, fit_calibration
from tabletop.kinematics import Kinematics, PlanningError
from tabletop.perception import Perception
from tabletop.scene import TCP_NAME, TCP_OFFSET
from tabletop.sim import SimFixture
from tabletop.station import ARM_NAMES


def test_held_out_calibration_fit(tmp_path):
    output = tmp_path / "camera.json"
    report = fit_calibration(Path("config/calibration.example.json"), output)
    assert report["held_out_points"] == 4
    assert report["max_xy_error_mm"] < 0.03
    assert Calibration.read(output).size == (640, 480)
    with pytest.raises(ValueError, match="held-out XY error"):
        fit_calibration(Path("config/calibration.example.json"), output, max_error_m=0.000001)


@pytest.mark.parametrize("xy", [(0.235, -0.100), (0.277, -0.096), (0.241, -0.046), (0.277, -0.046), (0.254, -0.082)])
def test_rgb_localization_against_held_out_scene_positions(sim, xy):
    fixture = SimFixture(sim)
    fixture.reset(xy)
    calibration = Calibration.from_mujoco(sim.data, sim.camera)
    perception = Perception(calibration, sim.station)
    first = sim.fresh_rgb(after=monotonic(), deadline=monotonic() + 3)
    second = sim.fresh_rgb(after=first.captured_at, deadline=monotonic() + 3)
    assert first.id < second.id and first.captured_at < second.captured_at
    assert np.array_equal(first.rgb, second.rgb)
    observation = perception.observe(second)
    assert observation.visibility == "visible"
    assert not observation.in_tray
    assert np.linalg.norm(np.asarray(xy) - observation.xy) < 0.0015


def test_ik_fk_nominal_grid_and_clearance(model_and_station):
    model, station, _ = model_and_station
    kinematics = Kinematics(model)
    data = mj.MjData(model)
    solutions = []
    for x in np.linspace(*station.pickup_x, 5):
        for y in np.linspace(*station.pickup_y, 5):
            target = np.array([x, y, station.grasp_height])
            hover = kinematics.solve([x, y, station.hover_height], station.park)
            descent = kinematics.vertical(hover, target, station.jaw_open)
            kinematics.check_path(np.asarray(station.park), [hover], station.jaw_open)
            solutions.append(descent[-1])
            for name, value in zip(ARM_NAMES, descent[-1], strict=True):
                data.joint(name).qpos[0] = value
            mj.mj_forward(model, data)
            gripper = data.body("gripper")
            offset_from_body = gripper.xpos + gripper.xmat.reshape(3, 3) @ TCP_OFFSET
            position, rotation = kinematics.fk(descent[-1])
            assert np.allclose(position, data.site(TCP_NAME).xpos, atol=1e-10)
            assert np.allclose(position, offset_from_body, atol=1e-10)
            assert np.linalg.norm(position - target) < 0.0015
            assert rotation[2, 2] > 0.997
            assert np.all(kinematics.limits[:5, 0] <= descent[-1])
            assert np.all(descent[-1] <= kinematics.limits[:5, 1])
    assert np.ptp(np.array(solutions)[:, 2]) > 0.7
    with pytest.raises(PlanningError, match="IK failed"):
        kinematics.solve([0.60, 0, 0.017], station.park)
    with pytest.raises(PlanningError, match="out-of-bounds"):
        kinematics.clearance([2, 0, 0, 0, 0], station.jaw_open)
    with pytest.raises(PlanningError, match="clearance collision"):
        kinematics.clearance([1.32, -0.55, 1.24, 0.35, 0], station.jaw_open)
