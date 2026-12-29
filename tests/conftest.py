import os
from pathlib import Path

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from tabletop.scene import load_model
from tabletop.sim import SimRobot
from tabletop.station import load_station


@pytest.fixture(scope="session")
def model_and_station():
    station, camera = load_station()
    model = load_model(Path(os.environ.get("TABLETOP_TEST_ASSETS", ".assets/so101")), station, camera)
    return model, station, camera


@pytest.fixture(scope="session")
def sim(model_and_station):
    robot = SimRobot(*model_and_station)
    try:
        yield robot
    finally:
        robot.close()
