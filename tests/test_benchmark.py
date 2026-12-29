import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tabletop.benchmark import BenchBaseline, contracts, run_episode
from tabletop.benchmark_scene import benchmark_model
from tabletop.sim import SimRobot
from tabletop.tasks import TASKS


class PacedSimRobot(SimRobot):
    """Settle between individual waypoints as the broker adapter does."""

    def move(self, waypoints, *, deadline):
        for waypoint in waypoints:
            super().move([waypoint], deadline=deadline)


@pytest.mark.parametrize("task", TASKS.values(), ids=TASKS)
def test_paired_benchmark_episode(task, model_and_station):
    _, station, camera = model_and_station
    camera = replace(camera, width=800, height=600)
    assets = Path(os.environ.get("TABLETOP_TEST_ASSETS", ".assets/so101"))
    robot = SimRobot(benchmark_model(assets, station, camera, task), station, camera)
    try:
        normal, recovery = [run_episode(robot, task, condition, 42, BenchBaseline(task), time_limit=30)
                            for condition in ("normal", "recovery")]
    finally:
        robot.close()
    assert normal["passed"] and recovery["passed"]
    assert normal["disturbance"] is None
    assert recovery["disturbance"]["part"] == task.moved_part
    assert recovery["disturbance"]["displacement_m"] >= .02
    assert recovery["disturbance"]["completed_sim_s"] > recovery["disturbance"]["approach_sim_s"]
    for part in task.parts:
        np.testing.assert_allclose(normal["initial_poses"][part.id], recovery["initial_poses"][part.id])
    for outcome in (normal, recovery):
        assert outcome["history"][-1]["result"]["status"] == "confirmed"
        assert all(outcome["simulator_score"]["checks"].values())
        assert all("simulator_score" not in entry["result"] and "disturbance" not in entry["result"]
                   for entry in outcome["history"])
    assert ("slide" in contracts(task)) == bool(task.rails)


@pytest.mark.parametrize("task_id", ("bridge", "drawer"))
def test_contact_tasks_with_broker_waypoint_pacing(task_id, model_and_station):
    _, station, camera = model_and_station
    task = TASKS[task_id]
    camera = replace(camera, width=800, height=600)
    assets = Path(os.environ.get("TABLETOP_TEST_ASSETS", ".assets/so101"))
    robot = PacedSimRobot(benchmark_model(assets, station, camera, task), station, camera)
    try:
        for condition in ("normal", "recovery"):
            result = run_episode(robot, task, condition, 42, BenchBaseline(task), time_limit=30)
            assert result["passed"], result["reason"]
    finally:
        robot.close()
