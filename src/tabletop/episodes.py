"""Seeded fixture scenarios and scores for repeatable MuJoCo experiments."""

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .agent import Planner, run_agent
from .calibration import Calibration
from .kinematics import Kinematics
from .perception import Perception
from .sim import ExternalBlockMove, SimFixture, SimRobot
from .skills import Skills
from .station import Station

LOG = logging.getLogger(__name__)
SCENARIOS = ("nominal", "moved-block")


def seeded_pickups(station: Station, count: int, seed: int):
    rng = np.random.default_rng(seed)
    cells = rng.permutation(4)
    low = np.array([station.pickup_x[0], station.pickup_y[0]]) + 0.002
    high = np.array([station.pickup_x[1], station.pickup_y[1]]) - 0.002
    for index in range(count):
        cell = cells[index % 4]
        fractions = (np.array([cell // 2, cell % 2]) + rng.random(2)) / 2
        yield low + (high - low) * fractions


class Video:
    def __init__(self, path: Path, size: tuple[int, int]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, size)
        if not self.writer.isOpened():
            raise ValueError(f"could not create MP4 at {path}")

    def write(self, rgb):
        self.writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        self.writer.release()


def _caption_external_move(rgb, external: ExternalBlockMove):
    moving = external.started_at is not None and external.robot.data.time - external.started_at < 1.8
    caption = "Simulated external move" if moving else "Moved block recovery"
    frame = rgb.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(caption, font, 0.61, 1)[0][0]
    cv2.rectangle(frame, (12, 12), (width + 34, 45), (24, 34, 45), -1)
    cv2.putText(frame, caption, (23, 35), font, 0.61, (248, 250, 252), 1, cv2.LINE_AA)
    return frame


def run_sim_episode(robot: SimRobot, scenario: str, xy, planner: Planner, instruction: str, time_limit: float,
                    *, adapter=None, on_tool_result: Callable[[dict], None] | None = None) -> dict:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown simulation scenario: {scenario}")
    fixture = SimFixture(robot)
    external = ExternalBlockMove(fixture, xy) if scenario == "moved-block" else None
    video_output, physics_callback = robot.on_video_frame, robot.on_physics_step
    if external:
        robot.on_physics_step = external.step
        if video_output:
            robot.on_video_frame = lambda rgb: video_output(_caption_external_move(rgb, external))
    try:
        fixture.reset(xy)
        initial = fixture.block_xyz().tolist()
        LOG.info("%s | simulated start XY (%.3f, %.3f) m", scenario, initial[0], initial[1])
        calibration = Calibration.from_mujoco(robot.data, robot.camera)
        vision = Perception(calibration, robot.station)
        skills = Skills(adapter or robot, Kinematics(robot.model), vision, robot.station)
        result = asyncio.run(run_agent(skills, planner, instruction, time_limit=time_limit, on_tool_result=on_tool_result))
    finally:
        if external:
            external.clear_force()
            robot.on_video_frame, robot.on_physics_step = video_output, physics_callback
    scored = fixture.scored_in_tray()
    missed = sum(entry["result"]["status"] == "missed_grasp" for entry in result["history"])
    goal_reached = result["status"] == "confirmed" and scored
    if external:
        result["external_move"] = external.event
    result.update(scenario=scenario, initial_xyz=initial,
                  final_xyz=fixture.block_xyz().tolist(), scored_in_tray=scored, missed_grasps=missed,
                  recovered=bool(goal_reached and missed), goal_reached=goal_reached)
    LOG.info("%s | %s in %.2fs | simulator in-tray check %s | missed grasps %d",
             scenario, result["status"], result["elapsed_s"], "passed" if scored else "failed", missed)
    return result


def expected_outcome(episode: dict) -> bool:
    if episode["scenario"] == "moved-block":
        move = episode["external_move"]
        return bool(move and move["displacement_m"] > 0.02 and episode["missed_grasps"] == 1 and episode["recovered"])
    return episode["goal_reached"] and episode["missed_grasps"] == 0
