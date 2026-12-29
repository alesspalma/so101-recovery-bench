"""Camera-guided pick and place skills shared by simulation and the SDK robot."""

import logging
from time import monotonic

import numpy as np

from .kinematics import Kinematics, PlanningError
from .perception import Observation, Perception
from .robot import Frame, Robot, RobotError
from .station import Station

LOG = logging.getLogger(__name__)
OBJECT_ID = "red_block"
TRAY_ID = "tray"
GOAL = "red_block_in_tray"
APPROACHES = ("center", "offset")


class Skills:
    def __init__(self, robot: Robot, kinematics: Kinematics, perception: Perception, station: Station):
        self.robot = robot
        self.kinematics = kinematics
        self.perception = perception
        self.station = station
        self.latest: Observation | None = None
        self.grasp = "empty"
        self.last_frame_id = -1
        self.last_capture = 0.0
        self.settled_at = 0.0

    def _frame(self, deadline: float) -> Frame:
        if monotonic() >= deadline:
            raise RobotError("skill deadline exceeded before image acquisition")
        after = max(self.settled_at, self.last_capture)
        frame = self.robot.fresh_rgb(after=after, deadline=deadline)
        if frame.id <= self.last_frame_id or frame.captured_at <= after:
            raise RobotError("camera returned an old frame")
        self.last_frame_id = frame.id
        self.last_capture = frame.captured_at
        return frame

    def _observe(self, deadline: float) -> dict:
        self.latest = self.perception.observe(self._frame(deadline))
        return self.latest.as_dict()

    def _move(self, name: str, waypoints: list[np.ndarray], deadline: float, *, held=False) -> None:
        q = self.robot.joints(deadline=deadline)
        self.kinematics.check_path(q[:5], waypoints, q[5])
        if held:
            # The held block can rotate with the tool. Bound its full half-diagonal
            # plus the offset from its centre to the TCP during horizontal moves.
            min_height = self.station.tray_rim + np.linalg.norm(self.station.block_size) / 2 + 0.008
            start = q[:5]
            for end in waypoints:
                count = max(1, int(np.ceil(np.max(np.abs(end - start)) / 0.04)))
                if any(self.kinematics.fk(point)[0][2] < min_height for point in np.linspace(start, end, count + 1)):
                    raise PlanningError("held block lacks transit clearance over the tray rim")
                start = end
        LOG.debug("motion %s, %d waypoint(s), arm target rad=%s", name, len(waypoints), np.round(waypoints[-1], 4).tolist())
        self.robot.move(waypoints, deadline=deadline)
        self.settled_at = monotonic()

    def _check_jaw_sweep(self, arm: np.ndarray, start: float, end: float) -> None:
        for jaw in np.linspace(start, end, 12):
            self.kinematics.clearance(arm, jaw)

    def _jaw(self, opened: bool, deadline: float) -> None:
        q = self.robot.joints(deadline=deadline)
        target = self.station.jaw_open if opened else self.station.jaw_closed
        self._check_jaw_sweep(q[:5], q[5], target)
        LOG.debug("gripper %s", "open" if opened else "close")
        self.robot.grip(opened, deadline=deadline)
        self.settled_at = monotonic()

    def _inspect(self, deadline: float) -> dict:
        samples = []
        for index, xyz in enumerate(self.station.inspection, start=1):
            target = self.kinematics.solve(xyz, self.robot.joints(deadline=deadline)[:5])
            self._move(f"inspect {index}", [target], deadline, held=True)
            frame = self._frame(deadline)
            tcp, rotation = self.kinematics.fk(self.robot.joints(deadline=deadline)[:5])
            samples.append((frame, tcp, rotation))
        status, reason, evidence = self.perception.assess_grasp(samples)
        self.grasp = "held" if status == "held" else "uncertain"
        result = {"status": status, "reason": reason, "inspection": evidence}
        if status == "missed_grasp":
            self._jaw(True, deadline)
            self.grasp = "empty"
            result["observation"] = self._observe(deadline)
        return result

    def observe(self, *, deadline: float) -> dict:
        if self.grasp == "uncertain":
            return self._inspect(deadline)
        if self.grasp == "held":
            frame = self._frame(deadline)
            probe = self.perception.confirm_visible_hold(frame, *self.kinematics.fk(self.robot.joints(deadline=deadline)[:5]))
            if probe["near_gripper"]:
                return {"status": "held", "inspection": [probe]}
            self.grasp = "uncertain"
            return {"status": "unknown", "reason": "previously held block is no longer visible at the gripper", "inspection": [probe]}
        obs = self._observe(deadline)
        return {"status": obs["visibility"], "observation": obs}

    def pick(self, object_id: str, approach: str, *, deadline: float) -> dict:
        if object_id != OBJECT_ID or approach not in APPROACHES:
            return {"status": "invalid_arguments", "reason": "invalid object or grasp approach"}
        if self.grasp != "empty":
            return {"status": "precondition_failed", "reason": "establish an empty gripper before picking"}
        observation = self._observe(deadline)
        result = {"observation": observation, "approach": approach}
        if observation["xy"] is None:
            return {**result, "status": "unknown", "reason": observation["reason"]}
        if observation["in_tray"]:
            return {**result, "status": "already_in_tray"}
        if not self.station.in_pickup(observation["xy"]):
            return {**result, "status": "out_of_reach", "reason": "observed block centre is outside the validated pickup region"}
        xy = np.asarray(observation["xy"])
        yaw = np.pi / 2
        if approach == "offset":
            xy = xy + [0.002, 0.001]
            yaw -= 0.07
        target = np.r_[xy, self.station.grasp_height]
        hover_xyz = np.r_[target[:2], self.station.hover_height]
        q = self.robot.joints(deadline=deadline)
        try:
            hover = self.kinematics.solve(hover_xyz, q[:5], yaw=yaw)
            self.kinematics.check_path(q[:5], [hover], self.station.jaw_open)
            descent = self.kinematics.vertical(hover, target, self.station.jaw_open, yaw=yaw)
            self._check_jaw_sweep(descent[-1], self.station.jaw_open, self.station.jaw_closed)
            lift = self.kinematics.vertical(descent[-1], hover_xyz, self.station.jaw_closed, yaw=yaw)
        except PlanningError as exc:
            return {**result, "status": "out_of_reach", "reason": str(exc)}
        result["target_xyz"] = np.round(target, 5).tolist()
        self._jaw(True, deadline)
        self._move("pick approach", [hover], deadline)
        self._move("pick descent", descent, deadline)
        self.grasp = "uncertain"
        self._jaw(False, deadline)
        self._move("pick lift", lift, deadline)
        return {**result, **self._inspect(deadline), "pick_observation": observation}

    def place(self, tray_id: str, *, deadline: float) -> dict:
        if tray_id != TRAY_ID:
            return {"status": "invalid_arguments", "reason": "invalid tray"}
        if self.grasp != "held":
            return {"status": "precondition_failed", "reason": "place requires a visually confirmed held object"}
        frame = self._frame(deadline)
        q = self.robot.joints(deadline=deadline)
        evidence = self.perception.confirm_visible_hold(frame, *self.kinematics.fk(q[:5]))
        if not evidence["near_gripper"]:
            self.grasp = "uncertain"
            return {"status": "unknown", "reason": "fresh pre-place view did not confirm the block at the gripper", "inspection": [evidence]}
        xy = self.station.tray_xy
        hover_xyz = np.r_[xy, self.station.hover_height]
        release = np.r_[xy, self.station.tray_rim + np.linalg.norm(self.station.block_size) / 2 + 0.011]
        hover = self.kinematics.solve(hover_xyz, q[:5])
        down = self.kinematics.vertical(hover, release, q[5])
        self._check_jaw_sweep(down[-1], q[5], self.station.jaw_open)
        retreat = self.kinematics.vertical(down[-1], hover_xyz, self.station.jaw_open)
        self._move("tray transit", [hover], deadline, held=True)
        self._move("tray descent", down, deadline)
        self.grasp = "uncertain"
        self._jaw(True, deadline)
        self.grasp = "empty"
        self._move("tray retreat", retreat, deadline)
        return {"status": "released", "pre_place_evidence": evidence, "observation": self._observe(deadline)}

    def verify(self, goal: str, *, deadline: float) -> dict:
        if goal != GOAL:
            return {"status": "invalid_arguments", "reason": "unsupported verification goal"}
        if self.grasp != "empty":
            return {"status": "unknown", "reason": "tray verification requires an empty gripper and a clear view"}
        obs = self._observe(deadline)
        status = {True: "confirmed", False: "not_in_tray", None: "unknown"}[obs["in_tray"]]
        return {"status": status, "observation": obs}

    def ask_for_help(self, reason: str, *, deadline: float) -> dict:
        return {"status": "help_requested", "reason": reason}
