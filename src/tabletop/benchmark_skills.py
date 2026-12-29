"""Reusable RGB-guided pick, place, and prismatic fixture skills."""

from math import atan2, cos, pi, sin

import numpy as np

from .kinematics import PlanningError
from .skills import Skills
from .tasks import rotation


class BenchSkills(Skills):
    def __init__(self, robot, kinematics, vision, station, on_approach=None):
        super().__init__(robot, kinematics, vision, station)
        self.task = vision.task
        self.held = None
        self.hold_offset = None
        self.hold_yaw = None
        self.pending_grasp = None
        self.on_approach = on_approach
        self.closed_evidence = {}

    def _snapshot(self, deadline):
        self.latest = self.perception.observe(self._frame(deadline), held=self.held)
        for key, state in self.latest.fixtures.items():
            if "progress" in state:
                rail = self.perception.rails[key]
                value = np.clip(state["progress"], 0., 1.) * rail.length
                self.kinematics.data.joint(f"{key}_travel").qpos[0] = value
        return self.latest

    def _view(self, deadline):
        scene = self._snapshot(deadline)
        return {"observation": scene.as_dict(), "achieved": self.perception.achieved(scene)}

    def _clear_view(self, scene, deadline, *, parts=(), fixtures=()):
        if not (any(scene.parts[key]["visibility"] == "unknown" for key in parts) or
                any(scene.fixtures[key]["state"] == "unknown" for key in fixtures)):
            return scene
        viewpoint = (.191, -.121, .155)
        q = self.robot.joints(deadline=deadline)
        tcp, rot = self.kinematics.fk(q[:5])
        if np.linalg.norm(tcp - viewpoint) > .005:
            yaw = atan2(rot[1, 0], rot[0, 0]) if self.held else pi / 2
            target = self.kinematics.solve(viewpoint, q[:5], yaw=yaw)
            self._move("clear camera view", [target], deadline, held=self.held is not None)
        return self._snapshot(deadline)

    def observe(self, *, deadline):
        if self.pending_grasp is not None:
            part, offset, yaw = self.pending_grasp
            return {"object_id": part.id, **self._inspect_part(part, offset, yaw, deadline)}
        scene = self._snapshot(deadline)
        gated = {part for part, rail in self.task.access if scene.fixtures[rail]["state"] == "closed"}
        visible_parts = self.perception.parts.keys() - gated
        scene = self._clear_view(scene, deadline, parts=visible_parts, fixtures=scene.fixtures)
        return {"status": "visible", "observation": scene.as_dict(), "achieved": self.perception.achieved(scene)}

    def _inspect_part(self, part, expected_offset, expected_yaw, deadline):
        samples = []
        for i, position in enumerate(self.station.inspection, start=1):
            q = self.robot.joints(deadline=deadline)
            _, rot = self.kinematics.fk(q[:5])
            yaw = atan2(rot[1, 0], rot[0, 0])
            target = self.kinematics.solve(position, q[:5], yaw=yaw)
            self._move(f"inspect {i}", [target], deadline, held=True)
            frame = self._frame(deadline)
            tcp, rot = self.kinematics.fk(self.robot.joints(deadline=deadline)[:5])
            near, pose = self.perception.lifted(frame, part, tcp, rot, expected_offset)
            samples.append((frame, near, pose))
        evidence = [{"frame_id": frame.id, "near_gripper": near} for frame, near, _ in samples]
        if all(sample[1] for sample in samples):
            image_motion = samples[1][2][0] - samples[0][2][0]
            tool_motion = samples[1][2][1] - samples[0][2][1]
            if np.linalg.norm(image_motion - tool_motion) < max(14., .34 * np.linalg.norm(tool_motion)):
                self.hold_offset = expected_offset
                self.hold_yaw = expected_yaw
                self.held = part.id
                self.pending_grasp = None
                return {"status": "held", "inspection": evidence}
        static = [self.perception.observe(sample[0]).parts[part.id] for sample in samples]
        if (not any(sample[1] for sample in samples) and all("xy" in view for view in static)
                and np.linalg.norm(np.subtract(static[0]["xy"], static[1]["xy"])) < .005):
            self._jaw(True, deadline)
            self.held = None
            self.pending_grasp = None
            return {"status": "missed_grasp", "reason": "part stayed on its support as the gripper moved",
                    "inspection": evidence, **self._view(deadline)}
        self.held = part.id
        self.pending_grasp = (part, expected_offset, expected_yaw)
        return {"status": "unknown", "reason": "two RGB views could not confirm a held or stationary part",
                "inspection": evidence}

    def pick(self, object_id, *, deadline):
        if self.held is not None:
            return {"status": "precondition_failed", "reason": "gripper is already holding a part"}
        scene = self._snapshot(deadline)
        for part_id, rail in self.task.access:
            if part_id == object_id and scene.fixtures[rail]["state"] != "open":
                return {"status": "precondition_failed", "reason": f"{rail} must be open before reaching {object_id}"}
        pose = scene.parts[object_id]
        if "xy" not in pose:
            return {"status": "unknown", "reason": f"{object_id} is not visible", "observation": scene.as_dict()}
        part = self.perception.parts[object_id]
        if pose["support_height_m"] >= .02:
            return {"status": "precondition_failed", "reason": "part is already on an elevated support"}
        angle = pose["yaw_rad"]
        if part.symmetric:
            angle = (angle + pi / 2) % pi - pi / 2
        yaw = angle + pi / 2
        xy = np.asarray(pose["xy"]) + rotation(angle) @ np.array([part.grasp_x, 0.])
        target = np.r_[xy, pose["support_height_m"] + part.pinch_height]
        hover = np.r_[xy, self.station.hover_height]
        q = self.robot.joints(deadline=deadline)
        try:
            pre = self.kinematics.solve(hover, q[:5], yaw=yaw)
            self.kinematics.check_path(q[:5], [pre], self.station.jaw_open)
            descent = self.kinematics.vertical(pre, target, self.station.jaw_open, yaw=yaw)
            self._check_jaw_sweep(descent[-1], self.station.jaw_open, self.station.jaw_closed)
            lift = self.kinematics.vertical(descent[-1], hover, self.station.jaw_closed, yaw=yaw)
        except PlanningError as exc:
            return {"status": "out_of_reach", "reason": str(exc), "observation": scene.as_dict()}
        self._jaw(True, deadline)
        if self.on_approach:
            self.on_approach(object_id)
        self._move("pick approach", [pre], deadline)
        self._move("pick descent", descent, deadline)
        self._jaw(False, deadline)
        self._move("pick lift", lift, deadline)
        relative = rotation(yaw).T @ (np.asarray(pose["xy"]) - xy)
        inspection = self._inspect_part(part, relative, angle - yaw, deadline)
        return {"object_id": object_id, "target_xyz": target.tolist(), "observation": scene.as_dict(), **inspection}

    def place(self, destination_id, *, deadline):
        if self.held is None or self.hold_offset is None:
            return {"status": "precondition_failed", "reason": "place requires a visually confirmed held part"}
        scene = self._snapshot(deadline)
        zone = self.perception.zones[destination_id]
        scene = self._clear_view(scene, deadline, parts=zone.supports, fixtures=(zone.slide,) if zone.slide else ())
        if zone.slide and scene.fixtures[zone.slide]["state"] != "open":
            return {"status": "precondition_failed", "reason": f"{zone.slide} is not open"}
        if any(key != self.held for key in scene.occupancy[destination_id]):
            return {"status": "precondition_failed", "reason": f"{destination_id} is occupied",
                    "observation": scene.as_dict()}
        ready = self.perception.achieved(scene)
        for support in zone.supports:
            if not any(goal.part == support and goal.zone in ready for goal in self.task.goals):
                return {"status": "precondition_failed", "reason": f"seat {support} before placing on {destination_id}",
                        "observation": scene.as_dict()}
        part = self.perception.parts[self.held]
        q = self.robot.joints(deadline=deadline)
        tcp, rot = self.kinematics.fk(q[:5])
        near, _ = self.perception.lifted(self._frame(deadline), part, tcp, rot, self.hold_offset)
        if not near:
            self.pending_grasp = (part, self.hold_offset, self.hold_yaw)
            self.hold_offset = self.hold_yaw = None
            return {"status": "unknown", "reason": "fresh RGB could not recheck the held part"}
        yaw = atan2(rot[1, 0], rot[0, 0]) if zone.yaw is None else zone.yaw - self.hold_yaw
        xy = self.perception.centre(zone, scene.fixtures) - rotation(yaw) @ self.hold_offset
        hover = np.r_[xy, max(self.station.hover_height, zone.floor + .074)]
        release = np.r_[xy, zone.floor + part.pinch_height + (.009 if zone.pocket else .006)]
        pre = self.kinematics.solve(hover, q[:5], yaw=yaw)
        descent = self.kinematics.vertical(pre, release, q[5], yaw=yaw)
        self._check_jaw_sweep(descent[-1], q[5], self.station.jaw_open)
        retreat = self.kinematics.vertical(descent[-1], hover, self.station.jaw_open, yaw=yaw)
        self._move("place transit", [pre], deadline, held=True)
        self._move("place descent", descent, deadline)
        self._jaw(True, deadline)
        self.held = self.hold_offset = self.hold_yaw = None
        self._move("place retreat", retreat, deadline)
        return {"status": "released", "destination": destination_id, **self._view(deadline)}

    def slide(self, fixture_id, target_state, *, deadline):
        if self.held is not None:
            return {"status": "precondition_failed", "reason": "slide requires an empty gripper"}
        view = self._view(deadline)
        scene = self.latest
        rail = self.perception.rails[fixture_id]
        current = scene.fixtures[fixture_id]
        if "handle_xy" not in current:
            return {"status": "unknown", "reason": "handle pose could not be measured in RGB", **view}
        if current["state"] == target_state:
            return {"status": "already_set", **view}
        if target_state == "closed" and not set(rail.requires_closed) <= set(view["achieved"]):
            return {"status": "precondition_failed", "reason": "check the required placements before closing", **view}
        origin = np.r_[current["handle_xy"], rail.handle[2]]
        end = np.r_[rail.handle[:2], rail.handle[2]]
        if target_state == "open":
            end[:2] += rail.travel
        yaw = pi / 2
        q = self.robot.joints(deadline=deadline)
        hover_height = max(.109, rail.handle[2] + .043)
        above = np.r_[origin[:2], hover_height]
        away = np.r_[end[:2], hover_height]
        k = self.kinematics
        pre = k.solve(above, q[:5], yaw=yaw)
        k.check_path(q[:5], [pre], self.station.jaw_open)
        self._move("slide approach", [pre], deadline)
        bodies = [rail.id, *(zone.id for zone in self.task.zones if zone.slide == rail.id)]
        k.controlled_contact_bodies = {k.model.body(str(name)).id for name in bodies}
        try:
            down = k.vertical(pre, origin, self.station.jaw_open, yaw=yaw)
            path = k.vertical(down[-1], end, self.station.jaw_closed, yaw=yaw)
            retreat = k.vertical(path[-1], away, self.station.jaw_open, yaw=yaw)
            self._move("slide grasp", down, deadline)
            self._jaw(False, deadline)
            self._move("slide travel", path, deadline)
            self._jaw(True, deadline)
            self._move("slide retreat", retreat, deadline)
        finally:
            k.controlled_contact_bodies.clear()
        outcome = self._view(deadline)
        reached = self.latest.fixtures[fixture_id]["state"] == target_state
        if reached and target_state == "closed":
            self.closed_evidence[fixture_id] = (scene.frame_id, set(view["achieved"]))
        return {"status": target_state if reached else "unknown", **outcome}

    def verify(self, *, deadline):
        scene = self._snapshot(deadline)
        visible_goals = tuple(goal.part for goal in self.task.goals if
                              self.perception.zones[goal.zone].slide not in self.closed_evidence)
        scene = self._clear_view(scene, deadline, parts=visible_goals, fixtures=scene.fixtures)
        view = {"observation": scene.as_dict(), "achieved": self.perception.achieved(scene)}
        achieved = set(view["achieved"])
        closed = []
        for rail in self.task.rails:
            if self.latest.fixtures[rail.id]["state"] == "closed":
                closed.append(rail.id)
                if rail.id in self.closed_evidence:
                    frame, goals = self.closed_evidence[rail.id]
                    achieved.update(goals & {zone.id for zone in self.task.zones if zone.slide == rail.id})
        pending = [f"{goal.part} in {goal.zone}" for goal in self.task.goals if goal.zone not in achieved]
        pending.extend(f"{rail.id} closed" for rail in self.task.rails if rail.id not in closed)
        return {"status": "incomplete" if pending or self.held else "confirmed", "pending": pending,
                "pre_close_frames": {key: evidence[0] for key, evidence in self.closed_evidence.items()}, **view}
