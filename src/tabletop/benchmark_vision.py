"""RGB observations for the known-object tasks, in the calibrated robot frame."""

from dataclasses import asdict, dataclass
from math import atan2

import cv2
import numpy as np

from .perception import _blobs
from .tasks import rotation, yaw_error, zone_contains


@dataclass(frozen=True)
class SceneObservation:
    frame_id: int
    captured_at: float
    visibility: str
    parts: dict
    fixtures: dict
    occupancy: dict

    def as_dict(self):
        return asdict(self)


class BenchVision:
    def __init__(self, calibration, task):
        self.calibration = calibration
        self.task = task
        self.parts = {part.id: part for part in task.parts}
        self.zones = {zone.id: zone for zone in task.zones}
        self.rails = {rail.id: rail for rail in task.rails}

    def _blobs(self, hsv, hue, *, value=155, radius=6, minimum=3.5):
        h, s, v = hsv
        distance = np.abs(h.astype(np.int16) - hue)
        red_or_other = np.minimum(distance, 180 - distance) <= radius
        mask = (red_or_other & (s >= 145) & (v >= value)).astype(np.uint8) * 255
        return sorted(_blobs(mask, minimum), key=lambda blob: blob.area, reverse=True)

    def pixels(self, rgb):
        hsv = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        markers = {}
        for part in self.parts.values():
            first = self._blobs(hsv, part.hue)
            second = self._blobs(hsv, part.second_hue)
            if first and second and (len(first) == 1 or first[0].area > 2.5 * first[1].area) and (
                    len(second) == 1 or second[0].area > 2.5 * second[1].area):
                markers[part.id] = np.array([first[0].pixel, second[0].pixel])
        handles = {}
        for rail in self.rails.values():
            blobs = self._blobs(hsv, rail.marker_hue)
            if len(blobs) == 1:
                handles[rail.id] = blobs[0].pixel
        return markers, handles

    def _fixture_states(self, handles):
        states = {}
        for name, rail in self.rails.items():
            if name not in handles:
                states[name] = {"state": "unknown", "reason": "handle marker is occluded or ambiguous"}
                continue
            xy = self.calibration.intersect(handles[name], rail.handle[2] + .008)[0]
            travel = np.asarray(rail.travel)
            progress = float((xy - rail.handle[:2]) @ travel / rail.length ** 2)
            perpendicular = np.linalg.norm(xy - rail.handle[:2] - progress * travel)
            if perpendicular > .014 or not -.17 < progress < 1.17:
                states[name] = {"state": "unknown", "reason": "marker is outside the calibrated guide"}
                continue
            state = "open" if progress >= .90 else "closed" if progress <= .10 else "partial"
            states[name] = {"state": state, "progress": round(progress, 4), "handle_xy": xy.tolist()}
        return states

    def centre(self, zone, fixtures):
        centre = np.asarray(zone.xy)
        if zone.slide:
            rail = self.rails[zone.slide]
            progress = np.clip(fixtures[zone.slide].get("progress", 0.), 0., 1.)
            centre = centre + (progress - 1.) * np.asarray(rail.travel)
        return centre

    def pose_at(self, part, points, floor):
        projected = self.calibration.intersect(points, floor + part.height + .00035)
        vector = projected[1] - projected[0]
        yaw = atan2(vector[1], vector[0])
        position = projected.mean(axis=0) - rotation(yaw) @ np.array([0., part.tag_y])
        error = abs(np.linalg.norm(vector) / part.tag_spacing - 1.)
        return position, yaw, error

    def observe(self, frame, *, held=None):
        markers, handles = self.pixels(frame.rgb)
        fixtures = self._fixture_states(handles)
        parts = {}
        occupancy = {zone.id: [] for zone in self.zones.values()}
        for part in self.parts.values():
            if part.id == held:
                parts[part.id] = {"visibility": "held"}
                continue
            if part.id not in markers:
                parts[part.id] = {"visibility": "unknown", "reason": "top markers are occluded or ambiguous"}
                continue
            pixels = markers[part.id]
            floor = 0.
            xy, yaw, error = self.pose_at(part, pixels, floor)
            possible = []
            for zone in self.zones.values():
                if zone.supports and not any(goal.part == part.id and goal.zone == zone.id for goal in self.task.goals):
                    continue
                if zone.slide and fixtures[zone.slide]["state"] not in {"open", "closed"}:
                    continue
                position, angle, candidate_error = self.pose_at(part, pixels, zone.floor)
                centre = self.centre(zone, fixtures)
                if zone_contains(part, zone, position, angle, centre=centre, margin=-.005):
                    possible.append((zone.floor, candidate_error, zone.id, position, angle))
            if possible:
                # The highest matching support plane wins where a raised support
                # and the table project into different valid regions.
                floor, error, _, xy, yaw = max(possible, key=lambda match: (match[0], -match[1]))
            if error > .27:
                parts[part.id] = {"visibility": "unknown", "reason": "marker spacing disagrees with a supported pose"}
                continue
            containing = []
            for zone in self.zones.values():
                if zone.slide and fixtures[zone.slide]["state"] not in {"open", "closed"}:
                    continue
                centre = self.centre(zone, fixtures)
                if abs(zone.floor - floor) < .004:
                    if zone_contains(part, zone, xy, yaw, centre=centre):
                        containing.append(zone.id)
                    if np.all(np.abs((xy - centre) @ rotation(zone.yaw or 0.)) <= np.asarray(zone.half) + .008):
                        occupancy[zone.id].append(part.id)
            parts[part.id] = {"visibility": "visible", "xy": xy.tolist(), "yaw_rad": yaw,
                              "support_height_m": floor, "inside": containing}
        return SceneObservation(frame.id, frame.captured_at, "visible", parts, fixtures, occupancy)

    def achieved(self, observation):
        complete = []
        for goal in self.task.goals:
            part = self.parts[goal.part]
            zone = self.zones[goal.zone]
            pose = observation.parts[part.id]
            if zone.id not in pose.get("inside", ()):
                continue
            if zone.yaw is not None and yaw_error(pose["yaw_rad"], zone.yaw, symmetric=part.symmetric) > zone.yaw_tolerance:
                continue
            complete.append(goal.zone)
        return complete

    def lifted(self, frame, part, tcp, rotation_matrix, expected_offset):
        hsv = cv2.split(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV))
        first = self._blobs(hsv, part.hue)
        second = self._blobs(hsv, part.second_hue)
        tags = first[:1] + second[:1]
        if not tags:
            return False, None
        tool_yaw = atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        xy = tcp[:2] + rotation(tool_yaw) @ expected_offset
        centre = np.r_[xy, tcp[2]] + (part.height - part.pinch_height) * rotation_matrix[:, 2]
        predicted = self.calibration.project(centre)[0]
        observed = np.mean([tag.pixel for tag in tags], axis=0)
        near = np.linalg.norm(observed - predicted) < 27
        return bool(near), (observed, predicted)
