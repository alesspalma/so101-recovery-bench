"""Color/shape evidence from RGB, including two-pose visual grasp confirmation."""

from dataclasses import asdict, dataclass
from itertools import product

import cv2
import numpy as np

from .calibration import Calibration
from .robot import Frame
from .station import Station


@dataclass
class Observation:
    frame_id: int
    captured_at: float
    visibility: str
    reason: str
    xy: tuple[float, float] | None = None
    pixel: tuple[float, float] | None = None
    in_tray: bool | None = None
    top_area_px: float | None = None

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Blob:
    contour: np.ndarray
    pixel: np.ndarray
    area: float


def _blobs(mask: np.ndarray, min_area: float) -> list[Blob]:
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        moments = cv2.moments(contour)
        pixel = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        found.append(Blob(contour, pixel, area))
    return found


class Perception:
    def __init__(self, calibration: Calibration, station: Station):
        self.calibration = calibration
        self.station = station
        self.area_scale = np.prod(calibration.size) / (640 * 480)
        self.block_corners = np.array(list(product((-1, 1), repeat=3))) * np.asarray(station.block_size) / 2

    def _segment(self, frame: Frame):
        if frame.rgb.shape != (self.calibration.size[1], self.calibration.size[0], 3):
            return None, None, "RGB dimensions disagree with camera calibration"
        h, s, v = cv2.split(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV))
        red = ((h <= 11) | (h >= 169)) & (s >= 145)
        mask = ((red & (v > 48)) * 255).astype(np.uint8)
        objects = _blobs(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), 40 * self.area_scale)
        if not objects:
            return None, None, "no visible red component, target may be occluded"
        if len(objects) != 1:
            return None, None, "ambiguous frame contains multiple red components"
        block = objects[0]
        x, y, w, height = cv2.boundingRect(block.contour)
        hull_area = cv2.contourArea(cv2.convexHull(block.contour))
        if (x <= 1 or y <= 1 or x + w >= self.calibration.size[0] - 1
                or y + height >= self.calibration.size[1] - 1
                or block.area > 3200 * self.area_scale or block.area / hull_area < 0.70):
            return None, None, "red component is clipped, oversized, or has an implausible outline"
        top = _blobs(((red & (v >= 170)) * 255).astype(np.uint8), 25 * self.area_scale)
        return block, top[0] if len(top) == 1 else None, "red component detected"

    def observe(self, frame: Frame) -> Observation:
        block, top, reason = self._segment(frame)
        obs = Observation(frame.id, frame.captured_at, "unknown", reason)
        if block is None:
            return obs
        if top is None or cv2.pointPolygonTest(block.contour, tuple(top.pixel), False) < 0:
            obs.reason = "bright top face is occluded or ambiguous"
            return obs
        obs.top_area_px = round(top.area, 1)
        obs.pixel = tuple(np.round(top.pixel, 2))
        top_height = self.station.block_size[2]
        height_in_tray = top_height + self.station.tray_floor
        contour = top.contour.reshape(-1, 2)
        table_contour = self.calibration.intersect(contour, top_height)
        tray_contour = self.calibration.intersect(contour, height_in_tray)
        tray_center = np.asarray(self.station.tray_xy)
        half_inside = np.asarray(self.station.tray_half_inside)
        extent = (np.abs(tray_contour - tray_center) - half_inside).max()
        near_tray = self.station.tray_contains(self.calibration.intersect(top.pixel, top_height)[0], margin=-0.018)
        if near_tray and extent > -0.003:
            obs.reason = "top face overlaps the calibrated tray rim or its uncertainty margin"
            return obs
        in_tray = bool(near_tray and extent <= -0.003)
        footprint = tray_contour if in_tray else table_contour
        moments = cv2.moments(footprint.astype(np.float32))
        area = moments["m00"]
        expected = np.prod(self.station.block_size[:2])
        if not 0.68 * expected <= area <= 1.28 * expected:
            obs.reason = "top-face size disagrees with a full block on the calibrated plane"
            return obs
        obs.xy = (moments["m10"] / area, moments["m01"] / area)
        obs.visibility = "visible"
        obs.in_tray = in_tray
        obs.reason = "full top face inside tray margin" if in_tray else "full top face localized on tabletop plane"
        return obs

    def _gripper_evidence(self, frame: Frame, tcp: np.ndarray, rotation: np.ndarray) -> dict:
        block, _, reason = self._segment(frame)
        # The stationary reference is the projected pinch centre plus the nominal
        # drop from the gripping band to the block's geometric centre.
        expected_center = tcp - 0.004 * rotation[:, 2]
        corner_pixels = self.calibration.project(self.block_corners @ rotation.T + expected_center)
        expected_area = cv2.contourArea(cv2.convexHull(corner_pixels.astype(np.float32)))
        predicted = self.calibration.project(expected_center)[0]
        if block is None:
            return {"frame_id": frame.id, "near_gripper": False, "reason": reason,
                    "expected_pixel": predicted.tolist(), "pixel": None}
        distance = float(np.linalg.norm(block.pixel - predicted))
        tolerance = np.sqrt(expected_area) * 0.62
        ratio = block.area / expected_area
        return {"frame_id": frame.id, "pixel": block.pixel.tolist(), "expected_pixel": predicted.tolist(),
                "distance_px": round(distance, 2), "area_ratio": round(ratio, 3),
                "near_gripper": bool(distance < tolerance and 0.39 <= ratio <= 1.42)}

    def assess_grasp(self, samples: list[tuple[Frame, np.ndarray, np.ndarray]]) -> tuple[str, str, list[dict]]:
        if len(samples) != 2 or samples[1][0].id <= samples[0][0].id:
            raise ValueError("grasp verification requires two increasing frame IDs")
        evidence = [self._gripper_evidence(*sample) for sample in samples]
        if all(item["near_gripper"] for item in evidence):
            actual = np.subtract(evidence[1]["pixel"], evidence[0]["pixel"])
            predicted = np.subtract(evidence[1]["expected_pixel"], evidence[0]["expected_pixel"])
            if np.linalg.norm(predicted) >= 0.027 * self.calibration.size[0] and np.linalg.norm(actual - predicted) < 0.32 * np.linalg.norm(predicted):
                return "held", "red block follows the lifted gripper across two poses", evidence
        observations = [self.observe(sample[0]) for sample in samples]
        if (all(obs.xy is not None for obs in observations)
                and not any(item["near_gripper"] for item in evidence)
                and np.linalg.norm(np.subtract(observations[0].xy, observations[1].xy)) < 0.004):
            return "missed_grasp", "red block stays on the work surface as the lifted gripper moves", evidence
        return "unknown", "two views did not establish a held block or a stationary tabletop block", evidence

    def confirm_visible_hold(self, frame: Frame, tcp: np.ndarray, rotation: np.ndarray) -> dict:
        return self._gripper_evidence(frame, tcp, rotation)
