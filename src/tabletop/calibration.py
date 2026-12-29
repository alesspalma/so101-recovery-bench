"""Pinhole projection and distortion-aware intersection with a known Z plane."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .scene import CAMERA_NAME


@dataclass(frozen=True)
class Calibration:
    size: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray
    rotation: np.ndarray  # Rodrigues rotation, base to optical frame
    translation: np.ndarray

    @classmethod
    def from_mujoco(cls, data, camera):
        fixed = data.camera(CAMERA_NAME)
        world_to_optical = np.diag([1, -1, -1]) @ fixed.xmat.reshape(3, 3).T
        f = camera.height / (2 * np.tan(np.deg2rad(camera.fovy) / 2))
        matrix = np.array([[f, 0, (camera.width - 1) / 2], [0, f, (camera.height - 1) / 2], [0, 0, 1]])
        return cls((camera.width, camera.height), matrix, np.zeros(5),
                   cv2.Rodrigues(world_to_optical)[0], -world_to_optical @ fixed.xpos)

    @classmethod
    def read(cls, path: Path):
        values = json.loads(path.read_text())
        return cls(tuple(values["size"]), *(np.asarray(values[key], dtype=float) for key in
                   ("matrix", "distortion", "rotation", "translation")))

    def write(self, path: Path) -> None:
        names = ("matrix", "distortion", "rotation", "translation")
        values = {name: getattr(self, name).tolist() for name in names}
        path.write_text(json.dumps({"size": self.size, **values}, indent=2) + "\n")

    def project(self, xyz) -> np.ndarray:
        points = np.asarray(xyz, dtype=float).reshape(-1, 3)
        optical_rot = cv2.Rodrigues(self.rotation)[0]
        if np.any((points @ optical_rot.T + self.translation.reshape(3))[:, 2] <= 0):
            raise ValueError("3D point is behind the camera")
        return cv2.projectPoints(points, self.rotation, self.translation, self.matrix, self.distortion)[0].reshape(-1, 2)

    def intersect(self, uv, z: float) -> np.ndarray:
        pixels = np.asarray(uv, dtype=float).reshape(-1, 1, 2)
        normalized = cv2.undistortPoints(pixels, self.matrix, self.distortion).reshape(-1, 2)
        optical_rot = cv2.Rodrigues(self.rotation)[0]
        camera = -optical_rot.T @ self.translation.reshape(3)
        rays = np.column_stack((normalized, np.ones(len(normalized)))) @ optical_rot
        if np.any(np.abs(rays[:, 2]) < 1e-8):
            raise ValueError("camera ray is parallel to localization plane")
        scale = (z - camera[2]) / rays[:, 2]
        if np.any(scale <= 0):
            raise ValueError("localization plane is behind the camera")
        return camera[:2] + rays[:, :2] * scale[:, None]


def fit_calibration(path: Path, output: Path, max_error_m: float = 0.003) -> dict:
    """Fit extrinsics from measured correspondences and enforce independent error."""
    values = json.loads(path.read_text())
    matrix = np.asarray(values["matrix"], dtype=float)
    distortion = np.asarray(values["distortion"], dtype=float)
    if len(values["fit"]) < 6 or len(values["check"]) < 3:
        raise ValueError("provide at least six fit points and three held-out points")
    fit_xyz = {tuple(sample["xyz"]) for sample in values["fit"]}
    check_xyz = {tuple(sample["xyz"]) for sample in values["check"]}
    if fit_xyz & check_xyz or len(fit_xyz) < 6 or len(check_xyz) < 3:
        raise ValueError("fit and held-out correspondences need distinct base-frame points")
    xyz = np.asarray([sample["xyz"] for sample in values["fit"]], dtype=float)
    uv = np.asarray([sample["uv"] for sample in values["fit"]], dtype=float)
    if np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
        raise ValueError("fit points must span the workspace in two dimensions")
    fitted, rotation, translation = cv2.solvePnP(xyz, uv, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not fitted:
        raise ValueError("camera extrinsics did not converge")
    result = Calibration(tuple(values["size"]), matrix, distortion, rotation, translation)
    errors = []
    pixels = []
    for sample in values["check"]:
        projected = result.project(sample["xyz"])[0]
        actual = result.intersect(sample["uv"], sample["xyz"][2])[0]
        errors.append(float(np.linalg.norm(actual - sample["xyz"][:2])))
        pixels.append(float(np.linalg.norm(projected - sample["uv"])))
    if max(errors) > max_error_m:
        raise ValueError(f"held-out XY error {max(errors) * 1000:.2f} mm exceeds {max_error_m * 1000:.1f} mm")
    result.write(output)
    return {"held_out_points": len(errors), "max_xy_error_mm": 1000 * max(errors), "max_pixel_error": max(pixels)}


def fit_intrinsics(images: list[Path], pattern: tuple[int, int], square_m: float, output: Path) -> dict:
    """Estimate lens intrinsics from checkerboard images taken at the working resolution."""
    if len(images) < 10 or min(pattern) < 3 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError("provide at least ten images, a valid inner-corner grid, and the measured square size")
    points = np.zeros((pattern[0] * pattern[1], 3), dtype=np.float32)
    points[:, :2] = np.mgrid[:pattern[0], :pattern[1]].T.reshape(-1, 2) * square_m
    world_sets, pixel_sets = [], []
    size = None
    for path in images:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"could not read checkerboard image {path}")
        if size is not None and gray.shape[::-1] != size:
            raise ValueError("checkerboard images must share the calibrated resolution")
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            world_sets.append(points)
            pixel_sets.append(corners)
    if len(world_sets) < 10:
        raise ValueError(f"the full corner grid was detected in only {len(world_sets)} images")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(world_sets, pixel_sets, size, None, None)
    if not np.isfinite(rms) or rms > 1.0:
        raise ValueError(f"checkerboard fit RMS {rms:.2f} px exceeds the 1 px calibration budget")
    template = {"size": size, "matrix": matrix.tolist(), "distortion": distortion.ravel().tolist(), "fit": [], "check": []}
    output.write_text(json.dumps(template, indent=2) + "\n")
    return {"views_used": len(world_sets), "views_supplied": len(images), "rms_pixels": rms}
