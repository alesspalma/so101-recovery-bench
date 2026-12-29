"""Station dimensions in metres and the model's zero conventions in radians."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINT_NAMES = (*ARM_NAMES, "gripper")


@dataclass(frozen=True)
class Station:
    block_size: tuple[float, float, float]
    pickup_x: tuple[float, float]
    pickup_y: tuple[float, float]
    tray_xy: tuple[float, float]
    tray_half_inside: tuple[float, float]
    tray_floor: float
    tray_rim: float
    park: tuple[float, ...]
    inspection: tuple[tuple[float, float, float], ...]
    grasp_height: float
    hover_height: float
    jaw_open: float
    jaw_closed: float

    def in_pickup(self, xy) -> bool:
        x, y = xy
        return self.pickup_x[0] <= x <= self.pickup_x[1] and self.pickup_y[0] <= y <= self.pickup_y[1]

    def tray_contains(self, xy, margin=0.0) -> bool:
        return bool(np.all(np.abs(np.asarray(xy) - self.tray_xy) <= np.asarray(self.tray_half_inside) - margin))


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    eye: tuple[float, float, float]
    look_at: tuple[float, float, float]
    fovy: float


def load_station(path: Path | None = None) -> tuple[Station, Camera]:
    path = path or Path(__file__).with_name("config") / "station.toml"
    with path.open("rb") as file:
        values = tomllib.load(file)
    return Station(**values["station"]), Camera(**values["camera"])
