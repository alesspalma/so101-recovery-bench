"""The measured-state and bounded-motion interface shared by robot adapters."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class RobotError(RuntimeError):
    """The adapter could not complete a command or return a measurement."""


@dataclass(frozen=True)
class Frame:
    id: int
    captured_at: float
    rgb: NDArray[np.uint8]


class Robot(Protocol):
    def fresh_rgb(self, *, after: float, deadline: float) -> Frame: ...
    def joints(self, *, deadline: float = float("inf")) -> NDArray[np.float64]: ...
    def move(self, waypoints: list[NDArray[np.float64]], *, deadline: float) -> None: ...
    def grip(self, opened: bool, *, deadline: float) -> None: ...
