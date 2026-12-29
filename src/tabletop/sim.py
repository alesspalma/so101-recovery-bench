"""MuJoCo adapter and a separate fixture for rearranging and scoring episodes."""

import logging
from collections.abc import Callable
from time import monotonic

import mujoco as mj
import numpy as np

from .robot import Frame, RobotError
from .scene import CAMERA_NAME
from .station import JOINT_NAMES, Camera, Station

LOG = logging.getLogger(__name__)


class SimRobot:
    def __init__(self, model: mj.MjModel, station: Station, camera: Camera):
        self.model = model
        self.data = mj.MjData(model)
        self.station = station
        self.camera = camera
        self.addresses = [model.joint(name).qposadr[0] for name in JOINT_NAMES]
        self.controls = [model.actuator(name).id for name in JOINT_NAMES]
        self.limits = model.actuator_ctrlrange[self.controls]
        self.renderer = mj.Renderer(model, height=camera.height, width=camera.width)
        self.frame_id = 0
        self.next_video_at = 0.0
        self.on_video_frame: Callable[[np.ndarray], None] | None = None
        self.on_physics_step: Callable[[bool], None] | None = None

    def close(self) -> None:
        self.renderer.close()

    def _render(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=CAMERA_NAME)
        return self.renderer.render()

    def fresh_rgb(self, *, after: float, deadline: float) -> Frame:
        captured = monotonic()
        if captured <= after or captured >= deadline:
            raise RobotError("simulation camera could not acquire within the requested time window")
        self.frame_id += 1
        return Frame(self.frame_id, captured, self._render())

    def joints(self, *, deadline: float = float("inf")) -> np.ndarray:
        return self.data.qpos[self.addresses].copy()

    def _step(self, steps: int, deadline: float, *, arm_moving: bool = False) -> None:
        for _ in range(steps):
            if monotonic() >= deadline:
                self.data.ctrl[self.controls] = np.clip(self.joints(), *self.limits.T)
                raise RobotError("simulation command exceeded its deadline")
            if self.on_physics_step:
                self.on_physics_step(arm_moving)
            mj.mj_step(self.model, self.data)
            if self.on_video_frame and self.data.time >= self.next_video_at:
                mj.mj_forward(self.model, self.data)
                self.on_video_frame(self._render())
                self.next_video_at = self.data.time + 1 / 24
        mj.mj_forward(self.model, self.data)

    def _validate(self, targets, width: int) -> None:
        low, high = self.limits[:width].T
        if targets.ndim != 2 or targets.shape[1] != width or not np.isfinite(targets).all():
            raise RobotError("invalid joint trajectory")
        if np.any(targets < low) or np.any(targets > high):
            raise RobotError("joint goal outside actuator limits")

    def move(self, waypoints: list[np.ndarray], *, deadline: float) -> None:
        if not waypoints:
            return
        self._validate(np.asarray(waypoints), 5)
        arm_controls = self.controls[:5]
        start = self.joints()[:5]
        dt = self.model.opt.timestep
        for target in waypoints:
            steps = max(7, int(np.ceil(np.max(np.abs(target - start)) / (0.85 * dt))))
            for i in range(1, steps + 1):
                self.data.ctrl[arm_controls] = start + (target - start) * (i / steps)
                self._step(1, deadline, arm_moving=True)
            start = target
        self._step(120, deadline)
        error = np.max(np.abs(self.joints()[:5] - target))
        if error > 0.009:
            raise RobotError(f"simulation arm did not settle at target (error {error:.3f} rad)")

    def grip(self, opened: bool, *, deadline: float) -> None:
        target = self.station.jaw_open if opened else self.station.jaw_closed
        if not self.limits[5, 0] <= target <= self.limits[5, 1]:
            raise RobotError("gripper goal outside actuator limits")
        start = self.joints()[5]
        for value in np.linspace(start, target, 155):
            self.data.ctrl[self.controls[5]] = value
            self._step(1, deadline)
        self._step(360, deadline)
        if opened and abs(self.joints()[5] - target) > 0.035:
            raise RobotError("simulation jaw did not reach its open position")


class SimFixture:
    """Ground truth for scene setup, scripted disturbances and independent scoring."""

    def __init__(self, robot: SimRobot):
        self.robot = robot
        self.address = robot.model.joint("block_free").qposadr[0]

    def reset(self, xy) -> None:
        robot = self.robot
        mj.mj_resetData(robot.model, robot.data)
        q = [*robot.station.park, robot.station.jaw_open]
        robot.data.qpos[robot.addresses] = q
        robot.data.ctrl[robot.controls] = q
        robot.data.qpos[self.address:self.address + 7] = [*xy, robot.station.block_size[2] / 2 + 0.001, 1, 0, 0, 0]
        robot.next_video_at = 0.0
        robot._step(220, monotonic() + 10)

    def block_xyz(self) -> np.ndarray:
        return self.robot.data.qpos[self.address:self.address + 3].copy()

    def scored_in_tray(self) -> bool:
        robot = self.robot
        station = robot.station
        data = robot.data
        rotation = data.body("block").xmat.reshape(3, 3)
        half_extent = np.abs(rotation) @ (np.array(station.block_size) / 2)
        x, y, z = self.block_xyz()
        horizontal = np.abs(np.array([x, y]) - station.tray_xy) + half_extent[:2]
        expected_bottom = station.tray_floor
        speed = float(np.linalg.norm(data.body("block").cvel))
        return bool(np.all(horizontal <= station.tray_half_inside)
                    and abs(z - half_extent[2] - expected_bottom) < 0.0025 and speed < 0.015)


class ExternalBlockMove:
    """Apply a one-time external force while the first arm approach is in progress."""

    DELAY_S = 0.48
    SLIDE_S = 0.68
    SETTLE_S = 0.24

    def __init__(self, fixture: SimFixture, initial_xy):
        self.fixture = fixture
        self.robot = fixture.robot
        x_bounds, y_bounds = self.robot.station.pickup_x, self.robot.station.pickup_y
        lower = np.array([x_bounds[0], y_bounds[0]]) + 0.003
        upper = np.array([x_bounds[1], y_bounds[1]]) - 0.003
        self.destination = np.where(np.asarray(initial_xy) < (lower + upper) / 2, upper, lower)
        self.body = self.robot.model.body("block").id
        self.velocity_address = self.robot.model.joint("block_free").dofadr[0]
        self.arm_started_at: float | None = None
        self.started_at: float | None = None
        self.start_xy = np.asarray(initial_xy, dtype=float)
        self.event: dict | None = None

    def step(self, arm_moving: bool) -> None:
        data = self.robot.data
        now = data.time
        if self.arm_started_at is None:
            if not arm_moving:
                return
            self.arm_started_at = now
        if now - self.arm_started_at < self.DELAY_S:
            return
        if self.started_at is None:
            if not arm_moving:
                return
            self.started_at = now
            self.start_xy = self.fixture.block_xyz()[:2]
            LOG.debug("simulated external block move begins during arm approach, XY m=%s",
                      self.start_xy.round(5).tolist())
        elapsed = now - self.started_at
        if elapsed >= self.SLIDE_S + self.SETTLE_S:
            self.clear_force()
            self.robot.on_physics_step = None
            to_xy = self.fixture.block_xyz()[:2]
            self.event = {"source": "simulated_external_force", "arm_motion_started_sim_s": self.arm_started_at,
                          "started_sim_s": self.started_at, "completed_sim_s": now,
                          "from_xy_m": self.start_xy.tolist(), "to_xy_m": to_xy.tolist(),
                          "displacement_m": float(np.linalg.norm(to_xy - self.start_xy))}
            LOG.info("Simulated block moved %.1f cm during the approach", 100 * self.event["displacement_m"])
            return
        # A smooth reference and bounded planar force let MuJoCo resolve the
        # block's sliding contact with the table throughout the disturbance.
        u = min(elapsed / self.SLIDE_S, 1.0)
        displacement = self.destination - self.start_xy
        position = self.start_xy + u**2 * (3 - 2 * u) * displacement
        velocity = 6 * u * (1 - u) / self.SLIDE_S * displacement
        measured_velocity = data.qvel[self.velocity_address:self.velocity_address + 2]
        force = 100 * (position - self.fixture.block_xyz()[:2]) + 1.8 * (velocity - measured_velocity)
        force /= max(1.0, np.linalg.norm(force) / 0.46)
        # Push low on the block so the disturbance slides it across the table.
        lever_z = 0.003 - self.robot.station.block_size[2] / 2
        data.xfrc_applied[self.body, :2] = force
        data.xfrc_applied[self.body, 3:5] = lever_z * np.array([-force[1], force[0]])

    def clear_force(self) -> None:
        self.robot.data.xfrc_applied[self.body] = 0
