"""Bounded five-axis IK and clearance checking against the calibrated fixture model."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .scene import TCP_NAME
from .station import JOINT_NAMES


class PlanningError(RuntimeError):
    """The target or connecting path could not be made feasible."""


class Kinematics:
    def __init__(self, model: mj.MjModel, *, free_bodies=("block",), fixtures=("tray",)):
        self.model = model
        self.data = mj.MjData(model)
        joints = [model.joint(name).id for name in JOINT_NAMES]
        actuators = [model.actuator(name).id for name in JOINT_NAMES]
        self.addresses = model.jnt_qposadr[joints]
        self.limits = np.column_stack((
            np.maximum(model.jnt_range[joints, 0], model.actuator_ctrlrange[actuators, 0]),
            np.minimum(model.jnt_range[joints, 1], model.actuator_ctrlrange[actuators, 1]),
        ))
        self.free_bodies = {model.body(name).id for name in free_bodies}
        for name in free_bodies:
            address = model.joint(f"{name}_free").qposadr[0]
            self.data.qpos[address + 2] = -1.0
        self.fixture_bodies = {0, *(model.body(name).id for name in fixtures)}
        self.controlled_contact_bodies: set[int] = set()
        self.pick_seed = np.array([0.0, -0.5, 1.15, 0.9, 0.0])

    def fk(self, arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.addresses[:5]] = arm
        mj.mj_kinematics(self.model, self.data)
        site = self.data.site(TCP_NAME)
        return site.xpos.copy(), site.xmat.reshape(3, 3).copy()

    def solve(self, xyz, seed, *, yaw=np.pi / 2) -> np.ndarray:
        goal = np.asarray(xyz, dtype=float)
        x_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        radial = np.r_[goal[:2] - self.model.body("shoulder").pos[:2], 0.0]
        if np.linalg.norm(radial) < 0.03:
            raise PlanningError("TCP target lies too close to the shoulder axis")
        radial /= np.linalg.norm(radial)
        tilt = np.clip((goal[2] - 0.032) * 5.0, 0.0, 0.53)
        z_axis = np.array([0.0, 0.0, np.cos(tilt)]) - np.sin(tilt) * radial
        x_axis -= (x_axis @ z_axis) * z_axis
        x_axis /= np.linalg.norm(x_axis)
        lower, upper = self.limits[:5].T

        def residual(q):
            pos, rot = self.fk(q)
            return np.r_[pos - goal, 0.065 * (rot[:, 2] - z_axis), 0.025 * (rot[:, 0] - x_axis)]

        for initial in (seed, self.pick_seed, np.array([0.0, 0.1, 0.55, 1.45, 1.4])):
            fit = least_squares(residual, np.clip(initial, lower + 1e-6, upper - 1e-6),
                                bounds=(lower, upper), diff_step=1e-5, max_nfev=65,
                                ftol=1e-9, xtol=1e-9, gtol=1e-9)
            pos, rot = self.fk(fit.x)
            if (np.linalg.norm(pos - goal) < 0.0015 and rot[:, 2] @ z_axis > 0.997
                    and rot[:, 0] @ x_axis > 0.994):
                return fit.x
        raise PlanningError(f"IK failed for TCP {np.round(goal, 4).tolist()} m")

    def clearance(self, arm, jaw: float) -> None:
        q = np.r_[arm, jaw]
        if q.shape != (6,) or not np.isfinite(q).all() or np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise PlanningError("invalid or out-of-bounds joint state")
        self.data.qpos[self.addresses] = q
        mj.mj_forward(self.model, self.data)
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            bodies = set(self.model.geom_bodyid[[contact.geom1, contact.geom2]])
            if bodies <= self.fixture_bodies or bodies & (self.free_bodies | self.controlled_contact_bodies):
                continue
            names = [self.model.body(i).name or "world" for i in sorted(bodies)]
            geoms = [self.model.geom(i).name for i in (contact.geom1, contact.geom2)]
            raise PlanningError(f"clearance collision {', '.join(names)} ({', '.join(geoms)}) at {np.round(arm, 3).tolist()}")

    def check_path(self, start, waypoints, jaw: float) -> None:
        for target in waypoints:
            segments = max(1, int(np.ceil(np.max(np.abs(target - start)) / 0.04)))
            for sample in np.linspace(start, target, segments + 1):
                self.clearance(sample, jaw)
            start = target

    def vertical(self, start, xyz, jaw: float, *, yaw=np.pi / 2) -> list[np.ndarray]:
        beginning, _ = self.fk(start)
        segments = max(1, int(np.ceil(np.linalg.norm(xyz - beginning) / 0.012)))
        waypoints = []
        seed = start
        for point in np.linspace(beginning, xyz, segments + 1)[1:]:
            seed = self.solve(point, seed, yaw=yaw)
            waypoints.append(seed)
        self.check_path(start, waypoints, jaw)
        return waypoints
