"""MuJoCo setup, disturbances, and independent scoring for benchmark episodes."""

import logging
from colorsys import hsv_to_rgb
from math import cos, sin
from time import monotonic
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .scene import _values, load_model
from .tasks import seeded_layout, yaw_error, zone_contains

LOG = logging.getLogger(__name__)

# Keep paint and facing surfaces above their backing geometry by a small,
# render-only distance. The collision model keeps the calibrated dimensions.
SURFACE_GAP = .00035
POSITION_JITTER_M = .003
YAW_JITTER_RAD = .055


def _geom(body, name, centre, half, color, *, collision=True, visible=True, kind="box", **attrs):
    return ET.SubElement(body, "geom", name=name, pos=_values(centre), size=_values(half),
                         rgba=_values([*color, int(visible)]), type=kind, contype="1" if collision else "0",
                         conaffinity="1" if collision else "0", **attrs)


def _tiles(rectangles, bounds, *, inside):
    """Partition a union of axis-aligned rectangles, or its complement."""
    left, right, bottom, top = bounds
    xs = sorted({left, right, *(x for rect in rectangles for x in rect[:2] if left < x < right)})
    ys = sorted({bottom, top, *(y for rect in rectangles for y in rect[2:] if bottom < y < top)})
    for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
        for j, (y0, y1) in enumerate(zip(ys, ys[1:])):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            covered = any(a <= x <= b and c <= y <= d for a, b, c, d in rectangles)
            if covered == inside:
                yield i, j, x, y, (x1 - x0) / 2, (y1 - y0) / 2


def _mark(body, name, x, height, radius, color, y=0.):
    _geom(body, name, (x, y, height + .00035), (radius, .0003), color, collision=False, kind="cylinder")


def _add_part(world, part):
    x, y, floor = part.start
    body = ET.SubElement(world, "body", name=part.id, pos=_values((x, y, floor + part.height / 2)))
    ET.SubElement(body, "freejoint", name=f"{part.id}_free")
    color = np.asarray(part.color) * .32
    compound = len(part.boxes) > 1
    for i, (x, y, hx, hy) in enumerate(part.boxes):
        _geom(body, f"{part.id}_shape_{i}", (x, y, 0), (hx, hy, part.height / 2), color,
              visible=not compound, density="720", friction="0.88 0.012 0.002", condim="4")
    if compound:
        rectangles = [(x - hx, x + hx, y - hy, y + hy) for x, y, hx, hy in part.boxes]
        left, right, bottom, top = zip(*rectangles)
        bounds = min(left), max(right), min(bottom), max(top)
        for i, j, x, y, hx, hy in _tiles(rectangles, bounds, inside=True):
            _geom(body, f"{part.id}_surface_{i}_{j}", (x, y, 0), (hx, hy, part.height / 2), color,
                  collision=False, mass="0")
    _mark(body, f"{part.id}_large", -part.tag_spacing / 2, part.height / 2, .0048, part.color, part.tag_y)
    second = hsv_to_rgb(part.second_hue / 180, .95, 1.)
    _mark(body, f"{part.id}_small", part.tag_spacing / 2, part.height / 2, .0043, second, part.tag_y)


def _add_rail(world, rail):
    x, y, height = rail.handle
    body = ET.SubElement(world, "body", name=rail.id, pos=_values((x, y, height)))
    axis = np.r_[np.asarray(rail.travel) / rail.length, 0.]
    ET.SubElement(body, "joint", name=f"{rail.id}_travel", type="slide", axis=_values(axis),
                  range=f"0 {rail.length}", limited="true", damping=".7", frictionloss=".10")
    dx, dy, dz, hx, hy, hz = rail.plate
    _geom(body, f"{rail.id}_plate", (dx, dy, dz), (hx, hy, hz), (.67, .70, .73),
          density="380", friction="1.25 .012 .002", condim="4")
    _geom(body, f"{rail.id}_handle", (0, 0, -.004), (.013, .011, .012), (.16, .22, .26),
          density="450", friction="1.5 .014 .002", condim="4")
    _mark(body, f"{rail.id}_marker", 0., .008, .0057, (.05, 1., .62))
    if rail.cover:
        _geom(world, f"{rail.id}_cabinet", rail.cover[:3], rail.cover[3:], (.39, .44, .47))
    for sign in (-1, 1):
        centre = np.array([x, y, 0.]) + np.array([-axis[1], axis[0], 0.]) * sign * .026
        centre += axis * rail.length / 2
        # A low visual guide sits underneath the moving deck as it crosses.
        _geom(world, f"{rail.id}_guide_{sign}", (*centre[:2], SURFACE_GAP),
              (rail.length / 2 + .009, .002, SURFACE_GAP), (.38, .44, .47), collision=False,
              euler=f"0 0 {np.arctan2(axis[1], axis[0])}")
    return body


def _add_pocket(body, zone, part, facing_raise):
    gap = .005
    rectangles = [(x - hx - gap, x + hx + gap, y - hy - gap, y + hy + gap)
                  for x, y, hx, hy in part.boxes]
    hx, hy = zone.half
    for i, j, x, y, half_x, half_y in _tiles(rectangles, (-hx, hx, -hy, hy), inside=False):
        name = f"{zone.id}_edge_{i}_{j}"
        color = (.08, .59, .63)
        _geom(body, name, (x, y, .0025), (half_x, half_y, .0025), color,
              density="180", visible=facing_raise == 0)
        if facing_raise:
            # Neighbouring pockets on one deck may share a small part of a rim.
            # Give their visible facings distinct top heights at that join.
            half_height = .0025 + facing_raise / 2
            _geom(body, name + "_facing", (x, y, half_height), (half_x, half_y, half_height), color,
                  collision=False, mass="0")


def benchmark_model(assets, station, camera, task):
    def populate(world):
        moving = {rail.id: _add_rail(world, rail) for rail in task.rails}
        rails = {rail.id: rail for rail in task.rails}
        rim_count = {rail.id: 0 for rail in task.rails}
        part_by_zone = {goal.zone: next(part for part in task.parts if part.id == goal.part) for goal in task.goals}
        for zone in task.zones:
            if zone.supports:
                continue
            if zone.slide:
                rail = rails[zone.slide]
                local_xy = np.subtract(zone.xy, np.add(rail.handle[:2], rail.travel))
                parent = moving[zone.slide]
                local_z = zone.floor - rail.handle[2]
            else:
                parent, local_xy, local_z = world, zone.xy, zone.floor
            body = ET.SubElement(parent, "body", name=zone.id, pos=_values([*local_xy, local_z]),
                                 euler=f"0 0 {zone.yaw or 0.}")
            thickness = max(zone.floor, .0006)
            pad = f"{zone.id}_pad"
            color = (.10, .45, .48)
            raised_pad = zone.slide is None and zone.floor > 0
            # The drawer deck is the visible floor for its bays. Keep their
            # original invisible pads so the slide's inertia is preserved.
            _geom(body, pad, (0, 0, -thickness / 2), (*zone.half, thickness / 2),
                  color, collision=raised_pad, visible=raised_pad,
                  density="180", friction="1.25 .012 .002", condim="4")
            if zone.slide is None and not raised_pad:
                _geom(body, pad + "_paint", (0, 0, SURFACE_GAP), (*zone.half, SURFACE_GAP / 2),
                      color, collision=False, mass="0")
            if zone.pocket:
                facing_raise = 0.
                if zone.slide:
                    facing_raise = rim_count[zone.slide] * SURFACE_GAP
                    rim_count[zone.slide] += 1
                _add_pocket(body, zone, part_by_zone[zone.id], facing_raise)
        for part in task.parts:
            _add_part(world, part)
    return load_model(assets, station, camera, populate=populate)


class BenchmarkFixture:
    def __init__(self, robot, task, seed: int):
        self.robot, self.task, self.seed = robot, task, seed
        self.layout_index, self.layout = seeded_layout(task, seed)
        self.part_index = {part.id: (robot.model.body(part.id).id, robot.model.joint(f"{part.id}_free").qposadr[0])
                           for part in task.parts}
        self.rails = {rail.id: rail for rail in task.rails}
        self.disturbance = None
        self.armed = False
        self.arm_started = None
        self.start = None

    def reset(self):
        robot = self.robot
        mj.mj_resetData(robot.model, robot.data)
        q = [*robot.station.park, robot.station.jaw_open]
        robot.data.qpos[robot.addresses] = q
        robot.data.ctrl[robot.controls] = q
        rng = np.random.default_rng(self.seed)
        for part, (x, y, yaw) in zip(self.task.parts, self.layout.starts, strict=True):
            floor = part.start[2]
            x, y = np.array([x, y]) + rng.uniform(-POSITION_JITTER_M, POSITION_JITTER_M, 2)
            yaw += rng.uniform(-YAW_JITTER_RAD, YAW_JITTER_RAD)
            _, address = self.part_index[part.id]
            robot.data.qpos[address:address + 7] = [x, y, floor + part.height / 2 + .0008,
                                                     cos(yaw / 2), 0., 0., sin(yaw / 2)]
        robot.next_video_at = 0.
        robot._step(240, monotonic() + 15)

    def poses(self):
        return {key: self.robot.data.qpos[address:address + 3].tolist()
                for key, (_, address) in self.part_index.items()}

    def yaws(self):
        rotation_by_part = {part.id: self.robot.data.body(part.id).xmat.reshape(3, 3) for part in self.task.parts}
        return {key: float(np.arctan2(matrix[1, 0], matrix[0, 0])) for key, matrix in rotation_by_part.items()}

    def approach(self, part_id):
        if part_id == self.task.moved_part and self.disturbance is None and not self.armed:
            self.armed = True

    def step(self, moving):
        if not self.armed or self.disturbance is not None:
            return
        robot = self.robot
        key = self.task.moved_part
        body_id, address = self.part_index[key]
        now = robot.data.time
        xy = robot.data.qpos[address:address + 2]
        if self.arm_started is None:
            if not moving:
                return
            self.arm_started = now
            self.start = xy.copy()
        elapsed = now - self.arm_started
        if elapsed > .69:
            self.clear()
            self.disturbance = {
                "part": key, "source": "simulated_external_force", "approach_sim_s": self.arm_started,
                "completed_sim_s": now, "from_xy_m": self.start.tolist(), "to_xy_m": xy.tolist(),
                "displacement_m": float(np.linalg.norm(xy - self.start)),
            }
            LOG.info("External force moved %s %.1f cm during approach", key, 100 * self.disturbance["displacement_m"])
            return
        u = min(elapsed / .51, 1.0)
        delta = np.asarray(self.layout.moved_xy) - self.start
        reference = self.start + (3 * u ** 2 - 2 * u ** 3) * delta
        reference_vel = 6 * (u - u ** 2) / .51 * delta
        dof = robot.model.joint(f"{key}_free").dofadr[0]
        force = 115 * (reference - xy) + 2. * (reference_vel - robot.data.qvel[dof:dof + 2])
        force /= max(1., np.linalg.norm(force) / .65)
        robot.data.xfrc_applied[body_id, :2] = force
        z = robot.data.qpos[address + 2]
        robot.data.xfrc_applied[body_id, 3:5] = (.003 - z) * np.array([-force[1], force[0]])

    def clear(self):
        body, _ = self.part_index[self.task.moved_part]
        self.robot.data.xfrc_applied[body] = 0.

    def score(self):
        robot = self.robot
        parts = {part.id: part for part in self.task.parts}
        zones = {zone.id: zone for zone in self.task.zones}
        slide = {key: float(robot.data.joint(f"{key}_travel").qpos[0]) for key in self.rails}
        checks = {}
        for goal in self.task.goals:
            part, zone = parts[goal.part], zones[goal.zone]
            body = robot.data.body(part.id)
            rot = body.xmat.reshape(3, 3)
            yaw = np.arctan2(rot[1, 0], rot[0, 0])
            centre = np.asarray(zone.xy)
            if zone.slide:
                rail = self.rails[zone.slide]
                centre = centre + (slide[zone.slide] / rail.length - 1.) * np.asarray(rail.travel)
            pose_ok = (zone_contains(part, zone, body.xpos[:2], yaw, centre=centre)
                       and abs(body.xpos[2] - part.height / 2 - zone.floor) < .003
                       and rot[2, 2] > .985 and np.linalg.norm(body.cvel) < .05)
            aligned = zone.yaw is None or yaw_error(yaw, zone.yaw, symmetric=part.symmetric) <= zone.yaw_tolerance
            contacts = set()
            for contact in robot.data.contact:
                a, b = robot.model.geom_bodyid[[contact.geom1, contact.geom2]]
                if a == body.id and contact.dist <= .0005:
                    contacts.add(b)
                if b == body.id and contact.dist <= .0005:
                    contacts.add(a)
            supported = all(self.part_index[name][0] in contacts for name in zone.supports)
            checks[f"{part.id}:{zone.id}"] = bool(pose_ok and aligned and supported)
        checks.update({f"{key}:closed": abs(value) < .006 for key, value in slide.items()})
        return {"success": all(checks.values()), "checks": checks}
