"""Declared geometry, goals, and paired starts for the tabletop benchmark."""

from dataclasses import dataclass
from math import atan2, cos, sin

import numpy as np


@dataclass(frozen=True)
class Part:
    id: str
    color: tuple[float, float, float]
    hue: int
    # Local XY centre and half extents for each component of the rigid object.
    boxes: tuple[tuple[float, float, float, float], ...]
    height: float
    start: tuple[float, float, float]
    yaw: float = 0.0
    tag_spacing: float = 0.018
    grasp_x: float = 0.0
    symmetric: bool = False
    tag_y: float = 0.0

    @property
    def pinch_height(self):
        return self.height / 2 + 0.004

    @property
    def second_hue(self):
        return (self.hue + (-13 if self.hue == 56 else 14)) % 180


@dataclass(frozen=True)
class Zone:
    id: str
    xy: tuple[float, float]
    half: tuple[float, float]
    floor: float = 0.0
    yaw: float | None = None
    supports: tuple[str, ...] = ()
    slide: str | None = None
    pocket: bool = False
    yaw_tolerance: float = 0.16


@dataclass(frozen=True)
class Rail:
    id: str
    handle: tuple[float, float, float]
    travel: tuple[float, float]
    # Plate centre relative to handle, its half extents, and the plane it supports.
    plate: tuple[float, float, float, float, float, float]
    requires_closed: tuple[str, ...] = ()
    marker_hue: int = 78
    cover: tuple[float, float, float, float, float, float] | None = None

    @property
    def length(self):
        return float(np.linalg.norm(self.travel))


@dataclass(frozen=True)
class Goal:
    part: str
    zone: str


@dataclass(frozen=True)
class Layout:
    # XY in metres and yaw in radians, in the order of Task.parts.
    starts: tuple[tuple[float, float, float], ...]
    moved_xy: tuple[float, float]


@dataclass(frozen=True)
class Task:
    id: str
    instruction: str
    parts: tuple[Part, ...]
    zones: tuple[Zone, ...]
    goals: tuple[Goal, ...]
    moved_part: str
    moved_xy: tuple[float, float]
    rails: tuple[Rail, ...] = ()
    access: tuple[tuple[str, str], ...] = ()
    buffer: str | None = None


RED, GREEN, BLUE = (1., .03, .04), (.14, 1., .05), (.03, .23, 1.)
SQUARE = ((0., 0., .012, .012),)
TEE = ((-.007, 0., .017, .011), (.015, 0., .008, .021))
ELL = ((-.006, -.004, .016, .009), (.013, .006, .008, .020))
BAR = ((0., 0., .041, .011),)
SUPPORT = ((0., 0., .012, .014),)

CUBE = Task(
    "cube", "Put the red block in the tray.",
    (Part("red_block", RED, 0, SQUARE, .026, (.242, -.097, 0.), symmetric=True),),
    (Zone("tray", (.240, .112), (.046, .046), .003),),
    (Goal("red_block", "tray"),), "red_block", (.276, -.044),
)

KEYED = Task(
    "keyed", "Fit the red T-shaped part into the keyed recess.",
    (Part("red_tee", RED, 0, TEE, .026, (.235, -.091, 0.), .33, .029, -.009),),
    (Zone("keyed_recess", (.245, .084), (.031, .031), .002, 0., pocket=True),),
    (Goal("red_tee", "keyed_recess"),), "red_tee", (.275, -.038),
)

GUARD_RAIL = Rail("guard", (.215, .105, .062), (.063, 0.),
                  (.005, -.077, -.016, .032, .044, .003), ("delivery_tray",))
GUARD = Task(
    "guard", "Open the guard, put the blue part in the delivery tray, and close the guard.",
    (Part("blue_part", BLUE, 114, ELL, .023, (.212, .024, 0.), .10, .026, -.009),),
    (Zone("delivery_tray", (.254, -.086), (.045, .032), .002),),
    (Goal("blue_part", "delivery_tray"),), "blue_part", (.208, -.034),
    rails=(GUARD_RAIL,), access=(("blue_part", "guard"),),
)

SWAP = Task(
    "swap", "Swap the red T and blue L. Put the red T in the right dock and the blue L in the left dock. "
            "The buffer pad is available for temporary storage and both docks require alignment.",
    (Part("red_tee", RED, 0, TEE, .025, (.204, -.045, .002), .06, .029, -.009),
     Part("blue_ell", BLUE, 114, ELL, .024, (.270, .072, .002), -.12, .026, -.009)),
    (Zone("left_dock", (.204, -.045), (.033, .031), .002, -.14),
     Zone("right_dock", (.270, .072), (.033, .031), .002, .14),
     Zone("buffer", (.272, -.115), (.033, .031))),
    (Goal("red_tee", "right_dock"), Goal("blue_ell", "left_dock")), "red_tee", (.273, -.115), buffer="buffer",
)

BRIDGE = Task(
    "bridge", "Build the bridge. Seat the red support on the near base and the green support on the far base. "
              "Then rest the blue beam across both supports.",
    (Part("red_support", RED, 0, SUPPORT, .027, (.236, -.110, 0.), symmetric=True, tag_y=-.010),
     Part("green_support", GREEN, 56, SUPPORT, .027, (.274, -.012, 0.), symmetric=True, tag_y=-.010),
     Part("blue_beam", BLUE, 114, BAR, .022, (.199, -.030, 0.), .12, .031, 0., True)),
    (Zone("near_base", (.206, .058), (.023, .027), .002),
     Zone("far_base", (.268, .058), (.023, .027), .002),
     Zone("span", (.237, .070), (.048, .018), .029, 0., ("red_support", "green_support"))),
    (Goal("red_support", "near_base"), Goal("green_support", "far_base"), Goal("blue_beam", "span")),
    "red_support", (.278, -.115),
)

DRAWER_RAIL = Rail("drawer", (.183, .145, .044), (0., -.085),
                   (.061, -.078, -.043, .055, .046, .001), ("left_bay", "right_bay"),
                   cover=(.272, .075, .065, .049, .030, .004))
DRAWER = Task(
    "drawer", "Open the drawer, take the green spacer out to the staging pad, and seat the red T in the left bay "
              "and the blue L in the right bay. Check both inserts and close the drawer.",
    (Part("green_spacer", GREEN, 56, SQUARE, .026, (.218, .057, .002), symmetric=True),
     Part("red_tee", RED, 0, TEE, .025, (.215, -.113, 0.), .25, .029, -.009),
     Part("blue_ell", BLUE, 114, ELL, .023, (.151, -.066, 0.), -.22, .026, -.009)),
    (Zone("left_bay", (.218, -.028), (.030, .028), .002, 0., slide="drawer", pocket=True),
     Zone("right_bay", (.273, -.038), (.029, .027), .002, -.14, slide="drawer", pocket=True),
     Zone("staging_pad", (.245, .145), (.027, .025), .002)),
    (Goal("green_spacer", "staging_pad"), Goal("red_tee", "left_bay"), Goal("blue_ell", "right_bay")),
    "red_tee", (.246, -.107), rails=(DRAWER_RAIL,), access=(("green_spacer", "drawer"),),
)

TASKS = {task.id: task for task in (CUBE, KEYED, GUARD, SWAP, BRIDGE, DRAWER)}

# The nominal layout and these two variants make up each task's three start
# regions. Drawer and swap occupants stay inside their respective fixtures.
LAYOUT_VARIANTS = {
    "cube": (
        Layout(((.270, -.086, .24),), (.222, -.026)),
        Layout(((.220, -.042, -.34),), (.271, -.101)),
    ),
    "keyed": (
        Layout(((.262, -.091, -.28),), (.211, -.031)),
        Layout(((.229, .007, .52),), (.270, -.074)),
    ),
    "guard": (
        Layout(((.204, .045, .30),), (.212, -.048)),
        Layout(((.195, -.002, -.36),), (.223, -.064)),
    ),
    "swap": (
        Layout(((.199, -.050, -.13), (.265, .077, -.31)), (.273, -.115)),
        Layout(((.209, -.039, .23), (.275, .066, .21)), (.273, -.115)),
    ),
    "bridge": (
        Layout(((.267, -.099, -.19), (.190, -.085, .20), (.220, .004, -.27)), (.225, -.110)),
        Layout(((.206, -.024, -.28), (.271, -.061, .27), (.211, -.109, -.19)), (.234, -.051)),
    ),
    "drawer": (
        Layout(((.216, .053, -.13), (.265, -.098, -.25), (.158, -.087, .19)), (.216, -.121)),
        Layout(((.222, .060, .17), (.200, -.110, .37), (.151, -.112, -.29)), (.248, -.118)),
    ),
}


def seeded_layout(task: Task, seed: int) -> tuple[int, Layout]:
    variants = LAYOUT_VARIANTS.get(task.id, ())
    index = seed % (len(variants) + 1)
    if index:
        return index, variants[index - 1]
    return index, Layout(tuple((*part.start[:2], part.yaw) for part in task.parts), task.moved_xy)


def rotation(yaw: float) -> np.ndarray:
    return np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])


def yaw_error(actual: float, goal: float, *, symmetric: bool) -> float:
    delta = actual - goal
    order = 2 if symmetric else 1
    return abs(atan2(sin(delta * order), cos(delta * order)) / order)


def part_corners(part: Part, xy, yaw) -> np.ndarray:
    points = [[x + dx * hx, y + dy * hy] for x, y, hx, hy in part.boxes
              for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    return np.asarray(points) @ rotation(yaw).T + xy


def zone_contains(part, zone, xy, yaw, *, centre=None, margin=0.) -> bool:
    centre = zone.xy if centre is None else centre
    axes = rotation(zone.yaw or 0.)
    footprint = (part_corners(part, xy, yaw) - centre) @ axes
    return bool(np.all(np.abs(footprint) <= np.asarray(zone.half) - margin))
