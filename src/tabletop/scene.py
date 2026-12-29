"""Extend the upstream MJCF with a fixed camera and passive tabletop fixtures."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .station import Camera, Station

CAMERA_NAME = "tabletop"
TCP_NAME = "pinch_center"
# Pinch centroid in the upstream gripper body, at the flat section of the fingertips.
TCP_OFFSET = (0.002, 0.0, -0.092)


def _values(values) -> str:
    return " ".join(str(value) for value in values)


def load_model(asset_dir: Path, station: Station, camera: Camera, *, populate=None) -> mj.MjModel:
    upstream = asset_dir / "so101_new_calib.xml"
    if not upstream.is_file():
        raise ValueError(f"Upstream SO-101 missing at {upstream}. Run python scripts/fetch_so101.py")
    root = ET.parse(upstream).getroot()
    root.find("compiler").set("meshdir", str((asset_dir / "assets").resolve()))
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", iterations="80")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(camera.width), offheight=str(camera.height))
    ET.SubElement(visual, "headlight", active="0")
    world = root.find("worldbody")
    gripper = world.find(".//body[@name='gripper']")
    ET.SubElement(gripper, "site", name=TCP_NAME, pos=_values(TCP_OFFSET), size="0.001", group="3")
    moving_jaw = gripper.find("body")
    for link in (gripper, moving_jaw):
        for geom in link.findall("geom[@class='collision']"):
            if geom.get("mesh") != "sts3215_03a_v1":
                geom.attrib.update(contype="0", conaffinity="0")
    # The upstream mesh hulls bridge the finger and palm. Fit separate contact
    # boxes to the flat fingertip sections while retaining the upstream visuals.
    for link, name, center, size in (
        (gripper, "fixed_pad", (-0.016, 0, -0.092), (0.003, 0.0075, 0.009)),
        (moving_jaw, "moving_pad", (-0.0062, -0.0686, 0.0188), (0.004, 0.009, 0.0075)),
        (gripper, "palm", (0.001, 0, -0.046), (0.022, 0.020, 0.012)),
    ):
        ET.SubElement(link, "geom", name=name, type="box", pos=_values(center), size=_values(size),
                      group="3", friction="1.7 0.025 0.003", condim="4")
    root.find("./actuator/position[@name='gripper']").set("forcerange", "-0.70 0.70")
    ET.SubElement(world, "light", directional="true", pos="0.6 -0.4 0.8", dir="-0.5 0.3 -1",
                  diffuse="0.7 0.7 0.7", ambient="0.36 0.36 0.36", specular="0.12 0.12 0.12")
    ET.SubElement(world, "light", directional="true", pos="0.15 0.5 0.6", dir="0 -0.5 -1",
                  diffuse="0.35 0.35 0.35", castshadow="false")
    back = np.subtract(camera.eye, camera.look_at)
    back /= np.linalg.norm(back)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    ET.SubElement(world, "camera", name=CAMERA_NAME, pos=_values(camera.eye),
                  xyaxes=_values([*right, *up]), fovy=str(camera.fovy))
    ET.SubElement(world, "geom", name="table", type="box", pos="0.20 0 -0.025", size="0.39 0.32 0.025",
                  rgba="0.39 0.44 0.49 1")
    if populate is not None:
        populate(world)
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    tray = ET.SubElement(world, "body", name="tray", pos=_values([*station.tray_xy, 0]))
    hx, hy = station.tray_half_inside
    wall = 0.003
    floor = station.tray_floor
    rim = station.tray_rim
    ET.SubElement(tray, "geom", name="tray_floor", type="box", pos=_values([0, 0, floor / 2]),
                  size=_values([hx + 2 * wall, hy + 2 * wall, floor / 2]), rgba="0.12 0.37 0.40 1")
    for axis, half, other in ((0, hx, hy), (1, hy, hx)):
        for sign in (-1, 1):
            pos = [0, 0, rim / 2]
            pos[axis] = sign * (half + wall)
            size = [other + 2 * wall, other + 2 * wall, rim / 2]
            size[axis] = wall
            ET.SubElement(tray, "geom", name=f"tray_wall_{axis}_{sign}", type="box", pos=_values(pos),
                          size=_values(size), rgba="0.09 0.67 0.67 1")
    block = ET.SubElement(world, "body", name="block", pos="0.26 -0.07 0.04")
    ET.SubElement(block, "freejoint", name="block_free")
    bx, by, bz = np.asarray(station.block_size) / 2
    ET.SubElement(block, "geom", name="block_body", type="box", size=_values([bx, by, bz]), mass="0.013",
                  friction="1.4 0.015 0.002", condim="4", rgba="0.51 0.012 0.020 1")
    ET.SubElement(block, "geom", name="block_top", type="box", size=_values([bx, by, 0.00005]),
                  pos=_values([0, 0, bz]), mass="0", contype="0", conaffinity="0", rgba="1 0.022 0.035 1")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
