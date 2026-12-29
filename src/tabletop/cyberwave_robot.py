"""Cyberwave 0.7.6 joint target, measured feedback, and camera adapters."""

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic, sleep, time

import cv2
import numpy as np

from .robot import Frame, Robot, RobotError
from .station import JOINT_NAMES, Station

LOG = logging.getLogger(__name__)
ASSET = "the-robot-studio/so101"
# Catalog joint names, from the base-to-jaw link chain in the twin schema.
SO101_CATALOG_JOINTS = ("_1", "_2", "_3", "_4", "_5", "_6")


def _problem(action: str, exc: Exception) -> RobotError:
    code = getattr(exc, "status_code", None)
    detail = f"HTTP {code}" if code else type(exc).__name__
    return RobotError(f"Cyberwave {action} failed ({detail})")


@dataclass(frozen=True)
class JointMap:
    names: tuple[str, ...] = JOINT_NAMES
    scale: tuple[float, ...] = (1, 1, 1, 1, 1, 1)
    offset: tuple[float, ...] = (0, 0, 0, 0, 0, 0)

    def __post_init__(self):
        if (len(self.names) != 6 or len(set(self.names)) != 6 or any(not name for name in self.names)
                or np.shape(self.scale) != (6,) or np.shape(self.offset) != (6,)
                or not np.isfinite(self.scale).all() or not np.isfinite(self.offset).all()
                or any(abs(value) != 1 for value in self.scale)):
            raise ValueError("joint mapping needs six unique names, six signs ±1, and six finite radian offsets")

    def to_wire(self, q: np.ndarray, indices) -> dict:
        return {self.names[index]: float(value * self.scale[index] + self.offset[index])
                for index, value in zip(indices, q, strict=True)}

    def from_wire(self, positions: dict) -> np.ndarray:
        return (np.asarray([positions[name] for name in self.names]) - self.offset) / self.scale


@dataclass(frozen=True)
class LiveConfig:
    mapping: JointMap
    limits: np.ndarray
    camera: str

    @classmethod
    def read(cls, path: Path):
        data = json.loads(path.read_text())
        joints = data["joints"]
        if set(joints) != set(JOINT_NAMES):
            raise ValueError("live config must map all six upstream joint names")
        ordered = [joints[name] for name in JOINT_NAMES]
        mapping = JointMap(tuple(j["twin_name"] for j in ordered), tuple(j["sign"] for j in ordered),
                           tuple(j["offset_rad"] for j in ordered))
        limits = np.array([j["safe_limits_rad"] for j in ordered], dtype=float)
        camera = data["v4l2_device"]
        if (limits.shape != (6, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1])
                or not isinstance(camera, str) or not camera.startswith("/dev/video")):
            raise ValueError("live config needs calibrated safe joint limits and a /dev/video device")
        return cls(mapping, limits, camera)


class CyberwaveSession:
    def __init__(self, mode: str, mapping: JointMap | None = None):
        if mode == "live" and mapping is None:
            raise RobotError("live Cyberwave control requires a calibrated joint mapping")
        missing = [key for key in ("CYBERWAVE_API_KEY", "CYBERWAVE_ENVIRONMENT_ID", "CYBERWAVE_TWIN_ID")
                   if not os.environ.get(key)]
        if missing:
            raise RobotError("Cyberwave disconnected. Set " + ", ".join(missing))
        try:
            from cyberwave import Cyberwave
            from cyberwave.data.state_representation import parse_joint_mqtt_payload
            from cyberwave.exceptions import MQTTCredentialsRejectedError
        except ImportError as exc:
            raise RobotError("Cyberwave SDK missing. Install the project with .[cyberwave]") from exc
        self.mapping = mapping or JointMap()
        self.parse = parse_joint_mqtt_payload
        self.mode = mode
        self.source = "tele" if mode == "live" else "sim_tele"
        self._changed = Condition()
        self._sample: tuple[float, np.ndarray] | None = None
        self._pending: tuple[float, dict] | None = None
        self.client = Cyberwave(mode="live" if mode == "live" else "simulation", timeout=5.0)
        try:
            self.arm = self.client.twin(twin_id=os.environ["CYBERWAVE_TWIN_ID"])
            asset = self.client.assets.get_by_registry_id(ASSET)
            if asset is None or str(self.arm.asset_id) != str(asset.uuid):
                raise RobotError(f"configured twin is not catalog asset {ASSET}")
            if str(self.arm.environment_id) != os.environ["CYBERWAVE_ENVIRONMENT_ID"]:
                raise RobotError("twin environment does not match CYBERWAVE_ENVIRONMENT_ID (use the UUID)")
            self.mqtt = self.client.mqtt
            # The SDK creates its MQTT client lazily. Subscribing alone only
            # registers a callback and does not start the broker connection.
            try:
                self.mqtt.connect()
            except MQTTCredentialsRejectedError as exc:
                raise RobotError("Cyberwave MQTT rejected the credentials. Check the API token and any MQTT overrides.") from exc
            except Exception as exc:
                port = self.client.config.mqtt_port
                raise RobotError(f"Cyberwave MQTT connection failed ({type(exc).__name__}). "
                                 f"Check DNS, TLS and outbound TCP port {port}.") from exc
            self.topic = f"{self.mqtt.topic_prefix}cyberwave/joint/{self.arm.uuid}/update"
            self.mqtt.subscribe(self.topic, self._on_message, subscriber_key=self)
            limit = monotonic() + 6
            while self.mqtt.connected and not self.mqtt.is_subscribed(self.topic) and monotonic() < limit:
                sleep(0.05)
            if not self.mqtt.connected:
                raise RobotError("Cyberwave MQTT disconnected before acknowledging the joint subscription")
            if not self.mqtt.is_subscribed(self.topic):
                raise RobotError("Cyberwave MQTT stayed connected but did not accept the joint subscription. "
                                 "Check the token's twin permissions and the broker topic prefix.")
            available = set(self.arm.joints.list())
            if mapping is None and not set(JOINT_NAMES) <= available and set(SO101_CATALOG_JOINTS) <= available:
                self.mapping = JointMap(names=SO101_CATALOG_JOINTS)
            if not set(self.mapping.names) <= available:
                missing_names = sorted(set(self.mapping.names) - available)
                raise RobotError(f"twin schema is missing joint map names {missing_names}. Available: {sorted(available)}")
        except Exception as exc:
            self.client.disconnect()
            if isinstance(exc, RobotError):
                raise
            raise _problem("twin lookup or broker subscription", exc) from exc
        LOG.info("Cyberwave connected to the SO-101 twin")

    def close(self) -> None:
        self.client.disconnect()

    def _on_message(self, payload) -> None:
        if not isinstance(payload, dict):
            return
        source = payload.get("source_type")
        if self.mode == "bridge":
            if source != "sim_tele":
                return
            with self._changed:
                if self._pending == (payload.get("timestamp"), payload.get("target_positions")):
                    self._pending = None
                    self._changed.notify_all()
            return
        expected_sources = {"edge", "edge_follower"} if self.mode == "live" else {"sim"}
        if source not in expected_sources:
            return
        # Accept only complete, current measured positions. Command targets and
        # the SDK joint view's synthesized zeros cannot complete a move.
        try:
            positions = self.parse(payload).positions
            sample = self.mapping.from_wire(positions)
            producer_time = float(payload["timestamp"])
        except (KeyError, TypeError, ValueError):
            return
        if not np.isfinite(sample).all() or not -0.5 <= time() - producer_time <= 2.0:
            return
        with self._changed:
            if self._sample is None or producer_time > self._sample[0]:
                self._sample = (producer_time, sample)
                self._changed.notify_all()

    def measured(self, *, after: float = 0.0, deadline: float) -> tuple[float, np.ndarray]:
        with self._changed:
            while monotonic() < deadline:
                if not self.mqtt.connected:
                    raise RobotError("Cyberwave MQTT disconnected while waiting for measured joints")
                if self._sample and self._sample[0] > max(after, time() - 1.5):
                    return self._sample[0], self._sample[1].copy()
                self._changed.wait(min(0.2, max(0.0, deadline - monotonic())))
        raise RobotError("no fresh complete measured joints from the configured Cyberwave plant")

    def send(self, values: dict) -> float:
        if not self.mqtt.connected:
            raise RobotError("Cyberwave MQTT disconnected before joint command")
        stamp = time()
        try:
            self.arm.set_joints(values, source_type=self.source, timestamp=stamp)
        except Exception as exc:
            raise _problem("joint target", exc) from exc
        LOG.debug("Cyberwave SDK twin.set_joints source=%s target=%s", self.source, values)
        return stamp

    def bridge_target(self, values: dict, deadline: float) -> None:
        expires = min(deadline, monotonic() + 3.0)
        if not self.mqtt.connected or monotonic() >= expires:
            raise RobotError("Cyberwave MQTT unavailable before bridged joint command")
        stamp = time()
        try:
            with self._changed:
                self._pending = (stamp, values)
            self.mqtt.update_joints_state(str(self.arm.uuid), values, source_type="sim_tele",
                                          timestamp=stamp, as_targets=True)
            with self._changed:
                while self._pending is not None and monotonic() < expires:
                    self._changed.wait(max(0.0, expires - monotonic()))
                if self._pending is not None:
                    raise RobotError("Cyberwave broker did not deliver the bounded sim_tele target to the local plant")
        except RobotError:
            raise
        except Exception as exc:
            raise _problem("simulated joint target publish", exc) from exc
        finally:
            with self._changed:
                self._pending = None
        LOG.debug("Cyberwave SDK sim_tele target received from broker, joints=%s", values)

    def publish_sim_state(self, joints: np.ndarray) -> None:
        try:
            self.mqtt.update_joints_state(str(self.arm.uuid), self.mapping.to_wire(joints, range(6)),
                                          source_type="sim", timestamp=time())
        except Exception as exc:
            raise _problem("measured simulation state publish", exc) from exc


class BrokerRobot:
    """Local MuJoCo plant gated on a round trip through the existing twin's broker topic."""

    def __init__(self, local: Robot, session: CyberwaveSession, station: Station):
        self.local, self.session, self.station = local, session, station

    def joints(self, *, deadline=float("inf")):
        return self.local.joints(deadline=deadline)

    def fresh_rgb(self, *, after, deadline):
        return self.local.fresh_rgb(after=after, deadline=deadline)

    def move(self, waypoints, *, deadline):
        for target in waypoints:
            self.session.bridge_target(self.session.mapping.to_wire(target, range(5)), deadline)
            self.local.move([target], deadline=deadline)
            measured = self.joints()
            self.session.publish_sim_state(measured)
            LOG.debug("MuJoCo after SDK target, measured joints rad=%s", measured.round(4).tolist())

    def grip(self, opened, *, deadline):
        target = self.station.jaw_open if opened else self.station.jaw_closed
        self.session.bridge_target(self.session.mapping.to_wire(np.array([target]), [5]), deadline)
        self.local.grip(opened, deadline=deadline)
        measured = self.joints()
        self.session.publish_sim_state(measured)
        LOG.debug("MuJoCo after SDK gripper target, measured jaw rad=%.4f", measured[5])


class CloudCamera:
    def __init__(self, session: CyberwaveSession, size: tuple[int, int]):
        self.session = session
        self.camera_id = os.environ.get("CYBERWAVE_CAMERA_TWIN_ID")
        self.sensor_id = os.environ.get("CYBERWAVE_CAMERA_SENSOR_ID")
        if not self.camera_id:
            raise RobotError("set CYBERWAVE_CAMERA_TWIN_ID to the observer camera twin UUID")
        self.size = size
        self.id = 0

    def fresh_rgb(self, *, after: float, deadline: float) -> Frame:
        from cyberwave.exceptions import CyberwaveAPIError

        deadline = min(deadline, monotonic() + 5.0)
        baseline = None
        latest_error = "sim camera did not report two increasing frame generations"
        while monotonic() < deadline:
            try:
                budget = max(0.05, min(1.0, (deadline - monotonic()) / 2))
                payload, meta = self.session.client.twins.get_latest_frame(
                    self.camera_id, sensor_id=self.sensor_id, source_type="sim",
                    return_headers=True, _request_timeout=(budget, budget))
            except CyberwaveAPIError as exc:
                problem = _problem("sim camera fetch", exc)
                if exc.status_code in {401, 403}:
                    raise problem from exc
                latest_error = str(problem)
            else:
                generation = meta.get("generation")
                if generation is not None and baseline is not None and generation > baseline:
                    rgb = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR_RGB)
                    captured = monotonic()
                    if rgb is None or rgb.shape[:2] != self.size[::-1]:
                        raise RobotError("Cyberwave sim image decode or configured camera resolution mismatch")
                    if after < captured <= deadline:
                        self.id += 1
                        LOG.debug("Cyberwave sim RGB generation %s -> %s", baseline, generation)
                        return Frame(self.id, captured, rgb)
                if generation is not None and (baseline is None or generation < baseline):
                    baseline = generation
            sleep(0.04)
        raise RobotError(latest_error)


class V4L2Camera:
    """Asynchronous capture using V4L2 buffer timestamps on the host monotonic clock."""

    def __init__(self, device: str, size: tuple[int, int]):
        self.device = device
        self.size = size
        self._stop = Event()
        self._changed = Condition()
        self._frame: Frame | None = None
        self._error: str | None = None
        self.thread = Thread(target=self._capture, name="tabletop-v4l2", daemon=True)
        self.thread.start()

    def _capture(self) -> None:
        camera = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        try:
            if not camera.isOpened():
                self._fail(f"could not open {self.device} via V4L2")
                return
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            frame_id = 0
            while not self._stop.is_set():
                ok, bgr = camera.read()
                if not ok or bgr.shape[:2] != self.size[::-1]:
                    self._fail("local camera read failed or resolution disagrees with calibration")
                    return
                timestamp = camera.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not 0 <= monotonic() - timestamp <= 1:
                    self._fail("local camera does not report a recent V4L2 monotonic capture timestamp")
                    return
                frame_id += 1
                with self._changed:
                    if self._frame is None or timestamp > self._frame.captured_at:
                        self._frame = Frame(frame_id, timestamp, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                        self._changed.notify_all()
        except cv2.error:
            self._fail("OpenCV V4L2 capture error")
        finally:
            camera.release()

    def _fail(self, reason: str) -> None:
        with self._changed:
            self._error = reason
            self._changed.notify_all()

    def close(self) -> None:
        self._stop.set()
        self.thread.join(timeout=1)

    def fresh_rgb(self, *, after: float, deadline: float) -> Frame:
        deadline = min(deadline, monotonic() + 3.0)
        with self._changed:
            while monotonic() < deadline:
                if self._error:
                    raise RobotError(self._error)
                if self._frame and self._frame.captured_at > max(after, monotonic() - 0.5):
                    return self._frame
                self._changed.wait(max(0.0, deadline - monotonic()))
        raise RobotError("local camera did not produce fresh calibrated RGB")


class TwinRobot:
    def __init__(self, session: CyberwaveSession, camera, limits: np.ndarray, station: Station,
                 approval: Callable[[str, float], None] | None = None):
        self.session, self.camera, self.limits, self.station = session, camera, limits, station
        self.approval = approval
        self.speed = 0.27 if session.mode == "live" else 0.65
        self.settle_tolerance = 0.025 if session.mode == "live" else 0.016

    def joints(self, *, deadline=float("inf")):
        return self.session.measured(deadline=min(deadline, monotonic() + 2.0))[1]

    def fresh_rgb(self, *, after, deadline):
        if self.camera is None:
            raise RobotError("a calibrated camera is required")
        return self.camera.fresh_rgb(after=after, deadline=deadline)

    def _check(self, targets: np.ndarray, low, high) -> None:
        if not np.isfinite(targets).all() or np.any(targets < low) or np.any(targets > high):
            raise RobotError("Cyberwave trajectory exceeds calibrated joint limits")

    def move(self, waypoints, *, deadline):
        if not waypoints:
            return
        low, high = self.limits[:5].T
        targets = np.asarray(waypoints, dtype=float)
        if targets.ndim != 2 or targets.shape[1] != 5:
            raise RobotError("invalid Cyberwave arm trajectory shape")
        self._check(targets, low, high)
        if self.approval:
            self.approval(f"arm waypoint batch to {targets[-1].round(3).tolist()} rad", deadline)
        _, measured = self.session.measured(deadline=min(deadline, monotonic() + 2.0))
        start = measured[:5]
        self._check(start, low, high)
        stamp = 0.0
        for target in targets:
            count = max(1, int(np.ceil(np.max(np.abs(target - start)) / (self.speed * 0.10))))
            for point in np.linspace(start, target, count + 1)[1:]:
                if monotonic() + 0.10 >= deadline:
                    raise RobotError("Cyberwave trajectory reached deadline before next waypoint")
                if stamp:
                    _, measured = self.session.measured(deadline=min(deadline, monotonic() + 0.5))
                    if np.max(np.abs(point - measured[:5])) > 0.16:
                        raise RobotError("Cyberwave arm stopped tracking the commanded trajectory")
                stamp = self.session.send(self.session.mapping.to_wire(point, range(5)))
                sleep(0.10)
            start = target
        self._settle(stamp, targets[-1], slice(0, 5), deadline)

    def _settle(self, stamp, target, index, deadline):
        deadline = min(deadline, monotonic() + 4.0)
        consecutive = 0
        while monotonic() < deadline:
            stamp, q = self.session.measured(after=stamp, deadline=deadline)
            if np.max(np.abs(q[index] - target)) <= self.settle_tolerance:
                consecutive += 1
                if consecutive >= 2:
                    LOG.debug("Cyberwave measured joints after target rad=%s", q.round(4).tolist())
                    return
            else:
                consecutive = 0
        raise RobotError("Cyberwave measured joints did not settle at the target")

    def grip(self, opened, *, deadline):
        target = self.station.jaw_open if opened else self.station.jaw_closed
        self._check(np.array([target]), *self.limits[5])
        if self.approval:
            self.approval(f"gripper {'open' if opened else 'close'} to {target:.3f} rad", deadline)
        _, q = self.session.measured(deadline=min(deadline, monotonic() + 2.0))
        self._check(np.array([q[5]]), *self.limits[5])
        count = max(1, int(np.ceil(abs(target - q[5]) / 0.065)))
        for point in np.linspace(q[5], target, count + 1)[1:]:
            if monotonic() + 0.12 >= deadline:
                raise RobotError("Cyberwave gripper reached deadline before next waypoint")
            stamp = self.session.send(self.session.mapping.to_wire(np.array([point]), [5]))
            sleep(0.12)
        if opened:
            self._settle(stamp, target, 5, deadline)
        else:
            # A grasped block can prevent full closure. Require observed stable
            # jaw positions after issuing the target; vision decides if held.
            deadline = min(deadline, monotonic() + 4.0)
            previous = q[5]
            consecutive = 0
            while monotonic() < deadline:
                stamp, measured = self.session.measured(after=stamp, deadline=deadline)
                moved = abs(measured[5] - q[5]) > 0.025 or abs(measured[5] - target) < self.settle_tolerance
                consecutive = consecutive + 1 if moved and abs(measured[5] - previous) < 0.01 else 0
                if consecutive >= 2:
                    return
                previous = measured[5]
            raise RobotError("Cyberwave measured gripper did not settle")
