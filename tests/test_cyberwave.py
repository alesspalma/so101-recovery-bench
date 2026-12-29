from threading import Condition
from time import monotonic, time
from types import SimpleNamespace

import numpy as np
import pytest

from tabletop.cyberwave_robot import (
    SO101_CATALOG_JOINTS,
    BrokerRobot,
    CyberwaveSession,
    JointMap,
)
from tabletop.robot import RobotError
from tabletop.sim import SimFixture
from tabletop.station import JOINT_NAMES


@pytest.mark.parametrize("wire_names", [JOINT_NAMES, SO101_CATALOG_JOINTS])
def test_session_connects_before_subscribing_and_maps_catalog_joints(monkeypatch, wire_names):
    cyberwave = pytest.importorskip("cyberwave")
    env = {"CYBERWAVE_API_KEY": "test-key", "CYBERWAVE_ENVIRONMENT_ID": "test-environment",
           "CYBERWAVE_TWIN_ID": "test-twin"}
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    class LazyMQTT:
        connected = False
        topic_prefix = ""
        topic = None

        def connect(self):
            self.connected = True

        def subscribe(self, topic, callback, *, subscriber_key):
            assert self.connected
            self.topic = topic

        def is_subscribed(self, topic):
            return self.connected and self.topic == topic

    mqtt = LazyMQTT()
    arm = SimpleNamespace(uuid="test-twin", asset_id="test-asset", environment_id="test-environment",
                          joints=SimpleNamespace(list=lambda: list(reversed(wire_names))))
    client = SimpleNamespace(
        mqtt=mqtt, twin=lambda **kwargs: arm, disconnect=lambda: setattr(mqtt, "connected", False),
        assets=SimpleNamespace(get_by_registry_id=lambda _: SimpleNamespace(uuid="test-asset")),
    )
    monkeypatch.setattr(cyberwave, "Cyberwave", lambda **kwargs: client)
    session = CyberwaveSession("bridge")
    try:
        assert mqtt.topic == "cyberwave/joint/test-twin/update"
        assert session.mapping.names == wire_names
        assert session.mapping.to_wire(np.array([0.075]), [0]) == {wire_names[0]: 0.075}
    finally:
        session.close()


def _session(mode):
    mqtt_module = pytest.importorskip("cyberwave.mqtt")
    from cyberwave.data.state_representation import parse_joint_mqtt_payload

    session = CyberwaveSession.__new__(CyberwaveSession)
    session.mapping = JointMap()
    session.parse = parse_joint_mqtt_payload
    session.mode = mode
    session._changed = Condition()
    session._pending = session._sample = None
    session.arm = SimpleNamespace(uuid="offline-sdk-test")
    session.mqtt = mqtt_module.CyberwaveMQTTClient(api_key="offline-fixture", announce_twin_sessions=False)
    session.mqtt.connected = True
    return session


def test_real_sdk_message_codec_gates_sim_motion(sim, monkeypatch):
    wire = []
    session = _session("bridge")

    def loopback(topic, message, *_args, **_kwargs):
        wire.append((topic, message))
        session._on_message(message)
        return True

    monkeypatch.setattr(session.mqtt, "publish", loopback)
    SimFixture(sim).reset((0.263, -0.069))
    robot = BrokerRobot(sim, session, sim.station)
    start = sim.joints()
    target = start[:5].copy()
    target[0] += 0.075
    robot.move([target], deadline=monotonic() + 2)
    assert np.isclose(sim.joints()[0] - start[0], 0.075, atol=0.003)
    assert len(wire) == 2
    assert wire[0][0] == wire[1][0] == "cyberwave/joint/offline-sdk-test/update"
    command, measurement = [item[1] for item in wire]
    assert command["source_type"] == "sim_tele" and set(command["target_positions"]) == set(JOINT_NAMES[:5])
    assert "positions" not in command and "target_positions" not in measurement
    assert measurement["source_type"] == "sim" and set(measurement["positions"]) == set(JOINT_NAMES)
    start = sim.joints()
    monkeypatch.setattr(session.mqtt, "publish", lambda _topic, message: session._on_message({**message, "timestamp": 0}))
    with pytest.raises(RobotError, match="did not deliver"):
        robot.move([target], deadline=monotonic() + 0.04)
    assert np.array_equal(start, sim.joints())


def test_live_feedback_rejects_targets_other_sources_and_partial_samples():
    session = _session("live")
    values = dict(zip(JOINT_NAMES, (0.25, 0.1, 0.3, 0.2, 1.0, 0.55), strict=True))
    now = time()
    session._on_message({"timestamp": now, "source_type": "tele", "target_positions": values})
    session._on_message({"timestamp": now, "source_type": "sim", "positions": values})
    session._on_message({"timestamp": now, "source_type": "edge_follower", "positions": {"shoulder_pan": 0.25}})
    session._on_message({"timestamp": now - 5, "source_type": "edge_follower", "positions": values})
    with pytest.raises(RobotError, match="no fresh complete"):
        session.measured(deadline=monotonic() + 0.03)
    session._on_message({"timestamp": now, "source_type": "edge_follower", "positions": values})
    stamp, sample = session.measured(deadline=monotonic() + 0.1)
    assert stamp == now and np.allclose(sample, list(values.values()))


def test_cloud_camera_requires_new_render_generation(monkeypatch):
    pytest.importorskip("cyberwave")
    import cv2

    from tabletop.cyberwave_robot import CloudCamera

    _, jpeg = cv2.imencode(".jpg", np.full((12, 16, 3), (0, 0, 255), dtype=np.uint8))
    generations = iter([4, 4, 5, 5, 6])
    requests = []

    def latest(twin_id, **kwargs):
        requests.append((twin_id, kwargs))
        return jpeg.tobytes(), {"generation": next(generations)}

    monkeypatch.setenv("CYBERWAVE_CAMERA_TWIN_ID", "camera-fixture")
    reader = CloudCamera(SimpleNamespace(client=SimpleNamespace(twins=SimpleNamespace(get_latest_frame=latest))), (16, 12))
    first = reader.fresh_rgb(after=monotonic(), deadline=monotonic() + 1)
    second = reader.fresh_rgb(after=first.captured_at, deadline=monotonic() + 1)
    assert first.id < second.id and first.captured_at < second.captured_at
    assert np.array_equal(first.rgb, second.rgb)
    assert first.rgb[0, 0, 0] > 230 and first.rgb[0, 0, 2] < 15
    assert len(requests) == 5
    assert all(twin == "camera-fixture" and options["source_type"] == "sim" and options["return_headers"]
               for twin, options in requests)
