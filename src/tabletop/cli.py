"""Run the simulated station, calibrate the camera, or probe a Cyberwave twin."""

import argparse
import asyncio
import json
import logging
import os
import select
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

# Select EGL before MuJoCo imports. Set MUJOCO_GL=glfw for the Xvfb fallback.
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np

from .agent import DEFAULT_INSTRUCTION, ModelPlanner, OfflinePlanner, run_agent
from .benchmark import CONDITIONS, benchmark_main
from .calibration import Calibration, fit_calibration, fit_intrinsics
from .cyberwave_robot import (
    BrokerRobot,
    CloudCamera,
    CyberwaveSession,
    LiveConfig,
    TwinRobot,
    V4L2Camera,
)
from .dialogue_video import DialogueVideo
from .episodes import (
    SCENARIOS,
    Video,
    expected_outcome,
    run_sim_episode,
    seeded_pickups,
)
from .kinematics import Kinematics, PlanningError
from .perception import Perception
from .robot import RobotError
from .scene import load_model
from .sim import SimFixture, SimRobot
from .skills import Skills
from .station import JOINT_NAMES, load_station
from .tasks import TASKS

LOG = logging.getLogger(__name__)


def _planner(args):
    return ModelPlanner.from_env() if args.planner == "llm" else OfflinePlanner()


def _write_trace(path, result):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")


def _station(args):
    station, camera = load_station(args.station)
    return station, camera, load_model(args.assets, station, camera)


def _open_sim(stack, model, station, camera):
    robot = SimRobot(model, station, camera)
    stack.callback(robot.close)
    return robot


def _simulation(args):
    planner = _planner(args)
    station, camera, model = _station(args)
    if args.backend == "local":
        LOG.info("Cyberwave disconnected in local mode, using MuJoCo directly")
    with ExitStack() as stack:
        robot = _open_sim(stack, model, station, camera)
        on_tool_result = None
        if args.video:
            size = (camera.width, camera.height)
            if args.video_dialogue:
                recording = DialogueVideo(args.video, size, args.scenario)
                planner.on_exchange = recording.record
                on_tool_result = recording.tool_result
            else:
                recording = Video(args.video, size)
            stack.callback(recording.close)
            robot.on_video_frame = recording.write
        adapter = None
        if args.backend == "cyberwave-local":
            session = CyberwaveSession("bridge")
            stack.callback(session.close)
            adapter = BrokerRobot(robot, session, station)
        nominal = [("nominal", xy) for xy in seeded_pickups(station, args.episodes, args.seed)]
        recovery = [("moved-block", (0.242, -0.097))]
        if args.scenario == "suite":
            scenarios = nominal + recovery
        elif args.scenario == "nominal":
            scenarios = nominal
        else:
            scenarios = recovery
        if args.xy:
            if args.scenario == "suite" or (args.scenario == "nominal" and args.episodes != 1):
                raise ValueError("--xy requires a single episode")
            scenarios = [(args.scenario, args.xy)]
        results = [run_sim_episode(robot, name, xy, planner, args.instruction, args.timeout,
                                   adapter=adapter, on_tool_result=on_tool_result)
                   for name, xy in scenarios]
    summary = {"backend": args.backend, "planner": planner.label, "seed": args.seed, "episodes": len(results),
               "successful_placements": sum(item["goal_reached"] for item in results),
               "recovered_episodes": sum(item["recovered"] for item in results),
               "help_requested": sum(item["status"] == "help_requested" for item in results),
               "expected_outcomes": sum(expected_outcome(item) for item in results)}
    _write_trace(args.trace, {"summary": summary, "episodes": results})
    print(json.dumps(summary, indent=2))
    return 0 if all(expected_outcome(item) for item in results) else 1


def _approve(action: str, deadline: float) -> None:
    if not sys.stdin.isatty():
        raise RobotError("live motion requires the station owner at an interactive terminal")
    print(f"Live {action}. Type MOVE to approve this step: ", end="", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], max(0.0, deadline - monotonic()))
    if not ready or sys.stdin.readline().strip() != "MOVE":
        raise RobotError("live step was declined or timed out")


def _twin_adapter(stack, args, station, capture_size, kinematics, *, moving):
    live = args.backend == "cyberwave-live"
    configuration = LiveConfig.read(args.live_config) if live else None
    if moving and live and (not args.allow_live_motion or not sys.stdin.isatty()):
        raise RobotError("live movement requires --allow-live-motion and the owner at the station terminal")
    mapping = configuration.mapping if configuration else None
    session = CyberwaveSession("live" if live else "cloud", mapping)
    stack.callback(session.close)
    camera = None
    if capture_size and configuration:
        camera = V4L2Camera(configuration.camera, capture_size)
        stack.callback(camera.close)
    elif capture_size:
        camera = CloudCamera(session, capture_size)
    limits = kinematics.limits.copy()
    if configuration:
        limits[:, 0] = np.maximum(limits[:, 0], configuration.limits[:, 0])
        limits[:, 1] = np.minimum(limits[:, 1], configuration.limits[:, 1])
        if np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("physical safe limits do not overlap upstream joint limits")
    kinematics.limits = limits
    return TwinRobot(session, camera, limits, station, approval=_approve if live and moving else None)


def _integration(args):
    probe = args.command == "sdk-probe"
    moving = (not probe) or args.move
    if args.backend == "cyberwave-live" and not args.live_config:
        raise ValueError("cyberwave-live requires --live-config with measured joint mapping and safe limits")
    planner = None if probe else _planner(args)
    station, camera, model = _station(args)
    kinematics = Kinematics(model)
    calibration = Calibration.read(args.calibration) if args.calibration else None
    capture_size = calibration.size if calibration else None
    if probe and args.check_camera and capture_size is None:
        capture_size = (camera.width, camera.height)
    with ExitStack() as stack:
        if args.backend == "cyberwave-local":
            robot = _open_sim(stack, model, station, camera)
            SimFixture(robot).reset((0.263, -0.069))
            session = CyberwaveSession("bridge")
            stack.callback(session.close)
            twin = BrokerRobot(robot, session, station)
            calibration = Calibration.from_mujoco(robot.data, camera)
        else:
            twin = _twin_adapter(stack, args, station, capture_size, kinematics, moving=moving)
        deadline = monotonic() + args.timeout
        before = twin.joints(deadline=deadline)
        if probe:
            result = {"backend": args.backend, "joint_names": JOINT_NAMES,
                      "twin_joint_names": twin.session.mapping.names, "measured_before_rad": before.tolist()}
            if moving:
                target = before[:5].copy()
                target[0] += args.delta
                kinematics.check_path(before[:5], [target], before[5])
                twin.move([target], deadline=deadline)
                after = twin.joints(deadline=deadline)
                if abs(after[0] - before[0]) < abs(args.delta) * 0.55:
                    raise RobotError("measured shoulder pan movement was smaller than the commanded probe")
                result.update(measured_after_rad=after.tolist(), commanded_pan_delta_rad=args.delta,
                              observed_pan_delta_rad=float(after[0] - before[0]))
                twin.move([before[:5]], deadline=deadline)
                result["restored_joints_rad"] = twin.joints(deadline=deadline).tolist()
            if calibration or capture_size:
                first = twin.fresh_rgb(after=monotonic(), deadline=deadline)
                second = twin.fresh_rgb(after=first.captured_at, deadline=deadline)
                result.update(frame_ids=[first.id, second.id], rgb_shape=list(second.rgb.shape))
                if args.snapshot:
                    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(args.snapshot), cv2.cvtColor(second.rgb, cv2.COLOR_RGB2BGR)):
                        raise ValueError("could not save RGB snapshot")
            print(json.dumps(result, indent=2))
            _write_trace(args.trace, result)
            return 0
        if np.max(np.abs(before - [*station.park, station.jaw_open])) > 0.035:
            raise RobotError("stage the empty arm at the calibrated park pose with its jaw open before running")
        if args.backend == "cyberwave-live":
            _approve("start with verified park pose, an empty jaw, and a clear station", deadline)
        skills = Skills(twin, kinematics, Perception(calibration, station), station)
        result = asyncio.run(run_agent(skills, planner, args.instruction, time_limit=max(0.01, deadline - monotonic())))
        result["backend"] = args.backend
        _write_trace(args.trace, result)
        print(json.dumps({key: value for key, value in result.items() if key != "history"}, indent=2))
        return 0 if result["status"] == "confirmed" else 1


def _fit_camera(args):
    if args.command == "intrinsics":
        result = fit_intrinsics(args.images, tuple(args.pattern), args.square_m, args.output)
    else:
        result = fit_calibration(args.points, args.output)
    print(json.dumps(result, indent=2))
    return 0


def _show_compact_log(record: logging.LogRecord) -> bool:
    if record.name == "cyberwave.mqtt" and record.getMessage().startswith("MQTT connection settings:"):
        return False
    return record.levelno >= logging.WARNING or not record.name.startswith(("cyberwave", "httpx", "httpcore"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO",
                        help="use DEBUG for joint motion, SDK traffic, and full tool results")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--assets", type=Path, default=Path(".assets/so101"))
    common.add_argument("--station", type=Path, help="override the packaged station TOML")
    common.add_argument("--trace", type=Path)
    planning = argparse.ArgumentParser(add_help=False)
    planning.add_argument("--planner", choices=("offline", "llm"), default="offline")
    planning.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    sim = commands.add_parser("sim", parents=[common, planning], help="run the local physics station")
    sim.add_argument("--backend", choices=("local", "cyberwave-local"), default="local")
    sim.add_argument("--scenario", choices=(*SCENARIOS, "suite"), default="nominal",
                     help="nominal for normal placement, moved-block for recovery, or suite to run both")
    sim.add_argument("--episodes", type=int, default=1)
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--timeout", type=float, default=600, metavar="SECONDS",
                     help="time limit per simulation episode (default: %(default)s seconds)")
    sim.add_argument("--video", type=Path)
    sim.add_argument("--video-dialogue", action="store_true",
                     help="record simulator and LLM conversation side by side (requires --video and --planner llm)")
    sim.add_argument("--xy", nargs=2, type=float, metavar=("X", "Y"))
    sim.set_defaults(handler=_simulation)
    bench = commands.add_parser("benchmark", parents=[common], help="run the six-task paired tabletop benchmark")
    bench.add_argument("--task", choices=(*TASKS, "all"), default="all")
    bench.add_argument("--condition", choices=(*CONDITIONS, "paired"), default="paired")
    bench.add_argument("--backend", choices=("local", "cyberwave-local"), default="local")
    bench.add_argument("--planner", choices=("offline", "llm"), default="offline")
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--episodes", type=int, default=1, help="number of seeds per condition")
    bench.add_argument("--timeout", type=float, default=600, help="seconds per episode")
    bench.add_argument("--record", choices=("none", "camera", "dialogue"), default="none")
    bench.add_argument("--output-dir", type=Path)
    bench.set_defaults(handler=benchmark_main)
    integration = argparse.ArgumentParser(add_help=False)
    integration.add_argument("--live-config", type=Path)
    integration.add_argument("--allow-live-motion", action="store_true")
    integration.add_argument("--timeout", type=float, default=180)
    backends = ("cyberwave-cloud", "cyberwave-live")
    probe = commands.add_parser("sdk-probe", parents=[common, integration], help="check existing twin feedback and RGB")
    probe.add_argument("--backend", choices=("cyberwave-local", *backends), default="cyberwave-cloud")
    probe.add_argument("--calibration", type=Path)
    probe.add_argument("--move", action="store_true", help="command a small shoulder pan movement and restore")
    probe.add_argument("--delta", type=float, default=0.075)
    probe.add_argument("--snapshot", type=Path)
    probe.add_argument("--check-camera", action="store_true", help="check RGB at station resolution without calibration")
    probe.set_defaults(handler=_integration)
    run = commands.add_parser("run", parents=[common, integration, planning], help="run the shared agent against an SDK twin")
    run.add_argument("--backend", choices=backends, required=True)
    run.add_argument("--calibration", type=Path, required=True)
    run.set_defaults(handler=_integration)
    calibrate = commands.add_parser("calibrate", help="fit camera extrinsics and check independent points")
    calibrate.add_argument("--points", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.set_defaults(handler=_fit_camera)
    intrinsics = commands.add_parser("intrinsics", help="fit lens intrinsics from checkerboard images")
    intrinsics.add_argument("--pattern", nargs=2, type=int, default=[9, 6], metavar=("COLS", "ROWS"))
    intrinsics.add_argument("--square-m", required=True, type=float)
    intrinsics.add_argument("--output", type=Path, required=True)
    intrinsics.add_argument("images", nargs="+", type=Path)
    intrinsics.set_defaults(handler=_fit_camera)
    args = parser.parse_args(argv)
    console = logging.StreamHandler()
    if args.log_level != "DEBUG":
        console.addFilter(_show_compact_log)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", handlers=[console])
    if hasattr(args, "timeout") and (not np.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be positive and finite")
    if args.command == "sim" and (args.episodes < 1 or args.seed < 0 or (args.xy and not np.isfinite(args.xy).all())):
        parser.error("use positive --episodes, nonnegative --seed, and finite --xy")
    if args.command == "sim" and args.video_dialogue and (not args.video or args.planner != "llm"):
        parser.error("--video-dialogue requires --video and --planner llm")
    if args.command == "benchmark":
        if args.episodes < 1 or args.seed < 0:
            parser.error("benchmark requires positive --episodes and nonnegative --seed")
        if args.record != "none" and not args.output_dir:
            parser.error("benchmark recording requires --output-dir")
        if args.record == "dialogue" and args.planner != "llm":
            parser.error("dialogue recording requires --planner llm")
    if args.command == "sdk-probe" and not 0.05 <= abs(args.delta) <= 0.09:
        parser.error("probe --delta magnitude must be between 0.05 and 0.09 rad")
    try:
        return args.handler(args)
    except (OSError, KeyError, ValueError, cv2.error, RobotError, PlanningError) as exc:
        LOG.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
