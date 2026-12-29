"""Planner contracts, paired runs, and the benchmark command implementation."""

import asyncio
import json
import logging
from contextlib import ExitStack
from dataclasses import replace

from .agent import Call, ModelPlanner, _enum, run_agent
from .benchmark_scene import BenchmarkFixture, benchmark_model
from .benchmark_skills import BenchSkills
from .benchmark_vision import BenchVision
from .calibration import Calibration
from .cyberwave_robot import BrokerRobot, CyberwaveSession
from .dialogue_video import DialogueVideo
from .episodes import Video
from .kinematics import Kinematics
from .sim import SimRobot
from .station import load_station
from .tasks import TASKS

LOG = logging.getLogger(__name__)
CONDITIONS = ("normal", "recovery")
SLIDE_STATES = ("open", "closed")


def contracts(task):
    schema = {
        "observe": ("Acquire fresh RGB evidence for parts, fixture positions and destination occupancy.", {}),
        "pick": ("Measure and grasp a visible, accessible part. Report held after visual inspection.",
                 {"object_id": _enum(part.id for part in task.parts)}),
        "place": ("Place the held part in a calibrated destination. Occupied destinations are blocked.",
                  {"destination_id": _enum(zone.id for zone in task.zones)}),
        "verify": ("Check the requested goal from fresh sensor evidence. Confirm only when complete.", {}),
        "ask_for_help": ("Stop and describe a problem.", {"reason": {"type": "string", "maxLength": 240}}),
    }
    if task.rails:
        schema["slide"] = ("Move a guided fixture to its open or closed endpoint using its handle.",
                           {"fixture_id": _enum(rail.id for rail in task.rails), "target_state": _enum(SLIDE_STATES)})
    return schema


PROMPT = """You operate one calibrated tabletop station. Use one tool per turn and use its real result.
Only place a visually held part. When a grasp misses, get a new observation before another pick.
If a grasp check is inconclusive, observe again to establish the gripper state.
If a destination is occupied, use an available temporary zone or move its occupant to a free goal.
Use verify when the requested spatial and fixture goals are fulfilled. Ask for help if progress is blocked.
Treat observed coordinates as evidence. Tools compute all motions and reject invalid preconditions."""


def model_for(task, schema):
    planner = ModelPlanner.from_env()
    metadata = {
        "goal_placements": {goal.part: goal.zone for goal in task.goals},
        "access_requires_open": dict(task.access),
        "support_parts": {zone.id: zone.supports for zone in task.zones if zone.supports},
        "carried_by_fixture": {zone.id: zone.slide for zone in task.zones if zone.slide},
        "temporary_zone": task.buffer,
        "fixtures_to_close": [rail.id for rail in task.rails],
    }
    planner.system = PROMPT + "\nCalibrated station roles: " + json.dumps(metadata)
    if task.rails:
        planner.system += "\nOpen fixtures needed for access. Once all placements are done, verify the visible goal before closing."
    planner.tools = schema
    planner.max_completion_tokens = 1024
    return planner


class BenchBaseline:
    """Choose feasible unachieved relations from sensor results and the declared goal."""

    label = "deterministic-offline"

    def __init__(self, task):
        self.task = task
        self.goals = {goal.part: goal.zone for goal in task.goals}
        self.zones = {zone.id: zone for zone in task.zones}

    async def decide(self, instruction, latest, history, remaining):
        if not history:
            return Call("observe", {})
        last = history[-1]
        result = last["result"]
        state = result["status"]
        if state == "missed_grasp":
            return Call("observe", {})
        if state in {"unknown", "out_of_reach", "motion_or_sensor_error", "planning_failed", "precondition_failed"}:
            return Call("ask_for_help", {"reason": result.get("reason", state)[:240]})
        if last["tool"] == "slide" and last["arguments"]["target_state"] == "closed":
            return Call("verify", {})

        achieved = set(result.get("achieved", ()))
        fixtures = latest["fixtures"]
        occupies = latest["occupancy"]
        visible = latest["parts"]
        if state == "held":
            part = result["object_id"]
            intended = self.goals[part]
            free = not occupies[intended] or occupies[intended] == [part]
            return Call("place", {"destination_id": intended if free else self.task.buffer})

        complete = set(self.goals.values()) <= achieved
        if complete:
            opened = next((name for name, row in fixtures.items() if row["state"] == "open"), None)
            if opened:
                if last["tool"] != "verify":
                    return Call("verify", {})
                return Call("slide", {"fixture_id": opened, "target_state": "closed"})
            return Call("verify", {})
        for key, row in fixtures.items():
            if row["state"] == "closed":
                return Call("slide", {"fixture_id": key, "target_state": "open"})
        for part, zone_id in self.goals.items():
            if zone_id in achieved or visible[part]["visibility"] != "visible":
                continue
            zone = self.zones[zone_id]
            if any(self.goals[item] not in achieved for item in zone.supports):
                continue
            if any(other != part for other in occupies[zone_id]):
                continue
            return Call("pick", {"object_id": part})
        if self.task.buffer and not occupies[self.task.buffer]:
            for part in self.goals:
                if visible[part]["visibility"] == "visible" and part in {
                    occupant for zone in self.goals.values() for occupant in occupies[zone]
                }:
                    return Call("pick", {"object_id": part})
        if last["tool"] != "observe" and any(row["visibility"] == "unknown" for row in visible.values()):
            return Call("observe", {})
        return Call("ask_for_help", {"reason": "No visible feasible next action."})


def run_episode(robot, task, condition, seed, planner, *, time_limit=600, adapter=None, recording=None):
    schema = contracts(task)
    fixture = BenchmarkFixture(robot, task, seed)
    if recording:
        robot.on_video_frame = recording.write
    if condition == "recovery":
        robot.on_physics_step = fixture.step
    try:
        fixture.reset()
        initial = fixture.poses()
        initial_yaws = fixture.yaws()
        mobile = tuple(part.id for part in task.parts)
        surfaces = tuple(zone.id for zone in task.zones if not zone.supports) + tuple(rail.id for rail in task.rails)
        geometry = Kinematics(robot.model, free_bodies=mobile, fixtures=surfaces)
        vision = BenchVision(Calibration.from_mujoco(robot.data, robot.camera), task)
        skills = BenchSkills(adapter or robot, geometry, vision, robot.station,
                             fixture.approach if condition == "recovery" else None)
        on_result = None
        if isinstance(recording, DialogueVideo):
            planner.on_exchange = recording.record
            on_result = recording.tool_result
        limits = {name: 12 for name in schema}
        limits.update(ask_for_help=1, verify=6, pick=10, place=10)
        outcome = asyncio.run(run_agent(skills, planner, task.instruction, time_limit=time_limit, tools=schema,
                                        limits=limits, max_steps=36, on_tool_result=on_result,
                                        supported_instruction=True))
    finally:
        fixture.clear()
        robot.on_video_frame = robot.on_physics_step = None
    score = fixture.score()
    disturbance = fixture.disturbance
    outcome.update(task=task.id, condition=condition, seed=seed, layout=fixture.layout_index,
                   initial_poses=initial, initial_yaws_rad=initial_yaws,
                   final_poses=fixture.poses(), simulator_score=score, disturbance=disturbance)
    outcome["passed"] = (outcome["status"] == "confirmed" and score["success"] and
                         (condition == "normal" or bool(disturbance and disturbance["displacement_m"] >= .02)))
    LOG.info("%s %s seed %s | status %s | independent score %s", task.id, condition, seed,
             outcome["status"], score["success"])
    return outcome


def benchmark_main(args):
    station, camera = load_station(args.station)
    camera = replace(camera, width=800, height=600)
    tasks = tuple(TASKS.values()) if args.task == "all" else (TASKS[args.task],)
    conditions = CONDITIONS if args.condition == "paired" else (args.condition,)
    reports = []
    with ExitStack() as session_scope:
        session = None
        if args.backend == "cyberwave-local":
            session = CyberwaveSession("bridge")
            session_scope.callback(session.close)
        for task in tasks:
            model = benchmark_model(args.assets, station, camera, task)
            for seed in range(args.seed, args.seed + args.episodes):
                for condition in conditions:
                    with ExitStack() as scope:
                        robot = SimRobot(model, station, camera)
                        scope.callback(robot.close)
                        adapter = BrokerRobot(robot, session, station) if session else None
                        planner = model_for(task, contracts(task)) if args.planner == "llm" else BenchBaseline(task)
                        recording = None
                        stem = f"{task.id}-{condition}-{seed}"
                        if args.record != "none":
                            path = args.output_dir / f"{stem}.mp4"
                            if args.record == "dialogue":
                                recording = DialogueVideo(path, (camera.width, camera.height), f"{task.id} {condition}")
                            else:
                                recording = Video(path, (camera.width, camera.height))
                            scope.callback(recording.close)
                        outcome = run_episode(robot, task, condition, seed, planner, time_limit=args.timeout,
                                              adapter=adapter, recording=recording)
                    if args.output_dir:
                        args.output_dir.mkdir(parents=True, exist_ok=True)
                        (args.output_dir / f"{stem}.json").write_text(json.dumps(outcome, indent=2) + "\n")
                    reports.append({key: outcome[key] for key in ("task", "condition", "seed", "status", "passed")})
    summary = {"planner": args.planner, "backend": args.backend,
               "passed": sum(row["passed"] for row in reports), "episodes": len(reports), "results": reports}
    print(json.dumps(summary, indent=2))
    if args.output_dir:
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all(row["passed"] for row in reports) else 1
