import json

import httpx
import numpy as np
import pytest

from tabletop.agent import DEFAULT_INSTRUCTION, Call, ModelPlanner, OfflinePlanner
from tabletop.episodes import expected_outcome, run_sim_episode, seeded_pickups
from tabletop.kinematics import Kinematics
from tabletop.skills import GOAL, OBJECT_ID, TRAY_ID


def _episode(sim, name, xy, planner=None, **kwargs):
    return run_sim_episode(sim, name, xy, planner or OfflinePlanner(), DEFAULT_INSTRUCTION, 25, **kwargs)


def test_nominal_positions_across_region(sim):
    coordinates = list(seeded_pickups(sim.station, 4, 17))
    kinematics = Kinematics(sim.model)
    tray_hover = [*sim.station.tray_xy, sim.station.hover_height]
    for xy in coordinates:
        result = _episode(sim, "nominal", xy)
        assert expected_outcome(result)
        calls = result["history"]
        assert [call["tool"] for call in calls] == ["observe", "pick", "place", "verify"]
        assert calls[1]["result"]["status"] == "held"
        assert calls[3]["result"]["observation"]["frame_id"] > calls[2]["result"]["observation"]["frame_id"]
        assert result["scored_in_tray"]
        tcp, _ = kinematics.fk(sim.joints()[:5])
        np.testing.assert_allclose(tcp, tray_hover, atol=0.002, rtol=0)


def test_visible_outside_region_asks_for_help_without_motion(sim):
    result = _episode(sim, "nominal", (0.351, -0.077))
    assert result["status"] == "help_requested" and not result["scored_in_tray"]
    assert [entry["result"]["status"] for entry in result["history"]] == ["visible", "out_of_reach", "help_requested"]
    assert np.linalg.norm(np.subtract(result["initial_xyz"], result["final_xyz"])) < 0.0001


def test_external_move_during_approach_keeps_first_target_and_replans(sim, caplog):
    kinematics = Kinematics(sim.model)
    missed_grasp_poses = []

    def record_missed_grasp(entry):
        if entry["result"]["status"] == "missed_grasp":
            tcp, _ = kinematics.fk(sim.joints()[:5])
            missed_grasp_poses.append(tcp)

    with caplog.at_level("DEBUG", logger="tabletop"):
        result = _episode(sim, "moved-block", (0.242, -0.097), on_tool_result=record_missed_grasp)
    assert expected_outcome(result)
    after_miss, = missed_grasp_poses
    np.testing.assert_allclose(after_miss, sim.station.inspection[-1], atol=0.002, rtol=0)
    messages = [record.getMessage() for record in caplog.records]
    approach = next(i for i, message in enumerate(messages) if message.startswith("motion pick approach"))
    disturbance = next(i for i, message in enumerate(messages) if message.startswith("simulated external block move begins"))
    descent = next(i for i, message in enumerate(messages) if message.startswith("motion pick descent"))
    assert approach < disturbance < descent
    assert not any(message.startswith("motion park") for message in messages)
    move = result["external_move"]
    assert move["arm_motion_started_sim_s"] < move["started_sim_s"] < move["completed_sim_s"]
    assert move["displacement_m"] > 0.05
    _, pick, observe, retry, place, verify = result["history"]
    first, second = pick["result"], retry["result"]
    before, after = first["pick_observation"], second["pick_observation"]
    assert first["status"] == "missed_grasp" and second["status"] == "held"
    assert np.allclose(first["target_xyz"][:2], before["xy"], atol=0.00001)
    assert np.linalg.norm(np.subtract(before["xy"], move["from_xy_m"])) < 0.001
    assert before["frame_id"] < observe["result"]["observation"]["frame_id"] < after["frame_id"]
    assert np.linalg.norm(np.subtract(after["xy"], move["to_xy_m"])) < 0.002
    assert retry["arguments"]["approach"] == "offset"
    assert np.allclose(second["target_xyz"][:2], np.array(after["xy"]) + [0.002, 0.001], atol=0.00001)
    assert place["result"]["status"] == "released"
    assert verify["result"]["status"] == "confirmed" and result["scored_in_tray"]


@pytest.mark.parametrize("ministral", [False, True])
def test_chat_tool_mode_passes_actual_results_and_recovers(sim, monkeypatch, tmp_path, ministral):
    replies = [Call("observe", {}), Call("pick", {"object_id": OBJECT_ID, "approach": "center"}),
               Call("observe", {}), Call("pick", {"object_id": OBJECT_ID, "approach": "offset"}),
               Call("place", {"tray_id": TRAY_ID}), Call("verify", {"goal": GOAL})]
    seen = []

    def respond(request):
        body = json.loads(request.content)
        prior = [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
        expect = ["visible", "missed_grasp", "visible", "held", "released"][:len(seen)]
        assert [item["status"] for item in prior] == expect
        assert body["tool_choice"] == "required" and not body["parallel_tool_calls"]
        assert len(body["tools"]) == 5
        assert all(tool["function"]["strict"] for tool in body["tools"])
        if ministral:
            assert body["temperature"] == 0.7 and body["top_p"] == 0.95
            assert body["messages"][0]["content"][1] == {
                "type": "thinking", "thinking": "example thought", "closed": True,
            }
            assert [m["content"] for m in body["messages"] if m["role"] == "assistant"] == [
                [{"type": "thinking", "thinking": "fixture reasoning", "closed": True}]
            ] * len(seen)
        else:
            assert "temperature" not in body
            assert all(m["content"] is None for m in body["messages"] if m["role"] == "assistant")
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer local-test-key"
        reply = replies[len(seen)]
        seen.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"reasoning": "fixture reasoning", "tool_calls": [{
            "id": f"tool-{len(seen)}", "type": "function", "function": {"name": reply.name,
            "arguments": json.dumps(reply.arguments)},
        }]}}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    monkeypatch.setenv("TABLETOP_LLM_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("TABLETOP_LLM_MODEL", "fixture-model")
    monkeypatch.setenv("TABLETOP_LLM_API_KEY", "local-test-key")
    monkeypatch.delenv("TABLETOP_LLM_MINISTRAL_SYSTEM_PROMPT", raising=False)
    if ministral:
        prompt = tmp_path / "system_prompt.txt"
        prompt.write_text("Prefix [THINK]example thought[/THINK] Suffix", encoding="utf-8")
        monkeypatch.setenv("TABLETOP_LLM_MINISTRAL_SYSTEM_PROMPT", str(prompt))
    planner = ModelPlanner.from_env()
    exchanges = []
    planner.on_exchange = lambda kind, data: exchanges.append((kind, data))
    result = _episode(sim, "moved-block", (0.242, -0.097), planner,
                      on_tool_result=lambda entry: exchanges.append(("tool_result", entry)))
    assert expected_outcome(result) and len(seen) == 6
    assert result["planner"] == "llm-tool-calling"
    assert [kind for kind, _ in exchanges] == ["request", "response", "tool_result"] * 6
    assert exchanges[1][1]["message"]["reasoning"] == "fixture reasoning"
    assert exchanges[-1][1]["result"]["status"] == "confirmed"
    assert [entry["reasoning"] for entry in result["history"] if "reasoning" in entry] == (
        ["fixture reasoning"] * len(seen) if ministral else []
    )
    assert "local-test-key" not in json.dumps(exchanges)


def test_invalid_tool_payloads():
    for call in (Call("pick", {"object_id": OBJECT_ID, "approach": "far"}),
                 Call("place", {"tray_id": TRAY_ID, "joint": 1}), Call("observe", []),
                 Call("ask_for_help", {"reason": " "}), Call("raw_joint_control", {})):
        with pytest.raises(ValueError):
            call.validate()


def test_harness_bounds_retry_and_rejects_unsupported_goal():
    import asyncio

    from tabletop.agent import run_agent

    class RepeatedPick:
        label = "test"

        async def decide(self, instruction, latest, history, remaining):
            return Call("pick", {"object_id": OBJECT_ID, "approach": "center"})

    class NoMotion:
        latest = None
        attempts = 0

        def pick(self, **kwargs):
            self.attempts += 1
            return {"status": "missed_grasp"}

    station = NoMotion()
    run = asyncio.run(run_agent(station, RepeatedPick(), DEFAULT_INSTRUCTION))
    assert run["status"] == "retry_limit" and station.attempts == 2
    run = asyncio.run(run_agent(station, RepeatedPick(), "Do not move the block."))
    assert run["history"][0]["result"]["status"] == "precondition_failed" and station.attempts == 2
