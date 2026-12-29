"""Replay the captured simulator frames beside the actual model exchange."""

import json
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np

from .episodes import Video

SIZE = (1600, 900)
FPS = 24
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_X = 838
BODY_WIDTH = 692
LINES_PER_PAGE = 19
PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "→": "->", "…": "..."})


def _readable(text: str) -> str:
    return text.translate(PUNCTUATION).encode("ascii", "backslashreplace").decode("ascii")


def _observation_lines(observation: dict | None) -> list[str]:
    if observation is None:
        return ["Camera: no observation yet."]
    lines = [f"Camera frame {observation['frame_id']} | {observation['visibility']}"]
    for name, part in observation.get("parts", {}).items():
        if part.get("xy") is not None:
            x, y = part["xy"]
            inside = ", ".join(part.get("inside", ()))
            suffix = f" | {inside}" if inside else ""
            lines.append(f"{name}: ({x:.3f}, {y:.3f}) m{suffix}")
        else:
            lines.append(f"{name}: {part['visibility']}")
    lines.extend(f"{name}: {fixture['state']}" for name, fixture in observation.get("fixtures", {}).items())
    if observation.get("xy") is not None:
        x, y = observation["xy"]
        lines.append(f"Block XY: ({x:.4f}, {y:.4f}) m")
    if observation.get("in_tray") is not None:
        lines.append(f"In tray: {'yes' if observation['in_tray'] else 'no'}")
    if observation.get("reason"):
        lines.append(observation["reason"])
    return lines


def _cards(event: dict) -> list[tuple[str, list[str]]]:
    data = event["data"]
    if event["kind"] == "request":
        messages = data["messages"]
        latest = json.loads(messages[-1]["content"])["latest_observation"]
        input_lines = [messages[1]["content"], "", *_observation_lines(latest)]
        if messages[-2]["role"] == "tool":
            prior = json.loads(messages[-2]["content"])
            input_lines.extend(["", f"Previous tool result: {prior['status']}"])
            if prior.get("reason"):
                input_lines.append(prior["reason"])
        else:
            names = ", ".join(tool["function"]["name"] for tool in data["tools"])
            input_lines.extend(["", f"Available tools: {names}"])
        return [("Input to model", input_lines)]
    if event["kind"] == "response":
        message = data["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        cards = []
        if isinstance(reasoning, str) and reasoning.strip():
            cards.append(("Model reasoning", reasoning.strip().splitlines()))
        output = [message["content"]] if message.get("content") else []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            output.extend([function["name"], function["arguments"]])
        cards.append(("Model output", output or ["No tool call or text returned."]))
        return cards
    result = data["result"]
    lines = [f"{data['tool']} -> {result['status']}"]
    if result.get("reason"):
        lines.append(result["reason"])
    if result.get("pending"):
        lines.extend(["Pending:", *result["pending"]])
    if result.get("target_xyz") is not None:
        x, y, z = result["target_xyz"]
        lines.append(f"Grasp target XYZ: ({x:.4f}, {y:.4f}, {z:.4f}) m")
    if result.get("observation") is not None:
        lines.extend(["", *_observation_lines(result["observation"])])
    return [("Tool result", lines)]


def _text(frame: np.ndarray, text: str, origin: tuple[int, int], scale: float,
          color: tuple[int, int, int], *, width: int = BODY_WIDTH) -> None:
    text = _readable(text)
    text_width = cv2.getTextSize(text, FONT, scale, 1)[0][0]
    if text_width > width:
        scale *= width / text_width
    cv2.putText(frame, text, origin, FONT, scale, color, 1, cv2.LINE_AA)


def _layout(scenario: str, title: str, lines: list[str], turn: int, page: str) -> np.ndarray:
    frame = np.full((SIZE[1], SIZE[0], 3), (15, 21, 32), dtype=np.uint8)
    cv2.rectangle(frame, (818, 112), (1576, 861), (29, 39, 55), cv2.FILLED)
    _text(frame, "SO-101 tabletop", (32, 63), 1.15, (245, 248, 252))
    _text(frame, scenario.replace("-", " ").title(), (32, 105), 0.74, (169, 191, 210))
    _text(frame, "Fixed camera / MuJoCo", (32, 819), 0.68, (169, 191, 210))
    accent = (114, 216, 203)
    _text(frame, f"Turn {turn}   {page}" if turn else "Model conversation", (PANEL_X, 155), 0.74, accent)
    _text(frame, title, (PANEL_X, 210), 1.05, (245, 248, 252))
    for index, line in enumerate(lines):
        _text(frame, line, (PANEL_X, 262 + index * 29), 0.65, (228, 237, 245))
    _text(frame, "Exact messages in the accompanying transcript", (PANEL_X, 833), 0.57, (169, 191, 210))
    return frame


def _with_camera(panel: np.ndarray, camera_bgr: np.ndarray) -> np.ndarray:
    height, width = camera_bgr.shape[:2]
    scale = min(754 / width, 642 / height)
    camera = cv2.resize(camera_bgr, (round(width * scale), round(height * scale)))
    camera = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
    height, width = camera.shape[:2]
    x, y = 32 + (754 - width) // 2, 132 + (642 - height) // 2
    image = panel.copy()
    image[y:y + height, x:x + width] = camera
    return image


class DialogueVideo(Video):
    """Capture raw frames first so reading time does not affect the robot loop."""

    def __init__(self, path: Path, size: tuple[int, int], scenario: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._temporary = TemporaryDirectory(prefix=".dialogue-", dir=path.parent)
        self._source = Path(self._temporary.name) / "camera.mp4"
        self.path = path
        self.scenario = scenario
        self.started_at = monotonic()
        self.events: list[dict] = []
        self.frame_count = self.turn = self.playback_frames = 0
        super().__init__(self._source, size)

    def write(self, rgb):
        super().write(rgb)
        self.frame_count += 1

    def record(self, kind: str, data: dict) -> None:
        if kind == "request":
            self.turn += 1
        self.events.append({"kind": kind, "turn": self.turn, "camera_frame": self.frame_count,
                            "elapsed_s": round(monotonic() - self.started_at, 3), "data": data})

    def tool_result(self, entry: dict) -> None:
        self.record("tool_result", entry)

    def _replay(self, output: Video) -> None:
        source = cv2.VideoCapture(str(self._source))
        events = iter(self.events)
        event = next(events, None)
        panel = _layout(self.scenario, "Starting episode", [], 0, "")
        frame_index = 0
        previous = None
        try:
            while True:
                available, frame = source.read()
                if not available:
                    break
                while event is not None and event["camera_frame"] <= frame_index:
                    panel = self._show_event(output, event, previous if previous is not None else frame)
                    event = next(events, None)
                output.write(_with_camera(panel, frame))
                self.playback_frames += 1
                previous = frame
                frame_index += 1
            if frame_index != self.frame_count:
                raise OSError("the raw camera recording could not be decoded in full")
            while event is not None:
                self._show_event(output, event, previous)
                event = next(events, None)
        finally:
            source.release()

    def _show_event(self, output: Video, event: dict, camera: np.ndarray) -> np.ndarray:
        event["video_time_s"] = round(self.playback_frames / FPS, 3)
        for title, lines in _cards(event):
            wrapped = [part for line in lines for part in (textwrap.wrap(_readable(line), width=72) or [""])]
            pages = [wrapped[i:i + LINES_PER_PAGE] for i in range(0, len(wrapped), LINES_PER_PAGE)]
            for index, page in enumerate(pages, start=1):
                numbering = f"Page {index}/{len(pages)}" if len(pages) > 1 else ""
                panel = _layout(self.scenario, title, page, event["turn"], numbering)
                still = _with_camera(panel, camera)
                words = sum(len(line.split()) for line in page)
                duration = max(2.5, words / 3.8)
                copies = round(FPS * duration)
                for _ in range(copies):
                    output.write(still)
                self.playback_frames += copies
        return panel

    def close(self) -> None:
        super().close()
        try:
            if not self.frame_count:
                return
            output = Video(self.path, SIZE)
            try:
                self._replay(output)
            finally:
                output.close()
            transcript = self.path.with_suffix(".conversation.json")
            transcript.write_text(json.dumps({"scenario": self.scenario, "events": self.events},
                                             ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        finally:
            self._temporary.cleanup()
