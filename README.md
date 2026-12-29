# SO-101 Recovery Bench

**Can a small language model recover when a part moves after the robot starts reaching for it?** This benchmark runs six tabletop tasks twice per layout. In one trial the objects stay put. In the other, a simulated push moves the target as the SO-101 reaches for it. The model sees the outcome of each action and decides what to do next.

[![Watch the demonstration of the SO-101 finding, missing and picking the red T](docs/cover.png)](https://alesspalma.github.io/so101-recovery-bench/)

[Watch the demo](https://alesspalma.github.io/so101-recovery-bench/) · [Download MP4](https://raw.githubusercontent.com/alesspalma/so101-recovery-bench/main/docs/demo.mp4) · [Results and failures](results/README.md) · [Ubuntu setup](#run-on-ubuntu) · [Cyberwave setup](#cyberwave-setup-and-command-paths)

Built for the **Cyberwave Builders Program, Cohort 3, Hardware Track**. The submitted system runs in simulation. The physical arm has yet to be tested.

## What Cyberwave does

The model chooses a tool. Python skills use camera observations and inverse kinematics to produce bounded joint or gripper targets. With `--backend cyberwave-local`, **every target must travel through the Cyberwave Python SDK and the SO-101 digital twin’s MQTT topic before the simulated arm can move**. The adapter checks the returned timestamp and target values. A timeout stops execution. Local MuJoCo supplies the contact physics, joint measurements and camera frames. The adapter publishes measured joints back to the twin.

- [Control adapter](src/tabletop/cyberwave_robot.py) · [33-command demonstration trace](results/control.csv)
- [Agent loop](src/tabletop/agent.py) · [Task definitions](src/tabletop/tasks.py) · [RGB perception](src/tabletop/benchmark_vision.py) · [Shared skills](src/tabletop/benchmark_skills.py) · [Independent scorer](src/tabletop/benchmark_scene.py)

## Results

| Planner served through vLLM | Normal | Recovery | All episodes |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B | 16/18 | 17/18 | **33/36 (91.7%)** |
| Ministral-3-8B-Reasoning-2512 | 16/18 | 16/18 | **32/36 (88.9%)** |

Each model attempted every task and condition once at seeds 42, 43 and 44. Every attempt counts, including two broker timeouts. All 33 successful recovery episodes included a measured missed grasp. The small sample and different model settings limit comparisons. See the [72 episode records](results/episodes.csv) for the individual outcomes.

## Six-task benchmark

After [installing the project and fetching the assets](#run-on-ubuntu), run the deterministic planner locally or connect the same skills to a tool-calling LLM.

The benchmark runs the same tool-calling agent over calibrated tabletop scenes with known objects. Each seed has a normal episode and a recovery episode with the same initial poses and instruction. A bounded external force moves one declared part on its first pick approach in recovery. A successful recovery needs a verified goal and a measured displacement of at least 2 cm. A missed grasp is recorded separately.

| Task | Goal |
| --- | --- |
| `cube` | Put the red cube in the tray |
| `keyed` | Estimate the T part's yaw and seat it in the keyed recess |
| `guard` | Open the guard, deliver the blue part, and close the guard |
| `swap` | Exchange two parts between occupied docks with one buffer |
| `bridge` | Seat the two supports and balance the beam on both |
| `drawer` | Open the drawer, remove its spacer, seat both keyed inserts, and close it |

```bash
./tabletop benchmark --task all --condition paired --seed 42 --output-dir artifacts/offline
./tabletop benchmark --task all --condition paired --seed 42 --backend cyberwave-local \
  --planner llm --record dialogue --output-dir artifacts/llm
```

The first command works without credentials. With the authenticated LLM endpoint and Cyberwave twin configured in `.env`, the second command records one split-screen MP4, one exact conversation transcript, and one scored trace per episode. `--episodes N` runs N consecutive paired seeds per task. `--record camera` records the fixed view alone. The original `sim` command still runs the single-cube demo.

The planner selects parts, destinations, and fixture states through shared `observe`, `pick`, `place`, `slide`, and `verify` contracts. It uses the server's thinking settings, with a 1,024-token completion limit per benchmark decision. Two colored marks on each part provide identity and directed yaw in 800 × 600 RGB. Projected marker coordinates and known support heights give its planar pose. A handle marker gives a guided fixture's position. The tools use measured arm joints for FK and the declared dimensions for IK and clearance. Guard and drawer motion uses physical gripper contact with passive prismatic joints. The drawer check combines a fresh observation of the inserts before closing with a subsequent RGB check of its handle.

The simulator supplies exact camera calibration at setup. Live object poses, contact flags, and force settings belong to the separate fixture and scorer. The scorer checks the actual settled footprints, alignment and fixture state, and requires contact with both supports for the bridge. The traces keep scorer output separate from tool results.

Each task has three distinct starting layouts. The seed selects a layout and adds continuous jitter of up to 3 mm per axis and 0.055 rad in yaw around that layout. For example, the keyed part starts in regions about 10 cm apart and spans roughly 46° in yaw before jitter. The swap parts start inside their respective docks, and the drawer spacer starts inside the drawer. Normal and recovery use the same seeded start, and the scores record the layout index and each settled initial pose. Physical bring-up still starts with the existing paired cube demo.

Use the deterministic planner for debugging and feasibility checks. For an LLM evaluation, run each task and condition once per seed and count every attempt. This command runs the 36-episode matrix with no video encoding overhead.

```bash
./tabletop benchmark --task all --condition paired --episodes 3 --seed 42 \
  --backend cyberwave-local --planner llm --output-dir artifacts/llm-evaluation-rerun
```

### Interpretation and limits

The planner receives the task goals, calibrated fixture relationships, available tools and structured observations. It is instructed to reobserve after a miss. The skills acquire new RGB frames and compute the motion. Object markings, known part dimensions, a fixed calibrated camera and known destinations make this a test of planning with visual feedback in a controlled environment. The system does not attempt general-purpose object recognition.

The Qwen video examples are from earlier recordings with narrower starting layouts. The scored evaluation uses the wider layouts above. The instrumented cube demonstration uses the deterministic planner to isolate the SDK path. Neither the example recordings nor deterministic tests contribute to the 72 evaluation episodes.

## Run on Ubuntu

Tested on Ubuntu 24.04 with Python 3.12, MuJoCo 3.6.0 and headless EGL on Mesa llvmpipe. Run from the project root.

```bash
sudo apt install python3-venv libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri ffmpeg
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,cyberwave]'
python scripts/fetch_so101.py

# No credentials required. Run both conditions of the T-shaped part task.
./tabletop benchmark --task keyed --condition paired --seed 42 --output-dir artifacts/quickstart
```

The `cyberwave` extra is optional for local episodes. The asset script fetches the follower MJCF, its referenced STL files, and the upstream license into `.assets/so101`. The pinned upstream revision is `141aea7bcac2744d92998e30268c413202a56f96`. Pass `--assets /path/to/so101` to use a different local asset directory. EGL is the default renderer. On an Ubuntu system where EGL is unavailable, install `xvfb` and `xauth` and use `MUJOCO_GL=glfw xvfb-run -a tabletop sim`. [Upstream SO-101 model and calibration notes](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) · [MuJoCo Python documentation](https://mujoco.readthedocs.io/en/stable/python.html)

```bash
tabletop sim --scenario nominal --episodes 8 --seed 42 --trace artifacts/nominal.json
tabletop sim --scenario suite --episodes 8 --seed 42 --trace artifacts/suite.json
tabletop sim --scenario moved-block --timeout 150 --video artifacts/moved-block.mp4 --trace artifacts/moved-block.json
ffplay -autoexit artifacts/moved-block.mp4
python -m pytest -q
```

The task is **“Put the red block in the tray.”** The CLI accepts `--instruction`, and `--xy X Y` overrides the start for one episode in metres. Normal simulation requires no credentials and reports Cyberwave as disconnected.

- **Normal (`nominal`).** The arm localizes the block, picks it up, and verifies placement. Seeded runs sample a continuous XY in each of four pickup quadrants per group of four episodes.
- **Recovery (`moved-block`).** The arm starts toward the position measured in its first pick frame. A one-time simulated external force slides the block about 6 cm during that approach. After checking that the grasp missed, the arm opens the gripper at the second inspection pose. The agent reobserves from there and retries using the updated block location. The trace records the timing and displacement, and the video labels the external move.

`suite` runs the requested number of normal episodes followed by one recovery episode.

The console shows each tool call, its outcome and timings, and the episode result. Use `./tabletop --log-level DEBUG sim ...` for SDK traffic, joint waypoints, and full tool results. The `--trace` JSON lists the planner, tool arguments, elapsed time, frame IDs, estimated coordinates, visual grasp evidence, and final placement evidence. RGB images never go to the planner. The separate fixture records the simulator's starting and final poses and scores the resting block's full footprint inside the tray. A success in the simulation summary requires both fresh visual confirmation and an independent passing score.

### LLM planner

For the six-task benchmark the episode limit is 600 seconds or 36 tool calls, whichever comes first. The model must return one tool call per response within a 1,024 completion-token budget. The single-cube `sim` command below uses a separate, smaller set of limits.

Use one OpenAI-compatible Chat Completions endpoint that supports function tools, a required tool choice, and `parallel_tool_calls=false`. Provide the URL prefix, model ID, and a key only if the endpoint needs one. The harness limits the available actions, validates arguments, executes serially, and bounds the number of calls, attempts, and total episode time. Completion requires a `verify` result of `confirmed`.

The planner marks every function schema as strict and checks the returned call before execution. By default it uses the server's sampling and thinking settings and sends previous tool calls and their results as conversation history. The Ministral configuration below also replays the model's reasoning in its documented format. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices) · [vLLM tool calling](https://docs.vllm.ai/en/stable/features/tool_calling/)

The planner waits up to 120 seconds for each model response, bounded by the remaining episode time. The `tabletop sim` default is 600 seconds per episode, including all model calls and robot moves. Use `--timeout` to set a different limit.

To serve Qwen3.5-9B locally, run vLLM in its own Python environment. This example serves text only with a 32K context and thinking enabled. The endpoint binds to loopback. Change the GPU index and memory fraction to match your compute host. Download the weights into the project directory first with `hf download Qwen/Qwen3.5-9B --local-dir .assets/qwen35-9b`. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-9B) · [vLLM serving recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-9B)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 VLLM_HOST_IP=127.0.0.1 \
  VLLM_CACHE_ROOT="$PWD/.assets/vllm-cache" TRITON_CACHE_DIR="$PWD/.assets/vllm-triton" \
  vllm serve .assets/qwen35-9b --served-model-name Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 18091 --language-model-only --max-model-len 32768 \
  --max-num-seqs 2 --gpu-memory-utilization 0.60 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":true}'
```

In the project virtual environment, point the agent at the server. For an SSH tunnel listening on local port 8000, use `http://127.0.0.1:8000/v1`. Set the model to the ID reported by the server's `/v1/models` endpoint.

```bash
export TABLETOP_LLM_BASE_URL='http://127.0.0.1:18091/v1'
export TABLETOP_LLM_MODEL='Qwen/Qwen3.5-9B'
tabletop sim --scenario moved-block --planner llm --trace artifacts/llm-recovery.json
```

For an authenticated endpoint, set its URL and model identifier, and enter its key locally.

```bash
export TABLETOP_LLM_BASE_URL='https://your-provider.example/v1'
export TABLETOP_LLM_MODEL='your-tool-capable-model'
read -rsp 'LLM API key: ' TABLETOP_LLM_API_KEY; export TABLETOP_LLM_API_KEY
printf '\n'
tabletop sim --scenario moved-block --planner llm --trace artifacts/llm-recovery.json
```

With the project's virtual environment active and your settings saved in the private `.env`, use `./tabletop` from the project root. The launcher loads `.env` for that command and uses the active environment. It also works with the project's `.venv` directly when you start from a fresh shell.

```bash
./tabletop sim --backend cyberwave-local --scenario suite --episodes 1 --planner llm
```

#### Ministral 3 8B Reasoning

Serve `mistralai/Ministral-3-8B-Reasoning-2512` with Mistral-format tokenization and weights. Use the Mistral tool and reasoning parsers. [Ministral model card](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512) · [vLLM recipe](https://docs.vllm.ai/projects/recipes/en/stable/Mistral/Ministral-3-Reasoning.html)

```bash
vllm serve mistralai/Ministral-3-8B-Reasoning-2512 \
  --served-model-name Ministral-3-8B-Reasoning-2512 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --enable-auto-tool-choice --tool-call-parser mistral --reasoning-parser mistral
```

Fetch the checkpoint's system prompt from the project root.

```bash
mkdir -p .assets
curl -fsSL \
  https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512/resolve/f92c85c/SYSTEM_PROMPT.txt \
  -o .assets/Ministral-3-8B-Reasoning-2512-SYSTEM_PROMPT.txt
```

Set `TABLETOP_LLM_MODEL` to the served ID and `TABLETOP_LLM_MINISTRAL_SYSTEM_PROMPT` to the downloaded path in `.env`. The client sends the model-card thinking example as a structured content block, uses temperature 0.7 and top-p 0.95, and saves and replays reasoning returned with each tool call. Use `--record dialogue` to see the model's reasoning with the robot view.

```bash
./tabletop benchmark --task all --condition paired --episodes 3 --seed 42 \
  --backend cyberwave-local --planner llm --output-dir artifacts/ministral-reasoning-rerun
```

Add `--video-dialogue` to an LLM recording to put the fixed camera and the model conversation side by side. The replay holds the camera frame while you read each turn's input, returned reasoning, tool call, and result. The accompanying `.conversation.json` contains the exact request messages and tool schemas, model responses, and tool results with playback timestamps.

```bash
for scenario in nominal moved-block; do
  ./tabletop sim --backend cyberwave-local --scenario "$scenario" --planner llm \
    --video "artifacts/${scenario}-dialogue.mp4" --video-dialogue || break
done
```

## Single-cube station geometry and visual evidence

The model's `baseframe` origin is on the tabletop. +X points forward from the base toward the work, +Y points left from the front-facing arm's perspective, and +Z points up. Positions and dimensions are in metres, joint values are in radians, and RGB pixels follow OpenCV's top-left origin. The follower's new-calibration joint order is `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. The pinch TCP is `[0.002, 0, -0.092]` in the upstream gripper body, based on the fingertip geometry. The gripper body's local −Z points along the approach. At grasp height the jaws close approximately along base Y.

The packaged [station configuration](src/tabletop/config/station.toml) sets the 24 × 24 × 26 mm block, the pickup rectangle X 0.232–0.280 m and Y −0.105 to −0.041 m, the two inspection poses, the park pose, and the tray. The tray centre is `(0.240, 0.112)` m, with a 92 × 92 mm interior, a 3 mm floor, and a 13 mm rim above the tabletop. The fixed camera sits at `(0.635, −0.070, 0.535)` m in the simulation and looks toward `(0.175, 0, 0.065)` m. The tray, two lights, and dark-red block with a bright saturated red top are added to the upstream scene at runtime. The simulator retains the upstream arm geometry and includes fitted pad and palm contact shapes at the gripper. MuJoCo friction and jaw actuation carry the block through a grasp, lift, drop, and settling. The fixture supplies the initial block pose with its sides parallel to the tabletop axes. Station dimensions, camera geometry, and the simulated jaw dynamics are reversible design choices.

IK uses the upstream MuJoCo chain and bounds to solve for TCP position, approach direction, and a constrained jaw direction with the five arm joints. The approach is vertical near contact. At altitude it leans toward the longer available portion of the wrist range. Each skill samples the arm path for joint limits, collisions with fixtures, and self collisions. Vertical moves are subdivided in Cartesian space. Lifted transit also checks an envelope for the block. The alternate approach translates the measured target by `(2, 1)` mm and changes the jaw direction by about 4°. The tested geometry covers a controlled station with known fixtures and a near-axis-aligned square block.

Perception masks saturated red in HSV, rejects multiple substantial components, clipping, implausible outlines and poor top-face area, and uses the bright top face for XY. Distortion-corrected camera rays intersect the plane at the known top height. Tray confirmation uses the tray-floor-adjusted plane and requires the whole observed face inside the rim with a 3 mm margin. Two fresh lifted views must show a plausible red component near the projected pinch and moving with it to establish `held`. A stationary block on the tabletop in both views provides evidence of a miss. Occlusion, ambiguous localization and inconclusive grasp evidence return `unknown` with a reason. `place` needs verified hold and rechecks it from a new frame before transit. After release it retreats vertically to the tray hover pose and takes a fresh observation. `verify` acquires a separate frame from that pose.

## Cyberwave setup and command paths

Install `.[cyberwave]` to get SDK **0.7.6**. In the Cyberwave dashboard put the catalog asset `the-robot-studio/so101` in an environment and copy the environment and twin UUIDs. The app fetches this existing twin, checks its catalog asset and joint names, and verifies its environment. Create an API token in your profile. Copy `.env.example` to `.env`, add the private values, and source it with `set -a; source .env; set +a`. A multi-workspace token may need `CYBERWAVE_WORKSPACE_ID`. Use `CYBERWAVE_MQTT_USERNAME` if your broker setup requires it. Cloud and live motion use the assigned SDK or keyboard controller. Set `CYBERWAVE_SDK_AUTO_ATTACH_CONTROLLER=0` after assigning the intended controller to preserve the assignment. [Cyberwave Python SDK](https://github.com/cyberwave-os/cyberwave-python) · [SDK 0.7.6](https://pypi.org/project/cyberwave/0.7.6/) · [SO-101 catalog and pairing guide](https://cyberwave.com/the-robot-studio/so101)

The probe explicitly connects to MQTT before subscribing. The hosted broker uses TLS on `mqtt.cyberwave.com:8883`. A connection failure points to broker reachability or credentials. A subscription failure after connection points to the twin permissions or topic prefix. The simulation adapter accepts the catalog aliases `_1` through `_6` in base-to-jaw order and includes both model and twin joint names in the probe trace. Live control uses the calibrated mapping in the live configuration.

**SDK-driven local MuJoCo.** Use a dedicated simulation twin with no other simulation producer for the same twin. The skill's bounded joint or jaw waypoint goes through `CyberwaveMQTTClient.update_joints_state(..., source_type="sim_tele", as_targets=True)` on the twin's joint update topic. The local adapter waits for that exact command back from the broker before advancing the MuJoCo actuators. It then publishes measured angles with `source_type="sim"`. RGB comes from the fixed local MuJoCo camera. This command path uses the SDK and the broker before movement. A rejected subscription, lost connection, or missing command generates an integration error. The official SDK example shows the same local MuJoCo export and telemetry workflow, with a custom local sine-wave controller. [Official Cyberwave SO-101 MuJoCo example](https://github.com/cyberwave-os/cyberwave-python/tree/main/examples/so101_mujoco_demo)

```bash
tabletop sdk-probe --backend cyberwave-local --move --trace artifacts/sdk-probe.json
tabletop sim --backend cyberwave-local --scenario moved-block --timeout 150 \
  --video artifacts/sdk-moved-block.mp4 --trace artifacts/sdk-moved-block.json \
  2> artifacts/sdk-moved-block.log
```

**Cyberwave-managed simulation.** SDK 0.7.6 supports a managed MuJoCo run and a `latest-frame` simulation source with a render-generation header. Start an existing managed run for your SO-101 and fixed observer camera in the dashboard. The SDK's `affect("simulation")` can start a billable cloud instance, so this project connects to a run you start. Set `CYBERWAVE_CAMERA_TWIN_ID` to the observer camera UUID and optionally `CYBERWAVE_CAMERA_SENSOR_ID`. The probe sends a small shoulder-pan target through `twin.set_joints`, checks change in measured `sim` joint angles, restores the starting pose, and requests two fresh RGB frames. Use a staged, clear pose and a matching observer resolution. Successful probing establishes motion and frame availability. The full loop additionally needs the calibrated station fixtures in the managed scene and a contact test. Support for that exact scene and grasp on the managed service remains to be verified.

```bash
tabletop sdk-probe --backend cyberwave-cloud --move --check-camera \
  --snapshot artifacts/cloud-rgb.png --trace artifacts/cloud-probe.json
tabletop run --backend cyberwave-cloud --calibration config/camera.local.json \
  --trace artifacts/cloud-run.json
```

`--check-camera` uses the station resolution. Pass `--calibration` to use a separately measured camera resolution. The cloud camera must return increasing frame generations after each acquisition request. The cloud frame timestamp in the trace records when the adapter received the newer generation. The adapter reports a missing generation, decode error or unavailable frame. For either connected path, troubleshoot REST credentials and workspace first, then the MQTT subscription, joint names, controller assignment, and expected source. Run `tabletop sim` during connectivity issues. [SDK camera frame and joint interfaces](https://pypi.org/project/cyberwave/0.7.6/)

## Physical calibration and first bring-up

1. Assemble and secure the follower, using the new-calibration zero convention. Pair the intended SO-101 through the Cyberwave CLI on the Linux edge host with `sudo cyberwave pair` after installing the CLI per the official guide. Complete joint zero and travel calibration in the dashboard and select the SDK or keyboard controller. Verify measured follower angles are streaming. The project takes fixed RGB over local V4L2 on the machine that runs the agent. Give that process access to the camera device during calibration and runs. If you also pair a camera twin, check that its stream can share the device or pause its stream while the local adapter uses it. Joint and gripper commands run through the paired Cyberwave twin. [Cyberwave SO-101 hardware guide](https://cyberwave.com/the-robot-studio/so101) · [SO-101 edge driver](https://github.com/cyberwave-os/cyberwave-edge-so101)
2. Mount the base with the tabletop at Z=0, fit a bright-red-top block with darker red sides, and survey the tray in base XY. Start with the packaged tray and pickup dimensions. Use a private copy of `src/tabletop/config/station.toml` via `--station` to record measured dimensions, jaw endpoints, and park and inspection poses. Keep the camera rigid and lock resolution, focus, exposure, and white balance. Confirm the full pickup region, tray, and both lifted gripper poses are inside the frame. Use a matte neutral table and strong diffuse lighting.
3. Capture at least ten checkerboard views at the final resolution, covering the image centre and edges at varied tilts. Measure the square size. Create the capture directory with `mkdir -p artifacts/calibration`. With FFmpeg on the camera host, `ffmpeg -f v4l2 -video_size 640x480 -i /dev/video0 -frames:v 1 artifacts/calibration/board-01.png` saves a view. Repeat with distinct views and names. With 9 × 6 inner corners and 25 mm squares, use `tabletop intrinsics --pattern 9 6 --square-m 0.025 --output config/points.local.json artifacts/calibration/board-*.png`. The lens fit writes the camera matrix, distortion, and empty correspondence lists.
4. Place a surveyed planar grid at the red block's top height above the work surface. Use eight or more measured base-frame XY locations across the pickup region and the tray field of view, including the edges. Record each mark's `[x, y, z]` in metres and its `[u, v]` from a fixed-camera image. For example, [config/calibration.example.json](config/calibration.example.json) contains synthetic correspondences from the simulated camera. Fill `fit` and at least three disjoint `check` points in `config/points.local.json`. Fit camera-to-base extrinsics with `tabletop calibrate --points config/points.local.json --output config/camera.local.json`. The command requires held-out XY error below 3 mm. Check real RGB with the block at separate known positions and on the tray floor. Recalibrate after moving the camera or base or changing the image resolution.
5. Copy [config/live.example.json](config/live.example.json) to `config/live.local.json`. Measure the corresponding twin name, sign, offset in radians, and narrow safe range for each joint. The mapping is `twin = sign × model + offset`. The sample values describe a starting geometry for calibration. Verify your unit's jaw endpoints and range with power and workspace controls available. Run the read-only probe first and save its RGB. The camera adapter requires fresh V4L2 buffer timestamps in the host monotonic clock domain. The driver feedback must include all six measured positions and a recent producer timestamp. Synchronize clocks between the edge host and SDK client if they differ.
6. With the owner present and the workspace clear, use the bounded pan probe, which prompts separately for the move and restore. Verify the direction, amount, and reported motion. Validate the remaining joint directions, the gripper, FK against measured TCP points, the park pose, and each unloaded approach, inspection, release, and retreat pose against the real fixtures before attempting a pick. Check that the camera can see a block in the tray from the retreat pose. Begin at a verified empty park pose with an open jaw and a block near the centre of the pickup rectangle. The full live run requires an interactive terminal and `MOVE` for each arm waypoint batch and gripper action. Use the offline planner for first bring-up and repeat nominal and recovery scenarios with owner supervision once the physical setup has been checked.

```bash
# Read-only measured feedback and camera check
tabletop sdk-probe --backend cyberwave-live --live-config config/live.local.json \
  --calibration config/camera.local.json --snapshot artifacts/live-rgb.png

# Small motion with the owner present
tabletop sdk-probe --backend cyberwave-live --live-config config/live.local.json \
  --move --allow-live-motion --trace artifacts/live-probe.json

# Shared skills and agent against the paired follower
tabletop run --backend cyberwave-live --live-config config/live.local.json \
  --calibration config/camera.local.json --allow-live-motion --timeout 300 \
  --trace artifacts/live-run.json
```

## Verification on Ubuntu

| Scenario | Episodes | Observed outcome |
| --- | ---: | --- |
| Nominal, seeds 42 and 20261202 | 20 | All 20 placed and passed the independent score |
| External block move during the first approach | 7 local starts | The arm attempted the original camera-measured target, detected the empty grasp, and verified placement after replanning from the new XY in every run |
| SDK 0.7.6 and hosted Cyberwave broker with a configured SO-101 twin | 1 probe and both demo scenarios | The hosted broker delivered the aliased joint and gripper targets to local MuJoCo. The 0.075 rad pan probe restored its starting position, and fresh RGB and physics confirmed placement in both scenarios |
| Qwen3.5-9B BF16 on RTX A6000 with vLLM 0.19.0 and hosted Cyberwave broker | Both demo scenarios and a longer prompt probe | The scenarios passed with model-generated tool calls. The 32K server used about 28.9 GiB of VRAM and returned a valid tool call from a 10,278-token prompt |
| Qwen3.5-9B on Leonardo via a vLLM SSH tunnel with thinking enabled and the hosted Cyberwave broker | One nominal episode and one moved-block episode, seed 42 | Both passed fresh RGB verification and the independent physics score. The model recovered after the block moved 6.3 cm. All 10 tool decisions included a separate reasoning field and took 1.05–2.54 s each |

The tests cover all six benchmark pairs and reproduce the broker's waypoint timing for the bridge and drawer. They also check four held-out projected calibration points, five separate rendered positions, IK/FK and path clearance on a 25-point pickup grid, occlusion and ambiguity, frame freshness, and skill preconditions. An out-of-reach placement test checks that the agent requests help before moving. Tests exercise the offline agent, the Chat Completions request and response path with a scripted transport, and the SDK connection, catalog alias mapping, and target and feedback message formats. Target delivery to a managed physics plant, its RGB and grasp contacts, and motion of the paired physical arm remain to be verified. The SDK smoke command checks the exact missing environment variables on an unconfigured machine.

## Recording a demonstration

The [submission video](docs/demo.mp4) shows two matched trials, the recovery steps, a measured control trace and additional tasks. The title cards identify the planner and speed changes. Use `--record dialogue` to capture a new annotated replay, or `--record camera` for RGB alone. Record each run into a new directory. A dialogue run includes prompts, model output and tool data. Review footage and logs before sharing. Private configuration, calibration files named `*.local.json` or `*.local.toml`, upstream assets and raw artifacts are ignored by Git.

## License and attribution

The original project code is available under the [MIT License](LICENSE).

The retrieval script downloads the upstream [TheRobotStudio SO-ARM100 model and license](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96) separately. Model weights, the Cyberwave SDK and other dependencies remain subject to their own terms.
