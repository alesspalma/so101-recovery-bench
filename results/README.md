# Paired simulation results

Both models drove the SO-101 digital twin through the Cyberwave Python SDK and hosted MQTT broker. MuJoCo ran the local physics and fixed camera. The two evaluation runs used the same settled poses for each task and seed, including across normal and recovery conditions. Each cell below contains three first attempts, one each at seeds 42–44.

| Task | Qwen normal | Qwen recovery | Ministral normal | Ministral recovery |
| --- | ---: | ---: | ---: | ---: |
| Cube | 2/3 | 3/3 | 3/3 | 3/3 |
| Keyed insertion | 3/3 | 3/3 | 3/3 | 3/3 |
| Sliding guard | 3/3 | 3/3 | 3/3 | 3/3 |
| Swap | 2/3 | 3/3 | 3/3 | 2/3 |
| Bridge | 3/3 | 3/3 | 3/3 | 3/3 |
| Drawer | 3/3 | 2/3 | 1/3 | 2/3 |
| **Total** | **16/18** | **17/18** | **16/18** | **16/18** |

[Episode CSV](episodes.csv) · [Task definitions and layouts](../src/tabletop/tasks.py) · [Run instructions](../README.md#six-task-benchmark)

A pass requires the agent to call `verify` and obtain `confirmed` from fresh visual evidence, plus a successful independent simulator score. For the drawer, the perception check uses visible inserts before closure and the handle after closure. Recovery also requires at least 20 mm of displacement during approach. The planner gets the goal, calibrated object and fixture relationships, tool schemas, observations and previous results. It receives guidance to reobserve after a miss. Only the fixture and evaluator access the true part poses.

## Model settings and failures

Trials used vLLM tool calling with 36 steps and 600 seconds per episode, a 120-second request timeout and a maximum of 1,024 completion tokens per decision. Qwen3.5-9B used the server's sampling settings and thinking enabled. Ministral-3-8B-Reasoning-2512 used the model-card system prompt, temperature 0.7, top-p 0.95 and replay of previous reasoning when returned. The observed one-episode difference in overall success does not establish a model ranking.

- **Qwen3.5-9B** passed 33/36 (91.7%). A broker timeout stopped cube normal 42 and drawer recovery 44. Swap normal 42 ended without a model tool call. All 18 recovery trials had an external displacement.
- **Ministral** passed 32/36 (88.9%). The completion budget ran out before a tool call on swap recovery 44 and drawer normal 43, normal 44 and recovery 44. The swap run ended before the disturbance. All three failed drawer episodes passed the simulator check but lacked visual confirmation.
- Both models passed 30 of the same 36 cases. Only Qwen passed three, only Ministral passed two, and both failed one. The seven failures stay in the denominators. Every successful recovery included a missed grasp.

The [episode CSV](episodes.csv) gives elapsed wall time in seconds, number of executed tools, miss count, displacement in millimetres, final agent status, independent score and overall pass flag. Zero displacement indicates no recorded push. Layout is the zero-based index of the task's starting pose set. A small example to check the totals from the repository root follows.

```bash
python - <<'PY'
import csv
from collections import defaultdict
scores = defaultdict(list)
with open("results/episodes.csv") as f:
    for row in csv.DictReader(f):
        scores[row["model"], row["condition"]].append(int(row["passed"]))
for key, trials in scores.items():
    print(*key, sum(trials), "/", len(trials))
PY
```

## Separate SDK demonstration

[Control CSV](control.csv) records a deterministic cube trial in the demo. It contains one row per commanded joint, grouped by the 33 commands. Columns give the MQTT round-trip time in milliseconds and the target and final measured simulated angles in radians. A jaw can stop short of its target when the fingers contact the cube. The video displays intermediate measured angles during motion. The digital twin aliases `_1` through `_6` correspond to shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper. This check and the separately recorded Qwen clips are excluded from the 72 evaluation attempts.
