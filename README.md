# SimplerEnv-Spatial

English · [简体中文](README.zh-CN.md)

[Setup](#setup) · [Policy interface](#policy) · [Evaluation](#evaluate) · [Scoring](#score)

SimplerEnv-Spatial evaluates how well a robot policy follows spatial instructions. Your policy receives an RGB image and an instruction, then returns one action per simulator step. The benchmark runs on a simulated Google Robot. You can evaluate your own policy without downloading any model weights from this project.

| Suite | Tasks | What the robot must do |
| --- | ---: | --- |
| Spatial referring (SRef) | 10 | Select the intended object by order, distance or relative position. |
| Spatial reasoning (SRsn) | 10 | Interpret a viewpoint, direction or metric offset to plan a motion. |

<a id="setup"></a>
## Install and check the simulator

Use Linux with Python 3.10, GPU rendering and a working Vulkan driver. From the SimplerEnv-Spatial repository root, run the following once.

```bash
bash run.sh setup
```

Setup creates `.venv`, installs the simulator and verifies 11 camera overlays. Missing overlays are downloaded from [ManiSkill2_real2sim](https://github.com/simpler-env/ManiSkill2_real2sim/tree/ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682/data/real_inpainting). For an existing simulator environment, export `SIMPLER_PYTHON` to its Python executable and skip setup. Use `MS2_REAL2SIM_ASSET_DIR` to override the default `ManiSkill2_real2sim/data` directory.

```bash
bash run.sh smoke
```

The [example policy](examples/zero_policy.py) holds the arm still. Each task runs for at most two steps. Look for `20 tasks checked`. This checks rendering, observations and action delivery.

<a id="policy"></a>
## Connect your policy

Create `my_policy.py` in the repository root, or use an importable module on `PYTHONPATH`. This minimal adapter runs as written. Replace the return value with one action from your model. For a chunked policy, buffer the remaining actions in the adapter and clear them on every reset.

```python
import numpy as np

class Policy:
    def reset(self, instruction):
        self.instruction = instruction

    def step(self, image, instruction):
        return np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
```

Use `reset(instruction)` to clear policy state at the start of each episode. At each step, `image` is an RGB `uint8` array of shape `[512, 640, 3]` and `instruction` is the current English command. Return seven finite numbers in this order.

| Values | Meaning |
| --- | --- |
| `dx, dy, dz` | End-effector displacement in metres along the robot base axes. |
| `rx, ry, rz` | Rotation vector about the end effector, expressed in base axes. Its magnitude is the angle in radians. |
| `gripper` | Use `0` for closed or `1` for open. The adapter interprets values above `0.5` as open. |

Return absolute gripper openness. The first value sets the reference. When the gripper changes state, the controller holds the command for 15 steps. During a hold, new values update the reference without queuing a command.

```bash
bash run.sh smoke my_policy:Policy
```

The argument is `module:ClassName`. Install your policy's dependencies in the evaluation environment or call a separately hosted model from `step`. To pass constructor arguments, append `--policy-kwargs '{"checkpoint":"./weights"}'` if your class accepts `checkpoint`.

To select a GPU for rendering, append `--renderer-device cuda:0` to a policy command.

<a id="evaluate"></a>
## Evaluate your policy

Preview your policy with three full episodes per task, 60 in total.

```bash
bash run.sh eval-60 my_policy:Policy
```

The full evaluation runs 72 episodes on each of the 20 tasks, for a total of 1,440 episodes.

```bash
bash run.sh eval my_policy:Policy
```

Each episode starts from the configured robot pose and ends on success or after at most 120 simulator steps. Reaching the step limit without success counts as a failure. A policy exception stops the run and leaves a log in its output directory.

<a id="score"></a>
## Read the scores

A full run writes `summary.json` and per-task records under `results/eval-XXXXXXXX/`. To rescore saved results, use the directory printed at startup.

```bash
bash run.sh score results/eval-XXXXXXXX
```

The scorer checks all 1,440 episode IDs for completeness and uniqueness. Each task score is the success rate over 72 trials. `SRef` and `SRsn` each average ten task scores. `Avg` averages all 20. The terminal displays percentages and JSON stores fractions.

For a model-specific integration, see the [SpaVLA example](https://blinleaf.github.io/spavla/docs/#en-model-evaluation). The benchmark code uses the [MIT license](LICENSE). The simulator includes its own [license](ManiSkill2_real2sim/LICENSE) and [notices](ManiSkill2_real2sim/NOTICE).
