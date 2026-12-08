# SimplerEnv-Spatial

[![Project Page](https://img.shields.io/badge/Project-Page-0b6e4f)](https://blinleaf.github.io/spavla/)
[![Paper](https://img.shields.io/badge/Paper-SpaVLA-004c4c)](https://blinleaf.github.io/spavla/)
[![Code](https://img.shields.io/badge/Code-SpaVLA-24292e)](https://github.com/blinleaf/SpaVLA)
[![Dataset](https://img.shields.io/badge/Dataset-ManiSpatial--565K-f59e0b)](https://huggingface.co/datasets/binwang02/ManiSpatial-565K)

Official evaluation benchmark for **SimplerEnv-Spatial** from the paper *SpaVLA: From Explicit 3D Spatial Understanding to Robotic Manipulation*.

SimplerEnv-Spatial evaluates whether a vision-language-action (VLA) model's 3D spatial understanding translates into manipulation success. It comprises **20 Google Robot manipulation tasks** (10 **Spatial Referring** and 10 **Spatial Reasoning**), evaluated across **3 random seeds** × **24 episodes/task** (**1,440 episodes total**).

---

## Benchmark Overview

- **Spatial Referring (`SRef`, 10 tasks)**: Disambiguates identical or similar objects using ordinal order (`move_ordinal`, `pick_ordinal`, `open_ordinal_drawer`), relative distance (`pick_distance_*`), and spatial relations (`pick_relative_cubes`, `move_ordinal_vegetables`).
- **Spatial Reasoning (`SRsn`, 10 tasks)**: Requires viewpoint-dependent frames, camera rotation, metric distance offsets, or compass directions (`pick_camera_rotation`, `move_direction_metric`, `pick_direction_metric`, `pick_viewpoint_*`, `pick_metric_*`, `move_compass_*`).

### Official Leaderboard (20 Tasks, 1,440 Episodes)

| Model | Spatial Referring (SRef) | Spatial Reasoning (SRsn) | Overall Avg. |
| :--- | :---: | :---: | :---: |
| OpenVLA-7B | 20.0 | 18.8 | 19.4 |
| SpatialVLA-4B | 21.2 | 19.0 | 20.1 |
| Magma-8B | 18.5 | 19.6 | 19.1 |
| $\pi_{0.5}$ | 21.2 | 26.8 | 24.0 |
| InstructVLA | 27.6 | 28.2 | 27.9 |
| InternVLA-M1 | 38.1 | 36.4 | 37.3 |
| **SpaVLA (Ours)** | **68.3** | **62.9** | **65.6** |

---

## Installation

```bash
git clone https://github.com/blinleaf/SimplerEnv-Spatial.git
cd SimplerEnv-Spatial

# Create or activate your Python >= 3.10 environment with SAPIEN & PyTorch installed
pip install -e ./ManiSkill2_real2sim
pip install -e . --no-deps
```

If you relocate the `ManiSkill2_real2sim/data` asset directory, export `MS2_REAL2SIM_ASSET_DIR=/path/to/ManiSkill2_real2sim/data` before running evaluations.

---

## Quick Start & Evaluation

### 1. Smoke Test (Dummy Policy across All 20 Tasks)

```bash
python scripts/eval_simplerenv_spatial.py \
  --config configs/simplerenv_spatial/google20_smoke.yaml \
  --policy simpler_env.policies.dummy_policy:DummyPolicy \
  --out-dir results/smoke \
  --max-steps 2 \
  --max-episodes 1
```

### 2. Full 3-Seed Evaluation (1,440 Episodes)

Run the three frozen seed configs (`20260810`, `20260922`, `20261022`) and aggregate scores with `scripts/score_simplerenv_spatial.py`:

```bash
for SEED in 20260810 20260922 20261022; do
  python scripts/eval_simplerenv_spatial.py \
    --config configs/simplerenv_spatial/google20_seed${SEED}.yaml \
    --policy your_module:YourPolicyClass \
    --out-dir results/simplerenv_spatial/seed-${SEED}
done

python scripts/score_simplerenv_spatial.py results/simplerenv_spatial/seed-* --json results/simplerenv_spatial/summary.json
```

`score_simplerenv_spatial.py` computes the unweighted mean across the 10 `SRef` tasks, the unweighted mean across the 10 `SRsn` tasks, and their overall average (`Avg`).

---

## Protocol & Success Criteria

The frozen YAML configs under `configs/simplerenv_spatial/` enforce the exact evaluation protocol:
- **Horizon & Early Stop**: `max_episode_steps: 120`, `success_mode: early_stop` (episode terminates as success on the first step where the task predicate holds).
- **Sticky Gripper**: Google Robot uses `sticky` (15-step hold on state transitions > 0.5).
- **Deterministic Episodes**: Episode `i` sets `seed = base_seed + i` with fixed `episode_sources` / `episode_perturbations` inside `configs/simplerenv_spatial/google20_seed*.yaml`.
- **Instruction Sync**: Language instructions are queried from the environment at reset and on every step.
- **Task Success Predicates**:
  - **Pick**: Target object lifted by at least `1 cm` above its resting surface without lifting distractor objects.
  - **Move**: Source object displaced by at least `5 cm`, placed within `10 cm` of the target destination, and at least `1 cm` closer to the target than alternative candidates.
  - **Open Drawer**: Target ordinal drawer opened by at least `15 cm` while all other drawers move by at most `3 cm`.

---

## Implementing a Custom Policy

Any policy class passed via `--policy module:ClassName` only needs two methods:

```python
class CustomPolicy:
    def reset(self, task_description: str) -> None:
        ...

    def step(self, image: np.ndarray, task_description: str) -> np.ndarray:
        # Return 7-DoF action [dx, dy, dz, rx, ry, rz, gripper_openness]
        # (or SimplerEnv's (raw_action, action_dict) tuple)
        ...
```

---

## 20-Task Breakdown

| Suite | Task Subname | Environment ID |
| :--- | :--- | :--- |
| `SRef` | `move_ordinal` | `IncrementalFractalQA21MovePhysicalCal-v2` |
| `SRef` | `move_ordinal_lemon_pepsi_real_overlay__vm24` | `IncrementalGoogleDiversityVMVA24-v2` |
| `SRef` | `pick_ordinal` | `IncrementalFractalQA21Pick-v2` |
| `SRef` | `pick_distance_pear_sponge_sim_background_1__va24` | `IncrementalGoogleDiversityVMVA24-v2` |
| `SRef` | `pick_distance_rank_pear__va24` | `IncrementalGoogleCompactQA21VMVA24-v2` |
| `SRef` | `move_ordinal_pear_sponge_sim_background_1__va24` | `IncrementalGoogleDiversityVMVA24-v2` |
| `SRef` | `pick_ordinal_lemon_pepsi__va24` | `IncrementalGoogleDiversityVMVA24-v2` |
| `SRef` | `move_ordinal_vegetables` | `IncrementalFractalQA21ObjectsMove-v1` |
| `SRef` | `pick_relative_cubes` | `IncrementalFractalQA21ObjectsPick-v1` |
| `SRef` | `open_ordinal_drawer` | `IncrementalGoogleOpenOrdinalDrawer-v0` |
| `SRsn` | `pick_camera_rotation` | `IncrementalFractalQA21Pick-v2` |
| `SRsn` | `move_direction_metric` | `IncrementalFractalQA21Move-v2` |
| `SRsn` | `pick_direction_metric` | `IncrementalFractalQA21Pick-v2` |
| `SRsn` | `move_direction_metric_fruits` | `IncrementalFractalQA21ObjectsMove-v1` |
| `SRsn` | `pick_viewpoint_pear__va24` | `IncrementalGoogleCompactQA21VMVA24-v2` |
| `SRsn` | `pick_viewpoint_lemon__va24` | `IncrementalGoogleCompactQA21VMVA24-v3` |
| `SRsn` | `pick_metric_pear__va24` | `IncrementalGoogleCompactQA21VMVA24-v2` |
| `SRsn` | `move_compass_lemon__va24` | `IncrementalGoogleCompactQA21VMVA24-v2` |
| `SRsn` | `pick_direction_metric_pear__va24` | `IncrementalGoogleCompactQA21VMVA24-v2` |
| `SRsn` | `move_compass_apple__va24` | `IncrementalGoogleCompactQA21VMVA24-v2` |

---

## License & Acknowledgements

- The benchmark harness, configs, and `simpler_env` scripts are licensed under the **MIT License** (`LICENSE`), built upon [SimplerEnv](https://github.com/simpler-env/SimplerEnv).
- `ManiSkill2_real2sim/` is licensed under the **Apache License 2.0** (`ManiSkill2_real2sim/LICENSE` and `ManiSkill2_real2sim/NOTICE`), derived from [ManiSkill2](https://github.com/haosulab/ManiSkill2), [ManiSkill2_real2sim](https://github.com/simpler-env/ManiSkill2_real2sim), and [my_maniskill](https://github.com/YangS03/my_maniskill).
