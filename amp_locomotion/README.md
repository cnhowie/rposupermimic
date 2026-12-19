# RPO-AMP locomotion policy (RSL-RL PPO-AMP on MuJoCo Warp)

Archived core files of the RPO-AMP omnidirectional walking/running policy
[`checkpoints/rpo_amp_v1_seg8.onnx`](../checkpoints/rpo_amp_v1_seg8.onnx)
(`seg8_full`, `model_2999.pt`). Training stack: **MuJoCo Warp physics
(`newton_mjwarp` backend) + RSL-RL 5.5.1 PPO-AMP** (LSGAN discriminator,
`task_style_lerp = 0.6`, symmetry data augmentation + mirror loss `0.2`).
Single final policy: 234-D observation history → 23-D joint action targets,
one RTX 4070 SUPER 12 GB, `--num_envs 4096`, 5000 iterations.

## Archived files

Paths mirror the `robolab` training workspace root:

| File | Role |
| --- | --- |
| [`robolab/tasks/manager_based/amp/agents/rpo_amp_agent_cfg.py`](robolab/tasks/manager_based/amp/agents/rpo_amp_agent_cfg.py) | PPO-AMP agent: actor/critic `[512,256,128]`, discriminator `[1024,512]`, `init_std = 0.35`, AMP `style_reward_scale = 1.5`, `task_style_lerp = 0.6`, mirror loss `0.2` |
| [`robolab/tasks/manager_based/amp/rpo_amp_env_cfg.py`](robolab/tasks/manager_based/amp/rpo_amp_env_cfg.py) | Environment: 30 `rpo_amp` expert `.pkl` motions + weights, command ranges, opt-in direction mix / tight tracking switches, `reset_robot_joints` `(-0.05, 0.05)` |
| [`robolab/tasks/manager_based/amp/mdp/rewards.py`](robolab/tasks/manager_based/amp/mdp/rewards.py) | Rewards incl. `track_lin_vel_xy_dir_tight_exp` (per-axis tight kernels for backward / strafe rows) |
| [`robolab/tasks/manager_based/amp/mdp/commands.py`](robolab/tasks/manager_based/amp/mdp/commands.py) | `DirectionMixUniformVelocityCommand`: direction-focused command mix, standard 70/10/10/10 and strafe-20 60/10/20/10 profiles |
| [`scripts/tools/export_rpo_amp_policy_onnx.py`](scripts/tools/export_rpo_amp_policy_onnx.py) | Deterministic actor → single-file ONNX export with empirical observation normalizer and CPU verification |
| [`scripts/tools/eval_rpo_amp_seg8_buckets.py`](scripts/tools/eval_rpo_amp_seg8_buckets.py) | Frozen six-regime / bucketed evaluation (128 envs × 6 = 768 rollouts, 1.2 s warm-up + 4.0 s measurement, deterministic actor) |

Only these core files are archived; the full training workspace is not part of this
repository.

## Training recipe — 5 key changes

1. **Startup self-collision & exploration (seg1).** `reset_robot_joints` position range tightened
   from ±0.15 to **±0.05 rad** (`rpo_amp_env_cfg.py`): 227/1024 initial self-contact envs → 0.
   Actor Gaussian `init_std` lowered from 1.0 to **0.35** (`rpo_amp_agent_cfg.py`):
   10-iteration mean episode length 5.66 → 61.4, then ~900 for the first full segment.
2. **Unlock the AMP discriminator (seg2–seg5).** Verified 67-D discriminator observation
   alignment on the Newton/JVM (MuJoCo Warp) backend (`ang_vel < 1e-6`, `dof = 0`,
   `key_bodies < 9e-4`). A short A/B comparison showed the original 8-clip weighted expert
   pool (not a clipped walking subset) works once the discriminator and the empirical
   observation normalizer statistics are reset instead of staying frozen at early
   statistics. A frozen-deterministic probe confirmed the policy already reaches ~73% of the
   maximum style reward (log `disc_score ≈ −0.96` is dominated by exploration noise).
3. **Direction-focused command mix, `RPO_AMP_DIRECTION_MIX=1` (seg6).** Switches the velocity
   command to `DirectionMixUniformVelocityCommand`: **70% normal / 10% backward
   (`vx ∈ [-0.50, -0.25]`) / 10% strafe (`vy ∈ ±[0.15, 0.50]`, 50/50 sign) / 10% turn in place
   (`wz ∈ ±[0.40, 1.50]` rad/s, 50/50 sign)**. The three special rows clear the parent
   heading/standing masks so `rel_heading_envs` cannot overwrite `wz` or zero the command.
4. **Per-axis tight tracking, `RPO_AMP_DIR_TRACK_TIGHT=1` (seg7).** Replaces the tracking
   kernel with `track_lin_vel_xy_dir_tight_exp`: backward rows use **`std_x = 0.30`**,
   strafe rows use **`std_y = 0.25`**, other rows keep the default `std = 0.50`. Removes the
   "stand still and collect reward" loophole on strafe rows.
5. **Strafe-20 mix, `RPO_AMP_STRAFE_MIX20=1` (seg8).** Profile switches to **60% normal /
   10% backward / 20% strafe (±10% each) / 10% turn**; `seg8_full` resumed `model_2600.pt`
   to `model_2999.pt`.

Command ranges: `vx ∈ (-0.5, 2.5)`, `vy ∈ (-0.5, 0.5)`, `wz ∈ (-1.5, 1.5)` rad/s.
`RPO_AMP_WALK_AB=A|B` is an optional steady-walk A/B comparison switch retained in the env
cfg (it restricts commands to `vx ∈ (0.25, 0.95)` and can swap to a walking-only expert
subset).

Example launch (from the full training workspace; env vars enable the final recipe):

```bash
RPO_AMP_DIRECTION_MIX=1 RPO_AMP_DIR_TRACK_TIGHT=1 RPO_AMP_STRAFE_MIX20=1 \
  python robolab/scripts/rsl_rl/train.py --task=RPO-AMP --viz=none \
  --logger=tensorboard --num_envs=4096 --max_iterations=5000
```

## Final evaluation (`model_2999.pt`, `seg8_full`)

Frozen six-regime evaluation, `ENV_SEED=123`, `COMMAND_SEED=20261219`, 128 envs per
regime (768 rollouts total), default RPO-AMP environment, deterministic actor means,
1.2 s warm-up + 4.0 s measurement: **768 / 768 survived (100%), 15 / 15 delivery checks
passed**.

| Regime | Survived | Measured velocity | Error | Delivery threshold | Result |
| --- | ---: | --- | --- | --- | :-: |
| Slow walk (`0.25–0.95 m/s`) | 128/128 | `vx +0.595 m/s` | `RMSE_xy 0.1020` | `≤ 0.12` | ✅ |
| Walking/jog (`1.0–1.5 m/s`) | 73/73 | `vx +1.237 m/s` | `RMSE_xy 0.0845` | `≤ 0.13` | ✅ |
| Fast run (`1.5–2.0 m/s`) | 55/55 | `vx +1.769 m/s` | `RMSE_xy 0.1366` | `≤ 0.18` | ✅ |
| Backward (`-0.50–-0.25 m/s`) | 128/128 | `vx -0.318 m/s` | `RMSE_xy 0.0710` | `≤ -0.23 m/s` & `≤ 0.20` | ✅ |
| Strafe (`vy ±0.15–0.50 m/s`) | 128/128 | `vy +0.149 / -0.160 m/s` (63.6% / 66.8% of command mean) | `RMSE_xy 0.1327` | `≥ 60%` each side & `≤ 0.18` | ✅ |
| Turn in place (`wz ±0.40–1.50 rad/s`) | 128/128 | `wz +0.499 / -0.491 rad/s` (65.4% / 66.4% of command mean) | `RMSE_wz 0.3129` | `≥ 60%` each side & `≤ 0.45` | ✅ |
| Stand still (`0, 0, 0`) | 128/128 | ≈ 0 | `RMSE_xy 0.0242`, `RMSE_wz 0.0198` | `≤ 0.04` & `≤ 0.03` | ✅ |

## ONNX deployment policy

[`checkpoints/rpo_amp_v1_seg8.onnx`](../checkpoints/rpo_amp_v1_seg8.onnx) is a single-file
ONNX (1.1 MB, embedded weights):

- Input `obs`: `float32 [batch, 234]` — 3-step history of the 78-D policy observation.
- Output `actions`: `float32 [batch, 23]` — joint position target offsets (action scale
  `0.25` rad/action, default RPO PD gains and torque limits).
- Architecture: `EmpiricalNormalization (eps=0.01, checkpoint state)` + MLP
  `[512, 256, 128]` with ELU + linear output; Torch vs ONNX CPU verification max absolute
  error **7.63e-6** over 256 random observations.
