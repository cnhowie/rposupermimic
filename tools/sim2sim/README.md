# Native CPU MuJoCo Sim2Sim (RPO / PartyMimic)

Standalone Sim2Sim runtime for RPO deployment ONNX policies. Runtime code here imports only
`mujoco`, `numpy`, `onnxruntime`, `yaml` (+ `glfw` via `mujoco.viewer` for `--viewer`).
No `mjlab`, `partymimic` or `torch` imports at runtime; `test_obs_align.py` is the only
script allowed to import the training stacks (Gate 1).

## Files

| file | purpose |
| --- | --- |
| `sim2sim.py` | single-entry runtime: `--mode velocity` (Stage 2 pure-proprio PPO) and `--mode mimic` (PartyMimic tracking) |
| `test_obs_align.py` | Gate 1 observation alignment against the original training environments (`velocity`, `mimic`) |
| `run_gates.py` | Gate 2 / Gate 3 batch runner (`gate2`, `gate3`, `all`) |

The shipped tracking policy is `checkpoints/rpo_stage2_v5_wmreuse_30k.onnx` with
`checkpoints/rpo_stage2_v5_wmreuse_30k.yaml`. The Stage-2 velocity ONNX and its profile are
external to this repository; pass `--onnx` and `--velocity-profile` (the defaults point at the
companion Stage-2 RPO workspace).

## Control kernel (both modes)

- Bare `src/partymimic/rpo/assets/rpo_box.xml` loaded via `MjSpec`; flat ground plane added
  (priority 0; foot geoms keep priority 1, armature 0.01 comes from the XML). Torques are
  written to `data.qfrc_applied` through joint-name -> `jnt_qposadr` / `jnt_dofadr` maps.
- Physics 200 Hz (`dt=0.005 s`, `implicitfast`, pyramidal, newton), policy 50 Hz (4 substeps).
- PD recomputed every physics substep: `tau = clip(kp*(q_target - q) - kd*qd, -lim, +lim)`,
  limits 120 N*m legs/torso, 27 N*m ankles/arms.
- `--delay-substeps N` delays the target by N physics substeps (1 substep = 5 ms, so
  10 ms = 2, 15 ms = 3, 20 ms = 4); `--lpf alpha` low-pass filters the joint target;
  `--tilt-stop 35` (default) switches to pure damping (`tau = clip(-5*qd, ±lim)`) past
  35 deg tilt. Use `--tilt-stop 180` for ground motions (get-up, kneeling, crawling) so the
  safety stop does not trigger while the robot is intentionally low.
- `--log-out x.npz` writes a 50 Hz black-box log: `t, q, qd, q_target, tau, imu_quat,
  imu_ang_vel` (+ `root_pos, root_vel, tilt, done`, and `ref_q` for mimic; mimic `f` = ref
  frame). `--metrics-out x.json` writes the rollout metrics.

## Mode A: Stage 2 velocity ONNX

390-D observation: 5-frame obs-major stack of `ang_vel(3), projected_gravity(3), joint_pos(23),
joint_vel(23), actions(23), command(3)`. `--cmd vx,vy,wz` (use `--cmd=-0.3,0,0` for negative
values so argparse does not read it as a flag).

```bash
# headless: 8 s at 0.6 m/s
.venv/bin/python tools/sim2sim/sim2sim.py --mode velocity --onnx <stage2.onnx> \
    --velocity-profile <stage2_proprio.yaml> --cmd=0.6,0,0 --seconds 8 \
    --log-out /tmp/vel.npz
# viewer (keys: W/S vx, A/D vy, Q/E wz, Space = zero command, Esc quit)
.venv/bin/python tools/sim2sim/sim2sim.py --mode velocity --onnx <stage2.onnx> \
    --velocity-profile <stage2_proprio.yaml> --viewer
```

## Mode B: PartyMimic tracking ONNX

```bash
# headless: full clip, 10 ms command delay
.venv/bin/python tools/sim2sim/sim2sim.py --mode mimic \
    --onnx checkpoints/rpo_stage2_v5_wmreuse_30k.onnx \
    --deploy-yaml checkpoints/rpo_stage2_v5_wmreuse_30k.yaml \
    --motion <reference_clip.npz> --delay-substeps 2 --log-out /tmp/track.npz
# viewer: Left/Right switch motion, Space pause, Esc quit
.venv/bin/python tools/sim2sim/sim2sim.py --mode mimic \
    --onnx checkpoints/rpo_stage2_v5_wmreuse_30k.onnx \
    --deploy-yaml checkpoints/rpo_stage2_v5_wmreuse_30k.yaml \
    --motion <clipA.npz> <clipB.npz> --delay-substeps 2 --tilt-stop 180 --viewer
```

- Motion `.npz` input: reference arrays (`joint_pos`, `body_pos_w[:,0]`, `body_quat_w[:,0]`,
  50 Hz). `--speed` scales reference playback (< 1 = slow motion); `--max-seconds` limits a
  clip to its first N seconds.
- `--init-mode stand` (default) starts the robot from the default standing pose, then rotates
  the offline reference heading (root quaternions + horizontal displacement about Z) to match
  the robot's initial onboard IMU yaw — the real-robot startup convention. `--init-mode motion`
  starts from the reference frame 0 pose instead. `--init-yaw-deg <deg>` sets an arbitrary
  initial heading for alignment testing.
- ONNX inputs (H = 10, K = 10): `proprio [750]`, `root_quat_hist [80]`,
  `ref_joint_pos [276]`, `ref_root [84]`; output `action [23]`.

## Gates

```bash
# Gate 1 (obs alignment < 1e-4): velocity with a mjlab-enabled venv, mimic with PartyMimic's venv
.venv/bin/python tools/sim2sim/test_obs_align.py velocity
.venv/bin/python tools/sim2sim/test_obs_align.py mimic
# Gate 2 (7 commands x 0 / 10 ms, 8 s) and Gate 3 (4 motions x 2 models x 0 / 15 ms)
.venv/bin/python tools/sim2sim/run_gates.py gate2
.venv/bin/python tools/sim2sim/run_gates.py gate3
```

Logs and `summary.json` are written under `logs/sim2sim/` (git-ignored).
