# Native CPU MuJoCo Sim2Sim (RPO / PartyMimic)

Standalone Sim2Sim runtime for RPO deployment ONNX policies. Runtime code here imports only
`mujoco`, `numpy`, `onnxruntime`, `yaml` (+ `glfw` via `mujoco.viewer` for `--viewer`).
No `mjlab`, `partymimic` or `torch` imports at runtime; `test_obs_align.py` is the only
script allowed to import the training stacks (Gate 1).

## Files

| file | purpose |
| --- | --- |
| `sim2sim.py` | single-entry runtime: `--mode velocity` (Stage 2 pure-proprio PPO), `--mode amp` (RPO-AMP locomotion), `--mode mimic` (PartyMimic tracking) and `--mode hybrid` (unified AMP<->SuperMimic, viewer/headless) |
| `unified_physics.py` | Runtime unified official RPO contact helper (91 geoms = 76 capsule + 14 mesh + 1 plane, condim=4, friction=[0.9,0.2,0.2], solref=[0.001,2.0], solimp=[0.9,0.95,0.001,0.5,2.0], priority=0, margin=gap=0, exact 8 exclude body-name pairs; runtime assertions, no legacy condim=3 fallback) |
| `hybrid_controller.py` | Shared-`MjData` AMP<->SuperMimic state machine, aligned reference, blend switches, target-rate cap, safety latches, optional torso lateral push protocol |
| `test_hybrid_safety.py` | 23 fault-injection / alignment / default-runtime / CLI-exit / forward-ramp / phased-rate / command-clamp unit tests |
| `test_obs_align.py` | Gate 1 observation alignment against the original training environments (`velocity`, `mimic`) |
| `run_gates.py` | Gate 2 / Gate 3 / Gate AMP / gate_hybrid batch runner (`gate_hybrid --workers 1 [--hybrid-push]`) |

The unified production deliverable ships with **AMP V6_unified** at
`checkpoints/rpo_amp_v6_unified.{onnx,yaml}` (sha256 ONNX
`691571c7e82f07a9833f5a61b4ae3e632eb52cbd0de81970e3d1fc82ec336214`) and
**SuperMimic V6_30k** at `checkpoints/rpo_stage2_v6_capsule_30k.{onnx,yaml}`
(ONNX sha256 `1ab2d542087b1e92cc4b15744a39fbcc4aa43f455caf9b064e8d12534d02bf39`).
The Stage-2 velocity ONNX and its profile are external to this repository; pass `--onnx` and
`--velocity-profile` (the defaults resolve under the sibling companion workspace
`../roboto_origin_beyondmimic`, or set `PARTYMIMIC_STAGE2_REPO`).

## Control kernel (all modes)

- Production default loads `src/partymimic/rpo/assets/rpo_capsule_official.xml` via `MjSpec`
  for **all** modes (AMP / Mimic / Hybrid, viewer and headless). The added flat ground plane
  `sim2sim_ground` explicitly uses official contact parameters (`condim=4`,
  `friction=[0.9,0.2,0.2]`, `solref=[0.001,2.0]`, official `solimp`, `priority=0`, `margin=0`,
  `gap=0`), yielding **91 colliding geoms = 76 capsule + 14 mesh + 1 ground plane**, 8 XML
  excludes. Legacy `rpo_capsule_v1.xml` / `rpo_box.xml` are only accessible by explicitly passing
  `--xml <path>` (explicit CLI fallback). `--legacy-profile-contact` is permitted **only** with
  single `--mode amp` for historical regression; `--mode hybrid` (and mimic/velocity) explicitly
  reject it with a clear non-zero error. Torques are written to `data.qfrc_applied` through joint-name ->
  `jnt_qposadr` / `jnt_dofadr` maps.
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

## Mode B: RPO-AMP locomotion ONNX (`--mode amp`)

Defaults: `checkpoints/rpo_amp_v6_unified.onnx` + `checkpoints/rpo_amp_v6_unified.yaml`
(override with `--onnx` / `--deploy-yaml`; historical V4/V5 models require explicit CLI paths).

- Observation (234-D = 3 frames × 78, **term-major**, oldest → newest per term):
  `base_ang_vel(3)`, `projected_gravity(3)`, `velocity_commands(3)` = `(vx, vy, wz)`,
  `joint_pos(23, relative to default)`, `joint_vel(23)`, `actions(23, raw previous action)`.
  Joint order is `RPO_JOINT_ORDER` from `roboparty.py` (interleaved left/right), not the XML chain
  order; `RobotSim` maps every joint by name. Verified against the training `ObservationManager`
  (3-frame `history_length`, flattened, `concatenate_terms=True`) with 0.0 max error.
- Action: `clip_actions: null` (the training AMP env and wrapper have no action clipping);
  `q_target = default + 0.25 × action`. Solver defaults 100/50 match the training MJWarp config.
- Contact: production `--mode amp` uses the same unified official plant as every other mode
  (the old silent per-YAML contact overwrite is removed). Historical profile contact fields are
  honored only with explicit `--legacy-profile-contact` in single-AMP mode; explicit legacy
  weights/XML are only via CLI paths. `tools/sim2sim/unified_physics.py` asserts all 91 colliding
  geoms, official contact parameters, margin=gap=0, capsule/mesh/ground counts and the exact 8
  exclude body-name pairs (see Mode D).

```bash
# headless: 8 s at 1.5 m/s
.venv/bin/python tools/sim2sim/sim2sim.py --mode amp --cmd=1.5,0,0 --seconds 8 \
    --log-out /tmp/amp.npz
# viewer: W/S vx, A/D vy, Q/E wz (0.15 step; vx -0.75..2.0, vy ±0.6, wz ±1.5),
#         Space/0 stop, Esc quit
# presets: 1 stand | 2 slow walk 0.6 | 3 fast run 1.5 | 4 backward -0.6 |
#          5 strafe left +0.5 | 6 strafe right -0.5 | 7 turn left +1.2 | 8 turn right -1.2
.venv/bin/python tools/sim2sim/sim2sim.py --mode amp --viewer
```

The viewer prints the active `cmd` on key/preset changes and prints `t`, `cmd`, measured
heading-frame velocity `(vx, vy, wz)` and `tilt` at 4 Hz. `run_gates.py gate_amp` runs the
8-command × {0 ms, 10 ms delay} acceptance matrix into `logs/sim2sim/gate_amp_rpo/`.

## Mode C: PartyMimic tracking ONNX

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
- Defaults: `checkpoints/rpo_stage2_v6_capsule_30k.onnx` + `checkpoints/rpo_stage2_v6_capsule_30k.yaml`
  (explicit `--onnx`/`--deploy-yaml` overrides for V5/historical models).
- `--init-mode stand` (default) starts the robot from the default standing pose, then rotates
  the offline reference heading (root quaternions + horizontal displacement about Z) to match
  the robot's initial onboard IMU yaw — the real-robot startup convention. `--init-mode motion`
  starts from the reference frame 0 pose instead. `--init-yaw-deg <deg>` sets an arbitrary
  initial heading for alignment testing.
- ONNX inputs (H = 10, K = 10): `proprio [750]`, `root_quat_hist [80]`,
  `ref_joint_pos [276]`, `ref_root [84]`; output `action [23]`.

## Mode D: Unified AMP <-> SuperMimic controller (`--mode hybrid`)

One `MjData` and one `RobotSim` on the default `src/partymimic/rpo/assets/rpo_capsule_official.xml`
for the whole session; no robot reset after initialization, only the active policy switches.
Default binary tuple:
- AMP **`checkpoints/rpo_amp_v6_unified.yaml`** -> `rpo_amp_v6_unified.onnx` (234-D obs -> 23-D raw action,
  Phase 2B `model_3999` unified official physics candidate);
- SuperMimic **`checkpoints/rpo_stage2_v6_capsule_30k.yaml`** -> `rpo_stage2_v6_capsule_30k.onnx` (V6_30k tracking policy).

### Unified official runtime contact (no legacy condim=3 path or silent fallback)
`tools/sim2sim/unified_physics.py` is imported by `HybridController`; construction of the single
`RobotSim` immediately applies and asserts official RPO contacts on all **91 collision geoms**
(90 robot + 1 ground `sim2sim_ground`; **76 capsule + 14 mesh + 1 plane**):
- `condim=4`, `friction=[0.9,0.2,0.2]`, `solref=[0.001,2.0]`,
  `solimp=[0.9,0.95,0.001,0.5,2.0]`, `priority=0`, `margin=0`, `gap=0` (feet and ground included);
- exact 8 exclude body-name pairs preserved in the compiled `MjModel` and asserted by name/signature:
  `left_arm_yaw_link/left_elbow_yaw_link`, `right_arm_yaw_link/right_elbow_yaw_link`,
  `base_link/left_thigh_pitch_link`, `base_link/right_thigh_pitch_link`,
  `left_knee_link/left_ankle_roll_link`, `right_knee_link/right_ankle_roll_link`,
  `left_thigh_yaw_link/left_thigh_pitch_link`, `right_thigh_yaw_link/right_thigh_pitch_link`
  (signatures `[65540, 65546, 131076, 327687, 524298, 720909, 1114131, 1441816]`);
- runtime actual foot-ground `MjData.contact` (`dim`, `friction`, `solref`, `solimp`) is sampled
  before/during/after switching and asserted unchanged (`metrics["runtime_contact"]`);
- any mismatch raises `AssertionError` (no silent fallback). Hybrid has **no** legacy
  profile-contact branch: `--mode hybrid --legacy-profile-contact` is explicitly rejected with a
  clear non-zero exit; default and explicit YAML combinations always run the official assertion.
Both ONNX Runtime sessions are created with explicit `intra_op_num_threads=1` and
`inter_op_num_threads=1` (`CPUExecutionProvider`). Construction also asserts by joint name that
AMP/SuperMimic share all 23 `default`, `Kp`, `Kd`, `effort` values, that timing is 5 ms x 4
(50 Hz control), and that action scales/observation histories match each YAML (AMP 3-frame
term-major 234-D stack; Mimic 10-step history + future-step reference windows; ONNX input/output
shape contracts). `metrics["frozen_contact"]` carries the full official values, counts, excludes,
assertion booleans and `shared3_fallback: false`; `metrics["ort_sessions"]` records the thread
settings and ONNX hashes.

### V6 motion slots (defaults, registered SHA256)
`default_motion_slots` maps every public slot to `data/rpo_stage2_v6_train/`:
| slot | V6 file | SHA256 |
|---|---|---|
| `wave` | `official_wave_mjlab.npz` | `586aef2af40c6ef38141b407ba0af0dabdfe19484252f25a3b9ecd449217d91b` |
| `reach` | `official_reach_mjlab.npz` | `fe522fecf713e22a0f5d4cea57313d074168734ab631792933c3fd4d82515f73` |
| `dance0` | `official_dance0_mjlab.npz` | `3e3a62f3a37970dd75931a4323fa2d0577994ef73e20dbb3c7ac802dd8e75a92` |
| `dance1` | `official_dance1_mjlab.npz` | `80bb90cf1f2fdb425e8c1b7995656f6622e8b60ed684ab7f18743d8af3b4843e` |
| `kneel_getup` | `kneel_double_l01.npz` | `e99fcdb80d338e24bb2aaf4f0acde5d67de4aeaede3ffc72ab0c8528cedb2273` |

The V6 manifest (`data/rpo_stage2_v6_train/manifest_v6.json`, SHA256
`53276aad7f93b842e8cf77c3718a3ca94c226e3ec6e4f0b1d1e3bb552a010860`) and each slot file are
hash-checked at controller construction unless a slot is explicitly overridden by `--motion`.

**Motion data preparation (not redistributed).** The V6 motion files are the training data set
and are not committed to this repository. Before running the default Hybrid controller, its
`gate_hybrid`, or `test_hybrid_safety.py`, place these six files under
`data/rpo_stage2_v6_train/` with the exact paths/SHA256 above (the five slot files plus
`manifest_v6.json`); the controller verifies every hash at construction. Obtain them from the
companion V6 training workspace (`data/rpo_stage2_v6_train/`) or rebuild them from the licensed
sources listed in the repository `README.md` Data section (the kneeling/crawling source clips are
in this repository under `assets/motions/kneel_crawl/`; the four official display motions come
from RoboParty's `roboparty_inference` motion set, GPL-3.0). The full 58-clip V6 training set and
its manifest are likewise required by `scripts/run_v6_capsule_30k.sh` and `--motion_dir`.

### Control / safety architecture
- Entry stand gate (AMP zero command): tilt < 8 deg, gyro norm < 0.15 rad/s, joint-speed RMS
  < 0.25 rad/s, held 0.4 s.
- Reference heading alignment at entry: yaw(robot IMU) - yaw(reference frame 0) applied once
  to all reference root quaternions; reference root xy origin shifted to frame 0 and rotated.
- 50 Hz shared ring buffer (10 frames) + policy-specific AMR(3)/Mimic(10) assembly; new policy
  previous-action slots inverse-solved from previous **executed** target (never delayed applied
  target); mimic reference history slots filled with aligned frame 0. Logs distinguish
  `raw_target`, `blended_target`, `executed_target` (+ delayed `applied_sub_target`).
- Compatibility check (first-frame joint max/RMS, relative/reference tilt), 0.8 s smoothstep
  blend under incoming-policy inference with **phased** per-tick target angle delta cap:
  normal stable `AMP_CONTROL` only uses `0.25 rad/tick` (`--normal-amp-target-rate-limit`
  default 0.25, hard cap 0.25); all switching/blending (`MIMIC_BLEND_IN`, `AMP_BLEND_OUT`),
  recovery/settle (`REARM_SETTLE`, `AMP_SETTLE`) and display (`MIMIC_PLAY`, `MIMIC_END_HOLD`)
  phases stay strictly `0.18 rad/tick` (`--target-rate-limit` default/hard 0.18), reference
  frozen at last frame for 0.2 s, 0.8 s smooth return to AMP zero command, then stand gate
  and joystick release.
- Uniform forward positive-vx command ramp at the actual AMP command entry: at 50 Hz the
  effective forward command rises by at most `+0.03 m/s per tick` (`+1.5 m/s^2`), covering
  Viewer presets (`3`), repeated key presses and Mimic-return-to-AMP commands. Policy
  observations/history and ring entries store the effective ramped command. Zero command,
  braking/deceleration/reduction, negative/reverse commands and safety forced-zero take effect
  immediately with no ramp. Leaving AMP or `explicit_rearm` clears ramp state. Joint limits,
  effort clipping and all safety thresholds are unchanged.
- Single-source three-axis Hybrid command limits in `hybrid_controller.py`
  (`COMMAND_LIMITS_DICT`, also imported by `sim2sim.py` Viewer/CLI):
  `vx ∈ [-0.75, 2.0] m/s`, `vy ∈ [-0.6, 0.6] m/s`, `wz ∈ [-1.5, 1.5] rad/s`.
  `HybridController.set_user_cmd()` clamps all programmatic/CLI/Viewer inputs and logs both
  `user_cmd_requested` (raw request) and `user_cmd` (clamped actual), with `cmd_clamp_applied`
  flag and metrics `command_clamp` (out-of-range counts/axis counts/limits); zero/brake/safety
  immediate behavior and 0.25/0.18 phased limits / +0.03 ramp are unchanged.
  Standing-display slots keep reference max tilt <=15 deg. `kneel_getup` is the ground-action
  slot (`kneel_double_l01`, reference max tilt 28.75 deg): its static compatibility allows
  reference tilt up to the unchanged 30 deg hard ceiling, and during Mimic ground-reference
  phases the controller uses the Phase-1 relative-reference root-orientation error with the
  same numeric SOFT=20 deg / HARD=30 deg thresholds (upright reference phases keep absolute
  tilt). Runtime safety thresholds are unchanged.
- Soft anomaly (tilt 20-30 deg or gyro >6 rad/s while still standable, Mimic phases only)
  -> controlled return to AMP zero command; hard anomaly (tilt >30 deg, measured joint outside
  MJCF limit + `HARD_JOINT_LIMIT_MARGIN_RAD`, target outside MJCF limit +
  `HARD_TARGET_LIMIT_MARGIN_RAD`, non-finite proprio/policy/target/torque) -> latched
  `HARD_SAFETY`. Every physics substep validates proprioception and computed torque:
  non-finite/invalid data writes finite zero torque, latches permanently, and never
  auto-restarts. `explicit_rearm(confirm=True)` requires a finite, in-range, standable state,
  then resets `sim.delay_buf`, target/LPF filters, previous executed target and observation
  history to measured q, clears pending commands, and enters independent `REARM_SETTLE`.
- Optional `--hybrid-push` headless protocol (forwarded by `run_gates.py gate_hybrid --hybrid-push`):
  torso **±5 N·s × 0.10 s** (5 control ticks = 20 physics substeps, 50 N magnitude, horizontal
  projection of torso local +Y at event start) once in each stable AMP walking window (`+5 N·s`)
  and once in each stable wave-play window (`-5 N·s`, 50 Hz control tick `ref_frame >= 40`);
  adjacent event signs alternate (`+5, -5, +5, -5, ...`). Actual force/lateral axis, start/end
  control tick and substeps, applied-substep count, and world impulse vector are recorded in
  metrics JSON and NPZ arrays (`push_event_*`).

### Unified official default commands (no model/profile/XML/motion overrides needed)
```bash
# strict CPU-limited prefix used for all Phase 3 acceptance (single worker; ORT intra=inter=1)
PREFIX="CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0-3 nice -n 19"

# interactive viewer: default AMP V6_unified + V6_30k, official XML/contact, V6 slots
# W/S vx, A/D vy, Q/E wz, Space/0 stop, 1-8 AMP presets; G wave, H reach, J dance0,
# K dance1, L kneel_getup; Esc quit. Startup prints model/XML/ONNX hashes and official physics.
eval "$PREFIX" .venv/bin/python tools/sim2sim/sim2sim.py --mode hybrid --viewer

# unit tests (23/23 PASS expected; required legacy/excludes/CLI-exit + original + forward-ramp/phased-rate/cmd-clamp; needs V6 motion data/manifest above)
eval "$PREFIX" .venv/bin/python tools/sim2sim/test_hybrid_safety.py -v

# nominal unified gate: 3/3 PASS (0/10/20 ms, 10 continuous AMP->stop->wave->AMP cycles + rewalk)
eval "$PREFIX" .venv/bin/python tools/sim2sim/run_gates.py gate_hybrid --workers 1 \
    --out-dir logs/sim2sim/unified_physics_p4_final/nominal

# push gate: 3/3 PASS (same 0/10/20 ms matrix + 20 alternating torso lateral push events per row)
eval "$PREFIX" .venv/bin/python tools/sim2sim/run_gates.py gate_hybrid --workers 1 --hybrid-push \
    --out-dir logs/sim2sim/unified_physics_p4_final/push

# default dynamic AMP gate (14 scenarios x 0/10 ms, V6_unified + official XML runtime verification)
eval "$PREFIX" .venv/bin/python tools/sim2sim/run_gates.py gate_amp_dynamic \
    --out-dir logs/sim2sim/unified_physics_p3/gate_amp_dynamic

# default headless replay with 10 ms command delay (10 cycles, wave, no overrides)
eval "$PREFIX" .venv/bin/python tools/sim2sim/sim2sim.py --mode hybrid --hybrid-cycles 10 \
    --delay-substeps 2 --log-out logs/sim2sim/unified_physics_p4_final/formal_replay/default_hybrid_wave_delay10ms.npz \
    --metrics-out logs/sim2sim/unified_physics_p4_final/formal_replay/default_hybrid_wave_delay10ms.json
```

`run_gates.py gate_hybrid` returns a non-zero exit code if any `all_ok` check fails. The gate
verifies 10/10 accepted/completed cycles, 20 switch events (10 mimic_enter + 10 amp_return,
40 pre/post full 0.8 s blend windows per row; 120 across 0/10/20 ms), substep-continuous
`MjData.time`, `reset_count=1`, zero falls/unexpected protection, phased executed target delta
(normal stable AMP_CONTROL <=0.25 rad/tick; all other phases <=0.18 rad/tick), finite pre/post-clip torques with postclip limits enforced, runtime actual
foot-ground contact invariance, and final rewalk tail speed >=0.25 m/s and displacement >=0.10 m.
Direct headless `sim2sim.py --mode hybrid` failures (non-empty `failures`, incomplete requested
cycles, or incomplete `--hybrid-push` protocol) still save JSON/NPZ and return exit code 1.
Public showcase actions (`wave`, `reach`, `dance0`, `dance1`, `kneel_getup`) are run singly at
10 ms delay via `logs/sim2sim/unified_physics_p4_final/run_showcase.py`; standing displays keep
display tilt <=15 deg while `kneel_getup` uses the Phase-1 relative-reference posture / true-fall
rubric.

## Gates

```bash
# Gate 1 (obs alignment < 1e-4): velocity with a mjlab-enabled venv, mimic with PartyMimic's venv
.venv/bin/python tools/sim2sim/test_obs_align.py velocity
.venv/bin/python tools/sim2sim/test_obs_align.py mimic
# Gate 2 (7 commands x 0 / 10 ms, 8 s) and Gate 3 (4 motions x 2 models x 0 / 15 ms)
.venv/bin/python tools/sim2sim/run_gates.py gate2
.venv/bin/python tools/sim2sim/run_gates.py gate3
# Gate AMP (RPO-AMP: 8 commands x 0 / 10 ms, 8 s)
.venv/bin/python tools/sim2sim/run_gates.py gate_amp
```

Logs and `summary.json` are written under `logs/sim2sim/` (git-ignored).
