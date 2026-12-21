#!/usr/bin/env python
"""Acceptance-gate batch runner for native Sim2Sim (Gate 2 velocity, Gate 3 mimic, Gate AMP,
dynamic AMP command switching, and unified AMP<->SuperMimic hybrid cycles).

Gate 2: Stage 2 velocity ONNX, 8 s headless, delay 0 ms and 10 ms, 7 commands.
Gate 3: PartyMimic 24k and lag14_ft6k, delay 0 ms and 15 ms, 4 motions.
Gate AMP: RPO-AMP seg8 ONNX, 8 s headless, delay 0 ms and 10 ms, 8 commands.
Gate AMP dynamic: 7 dynamic switch scenarios x {0, 10} ms delay (CPU MuJoCo), default
                  V6_unified model + official capsule XML with runtime model/XML verification.
Gate hybrid: default AMP V6_unified + SuperMimic V6_30k wave, 10 continuous
             AMP->stop->wave->AMP cycles, 0/10/20 ms delay, no reset, unified official
             contact assertions + runtime foot-ground contact invariance, protection/
             tilt/torque/target logs, and optional alternating +/-5 N*s torso lateral push.

Writes 50 Hz logs (.npz) + per-run metrics (.json) + summary.json under
logs/sim2sim/<gate>/ and prints a raw markdown-ish table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIM = HERE / "sim2sim.py"
PY = sys.executable

EXPECTED_OFFICIAL_XML = (REPO / "src/partymimic/rpo/assets/rpo_capsule_official.xml").resolve()
EXPECTED_OFFICIAL_XML_SHA256 = "55cb7311d009ac1c8e68a8b31271df61167ff8525be54dd1cc9f141d518dfe9b"
EXPECTED_AMP_V6_YAML = (REPO / "checkpoints/rpo_amp_v6_unified.yaml").resolve()
EXPECTED_AMP_V6_ONNX = (REPO / "checkpoints/rpo_amp_v6_unified.onnx").resolve()
EXPECTED_AMP_V6_ONNX_SHA256 = "691571c7e82f07a9833f5a61b4ae3e632eb52cbd0de81970e3d1fc82ec336214"
EXPECTED_MIMIC_V6_YAML = (REPO / "checkpoints/rpo_stage2_v6_capsule_30k.yaml").resolve()
EXPECTED_MIMIC_V6_ONNX = (REPO / "checkpoints/rpo_stage2_v6_capsule_30k.onnx").resolve()
EXPECTED_MIMIC_V6_ONNX_SHA256 = "1ab2d542087b1e92cc4b15744a39fbcc4aa43f455caf9b064e8d12534d02bf39"

GATE2_CMDS = [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.6, 0.0, 0.0), (-0.3, 0.0, 0.0),
              (0.0, 0.2, 0.0), (0.0, 0.0, 0.4), (0.0, 0.0, -0.4)]
GATE2_DELAYS = {0: 0, 10: 2}  # ms -> physics substeps (5 ms each)

GATE3_MODELS = {
    "24k": REPO / "exports/rpo_stage2_legbox_24k_deploy.yaml",
    "lag14_ft6k": REPO / "exports/rpo_stage2_legbox_lag14_ft6k_deploy.yaml",
}
GATE3_MOTIONS = [
    ("yundong0_mjlab", REPO / "motions_rpo/yundong0_mjlab.npz", 0.0),
    ("yundong1_mjlab", REPO / "motions_rpo/yundong1_mjlab.npz", 0.0),
    ("dance1_subject3", REPO / "data/rpo_stage2_legbox_split/heldout/dance1_subject3.npz", 30.0),
    ("walk2_subject4", REPO / "data/rpo_stage2_legbox_split/heldout/walk2_subject4.npz", 30.0),
]
GATE3_DELAYS = {0: 0, 15: 3}  # ms -> physics substeps

GATE_AMP_CMDS = [
    ("stand", (0.0, 0.0, 0.0)),
    ("walk_0.6", (0.6, 0.0, 0.0)),
    ("run_1.5", (1.5, 0.0, 0.0)),
    ("backward_-0.6", (-0.6, 0.0, 0.0)),
    ("strafe_left_+0.5", (0.0, 0.5, 0.0)),
    ("strafe_right_-0.5", (0.0, -0.5, 0.0)),
    ("turn_left_+1.2", (0.0, 0.0, 1.2)),
    ("turn_right_-1.2", (0.0, 0.0, -1.2)),
]
GATE_AMP_DELAYS = {0: 0, 10: 2}  # ms -> physics substeps


def run_one(cmd: list[str]) -> None:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"FAILED {' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def gate2(workers: int) -> None:
    out = REPO / "logs/sim2sim/gate2_stage2"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for vx, vy, wz in GATE2_CMDS:
        for dms, dsub in GATE2_DELAYS.items():
            tag = f"vel_vx{vx:+.1f}_vy{vy:+.1f}_wz{wz:+.1f}_delay{dms}ms"
            log = out / f"{tag}.npz"
            met = out / f"{tag}.json"
            jobs.append(([PY, str(SIM), "--mode", "velocity", f"--cmd={vx},{vy},{wz}",
                          "--seconds", "8", "--delay-substeps", str(dsub),
                          "--log-out", str(log), "--metrics-out", str(met)], met))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(run_one, c) for c, _ in jobs]:
            fut.result()
    rows = []
    for vx, vy, wz in GATE2_CMDS:
        for dms in GATE2_DELAYS:
            tag = f"vel_vx{vx:+.1f}_vy{vy:+.1f}_wz{wz:+.1f}_delay{dms}ms"
            rows.append({"tag": tag, **json.loads((out / f"{tag}.json").read_text()),
                         "log": str(out / f"{tag}.npz")})
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{'cmd':>16} {'delay':>5} {'fall':>5} {'tilt':>6} {'vx':>7} {'vy':>7} {'wz':>7} {'vx_mae':>7} {'vy_mae':>7} {'wz_mae':>7}")
    for r in rows:
        c = r["cmd"]
        print(f"{c[0]:+5.1f},{c[1]:+5.1f},{c[2]:+5.1f} {r['tag'].split('delay')[1]:>5} {str(r['fallen']):>5} "
              f"{r['max_tilt_deg']:6.1f} {r['vx_mean']:+7.3f} {r['vy_mean']:+7.3f} {r['wz_mean']:+7.3f} "
              f"{r['vx_mae']:7.3f} {r['vy_mae']:7.3f} {r['wz_mae']:7.3f}")


def gate3(workers: int) -> None:
    out = REPO / "logs/sim2sim/gate3_mimic"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for model, yaml_path in GATE3_MODELS.items():
        for motion, mpath, max_s in GATE3_MOTIONS:
            for dms, dsub in GATE3_DELAYS.items():
                tag = f"{model}_{motion}_delay{dms}ms"
                log = out / f"{tag}.npz"
                met = out / f"{tag}.json"
                cmd = [PY, str(SIM), "--mode", "mimic", "--deploy-yaml", str(yaml_path),
                       "--motion", str(mpath), "--delay-substeps", str(dsub),
                       "--log-out", str(log), "--metrics-out", str(met)]
                if max_s > 0:
                    cmd += ["--max-seconds", str(max_s)]
                jobs.append((cmd, tag, model, motion, dms))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(run_one, c) for c, *_ in jobs]:
            fut.result()
    rows = []
    for _, tag, model, motion, dms in jobs:
        res = json.loads((out / f"{tag}.json").read_text())
        key = next(iter(res))
        rows.append({"tag": tag, "model": model, "motion": motion, "delay_ms": dms,
                     **res[key], "log": str(out / f"{tag}.npz")})
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{'model':>11} {'motion':>16} {'dly':>4} {'fall':>5} {'surv':>6} {'tilt':>6} {'kneeL':>6} {'kneeR':>6} {'jerr':>6} {'ankL':>6} {'ankR':>6}")
    for r in rows:
        kl, kr = r["knee_err_med_LR_deg"]
        al, ar = r["ankle_sat_LR"]
        print(f"{r['model']:>11} {r['motion']:>16} {r['delay_ms']:>4} {str(r['fallen']):>5} "
              f"{r['survive_fraction']:6.3f} {r['max_tilt_deg']:6.1f} {kl:6.2f} {kr:6.2f} {r['joint_err_med_deg']:6.2f} "
              f"{al:6.3f} {ar:6.3f}")


def gate_amp(workers: int) -> None:
    out = REPO / "logs/sim2sim/gate_amp_rpo"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, (vx, vy, wz) in GATE_AMP_CMDS:
        for dms, dsub in GATE_AMP_DELAYS.items():
            tag = f"amp_{name}_delay{dms}ms"
            log = out / f"{tag}.npz"
            met = out / f"{tag}.json"
            jobs.append(([PY, str(SIM), "--mode", "amp", f"--cmd={vx},{vy},{wz}",
                          "--seconds", "8", "--delay-substeps", str(dsub),
                          "--log-out", str(log), "--metrics-out", str(met)], tag, name, dms))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(run_one, c) for c, *_ in jobs]:
            fut.result()
    rows = []
    for _, tag, name, dms in jobs:
        rows.append({"tag": tag, "case": name, "delay_ms": dms,
                     **json.loads((out / f"{tag}.json").read_text()),
                     "log": str(out / f"{tag}.npz")})
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{'case':>18} {'dly':>4} {'fall':>5} {'surv':>5} {'tilt':>6} {'vx':>7} {'vy':>7} {'wz':>7} "
          f"{'ankL':>6} {'ankR':>6} {'pL':>6} {'pR':>6}")
    for r in rows:
        c = r["cmd"]
        al, ar = r["ankle_any_sat_LR"]
        pl, pr = r["ankle_pitch_sat_LR"]
        print(f"{r['case']:>18} {r['delay_ms']:>4} {str(r['fallen']):>5} {r['survived_seconds']:5.1f} "
              f"{r['max_tilt_deg']:6.1f} {r['vx_mean']:+7.3f} {r['vy_mean']:+7.3f} {r['wz_mean']:+7.3f} "
              f"{al:6.3f} {ar:6.3f} {pl:6.3f} {pr:6.3f}")


GATE_AMP_DYNAMIC_DELAYS = {0: 0, 10: 2}  # ms -> physics substeps (5 ms each)
GATE_HYBRID_MODELS = {
    "amp_v6_unified": REPO / "checkpoints/rpo_amp_v6_unified.yaml",
}
GATE_HYBRID_DELAYS = {0: 0, 10: 2}
GATE_HYBRID_MIMIC_YAML = REPO / "checkpoints/rpo_stage2_v6_capsule_30k.yaml"
GATE_HYBRID_MOTION = REPO / "data/rpo_stage2_v6_train/official_wave_mjlab.npz"
GATE_HYBRID_CYCLES = 10
GATE_HYBRID_PUSH_IMPULSE_NS = 5.0
GATE_HYBRID_PUSH_DURATION_S = 0.10
DYNAMIC_HOLD_STEPS = 5  # 0.10 s sustained response criterion
TAU_SAT_RATIO = 0.999
RANDOM_TELEOP_SEED = 20261220
RANDOM_TELEOP_SECONDS = 60.0
RANDOM_TELEOP_TEMPLATES = [
    ("stand", (0.0, 0.0, 0.0)),
    ("slow_walk_0.4", (0.4, 0.0, 0.0)),
    ("slow_walk_0.6", (0.6, 0.0, 0.0)),
    ("fast_run_1.2", (1.2, 0.0, 0.0)),
    ("fast_run_1.5", (1.5, 0.0, 0.0)),
    ("backward_-0.5", (-0.5, 0.0, 0.0)),
    ("backward_-0.6", (-0.6, 0.0, 0.0)),
    ("strafe_left_+0.5", (0.0, 0.5, 0.0)),
    ("strafe_right_-0.5", (0.0, -0.5, 0.0)),
    ("turn_left_+1.2", (0.0, 0.0, 1.2)),
    ("turn_right_-1.2", (0.0, 0.0, -1.2)),
    ("diag_+0.6_+0.3", (0.6, 0.3, 0.0)),
    ("diag_+0.6_-0.3", (0.6, -0.3, 0.0)),
    ("arc_0.6_+0.6", (0.6, 0.0, 0.6)),
    ("arc_0.6_-0.6", (0.6, 0.0, -0.6)),
]


def _dynamic_phases(step_dt: float):
    """Return deterministic dynamic-command scenarios for gate_amp_dynamic."""
    def ph(label, seconds, cmd, check=None, stop_distance=False):
        return {
            "label": label,
            "seconds": float(seconds),
            "cmd": [float(x) for x in cmd],
            "check": check,
            "stop_distance": bool(stop_distance),
        }

    scenarios = [
        {
            "name": "start_0_to_0.6",
            "eval_start_phase": 1,
            "response_agg": "single",
            "phases": [
                ph("pre_stand", 1.0, (0.0, 0.0, 0.0)),
                ph("start_0.6", 4.0, (0.6, 0.0, 0.0),
                   {"mode": "vx_ge", "threshold": 0.9 * 0.6}),
            ],
        },
        {
            "name": "stop_0.6_to_0",
            "eval_start_phase": 1,
            "response_agg": "single",
            "phases": [
                ph("pre_stand", 1.0, (0.0, 0.0, 0.0)),
                ph("warmup_walk_0.6", 3.0, (0.6, 0.0, 0.0)),
                ph("stop_to_0", 3.0, (0.0, 0.0, 0.0),
                   {"mode": "vx_abs_le", "threshold": 0.1 * 0.6}, stop_distance=True),
            ],
        },
        {
            "name": "brake_1.5_to_0",
            "eval_start_phase": 1,
            "response_agg": "single",
            "phases": [
                ph("pre_stand", 1.0, (0.0, 0.0, 0.0)),
                ph("warmup_run_1.5", 4.0, (1.5, 0.0, 0.0)),
                ph("brake_to_0", 3.0, (0.0, 0.0, 0.0),
                   {"mode": "vx_abs_le", "threshold": 0.1 * 1.5}, stop_distance=True),
            ],
        },
        {
            "name": "reverse_strafe_+0.5_to_-0.5",
            "eval_start_phase": 1,
            "response_agg": "single",
            "phases": [
                ph("pre_stand", 1.0, (0.0, 0.0, 0.0)),
                ph("strafe_left_+0.5", 2.5, (0.0, 0.5, 0.0)),
                ph("reverse_strafe_-0.5", 2.5, (0.0, -0.5, 0.0),
                   {"mode": "vy_le", "threshold": -0.9 * 0.5}),
            ],
        },
        {
            "name": "reverse_turn_+1.2_to_-1.2",
            "eval_start_phase": 1,
            "response_agg": "single",
            "phases": [
                ph("pre_stand", 1.0, (0.0, 0.0, 0.0)),
                ph("turn_left_+1.2", 2.5, (0.0, 0.0, 1.2)),
                ph("reverse_turn_-1.2", 2.5, (0.0, 0.0, -1.2),
                   {"mode": "wz_le", "threshold": -0.9 * 1.2}),
            ],
        },
        {
            "name": "chain_straight_diag_arc",
            "eval_start_phase": 1,
            "response_agg": "max",
            "phases": [
                ph("pre_stand", 1.0, (0.0, 0.0, 0.0)),
                ph("straight_0.6", 2.0, (0.6, 0.0, 0.0)),
                ph("diag_0.6_+0.3", 2.0, (0.6, 0.3, 0.0),
                   {"mode": "vy_ge", "threshold": 0.9 * 0.3}),
                ph("arc_0.6_+0.6", 2.0, (0.6, 0.0, 0.6),
                   {"mode": "wz_ge", "threshold": 0.9 * 0.6}),
            ],
        },
    ]

    # 60 s random joystick: 15 templates (all required categories), shuffled order,
    # each held 3-5 s, total exactly 60 s (3000 control steps at 50 Hz).
    min_steps = int(round(3.0 / step_dt))
    max_steps = int(round(5.0 / step_dt))
    total_steps = int(round(RANDOM_TELEOP_SECONDS / step_dt))
    rng = np.random.default_rng(RANDOM_TELEOP_SEED)
    n_seg = len(RANDOM_TELEOP_TEMPLATES)
    seg_base = total_steps // n_seg
    seg_steps = np.full(n_seg, seg_base, dtype=int)
    for _ in range(total_steps - int(seg_steps.sum())):
        seg_steps[int(rng.integers(0, n_seg))] += 1
    # Random pair transfers while keeping every segment inside [3 s, 5 s].
    for _ in range(600):
        i, j = rng.choice(n_seg, size=2, replace=False)
        cap = min(int(seg_steps[i]) - min_steps, max_steps - int(seg_steps[j]))
        if cap <= 0:
            continue
        mv = int(rng.integers(1, cap + 1))
        seg_steps[i] -= mv
        seg_steps[j] += mv
    assert int(seg_steps.sum()) == total_steps
    assert int(seg_steps.min()) >= min_steps and int(seg_steps.max()) <= max_steps
    order = rng.permutation(n_seg)
    random_phases = []
    for idx in order:
        label, cmd = RANDOM_TELEOP_TEMPLATES[int(idx)]
        seconds = int(seg_steps[int(idx)]) * step_dt
        check = {
            "mode": "track",
            "lin_ratio": 0.70,
            "wz_ratio": 0.70,
            "stop_speed": 0.10,
            "wz_tol": 0.15,
        }
        random_phases.append(ph(label, seconds, cmd, check=check))
    scenarios.append({
        "name": "random_teleop_60s",
        "eval_start_phase": 0,
        "response_agg": "mean",
        "random_seed": RANDOM_TELEOP_SEED,
        "random_segments": [
            {"label": p["label"], "cmd": p["cmd"], "seconds": p["seconds"]}
            for p in random_phases
        ],
        "phases": random_phases,
    })
    return scenarios


def _phase_condition(mode: str, cfg: dict, cmd, vx, vy, wz):
    if mode == "vx_ge":
        return vx >= cfg["threshold"]
    if mode == "vx_abs_le":
        return np.abs(vx) <= cfg["threshold"]
    if mode == "vy_le":
        return vy <= cfg["threshold"]
    if mode == "vy_ge":
        return vy >= cfg["threshold"]
    if mode == "wz_le":
        return wz <= cfg["threshold"]
    if mode == "wz_ge":
        return wz >= cfg["threshold"]
    if mode == "track":
        cx, cy, cz = (float(x) for x in cmd)
        lin2 = cx * cx + cy * cy
        if lin2 > 0.05 ** 2 and abs(cz) > 0.05:
            proj = (vx * cx + vy * cy) / lin2
            return (proj >= cfg["lin_ratio"]) & ((wz / cz) >= cfg["wz_ratio"])
        if lin2 > 0.05 ** 2:
            proj = (vx * cx + vy * cy) / lin2
            return proj >= cfg["lin_ratio"]
        if abs(cz) > 0.05:
            return (wz / cz) >= cfg["wz_ratio"]
        speed = np.hypot(vx, vy)
        return (speed <= cfg["stop_speed"]) & (np.abs(wz) <= cfg["wz_tol"])
    raise ValueError(f"unknown dynamic response mode {mode!r}")


def _find_response(cond, start: int, end: int, hold: int, step_dt: float):
    n = end - start
    if n <= 0 or n < hold:
        return None, None
    for i in range(start, end - hold + 1):
        if bool(cond[i:i + hold].all()):
            return (i - start) * step_dt, i
    return None, None


def _resolve_dynamic_paths(onnx_path: Path | None, yaml_path: Path | None):
    default_yaml = REPO / "checkpoints/rpo_amp_v6_unified.yaml"
    default_onnx = REPO / "checkpoints/rpo_amp_v6_unified.onnx"
    if yaml_path is None:
        yaml_path = default_yaml
    if onnx_path is None:
        if yaml_path == default_yaml:
            onnx_path = default_onnx
        else:
            cand = yaml_path.with_name(yaml_path.stem + ".onnx")
            if cand.is_file():
                onnx_path = cand
            else:
                prof = __import__("yaml").safe_load(yaml_path.read_text()) or {}
                mp = prof.get("model_path")
                if mp:
                    p = Path(mp)
                    onnx_path = p if p.is_absolute() else (yaml_path.parent / p).resolve()
                else:
                    onnx_path = cand
    if not Path(onnx_path).is_file():
        raise FileNotFoundError(onnx_path)
    if not Path(yaml_path).is_file():
        raise FileNotFoundError(yaml_path)
    return Path(onnx_path), Path(yaml_path)


def gate_amp_dynamic(onnx=None, deploy_yaml=None, out_dir=None, xml_path=None) -> None:
    """Dynamic command-switch gate (7 scenarios x 2 delays) with frozen AMP contact.

    Scenarios: start 0->0.6; stop 0.6->0; brake 1.5->0; reverse strafe +0.5->-0.5;
    reverse turn +1.2->-1.2; straight->diagonal->arc; 60 s random teleop (3-5 s
    segments covering stand/slow/fast/backward/strafe/turn/diagonal/arc).
    Records survival, response time, stopping distance (braking), max tilt,
    torque saturation rate, and foot slip; writes per-run JSON/NPZ + summary.json.
    """
    import mujoco
    import onnxruntime as ort
    import yaml

    sys.path.insert(0, str(HERE))
    import sim2sim as S

    onnx_path, yaml_path = _resolve_dynamic_paths(onnx, deploy_yaml)
    out = Path(out_dir) if out_dir is not None else REPO / "logs/sim2sim/gate_amp_dynamic"
    out.mkdir(parents=True, exist_ok=True)
    xml_actual = (Path(xml_path) if xml_path is not None else S.RPO_XML).resolve()
    if not xml_actual.is_file():
        raise FileNotFoundError(f"gate_amp_dynamic XML not found: {xml_actual}")
    xml_sha_actual = hashlib.sha256(xml_actual.read_bytes()).hexdigest()
    if xml_actual != EXPECTED_OFFICIAL_XML or xml_sha_actual != EXPECTED_OFFICIAL_XML_SHA256:
        raise ValueError(
            f"gate_amp_dynamic requires official XML {EXPECTED_OFFICIAL_XML} sha256={EXPECTED_OFFICIAL_XML_SHA256}; "
            f"got path={xml_actual} sha256={xml_sha_actual}"
        )
    prof = yaml.safe_load(yaml_path.read_text())
    if prof.get("mode") not in (None, "amp"):
        raise ValueError(f"{yaml_path}: mode={prof.get('mode')!r}, expected amp")
    old_timing = S._apply_profile_timing(prof)
    try:
        step_dt = float(S.CTRL_DT)
        if abs(step_dt - 0.02) > 1e-9:
            raise ValueError(f"gate_amp_dynamic expects 50 Hz AMP control, got {step_dt}")
        names, default, kp, kd, scale, lim = S.robot_params(prof, "amp")
        lim = np.asarray(lim, dtype=np.float64)
        n_joints = len(names)
        clip_actions = prof.get("clip_actions")
        max_action = None if clip_actions is None else float(clip_actions)
        clip_cmd = S.parse_clip_cmd(prof.get("clip_cmd"))
        so_ort = ort.SessionOptions()
        so_ort.intra_op_num_threads = 1
        so_ort.inter_op_num_threads = 1
        so_ort.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=so_ort, providers=["CPUExecutionProvider"])
        in_name = prof["onnx"]["input_name"]
        tilt_stop = 35.0
        initial_height = float(prof.get("initial_root_height_m", 0.75))
        scenarios = _dynamic_phases(step_dt)

        def resolve_phase_steps(scn):
            phases = []
            cum = 0
            for ph in scn["phases"]:
                n = int(round(float(ph["seconds"]) / step_dt))
                if n <= 0:
                    raise ValueError(f"{scn['name']} phase {ph['label']} has no steps")
                phases.append({**ph, "steps": n, "start_step": cum})
                cum += n
            return phases, cum

        rows = []
        for scn in scenarios:
            phases, total_steps = resolve_phase_steps(scn)
            for dms, dsub in GATE_AMP_DYNAMIC_DELAYS.items():
                sim = S.RobotSim(
                    names, default, kp, kd, scale, lim,
                    delay_substeps=dsub, lpf=0.0, tilt_stop=tilt_stop,
                    solver_iters=100, ls_iters=50,
                    xml_path=xml_actual,
                )
                model = sim.model
                data = sim.data
                # Unified official runtime contact (no shared3 fallback).
                import unified_physics as UP
                contact_info = UP.apply_unified_official(model)
                ground_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sim2sim_ground")
                # Runtime verification of the actual loaded XML/model (not only meta fields):
                # inspect compiled colliders/contact and compare structural signature against a
                # fresh recompile of the official XML file.
                def _model_signature(m):
                    col = [i for i in range(m.ngeom) if int(m.geom_contype[i]) or int(m.geom_conaffinity[i])]
                    return (
                        int(m.nbody), int(m.njnt), int(m.nq), int(m.nv), int(m.ngeom),
                        int(m.nexclude), len(col), int(m.nmesh),
                        sum(1 for i in col if int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)),
                        sum(1 for i in col if int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_MESH)),
                        sum(1 for i in col if int(m.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_PLANE)),
                        tuple(sorted(str(m.geom(i).name) for i in col)),
                    )
                fresh_model = S.build_model(100, 50, EXPECTED_OFFICIAL_XML)
                sig_actual = _model_signature(model)
                sig_fresh = _model_signature(fresh_model)
                xml_path_loaded = Path(sim.xml_path).resolve()
                xml_sha_loaded = hashlib.sha256(xml_path_loaded.read_bytes()).hexdigest()
                collision_types = {}
                for i in range(model.ngeom):
                    if int(model.geom_contype[i]) or int(model.geom_conaffinity[i]):
                        k = str(int(model.geom_type[i]))
                        collision_types[k] = collision_types.get(k, 0) + 1
                runtime_xml_verification = {
                    "xml_path_actual": str(xml_path_loaded),
                    "xml_expected_official_path": str(EXPECTED_OFFICIAL_XML),
                    "xml_path_matches_expected_official": bool(xml_path_loaded == EXPECTED_OFFICIAL_XML),
                    "xml_sha256_actual": xml_sha_loaded,
                    "xml_sha256_expected_official": EXPECTED_OFFICIAL_XML_SHA256,
                    "xml_sha256_matches_expected_official": bool(xml_sha_loaded == EXPECTED_OFFICIAL_XML_SHA256),
                    "model_ngeom_total": int(model.ngeom),
                    "colliding_geoms": int(contact_info["geoms"]),
                    "colliding_capsules": int(contact_info["robot_capsule_geoms"]),
                    "colliding_meshes": int(contact_info["robot_mesh_geoms"]),
                    "colliding_planes": int(contact_info["ground_plane_geoms"]),
                    "colliding_geom_type_counts": collision_types,
                    "ground_geom_id": int(ground_gid),
                    "ground_geom_present": bool(ground_gid >= 0),
                    "nexclude": int(model.nexclude),
                    "contact_excludes_assertions": contact_info["assertions"],
                    "contact_all_assertions_pass": bool(contact_info["all_assertions_pass"]),
                    "fresh_official_recompile_signature_match": bool(sig_actual == sig_fresh),
                    "model_signature": {
                        "nbody": sig_actual[0], "njnt": sig_actual[1], "nq": sig_actual[2], "nv": sig_actual[3],
                        "ngeom_total": sig_actual[4], "nexclude": sig_actual[5],
                        "colliding_geoms": sig_actual[6], "nmesh": sig_actual[7],
                        "capsules": sig_actual[8], "meshes": sig_actual[9], "planes": sig_actual[10],
                    },
                }
                if not (
                    runtime_xml_verification["xml_path_matches_expected_official"]
                    and runtime_xml_verification["xml_sha256_matches_expected_official"]
                    and runtime_xml_verification["colliding_geoms"] == 91
                    and runtime_xml_verification["colliding_capsules"] == 76
                    and runtime_xml_verification["colliding_meshes"] == 14
                    and runtime_xml_verification["colliding_planes"] == 1
                    and runtime_xml_verification["contact_all_assertions_pass"]
                    and runtime_xml_verification["fresh_official_recompile_signature_match"]
                ):
                    raise AssertionError(f"gate_amp_dynamic runtime XML/model verification failed: {runtime_xml_verification}")
                foot_geom_sets = []
                foot_body_ids = []
                for side in ("left", "right"):
                    sset = set()
                    for gi in range(model.ngeom):
                        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gi])) or ""
                        if bn == f"{side}_ankle_roll_link":
                            sset.add(gi)
                    foot_geom_sets.append(sset)
                    foot_body_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link"))

                def foot_contact_force(i):
                    gl, gr = foot_geom_sets
                    lc = rc = False
                    lf = rf = 0.0
                    buf = np.zeros(6, dtype=np.float64)
                    for ci in range(data.ncon):
                        c = data.contact[ci]
                        if c.dist > 1e-4:
                            continue
                        g1, g2 = int(c.geom1), int(c.geom2)
                        is_l = (g1 == ground_gid and g2 in gl) or (g2 == ground_gid and g1 in gl)
                        is_r = (g1 == ground_gid and g2 in gr) or (g2 == ground_gid and g1 in gr)
                        if is_l or is_r:
                            mujoco.mj_contactForce(model, data, ci, buf)
                            fn = abs(float(buf[0]))
                            if is_l:
                                lc = True
                                lf += fn
                            if is_r:
                                rc = True
                                rf += fn
                    return lc, rc, lf, rf

                step_cmd = np.zeros((total_steps, 3), dtype=np.float64)
                for ph in phases:
                    c = S.clamp_command(np.asarray(ph["cmd"], dtype=np.float64), clip_cmd)
                    step_cmd[ph["start_step"]: ph["start_step"] + ph["steps"]] = c
                sim.reset(
                    np.array([0.0, 0.0, initial_height]),
                    np.array([1.0, 0.0, 0.0, 0.0]),
                    default,
                )
                obs = S.VelocityObs(prof)
                a_prev = np.zeros(n_joints)
                obs.reset(S.velocity_frame(sim.state(), a_prev, step_cmd[0], default))

                log = {
                    "t": [], "cmd": [], "action": [], "q_target": [], "tau": [],
                    "q": [], "qd": [], "root_pos": [], "root_vel": [], "imu_quat": [],
                    "imu_ang_vel": [], "tilt": [], "done": [], "contact_l": [], "contact_r": [],
                    "force_l": [], "force_r": [], "foot_pos_l": [], "foot_pos_r": [],
                }
                for k in range(total_steps):
                    a = sess.run(None, {in_name: obs.assemble()[None]})[0][0].astype(np.float64)
                    if max_action is not None:
                        a = np.clip(a, -max_action, max_action)
                    out_step = sim.step_policy(a)
                    s2 = sim.state()
                    lc, rc, lf, rf = foot_contact_force(k)
                    a_prev = a
                    log["t"].append(k * step_dt)
                    log["cmd"].append(step_cmd[k].copy())
                    log["action"].append(a.copy())
                    log["q_target"].append(np.asarray(out_step["target"], dtype=np.float64).copy())
                    log["tau"].append(np.asarray(out_step["tau"], dtype=np.float64).copy())
                    log["q"].append(s2["q"].copy())
                    log["qd"].append(s2["qd"].copy())
                    log["root_pos"].append(s2["root_pos"].copy())
                    log["root_vel"].append(s2["lin_vel_w"].copy())
                    log["imu_quat"].append(s2["root_quat"].copy())
                    log["imu_ang_vel"].append(s2["ang_vel_b"].copy())
                    log["tilt"].append(float(s2["tilt"]))
                    log["done"].append(bool(out_step["fallen"]))
                    log["contact_l"].append(lc)
                    log["contact_r"].append(rc)
                    log["force_l"].append(lf)
                    log["force_r"].append(rf)
                    log["foot_pos_l"].append(data.xpos[foot_body_ids[0]].copy())
                    log["foot_pos_r"].append(data.xpos[foot_body_ids[1]].copy())
                    next_cmd = step_cmd[k + 1] if k + 1 < total_steps else step_cmd[k]
                    obs.push(S.velocity_frame(s2, a_prev, next_cmd, default))
                    if out_step["fallen"]:
                        break

                arr = {key: np.asarray(val) for key, val in log.items()}
                actual = len(arr["t"])
                eval_start = phases[scn["eval_start_phase"]]["start_step"]
                e = min(actual, total_steps)
                s_eval = min(eval_start, max(e - 1, 0))
                quats = arr["imu_quat"]
                R = np.array([S.quat_to_mat(q) for q in quats]) if len(quats) else np.zeros((0, 3, 3))
                if len(quats):
                    v_b = np.einsum("nij,nj->ni", R.transpose(0, 2, 1), arr["root_vel"])
                    vx, vy = v_b[:, 0], v_b[:, 1]
                    wz = arr["imu_ang_vel"][:, 2]
                else:
                    vx = vy = wz = np.zeros(0)
                fallen = bool(arr["done"].any()) if actual else False
                survived = not fallen
                max_tilt = float(np.max(arr["tilt"][s_eval:e])) if e > s_eval else float("nan")
                tau_w = arr["tau"][s_eval:e]
                if len(tau_w):
                    ratio = np.abs(tau_w) / lim[None, :]
                    sat = ratio >= TAU_SAT_RATIO
                    tau_sat_rate = float(sat.any(axis=1).mean())
                    tau_sat_element_rate = float(sat.mean())
                    max_tau_ratio = float(ratio.max())
                else:
                    tau_sat_rate = tau_sat_element_rate = max_tau_ratio = float("nan")
                # Foot slip: horizontal displacement of a grounded foot body between
                # consecutive 50 Hz samples while it stays in ground contact.
                slip_speeds = []
                slip_distance = 0.0
                contact_time = 0.0
                for c_arr, p_arr in ((arr["contact_l"], arr["foot_pos_l"]),
                                     (arr["contact_r"], arr["foot_pos_r"])):
                    for i in range(max(s_eval + 1, 1), e):
                        if bool(c_arr[i]) and bool(c_arr[i - 1]):
                            d = float(np.linalg.norm(p_arr[i, :2] - p_arr[i - 1, :2]))
                            slip_speeds.append(d / step_dt)
                            slip_distance += d
                            contact_time += step_dt
                foot_slip_mean = float(slip_distance / contact_time) if contact_time > 0 else 0.0
                foot_slip_max = float(max(slip_speeds)) if slip_speeds else 0.0

                response_checks = []
                stop_distance_m = None
                for ph in phases:
                    check = ph.get("check")
                    if check is None:
                        continue
                    start_i = ph["start_step"]
                    end_i = min(start_i + ph["steps"], actual)
                    cfg = dict(check)
                    record = {
                        "phase": ph["label"],
                        "cmd": ph["cmd"],
                        "mode": cfg["mode"],
                        **{k: v for k, v in cfg.items() if k != "mode"},
                        "response_time_s": None,
                        "reached": False,
                    }
                    if start_i >= actual:
                        # Robot fell before this transition; transition never evaluated.
                        if ph.get("stop_distance"):
                            record["stopping_distance_m"] = None
                            stop_distance_m = None
                        response_checks.append(record)
                        continue
                    cond = _phase_condition(cfg["mode"], cfg, ph["cmd"], vx, vy, wz)
                    rt, hit_i = _find_response(cond, start_i, end_i, DYNAMIC_HOLD_STEPS, step_dt)
                    record["response_time_s"] = rt
                    record["reached"] = rt is not None
                    if ph.get("stop_distance"):
                        p_start = arr["root_pos"][start_i - 1, :2] if start_i > 0 else arr["root_pos"][0, :2]
                        idx_end = hit_i if hit_i is not None else max(end_i - 1, start_i)
                        idx_end = min(idx_end, actual - 1)
                        dist = float(np.linalg.norm(arr["root_pos"][idx_end, :2] - p_start))
                        record["stopping_distance_m"] = dist
                        stop_distance_m = dist
                    response_checks.append(record)

                response_times = [c["response_time_s"] for c in response_checks]
                reached_times = [t for t in response_times if t is not None]
                if not response_times:
                    response_time = None
                elif len(response_times) == 1:
                    response_time = response_times[0]
                elif scn.get("response_agg") == "mean":
                    response_time = float(np.mean(reached_times)) if reached_times else None
                else:  # "max": all stage transitions must reach target
                    response_time = float(max(reached_times)) if len(reached_times) == len(response_times) else None

                tag = f"dynamic_{scn['name']}_delay{dms}ms"
                log_path = out / f"{tag}.npz"
                meta_path = out / f"{tag}.json"
                np.savez_compressed(log_path, **arr)
                metric = {
                    "tag": tag,
                    "case": scn["name"],
                    "delay_ms": dms,
                    "delay_substeps": dsub,
                    "model_onnx": str(onnx_path),
                    "model_onnx_sha256": hashlib.sha256(Path(onnx_path).read_bytes()).hexdigest(),
                    "model_yaml": str(yaml_path),
                    "model_yaml_sha256": hashlib.sha256(Path(yaml_path).read_bytes()).hexdigest(),
                    "runtime_xml_verification": runtime_xml_verification,
                    "step_dt": step_dt,
                    "planned_steps": total_steps,
                    "simulated_steps": actual,
                    "survived": survived,
                    "fallen": fallen,
                    "survive_fraction": float(actual / total_steps),
                    "survived_seconds": float(actual * step_dt),
                    "planned_seconds": float(total_steps * step_dt),
                    "response_time_s": response_time,
                    "response_checks": response_checks,
                    "response_reached": len(reached_times),
                    "response_total": len(response_times),
                    "stopping_distance_m": stop_distance_m,
                    "max_tilt_deg": max_tilt,
                    "torque_sat_rate": tau_sat_rate,
                    "torque_sat_element_rate": tau_sat_element_rate,
                    "max_abs_torque_ratio": max_tau_ratio,
                    "foot_slip_mean_mps": foot_slip_mean,
                    "foot_slip_max_mps": foot_slip_max,
                    "foot_slip_distance_m": float(slip_distance),
                    "foot_contact_time_s": float(contact_time),
                    "schedule": [
                        {
                            "label": ph["label"],
                            "start_s": ph["start_step"] * step_dt,
                            "duration_s": ph["steps"] * step_dt,
                            "cmd": ph["cmd"],
                        }
                        for ph in phases
                    ],
                    "random_seed": scn.get("random_seed"),
                    "log": str(log_path),
                }
                if scn.get("random_segments") is not None:
                    metric["random_segments"] = scn["random_segments"]
                    metric["response_time_mean_s"] = (
                        float(np.mean(reached_times)) if reached_times else None
                    )
                    metric["response_time_max_s"] = (
                        float(max(reached_times)) if reached_times else None
                    )
                meta_path.write_text(json.dumps(metric, indent=1) + "\n")
                rows.append(metric)
                print(
                    f"DYN_DONE {scn['name']} delay={dms}ms surv={survived} "
                    f"resp={response_time if response_time is None else round(response_time, 3)} "
                    f"stop={None if stop_distance_m is None else round(stop_distance_m, 3)} "
                    f"tilt={max_tilt:.1f} tau_sat={tau_sat_rate:.3f} slip={foot_slip_mean:.3f}",
                    flush=True,
                )

        (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
        print(
            f"{'case':28s} {'dly':>4s} {'fall':>5s} {'resp_s':>7s} {'stop_m':>7s} "
            f"{'tilt':>6s} {'tau_sat':>7s} {'slip_mean':>9s} {'slip_max':>8s} {'slip_m':>7s}",
            flush=True,
        )
        for r in rows:
            rt = "None" if r["response_time_s"] is None else f"{r['response_time_s']:.3f}"
            sd = "-" if r["stopping_distance_m"] is None else f"{r['stopping_distance_m']:.3f}"
            print(
                f"{r['case']:28s} {r['delay_ms']:4d} {str(r['fallen']):>5s} {rt:>7s} {sd:>7s} "
                f"{r['max_tilt_deg']:6.1f} {r['torque_sat_rate']:7.3f} "
                f"{r['foot_slip_mean_mps']:9.3f} {r['foot_slip_max_mps']:8.3f} "
                f"{r['foot_slip_distance_m']:7.3f}",
                flush=True,
            )
    finally:
        S.DT, S.DECIMATION, S.CTRL_DT = old_timing


def gate_hybrid(workers: int = 4, xml_path=None, out_dir=None, hybrid_push: bool = False) -> bool:
    """Headless AMP <-> SuperMimic continuous 10-cycle gate (unified tuple x 0/10/20 ms).

    Verifies true MjData.time continuity, full 0.8 s blend-window torque
    finiteness/postclip limits, preclip spikes, explicit post-return rewalk,
    and optional alternating +/-5 N*s torso lateral push protocol.
    """
    out = Path(out_dir) if out_dir is not None else REPO / "logs/sim2sim/gate_hybrid"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for model, amp_yaml in GATE_HYBRID_MODELS.items():
        for dms, dsub in GATE_HYBRID_DELAYS.items():
            tag = f"hybrid_{model}_delay{dms}ms"
            log = out / f"{tag}.npz"
            met = out / f"{tag}.json"
            # No model/profile/XML/motion overrides: exercise the production defaults
            # (rpo_amp_v6_unified.yaml + rpo_stage2_v6_capsule_30k.yaml + official XML + wave).
            cmd = [
                PY, str(SIM), "--mode", "hybrid",
                "--hybrid-action", "wave",
                "--hybrid-cycles", str(GATE_HYBRID_CYCLES),
                "--delay-substeps", str(dsub),
                "--log-out", str(log), "--metrics-out", str(met),
            ]
            if xml_path is not None:
                cmd += ["--xml", str(xml_path)]
            if hybrid_push:
                cmd += ["--hybrid-push"]
            jobs.append((cmd, tag, model, dms, log, met))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(run_one, c) for c, *_ in jobs]:
            fut.result()
    rows = []
    for _, tag, model, dms, log, met in jobs:
        m = json.loads(met.read_text())
        per = m.get("per_cycle", [])
        z = np.load(log)
        mj_t = np.asarray(z["mj_time"], dtype=np.float64)
        mj_ts = np.asarray(z["mj_time_sub"], dtype=np.float64)
        dt = float(m.get("physics_dt", 0.005))
        cdt = float(m.get("control_dt", 0.02))
        D = int(m.get("decimation", 4))
        n_ctrl = int(m.get("control_steps", 0))
        n_sub = int(m.get("substeps", 0))
        mj_time_ok = bool(
            m.get("mj_time_continuous")
            and n_ctrl > 0 and len(mj_t) == n_ctrl and len(mj_ts) == n_sub
            and n_sub == D * n_ctrl
            and np.isfinite(mj_t).all() and np.isfinite(mj_ts).all()
            and np.allclose(np.diff(mj_t), cdt, atol=1e-9)
            and np.allclose(np.diff(mj_ts), dt, atol=1e-9)
            and np.allclose(mj_t, np.arange(1, n_ctrl + 1) * cdt, atol=1e-7)
            and np.allclose(mj_ts, np.arange(1, n_sub + 1) * dt, atol=1e-7)
            and np.allclose(mj_t, mj_ts[D - 1::D], atol=1e-7)
        )
        pre = np.asarray(z["tau_preclip"], dtype=np.float64)
        post = np.asarray(z["tau_postclip"], dtype=np.float64)
        lim = np.asarray(m.get("torque", {}).get("effort_limits_Nm", []), dtype=np.float64)
        torque_ok = bool(
            lim.size == pre.shape[-1] and pre.shape == post.shape
            and pre.shape[0] == n_sub
            and np.isfinite(pre).all() and np.isfinite(post).all()
            and bool(m.get("torque", {}).get("tau_preclip_all_finite"))
            and bool(m.get("torque", {}).get("tau_postclip_all_finite"))
            and bool(m.get("torque", {}).get("tau_postclip_within_limits"))
            and np.all(np.abs(post) <= lim[None, :] + 1e-5)
        )
        sw_all = m.get("switch_torque_summary", {}).get("all_switch_windows", {})
        sw_events = m.get("switch_events", [])
        switch_ok = bool(
            sw_all.get("event_count") == 2 * GATE_HYBRID_CYCLES
            and sw_all.get("mimic_enter_count") == GATE_HYBRID_CYCLES
            and sw_all.get("amp_return_count") == GATE_HYBRID_CYCLES
            and sw_all.get("all_finite")
            and sw_all.get("all_expected_blend_duration")
            and sw_all.get("postclip_within_limits_all")
            and len(sw_events) == 2 * GATE_HYBRID_CYCLES
            and all(
                ev.get("postclip", {}).get("full_blend_window", {}).get("stats", {}).get("finite")
                and ev.get("postclip", {}).get("full_blend_window", {}).get("stats", {}).get("within_limits")
                and ev.get("preclip", {}).get("full_blend_window", {}).get("stats", {}).get("finite")
                and abs(
                    ev.get("postclip", {}).get("full_blend_window", {}).get("duration_s", 0.0)
                    - ev.get("postclip", {}).get("full_blend_window", {}).get("expected_duration_s", -1.0)
                ) <= 1e-6
                for ev in sw_events
            )
            and all(
                ev.get("postclip", {}).get("release_after_blend", {}).get("stats", {}).get("finite", True)
                and ev.get("postclip", {}).get("release_after_blend", {}).get("stats", {}).get("within_limits", True)
                for ev in sw_events if ev.get("type") == "amp_return"
            )
        )
        rw = m.get("headless", {}).get("rewalk", {})
        rewalk_ok = bool(
            rw.get("requested") and rw.get("ok")
            and rw.get("tail_mean_vx_mps") is not None
            and rw.get("tail_mean_vx_mps") >= 0.25
            and rw.get("max_speed_mps") is not None
            and rw.get("max_speed_mps") >= 0.25
            and rw.get("displacement_m") is not None
            and rw.get("displacement_m") >= 0.10
            and not m.get("headless", {}).get("failures")
        )
        tc = m.get("target_changes", {})
        tq = m.get("torque", {})
        norm_amp_delta = tc.get("max_delta_executed_per_tick_rad_amp_control")
        non_amp_delta = tc.get("max_delta_executed_per_tick_rad_non_amp_control")
        delta_by_phase = tc.get("max_delta_executed_by_phase", {}) or {}
        rlim_by_phase = m.get("target_rate_limit_by_phase", {}) or {}
        target_delta_ok = bool(
            norm_amp_delta is not None and np.isfinite(float(norm_amp_delta))
            and float(norm_amp_delta) <= 0.25 + 1e-6
            and non_amp_delta is not None and np.isfinite(float(non_amp_delta))
            and float(non_amp_delta) <= 0.18 + 1e-6
            and abs(float(m.get("normal_amp_target_rate_limit_rad_per_tick", -1.0)) - 0.25) <= 1e-9
            and abs(float(rlim_by_phase.get("AMP_CONTROL", -1.0)) - 0.25) <= 1e-9
            and all(abs(float(v) - 0.18) <= 1e-9 for k, v in rlim_by_phase.items() if k != "AMP_CONTROL")
            and all(
                float(v) <= (0.25 if k == "AMP_CONTROL" else 0.18) + 1e-6
                for k, v in delta_by_phase.items()
            )
        )
        preclip_recorded_ok = bool(
            tq.get("tau_preclip_max_abs_Nm") is not None
            and np.isfinite(float(tq["tau_preclip_max_abs_Nm"]))
            and tq.get("tau_preclip_max_excess_over_limit_Nm") is not None
            and np.isfinite(float(tq["tau_preclip_max_excess_over_limit_Nm"]))
            and sw_all.get("preclip_boundary_jump_max_Nm_max") is not None
            and np.isfinite(float(sw_all["preclip_boundary_jump_max_Nm_max"]))
            and sw_all.get("preclip_exit_jump_max_Nm_max") is not None
            and np.isfinite(float(sw_all["preclip_exit_jump_max_Nm_max"]))
        )
        fc = m.get("frozen_contact", {})
        rc = m.get("runtime_contact", {})
        try:
            amp_yaml_path = str(Path(m.get("amp_yaml", "")).resolve())
            mimic_yaml_path = str(Path(m.get("mimic_yaml", "")).resolve())
            amp_onnx_path = str(Path(m.get("amp_onnx", "")).resolve())
            mimic_onnx_path = str(Path(m.get("mimic_onnx", "")).resolve())
            xml_path_m = str(Path(m.get("xml", "")).resolve())
        except Exception:
            amp_yaml_path = mimic_yaml_path = amp_onnx_path = mimic_onnx_path = xml_path_m = ""
        runtime_contact_ok = bool(
            amp_yaml_path == str(EXPECTED_AMP_V6_YAML)
            and mimic_yaml_path == str(EXPECTED_MIMIC_V6_YAML)
            and amp_onnx_path == str(EXPECTED_AMP_V6_ONNX)
            and mimic_onnx_path == str(EXPECTED_MIMIC_V6_ONNX)
            and m.get("amp_onnx_sha256") == EXPECTED_AMP_V6_ONNX_SHA256
            and m.get("mimic_onnx_sha256") == EXPECTED_MIMIC_V6_ONNX_SHA256
            and xml_path_m == str(EXPECTED_OFFICIAL_XML)
            and m.get("xml_sha256") == EXPECTED_OFFICIAL_XML_SHA256
            and fc.get("mode") == "unified_official"
            and fc.get("geoms") == 91 and fc.get("robot_geoms") == 90 and fc.get("ground_geoms") == 1
            and fc.get("robot_capsule_geoms") == 76 and fc.get("robot_mesh_geoms") == 14
            and fc.get("ground_plane_geoms") == 1
            and fc.get("condim") == 4 and fc.get("friction") == [0.9, 0.2, 0.2]
            and fc.get("solref") == [0.001, 2.0]
            and fc.get("solimp") == [0.9, 0.95, 0.001, 0.5, 2.0]
            and fc.get("priority") == 0 and fc.get("margin") == 0.0 and fc.get("gap") == 0.0
            and fc.get("excludes") == 8
            and fc.get("all_assertions_pass") is True
            and all(fc.get("assertions", {}).values())
            and fc.get("shared3_fallback") is False
            and rc.get("mode") == "unified_official"
            and rc.get("all_assertions_pass") is True
            and rc.get("unchanged_across_switch") is True
            and all(rc.get("assertions", {}).values())
        )
        full_blend_windows_count = int(2 * sw_all.get("event_count", 0))
        checks = {
            "continuous_no_reset": bool(
                m.get("no_reset") and m.get("continuous_time")
                and m.get("reset_count_final") == 1
                and m.get("reset_count_at_start") == 1
            ),
            "mj_data_time_continuous": bool(
                mj_time_ok and len(per) == GATE_HYBRID_CYCLES
            ),
            "cycles_10_completed": bool(
                m.get("cycles_completed") == GATE_HYBRID_CYCLES
                and m.get("entries_accepted") == GATE_HYBRID_CYCLES
                and m.get("headless", {}).get("cycles_completed_controller") == GATE_HYBRID_CYCLES
                and m.get("entry_rejections") == 0
                and len(per) == GATE_HYBRID_CYCLES
                and all(c.get("entry_attempt", {}).get("accepted") for c in per)
            ),
            "no_protection_trigger": bool(
                m.get("protection", {}).get("no_trigger")
                and m.get("protection", {}).get("soft_count") == 0
                and m.get("protection", {}).get("hard_count") == 0
                and not m.get("protection", {}).get("hard_latched")
            ),
            "no_fall": bool(m.get("survived") and not m.get("fall_detected")),
            "display_tilt_le_15deg": bool(
                m.get("mimic_phase_max_tilt_deg") is not None
                and m.get("display_window_max_tilt_deg") is not None
                and m.get("mimic_phase_max_tilt_deg") <= 15.0
                and m.get("display_window_max_tilt_deg") <= 15.0
                and all(
                    c.get("display_window_max_tilt_deg", 99) <= 15.0
                    for c in per
                )
            ),
            "torque_finite_and_postclip_within_limits": bool(torque_ok and preclip_recorded_ok),
            "phased_target_rate_limit_valid": target_delta_ok,
            "switch_full_blend_windows_valid": bool(switch_ok and full_blend_windows_count == 40),
            "runtime_contact_official_unchanged": runtime_contact_ok,
            "final_rewalk_velocity_response": rewalk_ok,
        }
        if hybrid_push:
            push = m.get("headless", {}).get("push", {})
            events = push.get("events", []) if isinstance(push, dict) else []
            expected_duration_sub = int(round(GATE_HYBRID_PUSH_DURATION_S / float(m.get("physics_dt", 0.005))))
            push_ok = bool(
                isinstance(push, dict) and push.get("enabled")
                and push.get("events_count") == 2 * GATE_HYBRID_CYCLES
                and len(events) == 2 * GATE_HYBRID_CYCLES
                and push.get("all_events_valid")
                and push.get("alternating_signs")
                and all(
                    ev.get("window") in ("stable_amp_walk", "stable_wave_play")
                    and ev.get("duration_substeps") == expected_duration_sub
                    and abs(float(ev.get("impulse_norm_Ns", 0.0)) - GATE_HYBRID_PUSH_IMPULSE_NS) <= 1e-4
                    and ev.get("start_substep") is not None and ev.get("end_substep") is not None
                    and int(ev["end_substep"]) - int(ev["start_substep"]) == expected_duration_sub
                    and 0 <= int(ev["start_substep"]) < int(ev["end_substep"]) <= int(m.get("substeps", 0))
                    and bool(ev.get("ok"))
                    for ev in events
                )
            )
            checks["hybrid_push_protocol"] = push_ok
        row = {
            "tag": tag, "model": model, "delay_ms": dms,
            "all_ok": bool(all(checks.values())), "checks": checks,
            "metrics_json": str(met), "log": str(log),
            "switch_preclip_window_max_excess_Nm": sw_all.get("preclip_max_excess_over_limit_Nm_max"),
            "switch_preclip_window_max_abs_Nm": sw_all.get("preclip_max_abs_Nm_max"),
            "switch_preclip_boundary_jump_Nm": sw_all.get("preclip_boundary_jump_max_Nm_max"),
            "switch_preclip_exit_jump_Nm": sw_all.get("preclip_exit_jump_max_Nm_max"),
            "switch_postclip_exit_jump_Nm": sw_all.get("postclip_exit_jump_max_Nm_max"),
            "checks_count": len(checks),
            "switch_events_count": int(sw_all.get("event_count", 0)),
            "full_blend_windows_count": full_blend_windows_count,
            "xml_sha256": m.get("xml_sha256"),
            "amp_onnx_sha256": m.get("amp_onnx_sha256"),
            "mimic_onnx_sha256": m.get("mimic_onnx_sha256"),
            "runtime_contact_assertions": rc.get("assertions"),
            "runtime_contact_unchanged": rc.get("unchanged_across_switch"),
            "rewalk_tail_mean_vx_mps": rw.get("tail_mean_vx_mps"),
            "rewalk_displacement_m": rw.get("displacement_m"),
            "mj_time_final_s": m.get("mj_time_final_s"),
            "metrics": m,
        }
        rows.append(row)
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(
        f"{'model':9s} {'dly':>4s} {'ALL':>5s} {'cyc':>3s} {'mjT':>4s} {'noRST':>5s} "
        f"{'prot':>4s} {'fall':>4s} {'tiltM':>6s} {'dExec':>6s} {'clip':>4s} "
        f"{'preMax':>7s} {'preExc':>7s} {'postMax':>7s} {'swPreEx':>7s} {'swJump':>7s} "
        f"{'rwVx':>6s} {'rwD':>5s}",
        flush=True,
    )
    for r in rows:
        m = r["metrics"]
        tc = m.get("target_changes", {})
        tq = m.get("torque", {})
        sw = m.get("switch_torque_summary", {}).get("all_switch_windows", {})
        print(
            f"{r['model']:9s} {r['delay_ms']:4d} {str(r['all_ok']):>5s} "
            f"{m.get('cycles_completed', 0):3d} {int(bool(m.get('mj_time_continuous'))):4d} "
            f"{int(bool(m.get('no_reset'))):5d} {int(m.get('protection', {}).get('no_trigger', False)):4d} "
            f"{int(not m.get('fall_detected', True)):4d} "
            f"{m.get('mimic_phase_max_tilt_deg', float('nan')):6.2f} "
            f"{tc.get('max_delta_executed_per_tick_rad', float('nan')):6.3f} "
            f"{tc.get('rate_limit_activations', 0):4d} "
            f"{tq.get('tau_preclip_max_abs_Nm', float('nan')):7.2f} "
            f"{tq.get('tau_preclip_max_excess_over_limit_Nm', float('nan')):7.2f} "
            f"{tq.get('tau_postclip_max_abs_Nm', float('nan')):7.2f} "
            f"{(sw.get('preclip_max_excess_over_limit_Nm_max') if sw.get('preclip_max_excess_over_limit_Nm_max') is not None else float('nan')):7.2f} "
            f"{(sw.get('preclip_exit_jump_max_Nm_max') if sw.get('preclip_exit_jump_max_Nm_max') is not None else float('nan')):7.2f} "
            f"{(r.get('rewalk_tail_mean_vx_mps') if r.get('rewalk_tail_mean_vx_mps') is not None else float('nan')):6.2f} "
            f"{(r.get('rewalk_displacement_m') if r.get('rewalk_displacement_m') is not None else float('nan')):5.2f}",
            flush=True,
        )
        print("  checks: " + " ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in r["checks"].items()), flush=True)
    all_ok = bool(rows and all(r["all_ok"] for r in rows))
    print(f"GATE_HYBRID_ALL_OK {all_ok} ({sum(r['all_ok'] for r in rows)}/{len(rows)})", flush=True)
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=("gate2", "gate3", "gate_amp", "gate_amp_dynamic", "gate_hybrid", "all"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--onnx", type=Path, default=None,
                    help="gate_amp_dynamic: ONNX override (default checkpoints/rpo_amp_v6_unified.onnx)")
    ap.add_argument("--deploy-yaml", type=Path, default=None,
                    help="gate_amp_dynamic: AMP profile YAML override (default checkpoints/rpo_amp_v6_unified.yaml)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="gate_amp_dynamic / gate_hybrid output directory override")
    ap.add_argument("--xml", type=Path, default=None,
                    help="gate_amp_dynamic / gate_hybrid robot MJCF override")
    ap.add_argument("--hybrid-push", action="store_true", default=False,
                    help="gate_hybrid only: forward alternating +/-5 N*s 0.10 s torso lateral push to headless")
    args = ap.parse_args()
    if args.hybrid_push and args.gate != "gate_hybrid":
        ap.error("--hybrid-push is only valid with gate_hybrid")
    if args.gate in ("gate2", "all"):
        gate2(args.workers)
    if args.gate in ("gate3", "all"):
        gate3(args.workers)
    if args.gate in ("gate_amp", "all"):
        gate_amp(args.workers)
    if args.gate in ("gate_amp_dynamic", "all"):
        gate_amp_dynamic(onnx=args.onnx, deploy_yaml=args.deploy_yaml, out_dir=args.out_dir, xml_path=args.xml)
    if args.gate in ("gate_hybrid", "all"):
        ok = gate_hybrid(args.workers, xml_path=args.xml, out_dir=args.out_dir, hybrid_push=args.hybrid_push)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
