#!/usr/bin/env python
"""Acceptance-gate batch runner for native Sim2Sim (Gate 2 velocity, Gate 3 mimic).

Gate 2: Stage 2 velocity ONNX, 8 s headless, delay 0 ms and 10 ms, 7 commands.
Gate 3: PartyMimic 24k and lag14_ft6k, delay 0 ms and 15 ms, 4 motions.

Writes 50 Hz logs (.npz) + per-run metrics (.json) + summary.json under
logs/sim2sim/<gate>/ and prints a raw markdown-ish table.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIM = HERE / "sim2sim.py"
PY = sys.executable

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=("gate2", "gate3", "all"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.gate in ("gate2", "all"):
        gate2(args.workers)
    if args.gate in ("gate3", "all"):
        gate3(args.workers)


if __name__ == "__main__":
    main()
