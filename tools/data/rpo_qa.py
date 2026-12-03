"""QA for retargeted RPO npz clips (self-penetration, velocity jumps, floor, limits).

    python tools/data/rpo_qa.py <npz dir> [--out qa.json]

Per clip (all frames):
  * robot-robot contact penetration frames and max depth
  * lowest collision point vs z=0 (min / p2)
  * root linear acceleration max (finite difference) and joint speed max
  * joint-limit violations (> 0.02 rad outside the MJCF range)
Exit code 1 if any clip fails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_box.xml"

MAX_PEN_M = 0.005
MAX_ROOT_ACC = 200.0
MAX_JOINT_VEL = 40.0
MAX_GROUND_PEN = 0.05
MAX_LIMIT_ERR = 0.02


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    joints = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    jmap = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in joints}
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in joints])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in joints])
    gids = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    verts = {}
    for g in gids:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            verts[g] = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]

    def lowest() -> float:
        zs = []
        for g in gids:
            p, R, s, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
            if t == mujoco.mjtGeom.mjGEOM_MESH:
                zs.append((verts[g] @ R.T)[:, 2].min() + p[2])
            elif t == mujoco.mjtGeom.mjGEOM_BOX:
                zs.append(p[2] - np.abs(R[2]) @ s[:3])
        return min(zs)

    rows = {}
    failed = []
    for f in sorted(a.src.glob("*.npz")):
        z = np.load(f)
        root = np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0]), -1)
        jp = z["joint_pos"]
        T = len(jp)
        pen_frames = 0
        pen_max = 0.0
        pen_runs: list[list[int]] = []
        lows = []
        for t in range(T):
            d.qpos[:7] = root[t]
            for k, n in enumerate(joints):
                d.qpos[jmap[n]] = jp[t, k]
            mujoco.mj_forward(m, d)
            hit = False
            for c in range(d.ncon):
                con = d.contact[c]
                if m.geom_bodyid[con.geom1] > 0 and m.geom_bodyid[con.geom2] > 0 and con.dist < -1e-4:
                    hit = True
                    pen_max = max(pen_max, -con.dist)
            if hit:
                pen_frames += 1
                if pen_runs and pen_runs[-1][1] == t - 1:
                    pen_runs[-1][1] = t
                else:
                    pen_runs.append([t, t])
            lows.append(lowest())
        vel = np.linalg.norm(np.diff(root[:, :3], axis=0) / 0.02, axis=-1)
        acc = np.linalg.norm(np.diff(root[:, :3], n=2, axis=0) / 0.02**2, axis=-1)
        jvel = np.abs(np.diff(jp, axis=0) / 0.02)
        limit_err = float(np.max(np.maximum(lo - jp, jp - hi)))
        ok = (
            pen_max <= MAX_PEN_M
            and float(np.max(acc)) <= MAX_ROOT_ACC
            and float(np.max(jvel)) <= MAX_JOINT_VEL
            and float(np.min(lows)) >= -MAX_GROUND_PEN
            and limit_err <= MAX_LIMIT_ERR
        )
        rows[f.stem] = {
            "frames": int(T),
            "duration_s": round((T - 1) / float(z["fps"][0]), 2),
            "self_pen_frames": int(pen_frames),
            "self_pen_intervals": [[round(r[0] / 50.0, 2), round(r[1] / 50.0, 2)] for r in pen_runs],
            "self_pen_max_mm": round(pen_max * 1000, 2),
            "sole_min_mm": round(float(np.min(lows)) * 1000, 1),
            "sole_p2_mm": round(float(np.percentile(lows, 2)) * 1000, 1),
            "root_speed_max": round(float(np.max(vel)), 2),
            "root_acc_max": round(float(np.max(acc)), 1),
            "joint_speed_max": round(float(np.max(jvel)), 2),
            "limit_err_rad": round(limit_err, 4),
            "pass": bool(ok),
        }
        if not ok:
            failed.append(f.stem)

    out = {"clips": rows, "passed": sorted(set(rows) - set(failed)), "failed": failed}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}, indent=1))
    for k, r in rows.items():
        print(
            f"{k:34s} {r['frames']:5d}f {r['duration_s']:6.2f}s "
            f"pen {r['self_pen_frames']:4d}/{r['self_pen_max_mm']:5.1f}mm "
            f"sole {r['sole_min_mm']:7.1f}/{r['sole_p2_mm']:7.1f}mm "
            f"rootA {r['root_acc_max']:7.1f} jV {r['joint_speed_max']:6.1f} "
            f"lim {r['limit_err_rad']:.3f} {'PASS' if r['pass'] else 'FAIL'}"
        )
    raise SystemExit(0 if not failed else 1)


if __name__ == "__main__":
    main()
