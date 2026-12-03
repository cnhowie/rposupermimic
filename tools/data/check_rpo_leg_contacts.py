"""Static knee-ankle and foot-ground contact check for the RPO leg boxes."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_box.xml"
MOTIONS = REPO / "data" / "rpo_npz_all"


def main() -> None:
    spec = mujoco.MjSpec.from_file(str(XML))
    spec.worldbody.add_geom(
        name="check_ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 1),
        pos=(0, 0, 0), contype=1, conaffinity=1,
    )
    m = spec.compile()
    d = mujoco.MjData(m)
    joints = [
        m.joint(i).name
        for i in range(m.njnt)
        if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ]
    jmap = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in joints}
    knee = {"left_knee_link", "right_knee_link"}
    ankle = {"left_ankle_roll_link", "right_ankle_roll_link"}
    foot_geoms = [
        g for g in range(m.ngeom)
        if "ankle_roll_link_collision" in (m.geom(g).name or "")
    ]
    total_frames = 0
    pen_frames = 0
    max_pen = 0.0
    foot_frames = 0
    per_clip = {}
    for path in sorted(MOTIONS.glob("*.npz")):
        z = np.load(path)
        root = np.concatenate((z["body_pos_w"][:, 0], z["body_quat_w"][:, 0]), -1)
        jp = z["joint_pos"]
        clip_pen = 0
        clip_foot = 0
        for t in range(len(jp)):
            d.qpos[:7] = root[t]
            for k, n in enumerate(joints):
                d.qpos[jmap[n]] = jp[t, k]
            mujoco.mj_forward(m, d)
            # Normalize the reference root down to the lowest foot mesh so the
            # check exercises the foot-ground contact.
            zmin = 1e9
            for g in foot_geoms:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[
                    m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]
                ]
                R = d.geom_xmat[g].reshape(3, 3)
                vw = v @ R.T + d.geom_xpos[g]
                zmin = min(zmin, float(vw[:, 2].min()))
            if zmin > 1e9:
                zmin = 0.0
            d.qpos[2] -= zmin
            mujoco.mj_forward(m, d)
            pen = 0.0
            feet = 0
            for c in range(d.ncon):
                con = d.contact[c]
                b1 = m.body(m.geom_bodyid[con.geom1]).name or ""
                b2 = m.body(m.geom_bodyid[con.geom2]).name or ""
                pair = {b1, b2}
                if (b1 == "left_knee_link" and b2 == "left_ankle_roll_link") or (
                    b1 == "right_knee_link" and b2 == "right_ankle_roll_link"
                ) or (
                    b2 == "left_knee_link" and b1 == "left_ankle_roll_link"
                ) or (
                    b2 == "right_knee_link" and b1 == "right_ankle_roll_link"
                ):
                    pen = min(pen, float(con.dist))
                g1 = (m.geom(con.geom1).name or "")
                g2 = (m.geom(con.geom2).name or "")
                if any("ankle_roll_link" in b for b in pair) and (
                    g1 == "check_ground" or g2 == "check_ground"
                ):
                    feet += 1
            if pen < -1e-4:
                clip_pen += 1
                pen_frames += 1
                max_pen = min(max_pen, pen)
            if feet:
                clip_foot += 1
                foot_frames += 1
            total_frames += 1
        per_clip[path.stem] = {
            "frames": int(len(jp)),
            "knee_ankle_pen_frames": clip_pen,
            "foot_contact_frames": clip_foot,
        }
    out = {
        "clips": len(per_clip),
        "total_frames": total_frames,
        "knee_ankle_penetration_frames": pen_frames,
        "max_knee_ankle_penetration_mm": max_pen * 1000.0,
        "foot_contact_frames": foot_frames,
        "per_clip": per_clip,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
