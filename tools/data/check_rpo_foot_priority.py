"""CPU check that the RPO foot geoms win the contact over the ground.

The foot contact is paired with a priority-0 ground plane. With the foot at
priority 1 and the ground at 0, MuJoCo must take the foot's friction and solref
for every sliding-friction value used by the Sim2Real profile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_box.xml"
FOOT_GEOMS = ("left_ankle_roll_link_collision_0", "right_ankle_roll_link_collision_0")
MU_VALUES = (0.4, 0.7, 1.2)
FOOT_SOLREF = (0.015, 0.90)
GROUND_SOLREF = (0.02, 0.50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=Path, default=DEFAULT_XML)
    args = ap.parse_args()

    spec = mujoco.MjSpec.from_file(str(args.xml))
    ground = spec.worldbody.add_geom(
        name="check_ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0.0, 0.0, 0.05),
        pos=(0.0, 0.0, 0.0),
        priority=0,
        friction=(0.40, 0.005, 0.0001),
        solref=GROUND_SOLREF,
        contype=1,
        conaffinity=1,
        condim=4,
    )
    m = spec.compile()
    d = mujoco.MjData(m)

    foot_ids = [m.geom(n).id for n in FOOT_GEOMS]
    ground_id = ground.id
    priorities = {
        "left": int(m.geom_priority[foot_ids[0]]),
        "right": int(m.geom_priority[foot_ids[1]]),
        "ground": int(m.geom_priority[ground_id]),
    }
    assert priorities == {"left": 1, "right": 1, "ground": 0}, priorities

    # Drop the stand pose onto the plane: find the lowest foot mesh point, then
    # put the root 0.1 mm below it so a real foot-ground contact exists.
    mujoco.mj_forward(m, d)
    foot_min = 1e9
    for gid in foot_ids:
        mid = m.geom_dataid[gid]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        R = d.geom_xmat[gid].reshape(3, 3)
        vw = v @ R.T + d.geom_xpos[gid]
        foot_min = min(foot_min, float(vw[:, 2].min()))
    d.qpos[2] += -foot_min - 1e-4
    mujoco.mj_forward(m, d)

    contacts = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 == ground_id and g2 in foot_ids:
            contacts.append(c)
        elif g2 == ground_id and g1 in foot_ids:
            contacts.append(c)
    assert contacts, "no foot-ground contact in the stand pose"

    checks = []
    for mu in MU_VALUES:
        m.geom_friction[foot_ids, 0] = mu
        m.geom_solref[foot_ids] = FOOT_SOLREF
        mujoco.mj_forward(m, d)
        active = 0
        max_friction_err = 0.0
        max_solref_err = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if not ({g1, g2} & set(foot_ids)) or not ({g1, g2} & {ground_id}):
                continue
            active += 1
            max_friction_err = max(max_friction_err, abs(float(c.friction[0]) - mu))
            max_solref_err = max(max_solref_err, float(np.max(np.abs(np.asarray(c.solref) - FOOT_SOLREF))))
        assert active, f"no foot-ground contact at mu={mu}"
        assert max_friction_err < 1e-6, (mu, max_friction_err)
        assert max_solref_err < 1e-6, (mu, max_solref_err)
        checks.append({
            "mu": mu,
            "contact_points": active,
            "max_friction_error": max_friction_err,
            "max_solref_error": max_solref_err,
        })

    print(json.dumps({
        "xml": str(args.xml),
        "priorities": priorities,
        "foot_solref": list(FOOT_SOLREF),
        "ground_solref": list(GROUND_SOLREF),
        "checks": checks,
    }, indent=1))


if __name__ == "__main__":
    main()
