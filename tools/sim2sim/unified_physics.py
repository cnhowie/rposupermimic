#!/usr/bin/env python3
"""Unified official RPO contact runtime helper for native CPU MuJoCo Sim2Sim.

Standalone CPU runtime module (NumPy only; no training-stack imports).  It is
used by every production Sim2Sim mode (AMP / Mimic / Hybrid, viewer and headless),
the hybrid gates and the dynamic AMP gate so every runtime path constructs the
same official-contact plant on the default capsule XML
(`rpo_capsule_official.xml`, 76 capsule + 14 mesh + 1 ground colliding geoms).

Official RPO contact baseline (91 physical collision geoms = 90 robot + 1 ground):
  condim   = 4
  friction = [0.9, 0.2, 0.2]  (sliding, torsional, rolling)
  solref   = [0.001, 2.0]
  solimp   = [0.9, 0.95, 0.001, 0.5, 2.0]
  priority = 0 on every robot collider and the ground plane
  excludes = exact 8 body-name body pairs from the official XML preserved in the compiled MjModel

The old shared3 contact mode is intentionally removed: there is no fallback.
Any mismatch raises AssertionError during controller construction.
"""
from __future__ import annotations

import numpy as np

OFFICIAL_CONDIM = 4
OFFICIAL_FRICTION = [0.9, 0.2, 0.2]
OFFICIAL_SOLREF = [0.001, 2.0]
OFFICIAL_SOLIMP = [0.9, 0.95, 0.001, 0.5, 2.0]
OFFICIAL_PRIORITY = 0
OFFICIAL_MARGIN = 0.0
OFFICIAL_GAP = 0.0
OFFICIAL_EXCLUDES = 8
OFFICIAL_TOTAL_GEOMS = 91
OFFICIAL_ROBOT_GEOMS = 90
OFFICIAL_GROUND_GEOMS = 1
OFFICIAL_ROBOT_CAPSULE_GEOMS = 76
OFFICIAL_ROBOT_MESH_GEOMS = 14
OFFICIAL_GROUND_PLANE_GEOMS = 1
OFFICIAL_GROUND_NAME = "sim2sim_ground"
OFFICIAL_XML_NAME = "rpo_capsule_official.xml"
OFFICIAL_XML_SHA256 = "55cb7311d009ac1c8e68a8b31271df61167ff8525be54dd1cc9f141d518dfe9b"
# Exact 8 body-name pairs from src/partymimic/rpo/assets/rpo_capsule_official.xml
# (same exclusions are preserved by rpo_capsule_v1.xml; hybrid must match all 8).
OFFICIAL_EXCLUDE_BODY_PAIRS = (
    ("left_arm_yaw_link", "left_elbow_yaw_link"),
    ("right_arm_yaw_link", "right_elbow_yaw_link"),
    ("base_link", "left_thigh_pitch_link"),
    ("base_link", "right_thigh_pitch_link"),
    ("left_knee_link", "left_ankle_roll_link"),
    ("right_knee_link", "right_ankle_roll_link"),
    ("left_thigh_yaw_link", "left_thigh_pitch_link"),
    ("right_thigh_yaw_link", "right_thigh_pitch_link"),
)
OFFICIAL_MODE = "unified_official"
# MuJoCo mjtGeom values (avoid importing mujoco in this numpy-only helper).
GEOM_TYPE_PLANE = 0
GEOM_TYPE_CAPSULE = 3
GEOM_TYPE_MESH = 7

# Backward-compatible aliases for diagnostics/tests.
UNIFIED_CONDIM = OFFICIAL_CONDIM
UNIFIED_FRICTION = OFFICIAL_FRICTION
UNIFIED_SOLREF = OFFICIAL_SOLREF
UNIFIED_SOLIMP = OFFICIAL_SOLIMP
UNIFIED_PRIORITY = OFFICIAL_PRIORITY


def _uniq_ints(vals):
    return sorted(set(int(x) for x in vals))


def _uniq_vec(vals, ndigits=6):
    return [
        [float(y) for y in tup]
        for tup in sorted(
            set(tuple(float(y) for y in np.round(np.asarray(v, dtype=float), ndigits)) for v in vals)
        )
    ]


def _uniq_floats(vals, ndigits=6):
    return sorted(set(float(x) for x in np.round(np.asarray(vals, dtype=float), ndigits)))


def _body_id(model, body_name):
    try:
        return int(model.body(body_name).id)
    except Exception as exc:  # pragma: no cover - explicit failure path
        raise AssertionError(f"official exclude body {body_name!r} missing from compiled MjModel: {exc}") from exc


def exclude_pair_signature(model, body1, body2):
    """MuJoCo exclude_signature encodes sorted body ids as (min_id << 16) + max_id."""
    i = _body_id(model, body1)
    j = _body_id(model, body2)
    if i > j:
        i, j = j, i
    return (i << 16) + j


def unified_contact_arrays(model):
    """Return effective descriptions/sets/counts of the model's colliding geoms."""
    geoms = [
        gi
        for gi in range(model.ngeom)
        if int(model.geom_contype[gi]) or int(model.geom_conaffinity[gi])
    ]
    try:
        ground = int(model.geom(OFFICIAL_GROUND_NAME).id)
    except Exception as exc:  # pragma: no cover - explicit failure path
        raise AssertionError(f"official ground geom {OFFICIAL_GROUND_NAME!r} missing: {exc}") from exc
    robot = [gi for gi in geoms if gi != ground]

    def geom_dict(gid):
        return {
            "name": str(model.geom(gid).name),
            "condim": int(model.geom_condim[gid]),
            "friction": [float(x) for x in model.geom_friction[gid]],
            "solref": [float(x) for x in model.geom_solref[gid]],
            "solimp": [float(x) for x in model.geom_solimp[gid]],
            "priority": int(model.geom_priority[gid]),
            "margin": float(model.geom_margin[gid]),
            "gap": float(model.geom_gap[gid]),
            "type": int(model.geom_type[gid]),
        }

    feet = {}
    for side in ("left", "right"):
        name = f"{side}_ankle_roll_link_collision_0"
        try:
            feet[name] = geom_dict(int(model.geom(name).id))
        except Exception:
            pass
    priorities = {
        str(p): int(sum(int(model.geom_priority[gi]) == p for gi in geoms))
        for p in sorted(set(int(model.geom_priority[gi]) for gi in geoms))
    }
    excludes = int(getattr(model, "nexclude", -1))
    exclude_sig = []
    if hasattr(model, "exclude_signature"):
        exclude_sig = [int(x) for x in np.asarray(model.exclude_signature).reshape(-1)[: max(0, excludes)]]
    exclude_body_pairs = []
    expected_exclude_signatures = []
    for body1, body2 in OFFICIAL_EXCLUDE_BODY_PAIRS:
        i = _body_id(model, body1)
        j = _body_id(model, body2)
        sig = (i << 16) + j if i <= j else (j << 16) + i
        expected_exclude_signatures.append(int(sig))
        exclude_body_pairs.append({
            "body1": body1, "body2": body2, "body1_id": int(i), "body2_id": int(j),
            "signature": int(sig),
        })
    exclude_signatures_expected = sorted(expected_exclude_signatures)
    exclude_signatures_actual = sorted(exclude_sig)
    robot_capsules = int(sum(int(model.geom_type[gi]) == GEOM_TYPE_CAPSULE for gi in robot))
    robot_meshes = int(sum(int(model.geom_type[gi]) == GEOM_TYPE_MESH for gi in robot))
    ground_planes = int(sum(int(model.geom_type[gi]) == GEOM_TYPE_PLANE for gi in geoms))
    type_counts = {}
    for gi in geoms:
        key = str(int(model.geom_type[gi]))
        type_counts[key] = type_counts.get(key, 0) + 1
    info = {
        "mode": OFFICIAL_MODE,
        "geoms": len(geoms),
        "robot_geoms": len(robot),
        "ground_geoms": 1 if ground in geoms else 0,
        "ground": geom_dict(ground),
        "feet": feet,
        "robot_capsule_geoms": robot_capsules,
        "robot_mesh_geoms": robot_meshes,
        "ground_plane_geoms": ground_planes,
        "geom_type_counts": type_counts,
        "robot_condim_set": _uniq_ints(model.geom_condim[robot]),
        "robot_solref_set": _uniq_vec([model.geom_solref[gi] for gi in robot], 6),
        "robot_friction_set": _uniq_vec([model.geom_friction[gi] for gi in robot], 6),
        "robot_solimp_set": _uniq_vec([model.geom_solimp[gi] for gi in robot], 6),
        "robot_priority_set": _uniq_ints(model.geom_priority[robot]),
        "geom_condim_set": _uniq_ints(model.geom_condim[geoms]),
        "geom_solref_set": _uniq_vec([model.geom_solref[gi] for gi in geoms], 6),
        "geom_friction_set": _uniq_vec([model.geom_friction[gi] for gi in geoms], 6),
        "geom_solimp_set": _uniq_vec([model.geom_solimp[gi] for gi in geoms], 6),
        "geom_margin_set": _uniq_floats(model.geom_margin[geoms], 6),
        "geom_gap_set": _uniq_floats(model.geom_gap[geoms], 6),
        "priority_counts": priorities,
        "nexclude": excludes,
        "exclude_count": excludes,
        "exclude_signatures": exclude_sig,
        "exclude_body_pairs": exclude_body_pairs,
        "exclude_body_names": [[body1, body2] for body1, body2 in OFFICIAL_EXCLUDE_BODY_PAIRS],
        "exclude_signatures_expected": exclude_signatures_expected,
        "exclude_signatures_actual": exclude_signatures_actual,
    }
    return info


def _official_assertions(info):
    return {
        "total_geoms_91": info["geoms"] == OFFICIAL_TOTAL_GEOMS,
        "robot_geoms_90": info["robot_geoms"] == OFFICIAL_ROBOT_GEOMS,
        "robot_capsule_geoms_76": info["robot_capsule_geoms"] == OFFICIAL_ROBOT_CAPSULE_GEOMS,
        "robot_mesh_geoms_14": info["robot_mesh_geoms"] == OFFICIAL_ROBOT_MESH_GEOMS,
        "ground_geoms_1": info["ground_geoms"] == OFFICIAL_GROUND_GEOMS,
        "ground_plane_geoms_1": info["ground_plane_geoms"] == OFFICIAL_GROUND_PLANE_GEOMS,
        "no_other_colliding_geom_types": bool(
            info["robot_capsule_geoms"] + info["robot_mesh_geoms"] == OFFICIAL_ROBOT_GEOMS
            and info["ground_plane_geoms"] == OFFICIAL_GROUND_PLANE_GEOMS
        ),
        "all_geoms_condim4": info["geom_condim_set"] == [OFFICIAL_CONDIM],
        "all_geoms_friction_0p9_0p2_0p2": all(
            np.allclose(v, OFFICIAL_FRICTION, atol=1e-6, rtol=0.0)
            for v in info["geom_friction_set"]
        )
        and len(info["geom_friction_set"]) == 1,
        "all_geoms_solref_0p001_2": all(
            np.allclose(v, OFFICIAL_SOLREF, atol=1e-6, rtol=0.0)
            for v in info["geom_solref_set"]
        )
        and len(info["geom_solref_set"]) == 1,
        "all_geoms_solimp_0p9_0p95_0p001_0p5_2": all(
            np.allclose(v, OFFICIAL_SOLIMP, atol=1e-6, rtol=0.0)
            for v in info["geom_solimp_set"]
        )
        and len(info["geom_solimp_set"]) == 1,
        "all_geom_priority0": info["priority_counts"] == {"0": info["geoms"]},
        "all_geoms_margin0": info["geom_margin_set"] == [0.0],
        "all_geoms_gap0": info["geom_gap_set"] == [0.0],
        "feet_priority0": bool(info["feet"])
        and all(v["priority"] == OFFICIAL_PRIORITY for v in info["feet"].values()),
        "ground_priority0": info["ground"]["priority"] == OFFICIAL_PRIORITY,
        "explicit_excludes_8": bool(info["nexclude"] == OFFICIAL_EXCLUDES and len(info["exclude_signatures_actual"]) == OFFICIAL_EXCLUDES),
        "exclude_pairs_exact_8_body_names": bool(
            len(OFFICIAL_EXCLUDE_BODY_PAIRS) == OFFICIAL_EXCLUDES
            and len(info["exclude_signatures_expected"]) == OFFICIAL_EXCLUDES
            and info["exclude_signatures_actual"] == info["exclude_signatures_expected"]
        ),
    }


def validate_unified_official(model):
    """Validate the compiled model without modifying it; raise on any mismatch."""
    info = unified_contact_arrays(model)
    assertions = _official_assertions(info)
    info["assertions"] = assertions
    info["all_assertions_pass"] = bool(all(assertions.values()))
    if not info["all_assertions_pass"]:
        fail = {k: v for k, v in assertions.items() if not v}
        raise AssertionError(f"unified official contact validation failed: {fail}; info={info}")
    return info


def apply_unified_official(model):
    """Overwrite every colliding geom (robot + ground) with official RPO contacts.

    No shared3 or silent fallback exists.  Runtime asserts 91 geoms (90 robot + 1
    ground), official condim/friction/solref/solimp/priority, and 8 excludes.
    """
    geoms = [
        gi
        for gi in range(model.ngeom)
        if int(model.geom_contype[gi]) or int(model.geom_conaffinity[gi])
    ]
    if len(geoms) != OFFICIAL_TOTAL_GEOMS:
        raise AssertionError(
            f"official runtime requires {OFFICIAL_TOTAL_GEOMS} collision geoms "
            f"(90 robot + 1 ground), got {len(geoms)}"
        )
    for gi in geoms:
        model.geom_condim[gi] = OFFICIAL_CONDIM
        model.geom_friction[gi] = OFFICIAL_FRICTION
        model.geom_solref[gi] = OFFICIAL_SOLREF
        model.geom_solimp[gi] = OFFICIAL_SOLIMP
        model.geom_priority[gi] = OFFICIAL_PRIORITY
        model.geom_margin[gi] = OFFICIAL_MARGIN
        model.geom_gap[gi] = OFFICIAL_GAP
    return validate_unified_official(model)


def frozen_contact_metrics(info):
    """Canonical `frozen_contact` metrics block for hybrid/gate JSON output."""
    assert info.get("all_assertions_pass") is True, "validate/apply_unified_official info required"
    return {
        "mode": OFFICIAL_MODE,
        "official_runtime_module": "tools/sim2sim/unified_physics.py",
        "condim": OFFICIAL_CONDIM,
        "friction": list(OFFICIAL_FRICTION),
        "solref": list(OFFICIAL_SOLREF),
        "solimp": list(OFFICIAL_SOLIMP),
        "priority": OFFICIAL_PRIORITY,
        "margin": OFFICIAL_MARGIN,
        "gap": OFFICIAL_GAP,
        "excludes": OFFICIAL_EXCLUDES,
        "nexclude": int(info["nexclude"]),
        "exclude_signatures": list(info.get("exclude_signatures", [])),
        "exclude_signatures_expected": list(info.get("exclude_signatures_expected", [])),
        "exclude_signatures_actual": list(info.get("exclude_signatures_actual", [])),
        "exclude_body_pairs": list(info.get("exclude_body_pairs", [])),
        "exclude_body_names": [list(x) for x in info.get("exclude_body_names", [])],
        "geoms": int(info["geoms"]),
        "robot_geoms": int(info["robot_geoms"]),
        "ground_geoms": int(info["ground_geoms"]),
        "robot_capsule_geoms": int(info["robot_capsule_geoms"]),
        "robot_mesh_geoms": int(info["robot_mesh_geoms"]),
        "ground_plane_geoms": int(info["ground_plane_geoms"]),
        "geom_type_counts": dict(info["geom_type_counts"]),
        "ground": info["ground"],
        "feet": info["feet"],
        "geom_condim_set": info["geom_condim_set"],
        "geom_friction_set": info["geom_friction_set"],
        "geom_solref_set": info["geom_solref_set"],
        "geom_solimp_set": info["geom_solimp_set"],
        "geom_margin_set": info["geom_margin_set"],
        "geom_gap_set": info["geom_gap_set"],
        "priority_counts": info["priority_counts"],
        "assertions": info["assertions"],
        "all_assertions_pass": bool(info["all_assertions_pass"]),
        "shared3_fallback": False,
    }
