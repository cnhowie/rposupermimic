"""RoboParty RPO (23-DoF) as PartyMimic models it.

RPO is the smaller RoboParty humanoid: 12 leg joints, one torso joint and 10 arm
joints (3 shoulder + 2 elbow per side, no wrist). The MJCF is a standalone copy of
``rpo_description/mjcf/rpo.xml`` with the Stage-3 URDF-style leg boxes baked in
(see ``assets/rpo_box.xml``); the ground, the original actuators and the actuator
sensors are removed so the terrain, the EntityCfg actuators and the tracker own them.

Actuators are the project-validated delayed PD groups (no DC speed envelope, unlike
RP1): effort limits 120 N*m legs / 27 N*m ankles+arms, armature 0.01, 0-2 physics
step command delay. The action scale is the validated uniform 0.25.
"""

from __future__ import annotations

import os
import re

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.dr import DomainRandCfg
from partymimic.motion import load_npz
from partymimic.robot import RobotSpec

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_DEFAULT_MJCF_PATH = os.path.abspath(os.path.join(ASSETS, "rpo_box.xml"))
_ENV_MJCF_PATH = os.environ.get("PARTYMIMIC_RPO_XML")


def _resolve_mjcf_path() -> str:
    """Explicit RPO MJCF selection: PARTYMIMIC_RPO_XML (absolute, cwd-relative or assets filename); default rpo_box.xml."""
    if not _ENV_MJCF_PATH:
        return _DEFAULT_MJCF_PATH
    raw = os.path.expanduser(_ENV_MJCF_PATH)
    if os.path.isabs(raw) or os.path.exists(raw):
        cand = os.path.abspath(raw)
    else:
        cand = os.path.abspath(os.path.join(ASSETS, raw))
    if not os.path.isfile(cand):
        raise FileNotFoundError(f"PARTYMIMIC_RPO_XML not found: {_ENV_MJCF_PATH!r} (resolved {cand})")
    return cand


MJCF_PATH = _resolve_mjcf_path()
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MOTION_DIR = os.path.join(REPO, "motions_rpo")

# (joint regex, stiffness, damping, effort limit, armature, delay min, delay max)
ACTUATORS = (
    (r".*_thigh_(yaw|roll|pitch)_joint", 100.0, 3.3, 120.0, 0.01, 0, 0),
    (r".*_knee_joint|torso_joint", 150.0, 5.0, 120.0, 0.01, 0, 0),
    (r".*_ankle_(pitch|roll)_joint|.*_arm_(pitch|roll|yaw)_joint", 40.0, 2.0, 27.0, 0.01, 0, 0),
    (r".*_elbow_pitch_joint", 30.0, 1.5, 27.0, 0.01, 0, 0),
    (r".*_elbow_yaw_joint", 20.0, 1.0, 27.0, 0.01, 0, 0),
)

TRACKED_BODIES = (
    "base_link",
    "left_thigh_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_thigh_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_arm_roll_link", "left_elbow_pitch_link", "left_elbow_yaw_link",
    "right_arm_roll_link", "right_elbow_pitch_link", "right_elbow_yaw_link",
)  # fmt: skip

DEFAULT_JOINT_POS = {
    ".*_thigh_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_arm_pitch_joint": 0.18,
    "left_arm_roll_joint": 0.06,
    "right_arm_roll_joint": -0.06,
    ".*_elbow_pitch_joint": 0.78,
}

ACTION_SCALE = 0.25


def actuator_of(joint: str) -> tuple[float, float, float, float, int, int]:
    for pat, *vals in ACTUATORS:
        if re.fullmatch(pat, joint):
            return tuple(vals)
    raise KeyError(joint)


def _model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(MJCF_PATH)


def _joint_names(m: mujoco.MjModel) -> tuple[str, ...]:
    return tuple(
        m.joint(i).name
        for i in range(m.njnt)
        if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    )


def mirror_signs(m: mujoco.MjModel, names: tuple[str, ...]) -> tuple[float, ...]:
    """Mirroring the world y axis maps joint j to ``q_k = s * q_j`` (see rp1_constants)."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    axis = {m.joint(i).name: d.xaxis[i].copy() for i in range(m.njnt)}
    mirror = np.diag([1.0, -1.0, 1.0])
    signs = []
    for name in names:
        partner = (
            name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        )
        a, b = mirror @ axis[name], axis[partner]
        if np.allclose(b, -a, atol=1e-6):
            signs.append(1.0)
        elif np.allclose(b, a, atol=1e-6):
            signs.append(-1.0)
        else:
            raise ValueError(f"{name} / {partner}: axes are not mirror images")
    return tuple(signs)


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(MJCF_PATH)


def get_robot_cfg() -> EntityCfg:
    acts = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(pat,),
            stiffness=kp,
            damping=kd,
            effort_limit=eff,
            armature=arm,
            delay_min_lag=lag_min,
            delay_max_lag=lag_max,
        )
        for pat, kp, kd, eff, arm, lag_min, lag_max in ACTUATORS
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.75),
            joint_pos=DEFAULT_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=acts, soft_joint_pos_limit_factor=0.9
        ),
    )


_M = _model()
JOINT_NAMES = _joint_names(_M)
assert len(JOINT_NAMES) == 23, JOINT_NAMES
for _name in TRACKED_BODIES:
    _M.body(_name)

_TORSO_MASS = float(_M.body("torso_link").mass[0])
_CONTACT_GEOMS = r".*(?:_collision_\d+|_urdf_box)"
SIM2REAL_DR = DomainRandCfg(
    friction_range=(0.4, 1.2),
    friction_geoms=_CONTACT_GEOMS,
    joint_offset={".*": 0.01},
    com_mass_range=(1.0 - 1.0 / _TORSO_MASS, 1.0 + 1.0 / _TORSO_MASS),
    link_mass_range=(0.9, 1.1),
    pd_gain_scale=((tuple(range(len(ACTUATORS))), (0.9, 1.1), (0.9, 1.1)),),
    armature_range=(0.8, 1.2),
    damping_range=(0.8, 1.2),
    solref_geoms=_CONTACT_GEOMS,
    solref_timeconst=(0.015, 0.025),
    solref_dampratio=(0.9, 1.1),
    static=True,
    push_interval_s=(10.0, 15.0),
    push_velocity=(0.3, 0.3, 0.0, 0.12, 0.12, 0.2),
)

SPEC = RobotSpec(
    name="rpo",
    mjcf_path=MJCF_PATH,
    joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={n: ACTION_SCALE for n in JOINT_NAMES},
    com_body="torso_link",
    com_range=((-0.025, 0.025), (-0.025, 0.025), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg,
    motion_dir=MOTION_DIR,
    motion_glob="*.npz",
    load_motion=load_npz,
    njmax=768,
    nconmax=64,
    mirror_sign=mirror_signs(_M, JOINT_NAMES),
    dr=SIM2REAL_DR,
)
