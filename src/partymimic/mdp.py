"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import terrain
from .kinematics import Kinematics
from .motion import CONTROL_DT, SPARSE5_ERR, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_log, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_err_dim(interface: str = "joint", obs_err: str = "none") -> int:
    """Size of the decoder-only block at the end of the observation (--interface sparse5 / --obs_err kp: MDP.kp_err)."""
    return SPARSE5_ERR if interface == "sparse5" or obs_err == "kp" else 0


def obs_dim(J: int, interface: str = "joint", obs_err: str = "none") -> int:
    return J + J + 3 + 3 + J + 6 + obs_err_dim(interface, obs_err)


def obs_scale(J: int, interface: str = "joint", obs_err: str = "none") -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6),
         torch.ones(obs_err_dim(interface, obs_err)))  # fmt: skip
    )


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact (as in tools/eval_metrics.py)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -5.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""
    wrist_frame: str = "world"
    """--wrist_frame pelvis: the wrist kernels compare wrist poses in the robot's / reference's own pelvis frame, so leg
    and root errors do not count (world: positions against the root-re-anchored reference, as the body kernels)."""
    w_wrist_ori: float = 0.0
    wrist_ori_std: float = 0.3
    """--wrist_ori_kernel: wrist orientation kernel w_wrist_ori exp(-e / wrist_ori_std^2) (e: mean squared angle)."""
    w_rate_ref: float = 0.0
    """--rate_ref: weight (<= 0) of the leg joints' setpoint change beyond the reference's, sum over legs of
    (alpha (a - a_prev) - qd_ref dt)^2 (rad^2): fast motion the reference asks for is not penalized."""
    w_foot: float = 0.0
    foot_w_std: float = 1.5
    foot_v_std: float = 0.3
    """--foot_stance: bounded reward w_foot c_ref exp(-|w_f - w_ref|^2 / foot_w_std^2 - |v_f - v_ref|^2 / foot_v_std^2)
    per foot while the reference foot is down: rocking and slipping against the reference foot's own motion."""
    contact_floor: bool = False
    """--contact_floor: the contact reward's simulated contact indicator against the clip's own foot floor (as the
    reference's), not the fixed CONTACT_Z (the RP1 standing ankle origin sits at 4.2-4.7 cm, LAFAN1 at 6-7 cm)."""


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg()):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.interface = motion.interface  # MotionLib.set_interface before the MDP is built
        self.obs_err = motion.obs_err
        self.obs_dim, self.xi_dim = obs_dim(J, self.interface, self.obs_err), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        if terrain.enabled:
            self.critic_extra += terrain.SCAN_DIM - terrain.XI_DIM
        self.obs_noise = obs_noise(sensing, J, self.interface, self.obs_err).to(dev)
        self.obs_scale = obs_scale(J, self.interface, self.obs_err).to(dev)
        self.wrists = [j for j, i in enumerate(kin.tracked_idx) if "_wrist_" in kin.body_names[i]]
        assert cfg.w_wrist == cfg.w_wrist_ori == 0 or len(self.wrists) == 2, self.wrists
        assert cfg.wrist_frame in ("world", "pelvis"), cfg.wrist_frame
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []
        # --rate_ref: action scale (action units -> rad) and the leg joints, set by the trainer
        self.alpha: torch.Tensor | None = None
        self.legs: list[int] = []

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        o = (q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel)
        if self.interface == "sparse5" or self.obs_err == "kp":
            o += (self.kp_err(R, q - dq0, f),)
        return torch.cat(o, -1)

    def kp_err(self, R, q, f) -> torch.Tensor:
        """--interface sparse5 observation block: wrist / ankle position errors (4 x 3), their so3_log orientation errors
        (4 x 3) and the head orientation error (3) of the robot (forward kinematics of the joint positions q for the
        root attitude R) against reference frame f, each side relative to its own pelvis heading frame."""
        m, kp = self.motion, self.motion.kp[1:]  # head, wrists, ankles
        bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, kp)
        Ht = yaw_mat(m.root_R[f]).transpose(-1, -2).unsqueeze(-3)
        rp = mv3(Ht, m.kp_p[f][..., 1:, :] - m.root_p[f].unsqueeze(-2))
        rR = mm3(Ht, m.kp_R[f][..., 1:, :, :])
        e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
        return torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        mbp, mbR, mbv, mbw = m.bodies(f)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), mbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((mbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        def track(c):
            return (
                torch.exp(-e_pos / c.body_pos_std**2)
                + torch.exp(-e_ori / c.body_ori_std**2)
                + torch.exp(-e_lv / c.body_linvel_std**2)
                + torch.exp(-e_av / c.body_angvel_std**2)
                + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
                + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
            )

        r_track = track(c)
        if c.w_wrist > 0 or c.w_wrist_ori > 0:
            W = self.wrists
            if c.wrist_frame == "pelvis":
                Rt, rRt = R.transpose(-1, -2).unsqueeze(-3), rR.transpose(-1, -2).unsqueeze(-3)
                wp = mv3(Rt, bp[..., W, :] - p.unsqueeze(-2))
                wp_ref = mv3(rRt, mbp[..., W, :] - rp.unsqueeze(-2))
                wR, wR_ref = mm3(Rt, bR[..., W, :, :]), mm3(rRt, mbR[..., W, :, :])
            else:
                wp, wp_ref, wR, wR_ref = bp[..., W, :], ref_bp[..., W, :], bR[..., W, :, :], ref_bR[..., W, :, :]
            if c.w_wrist > 0:
                e_wr = ((wp_ref - wp) ** 2).sum(-1).mean(-1)
                r_track = r_track + c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
            if c.w_wrist_ori > 0:
                e_wo = rot_angle_sq(wR_ref, wR).mean(-1)
                r_track = r_track + c.w_wrist_ori * torch.exp(-e_wo / c.wrist_ori_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if c.w_rate_ref != 0:
            L = self.legs
            e_rate = (self.alpha[L] * (a - a_prev)[..., L] - m.qd[f][..., L] * CONTROL_DT) ** 2
            r = r + c.w_rate_ref * e_rate.sum(-1) * CONTROL_DT
        rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (set by the trainer), else the fixed 4.5 cm
        if c.w_foot > 0:
            e_w = ((bw - mbw)[..., self.feet, :] ** 2).sum(-1) / c.foot_w_std**2
            e_v = ((bv - mbv)[..., self.feet, :] ** 2).sum(-1) / c.foot_v_std**2
            r = r + c.w_foot * (rc[f] * torch.exp(-e_w - e_v)).mean(-1) * CONTROL_DT
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], mbp[..., self.feet, 2]
            if terrain.enabled:  # foot height above the terrain under it
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., self.feet, 0], bp[..., self.feet, 1])
            z_on = m.ref_floor[f] + m.ref_margin if c.contact_floor else CONTACT_Z
            c_sim = torch.sigmoid((z_on - fz) / 0.005)
            c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, terrain.with_scan(S, xi)), -1)
