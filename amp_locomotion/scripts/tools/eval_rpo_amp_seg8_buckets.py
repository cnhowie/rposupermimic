#!/usr/bin/env python3
"""Frozen six-regime/bucket comparison for seg8_full (model_2600 vs model_2800 vs final).

Exact seg3/seg4 eval contract: ENV_SEED=123, NUM_ENVS=128, COMMAND_SEED=20261219,
same regime order/ranges and identical command fingerprints, default wide RPO-AMP env,
1.2 s warm-up discarded + 4.0 s measurement, deterministic actor means.
Adds per-bucket survival/failure counts, especially for high-speed forward buckets.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import robolab.tasks  # noqa: F401
from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.backends.train_rsl_rl import _parse_args
from isaaclab_rl.entrypoints.common import close_env, create_isaaclab_env
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config
from isaaclab.utils.math import quat_apply_inverse

NUM_ENVS = 128
ENV_SEED = 123
COMMAND_SEED = 20261219
WARMUP_STEPS = 60
COLLECT_STEPS = 200
DT = 0.02
REGIMES = [
    ("forward_slow", {"vx": (0.25, 0.95), "vy": (0.0, 0.0), "wz": (0.0, 0.0)}),
    ("forward_fast", {"vx": (1.0, 2.0), "vy": (0.0, 0.0), "wz": (0.0, 0.0)}),
    ("backward", {"vx": (-0.5, -0.25), "vy": (0.0, 0.0), "wz": (0.0, 0.0)}),
    ("strafe", {"vx": (0.0, 0.0), "vy": (-0.5, 0.5), "wz": (0.0, 0.0)}),
    ("turn_in_place", {"vx": (0.0, 0.0), "vy": (0.0, 0.0), "wz": (-1.5, 1.5)}),
    ("stand_still", {"vx": (0.0, 0.0), "vy": (0.0, 0.0), "wz": (0.0, 0.0)}),
]

def _make_commands(regime_idx: int, ranges: dict) -> torch.Tensor:
    g = torch.Generator().manual_seed(COMMAND_SEED + regime_idx)
    out = torch.zeros((NUM_ENVS, 3), dtype=torch.float32)
    for j, key in enumerate(("vx", "vy", "wz")):
        lo, hi = ranges[key]
        if lo == 0.0 and hi == 0.0: out[:, j] = 0.0
        elif lo == hi: out[:, j] = float(lo)
        else: out[:, j] = torch.empty(NUM_ENVS).uniform_(lo, hi, generator=g)
    return out

def _cmd_stats(cmds: np.ndarray) -> dict:
    return {
        "vx_mean": float(cmds[:, 0].mean()), "vx_min": float(cmds[:, 0].min()), "vx_max": float(cmds[:, 0].max()), "vx_std": float(cmds[:, 0].std()),
        "vy_mean": float(cmds[:, 1].mean()), "vy_min": float(cmds[:, 1].min()), "vy_max": float(cmds[:, 1].max()), "vy_std": float(cmds[:, 1].std()),
        "wz_mean": float(cmds[:, 2].mean()), "wz_min": float(cmds[:, 2].min()), "wz_max": float(cmds[:, 2].max()), "wz_std": float(cmds[:, 2].std()),
        "fingerprint_sha256": hashlib.sha256(cmds.astype("<f4").tobytes()).hexdigest(),
    }

def _velocity_metrics(lin: np.ndarray, angz: np.ndarray, cmd: np.ndarray, upright: np.ndarray) -> dict:
    if lin.shape[0] == 0: return {"active_samples": 0}
    cmd_xy = cmd[:, :2]; lin_err = lin - cmd_xy; ang_err = angz - cmd[:, 2]
    err2 = np.square(lin_err).sum(axis=1)
    track_split = np.exp(-err2 / 0.25) * (upright / 0.7)
    return {
        "active_samples": int(lin.shape[0]),
        "cmd_vx_mean": float(cmd[:, 0].mean()), "cmd_vy_mean": float(cmd[:, 1].mean()), "cmd_wz_mean": float(cmd[:, 2].mean()),
        "actual_vx_mean": float(lin[:, 0].mean()), "actual_vx_std": float(lin[:, 0].std()),
        "actual_vy_mean": float(lin[:, 1].mean()), "actual_vy_std": float(lin[:, 1].std()),
        "actual_wz_mean": float(angz.mean()), "actual_wz_std": float(angz.std()),
        "rmse_xy_mps": float(np.sqrt(err2.mean())),
        "mae_xy_mps": float(np.linalg.norm(lin_err, axis=1).mean()),
        "mae_vx_mps": float(np.abs(lin_err[:, 0]).mean()),
        "mae_vy_mps": float(np.abs(lin_err[:, 1]).mean()),
        "rmse_wz_radps": float(np.sqrt(np.square(ang_err).mean())),
        "mae_wz_radps": float(np.abs(ang_err).mean()),
        "actual_speed_xy_mean": float(np.linalg.norm(lin, axis=1).mean()),
        "cmd_speed_xy_mean": float(np.linalg.norm(cmd_xy, axis=1).mean()),
        "track_lin_vel_xy_exp_mean": float(track_split.mean()),
    }

def run_eval(checkpoint: str, label: str, regime_name: str, regime_idx: int, cmd_mat: np.ndarray,
             wrapped, raw, policy, cmd_term) -> dict:
    robot = raw.scene["robot"]
    with torch.no_grad():
        cmd_term.vel_command_b.copy_(torch.as_tensor(cmd_mat, dtype=torch.float32, device=raw.device))
        cmd_term.is_standing_env.fill_(False)
        if hasattr(cmd_term, "is_heading_env"): cmd_term.is_heading_env.fill_(False)
    wrapped.seed(ENV_SEED)
    obs, _ = wrapped.reset()
    if not np.array_equal(cmd_term.command.detach().cpu().numpy(), cmd_mat):
        raise AssertionError(f"{label}/{regime_name}: command mismatch after reset")
    policy.eval()

    diagnostics_enabled = regime_name == "strafe"
    strafe_context = None
    if diagnostics_enabled:
        contact_sensor = raw.scene.sensors["contact_forces"] if hasattr(raw.scene, "sensors") else raw.scene["contact_forces"]
        contact_names = list(contact_sensor.body_names)
        nonfoot_ids = [i for i, n in enumerate(contact_names) if "ankle" not in n.lower()]
        robot_body_names = list(robot.data.body_names)
        left_ankle_idx = robot_body_names.index("left_ankle_roll_link")
        right_ankle_idx = robot_body_names.index("right_ankle_roll_link")
        ankle_sep_rows, nonfoot_contact_rows, nonfoot_force_rows = [], [], []
        nonfoot_idx_t = torch.tensor(nonfoot_ids, dtype=torch.long, device=robot.data.body_pos_w.torch.device)
        strafe_context = {
            "contact_sensor": contact_sensor, "nonfoot_ids": nonfoot_ids,
            "nonfoot_idx_t": nonfoot_idx_t, "left_ankle_idx": left_ankle_idx,
            "right_ankle_idx": right_ankle_idx, "ankle_sep_rows": ankle_sep_rows,
            "nonfoot_contact_rows": nonfoot_contact_rows, "nonfoot_force_rows": nonfoot_force_rows,
        }

    # Environment-level bucket membership (for survival/failure counts by bucket).
    env_bucket_masks = {}
    if regime_name == "forward_fast":
        env_bucket_masks = {
            "vx_1.0_1.5": cmd_mat[:, 0] < 1.5,
            "vx_1.5_2.0": cmd_mat[:, 0] >= 1.5,
        }
    elif regime_name == "strafe":
        env_bucket_masks = {"vy_positive": cmd_mat[:, 1] > 0.0, "vy_negative": cmd_mat[:, 1] < 0.0}
    elif regime_name == "turn_in_place":
        env_bucket_masks = {"wz_positive": cmd_mat[:, 2] > 0.0, "wz_negative": cmd_mat[:, 2] < 0.0}

    warmup_done_events = 0
    with torch.inference_mode():
        for _ in range(WARMUP_STEPS):
            obs, rew, dones, extras = wrapped.step(policy(obs))
            warmup_done_events += int(dones.detach().cpu().reshape(-1).bool().sum().item())

    survived = torch.ones(NUM_ENVS, dtype=torch.bool)
    lin_rows, angz_rows, cmd_rows, upright_rows, q_rows, qd_rows = [], [], [], [], [], []
    survival_curve = []
    tm = raw.termination_manager; term_names = list(tm._term_names)
    first_fail_counts = {n: 0 for n in term_names}; event_fail_counts = {n: 0 for n in term_names}
    bucket_first_fail = {bn: {n: 0 for n in term_names} for bn in env_bucket_masks}
    unclassified_events = 0; failure_events = 0
    with torch.inference_mode():
        for step in range(COLLECT_STEPS):
            mask = survived.cpu()
            if bool(mask.any()):
                lin = robot.data.root_lin_vel_b.torch[:, :2].detach().cpu().float()
                angz = robot.data.root_ang_vel_b.torch[:, 2].detach().cpu().float()
                gz = robot.data.projected_gravity_b.torch[:, 2].detach().cpu().float()
                q = robot.data.joint_pos.torch.detach().cpu().float()
                qd = robot.data.joint_vel.torch.detach().cpu().float()
                cmd = cmd_term.command[:, :3].detach().cpu().float()
                lin_rows.append(lin[mask].numpy()); angz_rows.append(angz[mask].numpy())
                cmd_rows.append(cmd[mask].numpy()); upright_rows.append(torch.clamp(-gz[mask], 0.0, 0.7).numpy())
                q_rows.append(q[mask].numpy()); qd_rows.append(qd[mask].numpy())
                if diagnostics_enabled:
                    dev = robot.data.root_pos_w.torch.device
                    device_mask = survived.to(dev)
                    root_pos = robot.data.root_pos_w.torch[device_mask]
                    body_pos = robot.data.body_pos_w.torch[device_mask][:, [left_ankle_idx, right_ankle_idx], :]
                    root_quat = robot.data.root_quat_w.torch[device_mask]
                    rel = body_pos - root_pos[:, None, :]
                    q_expand = root_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
                    rel_b = quat_apply_inverse(q_expand, rel.reshape(-1, 3)).reshape(-1, 2, 3)
                    # Signed left-minus-right ankle y in robot base frame.
                    sep = rel_b[:, 0, 1] - rel_b[:, 1, 1]
                    ankle_sep_rows.append(sep.detach().cpu().float().numpy())
                    forces_hist = contact_sensor.data.net_forces_w_history.torch[device_mask]
                    nf_forces = forces_hist[:, :, nonfoot_idx_t, :].norm(dim=-1).amax(dim=(1, 2))
                    nonfoot_contact_rows.append((nf_forces > 1.0).detach().cpu().float().numpy())
                    nonfoot_force_rows.append(nf_forces.detach().cpu().float().numpy())
            obs, rew, dones, extras = wrapped.step(policy(obs))
            done = dones.detach().cpu().reshape(-1).bool()
            if bool(done.any()):
                failure_events += int(done.sum().item())
                first_done = done & survived
                td = getattr(tm, "_term_dones", None)
                if td is not None:
                    tdc = td.detach().cpu().bool()
                    if tdc.shape[0] == NUM_ENVS and tdc.shape[1] == len(term_names):
                        unclassified_events += int((~tdc[done].any(dim=1)).sum().item())
                        for j, name in enumerate(term_names):
                            event_fail_counts[name] += int(tdc[done, j].sum().item())
                            first_fail_counts[name] += int(tdc[first_done, j].sum().item())
                            for bn, bm in env_bucket_masks.items():
                                bucket_first_fail[bn][name] += int(tdc[first_done & bm, j].sum().item())
                    else: unclassified_events += int(done.sum().item())
                else: unclassified_events += int(done.sum().item())
            survived &= ~done
            survival_curve.append(int(survived.sum().item()))

    lin = np.concatenate(lin_rows, axis=0).astype(np.float64)
    angz = np.concatenate(angz_rows, axis=0).astype(np.float64)
    cmd = np.concatenate(cmd_rows, axis=0).astype(np.float64)
    upright = np.concatenate(upright_rows, axis=0).astype(np.float64)
    q = np.concatenate(q_rows, axis=0).astype(np.float64)
    qd = np.concatenate(qd_rows, axis=0).astype(np.float64)
    overall = _velocity_metrics(lin, angz, cmd, upright)

    sample_bucket_masks = {}
    if regime_name == "forward_fast":
        sample_bucket_masks = {"vx_1.0_1.5": (cmd[:, 0] >= 1.0) & (cmd[:, 0] < 1.5),
                               "vx_1.5_2.0": (cmd[:, 0] >= 1.5) & (cmd[:, 0] <= 2.0)}
    elif regime_name == "strafe":
        sample_bucket_masks = {"vy_positive": cmd[:, 1] > 0.0, "vy_negative": cmd[:, 1] < 0.0}
    elif regime_name == "turn_in_place":
        sample_bucket_masks = {"wz_positive": cmd[:, 2] > 0.0, "wz_negative": cmd[:, 2] < 0.0}
    buckets = {}
    survived_np = survived.cpu().numpy()
    for bname, bmask in sample_bucket_masks.items():
        bv = _velocity_metrics(lin[bmask], angz[bmask], cmd[bmask], upright[bmask])
        env_mask = np.asarray(env_bucket_masks[bname], dtype=bool)
        env_count = int(env_mask.sum())
        failed_envs = int(((~survived_np) & env_mask).sum())
        bv.update({
            "env_count": env_count, "failed_envs": failed_envs, "survived_envs": env_count - failed_envs,
            "survival_rate_4s": float((env_count - failed_envs) / env_count) if env_count else None,
            "first_failure_type_counts": bucket_first_fail[bname],
        })
        buckets[bname] = bv

    strafe_diagnostics = None
    if diagnostics_enabled and strafe_context is not None and strafe_context["ankle_sep_rows"]:
        sep_all = np.concatenate(strafe_context["ankle_sep_rows"]).astype(np.float64)
        nf_all = np.concatenate(strafe_context["nonfoot_contact_rows"]).astype(np.float64)
        nf_force_all = np.concatenate(strafe_context["nonfoot_force_rows"]).astype(np.float64)
        qs = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
        def _sep_stats(m):
            if not bool(m.any()):
                return {"sample_count": 0}
            x = sep_all[m]; f = nf_force_all[m]; c = nf_all[m]
            return {
                "sample_count": int(x.size),
                "ankle_y_separation_m": {
                    "mean": float(x.mean()), "std": float(x.std()),
                    "quantiles": {str(q): float(np.quantile(x, q)) for q in qs},
                },
                "nonfoot_contact_rate": float(c.mean()),
                "nonfoot_contact_samples": int(c.sum()),
                "nonfoot_max_force_N_quantiles": {str(q): float(np.quantile(f, q)) for q in qs},
            }
        def _cmd_vy_stats(m):
            if not bool(m.any()):
                return {"sample_count": 0}
            x_lin = lin[m]; x_cmd = cmd[m]; err = x_lin - x_cmd[:, :2]
            return {
                "sample_count": int(x_lin.shape[0]),
                "cmd_vy_mean": float(x_cmd[:, 1].mean()),
                "cmd_abs_vy_mean": float(np.abs(x_cmd[:, 1]).mean()),
                "actual_vy_mean": float(x_lin[:, 1].mean()),
                "actual_vy_std": float(x_lin[:, 1].std()),
                "actual_vx_mean": float(x_lin[:, 0].mean()),
                "rmse_xy": float(np.sqrt(np.square(err).sum(axis=1).mean())),
                "mae_vy": float(np.abs(err[:, 1]).mean()),
            }
        abs_vy = np.abs(cmd[:, 1])
        mag_masks = {
            "abs_vy_lt_0.15": abs_vy < 0.15,
            "abs_vy_0.15_0.30": (abs_vy >= 0.15) & (abs_vy < 0.30),
            "abs_vy_0.30_0.50": (abs_vy >= 0.30) & (abs_vy <= 0.50),
        }
        vy_mag_buckets = {}
        for bname, bm in mag_masks.items():
            vy_mag_buckets[bname] = {
                "all": _cmd_vy_stats(bm),
                "vy_positive": _cmd_vy_stats(bm & (cmd[:, 1] > 0.0)),
                "vy_negative": _cmd_vy_stats(bm & (cmd[:, 1] < 0.0)),
            }
        strafe_diagnostics = {
            "definition": {
                "ankle_y_separation": "signed left_ankle_roll_link y minus right_ankle_roll_link y in robot base frame (meters)",
                "nonfoot_contact": "max net-force norm over non-ankle contact_sensor bodies and 3-frame history > 1.0 N",
            },
            "overall": _sep_stats(np.ones_like(nf_all, dtype=bool)),
            "vy_positive": _sep_stats(cmd[:, 1] > 0.0),
            "vy_negative": _sep_stats(cmd[:, 1] < 0.0),
            "vy_cmd_magnitude_buckets": vy_mag_buckets,
            "sensor_body_names": list(strafe_context["contact_sensor"].body_names),
            "nonfoot_body_names": [strafe_context["contact_sensor"].body_names[i] for i in strafe_context["nonfoot_ids"]],
        }

    return {
        "checkpoint": checkpoint, "regime": regime_name, "commands": _cmd_stats(cmd_mat),
        "buckets": buckets, "strafe_diagnostics": strafe_diagnostics,
        "warmup_done_events": warmup_done_events,
        "survival": {
            "survival_rate_4s": float(survived.float().mean().item()),
            "survived_out_of_128": int(survived.sum().item()),
            "unique_failed_envs": int((~survived).sum().item()), "failure_events": failure_events,
            "first_failure_type_counts": first_fail_counts, "failure_event_type_counts": event_fail_counts,
            "unclassified_failure_events": unclassified_events,
            "survival_curve_every_10_steps": [survival_curve[i] for i in range(9, len(survival_curve), 10)],
        },
        "velocity": overall,
        "q_global": {"mean": float(q.mean()), "std": float(q.std()), "finite": bool(np.isfinite(q).all())},
        "qd_global": {"mean": float(qd.mean()), "std": float(qd.std()), "finite": bool(np.isfinite(qd).all())},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-checkpoint", required=True)
    ap.add_argument("--mid-checkpoint", required=True)
    ap.add_argument("--final-checkpoint", required=True)
    ap.add_argument("--out-json", type=Path, default=Path("logs/rsl_rl/rpo_amp_v1/eval_seg8_full_compare.json"))
    args = ap.parse_args()
    for _v in ("RPO_AMP_WALK_AB", "RPO_AMP_DIRECTION_MIX", "RPO_AMP_DIR_TRACK_TIGHT", "RPO_AMP_STRAFE_MIX20"):
        os.environ.pop(_v, None)
    task_args = ["--task", "RPO-AMP", "--agent", "rsl_rl_cfg_entry_point", "--num_envs", str(NUM_ENVS),
                 "--device", "cuda:0", "--frontend", "torch", "--seed", str(ENV_SEED)]
    args_cli = _parse_args(task_args)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    env_cfg.scene.num_envs = NUM_ENVS; env_cfg.sim.device = args_cli.device; env_cfg.seed = ENV_SEED
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.episode_length_s = 20.0
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    agent_cfg.device = args_cli.device

    checkpoints = [("model_2600", str(Path(args.baseline_checkpoint).resolve())),
                   ("seg8_2800", str(Path(args.mid_checkpoint).resolve())),
                   ("seg8_final", str(Path(args.final_checkpoint).resolve()))]
    for _, p in checkpoints:
        if not Path(p).is_file(): raise FileNotFoundError(p)
    command_mats = [(name, ranges, _make_commands(i, ranges).numpy()) for i, (name, ranges) in enumerate(REGIMES)]
    command_stats = {name: _cmd_stats(mat) for name, ranges, mat in command_mats}
    prev_compare = Path("logs/rsl_rl/rpo_amp_v1/eval_seg7_full_compare.json")
    fingerprints_match_prev = None
    if prev_compare.is_file():
        old = json.load(open(prev_compare))["meta"]["commands"]
        fingerprints_match_prev = all(old[name]["fingerprint_sha256"] == command_stats[name]["fingerprint_sha256"]
                                      for name, _, _ in command_mats)
    if fingerprints_match_prev is False:
        raise AssertionError("command fingerprints differ from seg7_full eval")

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(wrapped, agent_cfg, log_dir=None)
        cmd_term = raw.command_manager.get_term("base_velocity")
        cmd_term._resample_command = lambda env_ids: None
        results = {}
        for ckpt_label, ckpt in checkpoints:
            runner.load(ckpt, load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False, "amp": False},
                        map_location=args_cli.device)
            policy = runner.get_inference_policy(device=args_cli.device)
            results[ckpt_label] = {}
            for idx, (regime_name, ranges, cmd_mat) in enumerate(command_mats):
                res = run_eval(ckpt, ckpt_label, regime_name, idx, cmd_mat, wrapped, raw, policy, cmd_term)
                results[ckpt_label][regime_name] = res
                btxt = " ".join(f"{bn}:actvx={bv.get('actual_vx_mean', 0):+.3f},actvy={bv.get('actual_vy_mean', 0):+.3f},"
                                f"actwz={bv.get('actual_wz_mean', 0):+.3f},rmse_xy={bv.get('rmse_xy_mps', 0):.4f},"
                                f"rmse_wz={bv.get('rmse_wz_radps', 0):.4f},surv={bv.get('survived_envs')}/{bv.get('env_count')},"
                                f"fail={bv.get('failed_envs')}"
                                for bn, bv in res["buckets"].items())
                print(f"EVAL_DONE {ckpt_label} {regime_name} survival={res['survival']['survival_rate_4s']:.4f} "
                      f"fails={res['survival']['unique_failed_envs']} {res['survival']['first_failure_type_counts']} "
                      f"rmse_xy={res['velocity']['rmse_xy_mps']:.4f} rmse_wz={res['velocity']['rmse_wz_radps']:.4f}"
                      + (f" | {btxt}" if btxt else ""), flush=True)

    total_tests = NUM_ENVS * len(REGIMES)

    def _ratio(actual, cmd):
        if abs(float(cmd)) < 1e-9:
            return None
        return float(actual) / float(cmd)

    per_model = {}
    for label, _ in checkpoints:
        slow = results[label]["forward_slow"]
        ff = results[label]["forward_fast"]
        b10 = ff["buckets"]["vx_1.0_1.5"]
        b15 = ff["buckets"]["vx_1.5_2.0"]
        st = results[label]["stand_still"]
        back = results[label]["backward"]
        strf = results[label]["strafe"]
        turn = results[label]["turn_in_place"]
        sp = strf["buckets"]["vy_positive"]
        sn = strf["buckets"]["vy_negative"]
        tp = turn["buckets"]["wz_positive"]
        tn = turn["buckets"]["wz_negative"]
        survived_total = int(sum(results[label][r]["survival"]["survived_out_of_128"] for r, _ in REGIMES))

        strafe_pos_ratio = _ratio(sp.get("actual_vy_mean", 0.0), sp.get("cmd_vy_mean", 0.0))
        strafe_neg_ratio = _ratio(sn.get("actual_vy_mean", 0.0), sn.get("cmd_vy_mean", 0.0))
        turn_pos_ratio = _ratio(tp.get("actual_wz_mean", 0.0), tp.get("cmd_wz_mean", 0.0))
        turn_neg_ratio = _ratio(tn.get("actual_wz_mean", 0.0), tn.get("cmd_wz_mean", 0.0))

        strafe_pos_actual = float(sp.get("actual_vy_mean", 0.0))
        strafe_neg_actual = float(sn.get("actual_vy_mean", 0.0))
        strafe_pos_ratio_ok = strafe_pos_ratio is not None and strafe_pos_ratio >= 0.60
        strafe_neg_ratio_ok = strafe_neg_ratio is not None and strafe_neg_ratio >= 0.60
        strafe_pos_abs_ok = strafe_pos_actual >= 0.1408
        strafe_neg_abs_ok = strafe_neg_actual <= -0.1437
        checks = {
            "all_six_survival_768": survived_total == total_tests,
            "forward_slow_survival_128": slow["survival"]["survived_out_of_128"] == 128,
            "forward_slow_rmse_xy_le_0.12": slow["velocity"]["rmse_xy_mps"] <= 0.12,
            "forward_fast_1.0_1.5_rmse_xy_le_0.13": b10["rmse_xy_mps"] <= 0.13,
            "forward_fast_1.5_2.0_rmse_xy_le_0.18": b15["rmse_xy_mps"] <= 0.18,
            "stand_still_rmse_xy_le_0.04": st["velocity"]["rmse_xy_mps"] <= 0.04,
            "stand_still_rmse_wz_le_0.03": st["velocity"]["rmse_wz_radps"] <= 0.03,
            "backward_actual_vx_le_neg0.23": back["velocity"]["actual_vx_mean"] <= -0.23,
            "backward_rmse_xy_le_0.20": back["velocity"]["rmse_xy_mps"] <= 0.20,
            "strafe_positive_same_sign_ge_60pct": bool(strafe_pos_ratio_ok and strafe_pos_abs_ok and strafe_pos_actual > 0.0),
            "strafe_negative_same_sign_ge_60pct": bool(strafe_neg_ratio_ok and strafe_neg_abs_ok and strafe_neg_actual < 0.0),
            "strafe_rmse_xy_le_0.18": strf["velocity"]["rmse_xy_mps"] <= 0.18,
            "turn_positive_same_sign_ge_60pct": turn_pos_ratio is not None and turn_pos_ratio >= 0.60,
            "turn_negative_same_sign_ge_60pct": turn_neg_ratio is not None and turn_neg_ratio >= 0.60,
            "turn_rmse_wz_le_0.45": turn["velocity"]["rmse_wz_radps"] <= 0.45,
        }
        per_model[label] = {
            "total_survived_out_of_768": survived_total,
            "forward_slow_actual_vx": slow["velocity"]["actual_vx_mean"],
            "forward_slow_rmse_xy": slow["velocity"]["rmse_xy_mps"],
            "forward_fast_1.0_1.5_actual_vx": b10["actual_vx_mean"],
            "forward_fast_1.0_1.5_rmse_xy": b10["rmse_xy_mps"],
            "forward_fast_1.5_2.0_actual_vx": b15["actual_vx_mean"],
            "forward_fast_1.5_2.0_rmse_xy": b15["rmse_xy_mps"],
            "forward_fast_1.5_2.0_survived": b15.get("survived_envs"),
            "forward_fast_1.5_2.0_env_count": b15.get("env_count"),
            "stand_rmse_xy": st["velocity"]["rmse_xy_mps"],
            "stand_rmse_wz": st["velocity"]["rmse_wz_radps"],
            "backward_actual_vx": back["velocity"]["actual_vx_mean"],
            "backward_cmd_vx_mean": back["velocity"]["cmd_vx_mean"],
            "backward_rmse_xy": back["velocity"]["rmse_xy_mps"],
            "strafe_positive_cmd_vy": sp.get("cmd_vy_mean"),
            "strafe_positive_actual_vy": sp.get("actual_vy_mean"),
            "strafe_positive_ratio": strafe_pos_ratio,
            "strafe_positive_required_actual_vy_min": 0.1408,
            "strafe_positive_ratio_ge_60pct": strafe_pos_ratio_ok,
            "strafe_positive_abs_ge_0.1408": strafe_pos_abs_ok,
            "strafe_negative_cmd_vy": sn.get("cmd_vy_mean"),
            "strafe_negative_actual_vy": sn.get("actual_vy_mean"),
            "strafe_negative_ratio": strafe_neg_ratio,
            "strafe_negative_required_actual_vy_max": -0.1437,
            "strafe_negative_ratio_ge_60pct": strafe_neg_ratio_ok,
            "strafe_negative_abs_le_neg0.1437": strafe_neg_abs_ok,
            "strafe_rmse_xy": strf["velocity"]["rmse_xy_mps"],
            "turn_positive_cmd_wz": tp.get("cmd_wz_mean"),
            "turn_positive_actual_wz": tp.get("actual_wz_mean"),
            "turn_positive_ratio": turn_pos_ratio,
            "turn_negative_cmd_wz": tn.get("cmd_wz_mean"),
            "turn_negative_actual_wz": tn.get("actual_wz_mean"),
            "turn_negative_ratio": turn_neg_ratio,
            "turn_rmse_wz": turn["velocity"]["rmse_wz_radps"],
            "checks": checks,
            "all_delivery_checks_ok": all(bool(v) for v in checks.values()),
        }
    criteria = {
        "delivery_thresholds": {
            "all_six_survival": "768/768",
            "forward_slow_rmse_xy_mps": "<= 0.12",
            "forward_fast_1.0_1.5_rmse_xy_mps": "<= 0.13",
            "forward_fast_1.5_2.0_rmse_xy_mps": "<= 0.18",
            "stand_rmse_xy_mps": "<= 0.04",
            "stand_rmse_wz_radps": "<= 0.03",
            "backward_actual_vx": "<= -0.23 m/s",
            "backward_rmse_xy_mps": "<= 0.20",
            "strafe": "positive actual vy >= +0.1408 m/s and negative <= -0.1437 m/s (same sign, each >= 60% of commanded mean), RMSE_xy <= 0.18",
            "turn": "positive and negative wz same sign as command, each >= 60% of commanded mean, RMSE_wz <= 0.45",
        },
        "per_model": per_model,
    }
    payload = {
        "meta": {
            "description": "Seg8 six-regime/bucket frozen comparison with strafe magnitude buckets and ankle/contact diagnostics",
            "checkpoints": dict(checkpoints),
            "regimes": {name: {k: list(v) for k, v in ranges.items()} for name, ranges in REGIMES},
            "commands": command_stats, "command_fingerprints_match_prev": fingerprints_match_prev,
            "num_envs": NUM_ENVS, "env_seed": ENV_SEED, "command_seed": COMMAND_SEED,
            "warmup_steps": WARMUP_STEPS, "warmup_s": WARMUP_STEPS * DT,
            "collect_steps": COLLECT_STEPS, "collect_s": COLLECT_STEPS * DT,
            "deterministic_actions": True, "observation_corruption": False,
            "env_default_rpo_amp": True, "rpo_amp_walk_ab_env": "unset",
        },
        "criteria": criteria, "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE " + str(args.out_json), flush=True)

if __name__ == "__main__":
    main()
