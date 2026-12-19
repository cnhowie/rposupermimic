# Copyright (c) 2025-2026, The RoboLab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in RPO-AMP direction-mix velocity command.

Enabled only when the environment variable ``RPO_AMP_DIRECTION_MIX=1``.  It extends the
standard Isaac Lab ``UniformVelocityCommand`` by assigning each row a resample-persistent
direction category after the parent samples its full command:

* standard profile (default): 70% normal, 10% backward, 10% strafe, 10% turn;
* ``RPO_AMP_STRAFE_MIX20=1`` profile: 60% normal, 10% backward, 20% strafe, 10% turn
  (the same single uniform draw uses category boundaries [0.60, 0.70, 0.90]);
* normal rows keep the parent command, heading, and 2% standing logic unchanged;
* backward: vx in [-0.50, -0.25], vy=0, wz=0;
* strafe: vx=0, vy in +/-[0.15, 0.50] (50/50 signs, so left/right strafe are each half
  the strafe probability), wz=0;
* turn in place: vx=0, vy=0, wz in +/-[0.40, 1.50] rad/s (50/50 signs).

For the three special categories ``is_heading_env`` and ``is_standing_env`` are cleared so
the parent ``_update_command`` cannot overwrite their wz or zero their command.  The category
and masks persist until the row is resampled (full or partial env reset).
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand

DIRECTION_MIX_ENV_VAR = "RPO_AMP_DIRECTION_MIX"
STRAFE_MIX20_ENV_VAR = "RPO_AMP_STRAFE_MIX20"
DIRECTION_CATEGORY_NAMES = ("normal", "backward", "strafe", "turn_in_place")
CATEGORY_NORMAL = 0
CATEGORY_BACKWARD = 1
CATEGORY_STRAFE = 2
CATEGORY_TURN_IN_PLACE = 3
# Single source of truth: category probabilities in (normal, backward, strafe, turn) order.
DIRECTION_MIX_PROFILES = {
    "standard": (0.70, 0.10, 0.10, 0.10),
    "strafe20": (0.60, 0.10, 0.20, 0.10),
}
CATEGORY_PROBABILITIES = DIRECTION_MIX_PROFILES["standard"]


def direction_mix_enabled() -> bool:
    """Return whether the opt-in direction-mix command is active."""
    return os.environ.get(DIRECTION_MIX_ENV_VAR, "").strip() == "1"


def strafe_mix20_enabled() -> bool:
    """Return whether the strafe-doubling category profile is requested."""
    return os.environ.get(STRAFE_MIX20_ENV_VAR, "").strip() == "1"


def direction_mix_profile() -> str:
    """Return the active category-probability profile name."""
    return "strafe20" if strafe_mix20_enabled() else "standard"


def direction_mix_probabilities() -> tuple[float, float, float, float]:
    """Return the active (normal, backward, strafe, turn) probabilities."""
    return DIRECTION_MIX_PROFILES[direction_mix_profile()]


def direction_mix_thresholds() -> tuple[float, float, float]:
    """Return the one-draw category boundaries derived from the active probabilities."""
    probs = direction_mix_probabilities()
    # Round away binary floating-point noise while keeping the probabilities as the sole source.
    return (
        round(probs[0], 12),
        round(probs[0] + probs[1], 12),
        round(probs[0] + probs[1] + probs[2], 12),
    )


class DirectionMixUniformVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand with persistent direction-mix categories."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.direction_mix_category = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def _env_id_tensor(self, env_ids: Sequence[int] | slice) -> torch.Tensor:
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, dtype=torch.long, device=self.device)[env_ids]
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        return torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)

    def _resample_command(self, env_ids: Sequence[int] | slice):
        # When disabled, this is exactly the parent implementation (same RNG draws/outcomes).
        if not direction_mix_enabled():
            super()._resample_command(env_ids)
            return

        # 1) Parent samples the complete wide command + heading / standing masks.
        super()._resample_command(env_ids)
        ids = self._env_id_tensor(env_ids)
        n = ids.numel()
        if n == 0:
            return

        # 2) Assign resample-persistent direction categories per row using thresholds
        #    derived from the active probability tuple (one uniform draw).
        thresholds = direction_mix_thresholds()
        b_backward_end, b_strafe_end, b_turn_end = thresholds
        r = torch.empty(n, device=self.device).uniform_(0.0, 1.0)
        category = torch.zeros(n, dtype=torch.long, device=self.device)
        category[(r >= b_backward_end) & (r < b_strafe_end)] = CATEGORY_BACKWARD
        category[(r >= b_strafe_end) & (r < b_turn_end)] = CATEGORY_STRAFE
        category[r >= b_turn_end] = CATEGORY_TURN_IN_PLACE
        self.direction_mix_category[ids] = category

        # 3) Backward: (-0.50..-0.25, 0, 0)
        mask = category == CATEGORY_BACKWARD
        if bool(mask.any()):
            sub = ids[mask]
            m = sub.numel()
            vx = torch.empty(m, device=self.device).uniform_(-0.50, -0.25)
            self.vel_command_b[sub, 0] = vx
            self.vel_command_b[sub, 1] = 0.0
            self.vel_command_b[sub, 2] = 0.0

        # 4) Strafe: (0, +/-[0.15, 0.50], 0), signs 50/50
        mask = category == CATEGORY_STRAFE
        if bool(mask.any()):
            sub = ids[mask]
            m = sub.numel()
            mag = torch.empty(m, device=self.device).uniform_(0.15, 0.50)
            sign = torch.where(
                torch.empty(m, device=self.device).uniform_(0.0, 1.0) < 0.5,
                -torch.ones(m, device=self.device),
                torch.ones(m, device=self.device),
            )
            self.vel_command_b[sub, 0] = 0.0
            self.vel_command_b[sub, 1] = sign * mag
            self.vel_command_b[sub, 2] = 0.0

        # 5) Turn in place: (0, 0, +/-[0.40, 1.50]), signs 50/50
        mask = category == CATEGORY_TURN_IN_PLACE
        if bool(mask.any()):
            sub = ids[mask]
            m = sub.numel()
            mag = torch.empty(m, device=self.device).uniform_(0.40, 1.50)
            sign = torch.where(
                torch.empty(m, device=self.device).uniform_(0.0, 1.0) < 0.5,
                -torch.ones(m, device=self.device),
                torch.ones(m, device=self.device),
            )
            self.vel_command_b[sub, 0] = 0.0
            self.vel_command_b[sub, 1] = 0.0
            self.vel_command_b[sub, 2] = sign * mag

        # 6) Special rows must bypass parent heading override and standing zeroing.
        special = ids[category != CATEGORY_NORMAL]
        if special.numel() > 0:
            self.is_heading_env[special] = False
            self.is_standing_env[special] = False
