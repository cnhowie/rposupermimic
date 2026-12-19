#!/usr/bin/env python3
"""Export the deterministic RPO-AMP actor from a checkpoint to policy.onnx and verify on CPU.

The actor is an MLP over the 3-history policy observation (234-D for RPO-AMP) with a 23-D
action output. The exported graph includes the empirical observation normalizer and ELU layers.
CPU verification compares Torch vs ONNX (onnx.reference.ReferenceEvaluator) on 256 fixed random
policy observations and reports the max absolute error across all 23 action dimensions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from rsl_rl.modules.normalization import EmpiricalNormalization


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ExportActor(torch.nn.Module):
    def __init__(self, state: dict, obs_dim: int, hidden_dims: list[int], output_dim: int):
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(obs_dim)
        self.obs_normalizer.load_state_dict(
            {k.removeprefix("obs_normalizer."): v for k, v in state.items() if k.startswith("obs_normalizer.")}
        )
        layers = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers += [torch.nn.Linear(in_dim, h), torch.nn.ELU()]
            in_dim = h
        layers.append(torch.nn.Linear(in_dim, output_dim))
        self.mlp = torch.nn.Sequential(*layers)
        self.mlp.load_state_dict({k.removeprefix("mlp."): v for k, v in state.items() if k.startswith("mlp.")})

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, mod, in_dim):
        super().__init__()
        self.mod = mod
        self.input_size = in_dim

    def forward(self, x):
        return self.mod(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--validation-json", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=256)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = ckpt["actor_state_dict"]
    obs_dim = int(actor["mlp.0.weight"].shape[1])
    output_dim = int(actor["mlp.6.weight"].shape[0])
    hidden_dims = [int(actor[f"mlp.{i}.weight"].shape[0]) for i in (0, 2, 4)]
    if output_dim != 23:
        raise AssertionError(f"Expected 23-D action output, got {output_dim}")
    model = ExportActor(actor, obs_dim, hidden_dims, output_dim).eval()
    reconstructed = {
        f"obs_normalizer.{k}": v for k, v in model.obs_normalizer.state_dict().items()
    } | {f"mlp.{k}": v for k, v in model.mlp.state_dict().items()}
    for key, value in actor.items():
        if key.startswith("distribution."):
            # The stochastic std parameter is intentionally not part of deterministic export.
            continue
        if key not in reconstructed or not torch.equal(reconstructed[key], value):
            raise AssertionError(f"Reconstructed actor state differs at {key}")

    wrapper = _OnnxWrapper(model, obs_dim).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, obs_dim),),
        str(args.output),
        export_params=True,
        opset_version=18,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    )
    onnx.checker.check_model(str(args.output))
    ref = ReferenceEvaluator(str(args.output))
    rng = np.random.default_rng(20261219)
    x = rng.normal(size=(args.samples, obs_dim)).astype(np.float32)
    with torch.no_grad():
        y_torch = model(torch.from_numpy(x)).numpy()
    y_onnx = ref.run(None, {"obs": x})[0]
    diff = np.abs(y_torch - y_onnx)
    out = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "onnx": str(args.output.resolve()),
        "input_name": "obs",
        "output_name": "actions",
        "input_dim": obs_dim,
        "output_dim": output_dim,
        "hidden_dims": hidden_dims,
        "activation": "elu",
        "obs_normalizer": "EmpiricalNormalization (eps=0.01, checkpoint state)",
        "verification": {
            "device": "cpu",
            "samples": int(args.samples),
            "input_seed": 20261219,
            "torch_shape": list(y_torch.shape),
            "onnx_shape": list(y_onnx.shape),
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
            "max_abs_error_le_1e-5": bool(float(diff.max()) <= 1e-5),
            "allclose_atol_1e-4": bool(np.allclose(y_torch, y_onnx, atol=1e-4, rtol=1e-4)),
            "output_23d_finite": bool(np.isfinite(y_onnx).all()),
        },
        "onnx_bytes": int(args.output.stat().st_size),
        "onnx_sha256": _sha256(args.output),
        "checkpoint_sha256": _sha256(Path(args.checkpoint)),
    }
    args.validation_json.parent.mkdir(parents=True, exist_ok=True)
    args.validation_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
