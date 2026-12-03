"""CPU ONNX-vs-exported-action check for a deploy ONNX.

`tools/export_deploy_onnx.py` writes `<onnx>.check.npz` with the exact graph
inputs and the graph's action. This checks the ONNX Runtime CPU path against
those actions, so a deployment export cannot silently drift from the checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", type=Path)
    ap.add_argument("--check", type=Path, default=None)
    args = ap.parse_args()
    check = args.check or args.onnx.with_suffix(".check.npz")
    z = np.load(check)
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    feeds = {i.name: z[i.name] for i in sess.get_inputs()}
    out = sess.run(None, feeds)[0]
    ref = z["action"]
    err = float(np.max(np.abs(out - ref)))
    print(json.dumps({
        "onnx": str(args.onnx),
        "check": str(check),
        "inputs": [i.name for i in sess.get_inputs()],
        "output_shape": list(out.shape),
        "action_dim": int(out.shape[-1]),
        "max_abs_error": err,
        "ok": err < 1e-5,
    }, indent=1))


if __name__ == "__main__":
    main()
