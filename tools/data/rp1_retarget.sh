#!/bin/bash
# G1 -> RP1 retarget with human-humanoid-tools' robot-to-robot IK (R2R), as for the RP1 library and test sets.
# Set TARGET_ROBOT=rpo to use the RPO preset and HHT_GPU_BATCH=4 to batch Newton IK on one GPU.
#   HHT=<human-humanoid-tools checkout> tools/data/rp1_retarget.sh <G1 CSV dir> <out dir> [source fps, default 50]
# Input: tools/data/rp1_data.py g1csv (50 Hz) or md_in (120 Hz) output; its shard_* subdirectories are retargeted one
# after another into <out dir>/shard_* (run several copies on separate input dirs to use more GPUs). Robot presets:
# assets/hhtools_robots (G1 source, RP1 target with the zero-pose calibration), meshes from tools/download_data.sh.
# Resumable: a rerun skips finished clips (a Newton crash kills the worker, so each shard is retried).
set -u
IN=$(realpath "${1:?G1 CSV dir}"); OUT=$(realpath -m "${2:?out dir}"); SFPS=${3:-50}
HHT=$(realpath "${HHT:?set HHT to a checkout of github.com/Roboparty/human-humanoid-tools}")
cd "$(dirname "$0")/../.."
PY=${HHT_PYTHON:-$HHT/.venv/bin/python}
R=$PWD/data/hhtools_robots
TARGET=${TARGET_ROBOT:-rp1}
GPU_BATCH=${HHT_GPU_BATCH:-1}
case "$TARGET" in
  rp1) TARGET_MESHES="$PWD/data/rp1_28dof_mjlab/meshes" ;;
  rpo) TARGET_MESHES="$PWD/src/partymimic/rpo/assets/meshes" ;;
  *) echo "Unsupported target: $TARGET" >&2; exit 2 ;;
esac
for r in g1 "$TARGET"; do
  mkdir -p "$R/$r" &&
    cp "assets/hhtools_robots/$r/"*.{urdf,yaml} "$R/$r/" || exit 1
done
ln -sfn "$PWD/data/g1_description/meshes" "$R/g1/meshes" || exit 1
ln -sfn "$TARGET_MESHES" "$R/$TARGET/meshes" || exit 1
export HHTOOLS_ROBOT_PATH=$R PYTHONUNBUFFERED=1
shards=$(cd "$IN" && ls -d shard_* 2>/dev/null) || shards=.
incomplete=0
for s in $shards; do
  mkdir -p "$OUT/$s"
  for try in 1 2 3 4 5; do
    (cd "$HHT" && "$PY" scripts/batch_r2r_retarget.py --source-robot g1 --target-robot "$TARGET" --in "$IN/$s" --out "$OUT/$s" \
      --profile mimic --backend newton --source-fps "$SFPS" --fps 50 --ik-iterations 24 --skip-existing --in-process \
      --gpu-batch-size "$GPU_BATCH" \
      --failure-log "$OUT/$s/failures.jsonl" >> "$OUT/$s/log.txt" 2>&1) && break
    echo "try $try exit $?" >> "$OUT/$s/log.txt"
  done
  echo "$s: $(find "$OUT/$s" -name '*.csv' -size +0 | wc -l) clips"
  if [ "$TARGET" = rpo ]; then
    while IFS= read -r -d '' clip; do
      if [ ! -s "$OUT/$s/${clip#"$IN/$s/"}" ]; then
        echo "Missing RPO output for $clip" >&2
        incomplete=1
      fi
    done < <(find "$IN/$s" -type f -name '*.csv' -print0)
  fi
done
exit "$incomplete"
