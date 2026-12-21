#!/bin/bash
set -euo pipefail

# Script to train the GeoNoise distance function model.

# Training
cd "$(dirname "$0")/../distance_function/noise_distance_function"
echo "[$(date)] Starting training..."
# One trainer, with DataParallel for the teacher.
count=${NUM_GPUS:-1}
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$(cut -d, -f1-"$count" <<< "$CUDA_VISIBLE_DEVICES")"
else
    export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((count - 1)))"
fi
python train.py --config-name=config "$@"
echo "[$(date)] Training completed."
