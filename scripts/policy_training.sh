#!/bin/bash
set -euo pipefail

# Script to train the RL policy using distance function as input.
# Suppress logging
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet

# Thread settings
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TORCH_NUM_THREADS=1

cd "$(dirname "$0")/../habitat-lab"
# Multi-GPU training with torchrun
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NUM_GPUS:-8}" \
    -m habitat_baselines.run \
        --config-name=imagenav/ddppo_distance_overlap.yaml \
        habitat_baselines.evaluate=False "$@"

# Available configs:
# imagenav/ddppo_imagenav_distance.yaml  - VLD driven policy
# imagenav/ddppo_distance_gt.yaml        - Ground-truth distance (with optional OU noise)
# imagenav/ddppo_distance_overlap.yaml   - GeoNoise driven policy (default)

# For single GPU training, use:
# python -u -m habitat_baselines.run --config-name=imagenav/ddppo_distance_overlap.yaml habitat_baselines.evaluate=False
