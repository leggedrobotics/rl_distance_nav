#!/bin/bash
set -euo pipefail

# Script to train the VLD distance function model.

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# Training
cd "$(dirname "$0")/../distance_function/vint_based"
echo "[$(date)] Starting training..."

# Multi-GPU training
torchrun \
  --nproc_per_node="${NUM_GPUS:-4}" \
  --nnodes=1 \
  train.py \
  --config-name=config_vld_conf "$@"
