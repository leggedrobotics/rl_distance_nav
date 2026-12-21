#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../habitat-lab"

# Collect HM3D training episodes.
# --sample is the fraction of episodes skipped. Keep about 10% for training.
python episode_data_collection/collect_episodes.py \
    --save-dir data/train/habitat/ \
    --env-config instance_imagenav/instance_imagenav_hm3d_v2.yaml  \
    --split train \
    --sample 0.9 \
    --describe-goal \
    --zip

# Collect HM3D validation episodes.
python episode_data_collection/collect_episodes.py \
    --save-dir data/val/habitat/ \
    --env-config instance_imagenav/instance_imagenav_hm3d_v2.yaml  \
    --split val \
    --describe-goal \
    --collect-surface-points \
    --zip

# Collect Gibson validation episodes.
python episode_data_collection/collect_episodes.py \
    --save-dir data/gibson/val/ \
    --env-config imagenav/imagenav_gibson.yaml  \
    --split val \
    --describe-goal \
    --collect-surface-points
