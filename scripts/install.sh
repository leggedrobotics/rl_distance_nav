#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

eval "$(conda shell.bash hook)"
conda create -y -n vld -c pytorch -c nvidia -c aihabitat -c conda-forge \
    python=3.9 cmake=3.14 pytorch torchvision pytorch-cuda=12.1 \
    habitat-sim=0.3.3 withbullet headless pip
conda activate vld

python -m pip install --upgrade 'pip<26' 'setuptools<81' wheel
python -m pip install \
    numpy==1.26.4 pillow==10.4.0 opencv-python==4.10.0.84 gym==0.23.0 \
    gdown==4.4.0 flatten_dict tabulate pandas==2.2.3 scikit-learn==1.5.2 \
    scikit-video transforms3d moviepy==1.0.3 tensorboard termcolor \
    omegaconf==2.3.0 hydra-core==1.3.2 transformers==4.55.0 \
    warmup-scheduler efficientnet-pytorch einops grad-cam wandb \
    lmdb ifcfg webdataset==0.1.40 faster_fifo threadpoolctl \
    av numpy-quaternion attrs numba imageio-ffmpeg \
    git+https://github.com/openai/CLIP.git

python -m pip install --no-deps -e vip -e habitat-lab/habitat-lab \
    -e habitat-lab/habitat-baselines -e torch-quasimetric
python -m pip install -e distance_function

# The policy and collection packages live beside the two Habitat packages.
echo "$PWD/habitat-lab" > "$(python -c 'import site; print(site.getsitepackages()[0])')/vld_habitat.pth"
python -c 'import habitat_sim, habitat, habitat_baselines, torchqmet, vip, vint_based'
echo 'Activate with conda activate vld and run python scripts/download_weights.py --list'
