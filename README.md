# VLD: Visual Learned Distance as an Interface for Reinforcement Learning Navigation

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://leggedrobotics.github.io/rl_distance_nav/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2512.07976)
[![Citation](https://img.shields.io/badge/Citation-BibTeX-informational)](#citation)

**Lazar Milikic, Manthan Patel, Jonas Frey**  ·  SISREN Workshop at CoRL 2026

## Overview

This repository contains the code for training and evaluating Visual Learned Distance (VLD) models and RL navigation policies. VLD learns to estimate temporal distance to an image or text goal from video. We train a navigation policy separately in Habitat using GeoNoise, a model of the predictor's errors. At deployment the policy receives distance estimates from the learned predictor.

## Installation

### Prerequisites

For Habitat experiments, use Linux (Ubuntu 22.04), an NVIDIA GPU with CUDA 12.1 support, Conda, Git, a C++ compiler, FFmpeg, EGL and `unzip`. For the separate ROS 2 environment, see [Real-World Deployment](#real-world-deployment).

### Quick Start

```bash
git clone --recursive https://github.com/leggedrobotics/rl_distance_nav.git
cd rl_distance_nav
./scripts/install.sh
conda activate vld
```

The installer creates a Python 3.9 environment with headless Habitat-Sim 0.3.3 and Bullet. Run commands from the repository root unless shown otherwise. If Habitat needs an explicit EGL vendor on your system, set the following paths to match your installation.

```bash
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json:/usr/share/glvnd/egl_vendor.d/50_mesa.json
```

## Pre-trained Models

```bash
python scripts/download_weights.py --list
python scripts/download_weights.py --ids dist_decoder_conf_100max,vld_geonoise_policy
# For all training and evaluation examples below
python scripts/download_weights.py --group all
```

Groups are `vld`, `baselines`, `policies` and `all`. The script checks size and SHA-256, skips verified weights and installs the matching configs. Predictors go in `~/.dist_models/<id>/` or `~/.vip/<id>/` for VIP. Policies go in `models/policies/`. Use `--force` to reinstall or `--from-dir DIR` to install local release files. Local files are hard-linked when possible. Treat them as read-only.

DINOv2 and CLIP backbones are fetched from Hugging Face on first use. Collection with `--describe-goal` also downloads BLIP.

| Model ID | Model and use in the paper | Size |
|---|---|---:|
| `VLD_all` | VLD with DINOv2-S and CLIP, trained on all data (Table 1) | 386.5 MB |
| `VLD_synthetic` | VLD with DINOv2-B and CLIP, trained on HM3D only (Table 1) | 727.7 MB |
| `dist_decoder_conf_100max` | DINOv2-B image-goal predictor used in the VLD policies and as the GeoNoise teacher | 472.5 MB |
| `vint_dist_tuned` | ViNT-Tuned trained on HM3D (Tables 1 and 2) | 119.3 MB |
| `vip-resnet50-nav` | VIP-Nav with ResNet-50 trained on HM3D (Tables 1 and 2) | 102.8 MB |
| `vld_geonoise_policy` | GeoNoise controller with the VLD image-goal predictor (Table 2 and TurtleBot, Table 3) | 509.4 MB |
| `vld_geonoise_conf_policy` | GeoNoise controller with VLD distance and confidence (Table 2) | 509.4 MB |
| `vint_geonoise_policy` | GeoNoise controller with ViNT-Tuned (Table 2) | 156.2 MB |
| `vip_geonoise_policy` | GeoNoise controller with VIP-Nav (Table 2) | 139.6 MB |
| `geonoise_controller` | GeoNoise controller for attaching a separate predictor (Table 2) | 36.8 MB |

## Project Structure

```text
distance_function/vint_based/               VLD models, training and configs
distance_function/noise_distance_function/  GeoNoise training
distance_function/geodistance_correlation*  Ordinal consistency and videos
habitat-lab/episode_data_collection/         Collection and distance evaluation
habitat-lab/rl_distance_train/               Navigation policies and GeoNoise model
ros2/agent/                                 Policy inference without Habitat
weights/                                    Release manifest and predictor configs
```

## Datasets

### Synthetic Data (Habitat)

Follow the [Habitat dataset instructions](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md) for HM3D and Gibson. Under `habitat-lab/data/`, place Gibson scenes in `scene_datasets/` and episode files in `datasets/instance_imagenav/hm3d/v2/<split>/<split>.json.gz` and `datasets/pointnav/gibson/v1/<split>/<split>.json.gz`. Set `habitat.simulator.scene_dataset` and `habitat.dataset.scenes_dir` in `habitat-lab/habitat-lab/habitat/config/benchmark/nav/instance_imagenav/instance_imagenav_hm3d_v2.yaml` to your annotated scene config and scene directory.

```bash
./scripts/collect_habitat_episodes.sh
```

The script writes HM3D train and validation ZIPs to `habitat-lab/data/{train,val}/habitat/` and unzipped Gibson validation episodes to `habitat-lab/data/gibson/val/`. The environment config selects the dataset. The training argument `--sample 0.9` skips 90% of episodes at random.

- **VLD training** reads one ZIP per episode with `trajectory.mp4` and `goal_category.txt` at the archive root.
- **Ordinal consistency (Table 1)** reads episode folders with `trajectory.mp4` and `distances.pkl`. Keep the two-line `goal_category.txt` for text goals.
- **GeoNoise** reads HM3D episode folders with `trajectory.mp4` and `fov_points.pkl`. Collect surface points for training and unpack the validation ZIPs, which already contain these points.

```bash
(
  cd habitat-lab
  python episode_data_collection/collect_episodes.py \
    --env-config instance_imagenav/instance_imagenav_hm3d_v2.yaml \
    --split train --sample 0.9 --collect-surface-points --save-dir data/hm3d/train
  mkdir -p data/hm3d/val
  for file in data/val/habitat/*.zip; do
    unzip -q "$file" -d "data/hm3d/val/$(basename "$file" .zip)"
  done
)
```

### Real-World Data

We use [Ego4D](https://ego4d-data.org/), [SCAND](https://www.cs.utexas.edu/~xiao/SCAND/SCAND.html), [GrandTour](https://grand-tour.leggedrobotics.com/) and [CityWalker](https://huggingface.co/datasets/ai4ce/CityWalker). The walking footage comes from the five YouTube playlists listed in Appendix C.

[Day Walking Tours](https://www.youtube.com/playlist?list=PLsRHC_C5DDaP3aur0aHp1FsXr3tMY0sDh), [Sunset Walking Tours](https://www.youtube.com/playlist?list=PLsRHC_C5DDaM21SwCw7UJx1W_1uwCt3yq), [Rainy Walking Tours](https://www.youtube.com/playlist?list=PLsRHC_C5DDaPJiB6bLTxmWjRK0A1eOB5r), [Night City Walking Tours](https://www.youtube.com/playlist?list=PLsRHC_C5DDaOw4ByXDOULuqdT08txXKHQ), [Snow Days](https://www.youtube.com/playlist?list=PLsRHC_C5DDaOhAoKRbmf26MEDqU5EqRo_)

Preprocessing scripts for these third-party sources are not included. For mixed training, populate all three sources in **each** split. Store frames as consecutive, zero-based JPEGs. Each trajectory folder should contain only its frames.

```text
habitat-lab/data/<train-or-val>/
├── habitat/<episode>.zip
├── real_world/<traj>/%06d.jpg
├── robots/<traj>/%06d.jpg
└── negative/                  # Optional images for negative mining
```

## Training

### Train the VLD Distance Function

```bash
NUM_GPUS=1 ./scripts/train_dist.sh \
  datapath="$PWD/habitat-lab/data/train" valpath="$PWD/habitat-lab/data/val"
```

The default `config_vld_conf` uses mixed data. Set `wandbproject` to enable Weights & Biases logging. For an image-only predictor trained on HM3D ZIPs, use the flat archive directories.

```bash
NUM_GPUS=1 ./scripts/train_dist.sh --config-name=config_conf \
  datapath="$PWD/habitat-lab/data/train/habitat" valpath="$PWD/habitat-lab/data/val/habitat"
```

To load a trained model, copy `model.pt` and `.hydra/config.yaml` from the printed run directory into `~/.dist_models/<id>/`. Use a `VLD_` prefix for VLD, `dist_decoder_conf_` for the image-only confidence model or `vint_dist_` for ViNT-Tuned. IDs are case-sensitive.

### Train the GeoNoise Distance Function

```bash
NUM_GPUS=1 ./scripts/train_dist_noise.sh \
  data.train_path="$PWD/habitat-lab/data/hm3d/train" \
  data.val_path="$PWD/habitat-lab/data/hm3d/val"
```

GeoNoise uses `dist_decoder_conf_100max` as its teacher. The policy training config uses the pre-trained estimator in `habitat-lab/rl_distance_train/models/distance_estimator/model.pt`.

### Train RL Navigation Policies

```bash
NUM_GPUS=1 ./scripts/policy_training.sh
```

This trains the GeoNoise policy on Gibson with `imagenav/ddppo_distance_overlap.yaml`. The scripts accept Hydra overrides. The default GPU counts are four for VLD, one for GeoNoise and eight for policy training.

## Evaluation

### Ordinal Consistency (Table 1)

```bash
python distance_function/geodistance_correlation.py \
  -v habitat-lab/data/hm3d/val -m 20 -c kendall \
  -r VLD_all VLD_synthetic dist_decoder_conf_100max vint_dist_tuned vip-resnet50-nav
```

Use `-v habitat-lab/data/gibson/val` for Gibson. The script reports correlations against geodesic distance and a linear baseline separately. Add `--plot` to save curves.

### Distance Accuracy

```bash
(
  cd habitat-lab
  python episode_data_collection/compute_accuracy.py --split val --eval-model dist_decoder_conf_100max
)
```

### Policy Evaluation (Table 2)

Evaluate the complete VLD policy on Gibson validation episodes with the image-goal policy config. The empty `pretrained_weights` override skips training-time initialization.

```bash
(
  cd habitat-lab
  python -m habitat_baselines.run --config-name=imagenav/ddppo_imagenav_distance.yaml \
    habitat_baselines.evaluate=True habitat_baselines.load_resume_state_config=False \
    habitat_baselines.eval_ckpt_path_dir=../models/policies/vld_geonoise_policy.pth \
    habitat_baselines.rl.ddppo.pretrained_weights=
)
```

For `vld_geonoise_conf_policy.pth`, also pass `habitat_baselines.rl.ddppo.use_confidence=True`. For the ViNT or VIP policy, set `habitat_baselines.rl.ddppo.encoder_backbone` to `vint_dist_tuned` or `vip-resnet50-nav` respectively and install that predictor. The standalone `geonoise_controller.pth` is for initializing a policy with a separate predictor via `habitat_baselines.rl.ddppo.pretrained_weights` during training.

## Real-World Deployment

For [TurtleBot 4](https://turtlebot.github.io/turtlebot4-user-manual/), use Python 3.12, ROS 2 Jazzy with `cv_bridge`, and `uv`. In a fresh shell, source ROS and install the Habitat-free agent dependencies. Test the policy with dummy observations first.

```bash
source /opt/ros/jazzy/setup.bash
./scripts/ros2_python_deps.sh
source scripts/.venv/bin/activate
python scripts/download_weights.py --ids dist_decoder_conf_100max,vld_geonoise_policy
python ros2/agent/run.py --ckpt models/policies/vld_geonoise_policy.pth
```

The node reads RGB frames from `/oakd/rgb/preview/image_raw` and odometry from `/odom`. It sends velocity commands to `/cmd_vel`. Use `--image-topic` and `--cmd-vel-topic` to change the camera and command topics. The training camera was about 1 m high with a 90° field of view. To drive the robot, replace `goal.jpg` with your goal image.

```bash
python ros2/rl_turtlebot_node.py --goal-image goal.jpg --ckpt models/policies/vld_geonoise_policy.pth
```

The FGPrompt adapter is not included because FGPrompt has no license.

## Citation

```bibtex
@misc{milikic2026vld,
  title={{VLD}: Visual Learned Distance as an Interface for Reinforcement Learning Navigation},
  author={Milikic, Lazar and Patel, Manthan and Frey, Jonas},
  year={2026},
  howpublished={SISREN Workshop at CoRL 2026},
  note={Non-archival workshop paper},
  url={https://openreview.net/forum?id=rgHBhalQo6}
}
```

## Licensing

The repository is licensed under [MIT](LICENSE) except for the components listed in [NOTICE](NOTICE). VIP-derived code and weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
