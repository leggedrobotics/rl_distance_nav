# Pre-trained models

From the repository root, run `python scripts/download_weights.py --list` to see groups and install paths. Use `--ids` for individual models or `--group all` for the full release. The [manifest](manifest.json) lists file sizes, SHA-256 hashes and licenses.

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
