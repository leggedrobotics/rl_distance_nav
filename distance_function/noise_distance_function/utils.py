import numpy as np
import math
import torch
import torch.nn as nn

from typing import Optional, Dict, Tuple
from torch.utils.data import DataLoader

from data_loader import DataBuffer, TemporalDistance

# ----------------------------
# Reproducibility
# ----------------------------
def set_seed(seed: int):
    import random
    import numpy as np
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ----------------------------
# Data
# ----------------------------
def make_loader(cfg, split: str):
    assert split in ("train", "val")
    datapath = cfg.data.train_path if split == "train" else cfg.data.val_path

    class _Shim:
        doaug = cfg.data.doaug
        max_dist = cfg.data.max_dist
        step_size_dist = cfg.data.step_size_dist
        step_size_conf = cfg.data.step_size_conf

    dataset = DataBuffer(_Shim, datapath=datapath, rank=0, world_size=1)

    loader = DataLoader(
        dataset,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        prefetch_factor=cfg.data.prefetch_factor if cfg.data.num_workers > 0 else None,
        drop_last=True,
    )
    return loader


def make_distance_predictor(cfg):
    return TemporalDistance(cfg.data.rep, cfg.data.max_dist, cfg.data.step_size_dist, cfg.data.step_size_conf)

# ----------------------------
# Small helpers
# ----------------------------
def onehot_to_indices(onehot: torch.Tensor) -> torch.Tensor:
    return onehot.argmax(dim=1)

def topk_acc(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 5, 10)) -> Dict[str, float]:
    """
    logits: [B, C], targets: [B] int64
    returns dict { 'top1': float, 'top5': float, 'top10': float }
    """
    B, C = logits.shape
    out = {}
    max_k = min(max(ks), C)
    _, pred = logits.topk(max_k, dim=1)  # [B, max_k]
    for k in ks:
        k = min(k, C)
        correct = (pred[:, :k] == targets.unsqueeze(1)).any(dim=1).float().mean().item()
        out[f"top{k}"] = correct
    return out

# ----------------------------
# Optimizer & Scheduler
# ----------------------------
def build_optimizer(model: nn.Module, optim_cfg) -> torch.optim.Optimizer:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=optim_cfg.lr,
        betas=optim_cfg.betas,
        weight_decay=optim_cfg.weight_decay,
    )
    return opt

def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    """
    Linear warmup to base LR for `warmup_steps`, then cosine decay to 0 LR
    over the remaining (total_steps - warmup_steps). Stepped once per training step.
    """
    warmup_steps = max(0, int(warmup_steps))
    hold_steps = max(0, total_steps - warmup_steps)
    if warmup_steps == 0:
        # pure cosine over total_steps
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps), eta_min=0.0
        )
        return cosine

    # Warmup: LR linearly scales from 0 -> base LR
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, total_iters=warmup_steps
    )
    # Cosine over the rest
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, hold_steps), eta_min=0.0
    )
    # Chain: warmup then cosine
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )
    return scheduler
