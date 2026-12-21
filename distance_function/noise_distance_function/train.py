# train.py
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf, DictConfig

from utils import (
    set_seed,
    make_loader,
    make_distance_predictor,
    onehot_to_indices,
    topk_acc,
    build_optimizer,
    build_scheduler,
)
from model import DistanceEstimator

torch.backends.cudnn.benchmark = True

# ----------------------------
# Config (Hydra Structured)
# ----------------------------
@dataclass
class DataCfg:
    root: str = "data"
    train_path: str = os.path.join(root, "noisy_dist_data", "noisy_dist_train")
    val_path: str = os.path.join(root, "noisy_dist_data", "noisy_dist_val")
    doaug: Optional[str] = None
    rep: str = "dist_decoder_conf_100max"
    max_dist: int = 100
    step_size_dist: int = 2
    step_size_conf: float = 0.05
    batch_size: int = 32
    num_workers: int = 10
    pin_memory: bool = True
    prefetch_factor: int = 2

@dataclass
class ModelCfg:
    in_dim: int = 13
    hidden: List[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.1

@dataclass
class OptimCfg:
    lr: float = 3e-4
    weight_decay: float = 1e-4
    betas: tuple = (0.9, 0.999)
    grad_clip_norm: Optional[float] = 1.0
    warmup_steps: int = 5_000  # warmup steps before cosine decay

@dataclass
class TrainCfg:
    total_steps: int = 100_000
    log_every: int = 100
    val_every: int = 1_000
    ckpt_every: int = 10_000
    amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

@dataclass
class PathsCfg:
    log_dir: str = "runs/temporal_dist_conf"
    save_dir: str = "checkpoints"

@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    paths: PathsCfg = field(default_factory=PathsCfg)

cs = ConfigStore.instance()
cs.store(name="config", node=Config)

# ----------------------------
# Metrics helpers (small & local)
# ----------------------------
def step_metrics(
    dist_logits: torch.Tensor,
    conf_logits: torch.Tensor,
    dist_idx: torch.Tensor,
    conf_idx: torch.Tensor,
    gt_idx: torch.Tensor,
) -> Dict[str, float]:
    """
    Computes top1/5/10 for:
      - distance vs dist_idx (teacher)
      - confidence vs conf_idx
      - distance vs gt_idx (ground-truth)
    """
    with torch.no_grad():
        acc_d = topk_acc(dist_logits, dist_idx, ks=(1, 5, 10))
        acc_c = topk_acc(conf_logits, conf_idx, ks=(1, 5, 10))
        acc_gt = topk_acc(dist_logits, gt_idx, ks=(1, 5, 10))

    return {
        "acc_dist_top1": acc_d["top1"],
        "acc_dist_top5": acc_d["top5"],
        "acc_dist_top10": acc_d["top10"],
        "acc_conf_top1": acc_c["top1"],
        "acc_conf_top5": acc_c["top5"],
        "acc_conf_top10": acc_c["top10"],
        "gt_acc_top1": acc_gt["top1"],
        "gt_acc_top5": acc_gt["top5"],
        "gt_acc_top10": acc_gt["top10"],
    }

def save_ckpt(model, opt, step, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step}, path)

# ----------------------------
# Validation
# ----------------------------
def run_validation(model, val_loader, device, tmp_dist, max_batches=100):
    model.eval()
    n_batches = 0
    total_loss = 0.0

    agg = {
        "acc_dist_top1": 0.0, "acc_dist_top5": 0.0, "acc_dist_top10": 0.0,
        "acc_conf_top1": 0.0, "acc_conf_top5": 0.0, "acc_conf_top10": 0.0,
        "gt_acc_top1": 0.0, "gt_acc_top5": 0.0, "gt_acc_top10": 0.0,
    }
    ce = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in val_loader:
            # (feat_13, im0, imG, gt_dist_one_hot)
            feat_13, im0, imG, gt_oh = batch
            dist_oh, conf_oh = tmp_dist.get_temporal_distance(im0, imG)

            feat_13 = feat_13.to(device=device, dtype=torch.float32, non_blocking=True)
            dist_oh = dist_oh.to(device=device, dtype=torch.float32, non_blocking=True)
            conf_oh = conf_oh.to(device=device, dtype=torch.float32, non_blocking=True)
            gt_oh = gt_oh.to(device=device, dtype=torch.float32, non_blocking=True)

            dist_idx = onehot_to_indices(dist_oh).long()
            conf_idx = onehot_to_indices(conf_oh).long()
            gt_idx = onehot_to_indices(gt_oh).long()

            dist_logits, conf_logits = model(feat_13)
            loss = ce(dist_logits, dist_idx) + ce(conf_logits, conf_idx)
            total_loss += loss.item()

            m = step_metrics(dist_logits, conf_logits, dist_idx, conf_idx, gt_idx)
            for k in agg:
                agg[k] += m[k]

            n_batches += 1
            if n_batches >= max_batches:
                break

    model.train()
    if n_batches == 0:
        return {"val_loss": float("nan")}
    out = {"val_loss": total_loss / n_batches}
    for k in agg:
        out[k] = agg[k] / n_batches
    return out

# ----------------------------
# Main
# ----------------------------
@hydra.main(config_path='.', config_name="config")
def main(cfg: DictConfig):
    cfg = OmegaConf.to_object(cfg)  # dataclass-like
    cfg: Config

    set_seed(cfg.train.seed)
    device = torch.device(cfg.train.device)

    # Data
    train_loader = make_loader(cfg, split="train")
    val_loader = make_loader(cfg, split="val")
    tmp_dist = make_distance_predictor(cfg)

    # Peek to infer head sizes
    n_dist = len(tmp_dist.dist_bins)
    n_conf = len(tmp_dist.conf_bins)

    # Model
    model = DistanceEstimator(
        in_dim=cfg.model.in_dim,
        hidden=cfg.model.hidden,
        dropout=cfg.model.dropout,
        n_dist=n_dist,
        n_conf=n_conf,
    ).to(device)

    # Optimizer + Cosine with Warmup
    opt = build_optimizer(model, cfg.optim)
    scheduler = build_scheduler(
        optimizer=opt,
        total_steps=cfg.train.total_steps,
        warmup_steps=max(0, cfg.optim.warmup_steps),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp)
    ce = nn.CrossEntropyLoss()

    # Logging
    writer = SummaryWriter(log_dir=cfg.paths.log_dir)
    os.makedirs(cfg.paths.save_dir, exist_ok=True)

    # Training loop (by steps)
    model.train()
    step = 0
    running = {
        "loss": 0.0,
        "loss_dist": 0.0,
        "loss_conf": 0.0,
        "acc_dist_top1": 0.0, "acc_dist_top5": 0.0, "acc_dist_top10": 0.0,
        "acc_conf_top1": 0.0, "acc_conf_top5": 0.0, "acc_conf_top10": 0.0,
        "gt_acc_top1": 0.0, "gt_acc_top5": 0.0, "gt_acc_top10": 0.0,
        "data_time": 0.0,
        "update_time": 0.0,
    }

    train_iter = iter(train_loader)

    # For timing, we’ll measure per-batch and aggregate over the log window.
    while step < cfg.train.total_steps:
        # -----------------------
        # Data load timing
        # -----------------------
        t_load_start = time.perf_counter()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        data_time = time.perf_counter() - t_load_start

        # (feat_13, im0, imG, gt_dist_one_hot)
        feat_13, im0, imG, gt_oh = batch
        dist_oh, conf_oh = tmp_dist.get_temporal_distance(im0, imG)

        feat_13 = feat_13.to(device=device, dtype=torch.float32, non_blocking=True)
        dist_oh = dist_oh.to(device=device, dtype=torch.float32, non_blocking=True)
        conf_oh = conf_oh.to(device=device, dtype=torch.float32, non_blocking=True)
        gt_oh = gt_oh.to(device=device, dtype=torch.float32, non_blocking=True)

        dist_idx = onehot_to_indices(dist_oh).long()
        conf_idx = onehot_to_indices(conf_oh).long()
        gt_idx = onehot_to_indices(gt_oh).long()

        # -----------------------
        # Update timing (fwd+bwd+step)
        # -----------------------
        t_upd_start = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=cfg.train.amp):
            dist_logits, conf_logits = model(feat_13)
            loss_dist = ce(dist_logits, dist_idx)
            loss_conf = ce(conf_logits, conf_idx)
            loss = loss_dist + loss_conf

        scaler.scale(loss).backward()

        if cfg.optim.grad_clip_norm is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip_norm)

        scaler.step(opt)
        scaler.update()

        # Cosine schedule (step each optimizer step)
        scheduler.step()

        update_time = time.perf_counter() - t_upd_start

        # Metrics
        m = step_metrics(dist_logits, conf_logits, dist_idx, conf_idx, gt_idx)

        # Accumulate running averages for logging
        running["loss"] += loss.item()
        running["loss_dist"] += float(loss_dist.item())
        running["loss_conf"] += float(loss_conf.item())
        running["data_time"] += data_time
        running["update_time"] += update_time
        for k in ("acc_dist_top1","acc_dist_top5","acc_dist_top10",
                  "acc_conf_top1","acc_conf_top5","acc_conf_top10",
                  "gt_acc_top1","gt_acc_top5","gt_acc_top10"):
            running[k] += m[k]

        step += 1

        # Logging
        if step % cfg.train.log_every == 0:
            denom = float(cfg.train.log_every)
            avg_loss = running["loss"] / denom
            avg_loss_dist = running["loss_dist"] / denom
            avg_loss_conf = running["loss_conf"] / denom
            avg_data_t = running["data_time"] / denom
            avg_upd_t = running["update_time"] / denom
            lr = opt.param_groups[0]["lr"]

            # TensorBoard scalars
            writer.add_scalar("train/loss", avg_loss, step)
            writer.add_scalar("train/loss_dist", avg_loss_dist, step)
            writer.add_scalar("train/loss_conf", avg_loss_conf, step)
            writer.add_scalar("train/acc_dist_top1", running["acc_dist_top1"] / denom, step)
            writer.add_scalar("train/acc_dist_top5", running["acc_dist_top5"] / denom, step)
            writer.add_scalar("train/acc_dist_top10", running["acc_dist_top10"] / denom, step)
            writer.add_scalar("train/acc_conf_top1", running["acc_conf_top1"] / denom, step)
            writer.add_scalar("train/acc_conf_top5", running["acc_conf_top5"] / denom, step)
            writer.add_scalar("train/acc_conf_top10", running["acc_conf_top10"] / denom, step)
            writer.add_scalar("train/gt_acc_top1", running["gt_acc_top1"] / denom, step)
            writer.add_scalar("train/gt_acc_top5", running["gt_acc_top5"] / denom, step)
            writer.add_scalar("train/gt_acc_top10", running["gt_acc_top10"] / denom, step)
            writer.add_scalar("train/data_time_avg_sec", avg_data_t, step)
            writer.add_scalar("train/update_time_avg_sec", avg_upd_t, step)
            writer.add_scalar("train/lr", lr, step)

            # Console print (concise)
            print(
                f"[step {step:>7}/{cfg.train.total_steps}] "
                f"data {avg_data_t:.4f}s | upd {avg_upd_t:.4f}s | "
                f"lr {lr:.6f} | "
                f"loss {avg_loss:.4f} (d {avg_loss_dist:.4f}, c {avg_loss_conf:.4f}) | "
                f"d@1 {running['acc_dist_top1']/denom:.3f} d@5 {running['acc_dist_top5']/denom:.3f} d@10 {running['acc_dist_top10']/denom:.3f} | "
                f"c@1 {running['acc_conf_top1']/denom:.3f} c@5 {running['acc_conf_top5']/denom:.3f} c@10 {running['acc_conf_top10']/denom:.3f} | "
                f"gt@1 {running['gt_acc_top1']/denom:.3f} gt@5 {running['gt_acc_top5']/denom:.3f} gt@10 {running['gt_acc_top10']/denom:.3f}"
            )

            # Reset running window
            for k in running:
                running[k] = 0.0

        # Validation
        if step % cfg.train.val_every == 0 or step == cfg.train.total_steps:
            val_stats = run_validation(model, val_loader, device, tmp_dist)
            for k, v in val_stats.items():
                writer.add_scalar(f"val/{k}", v, step)
            # Console print for validation as well
            vmsg = " | ".join([f"{k} {v:.4f}" for k, v in val_stats.items()])
            print(f"[val @ step {step}] {vmsg}")

        # Checkpointing
        if step % cfg.train.ckpt_every == 0 or step == cfg.train.total_steps:
            ckpt_path = os.path.join(cfg.paths.save_dir, f"step_{step}.pt")
            save_ckpt(model, opt, step, ckpt_path)
            print(f"[ckpt] saved to {ckpt_path}")

    # Final save
    final_path = os.path.join(cfg.paths.save_dir, "last.pt")
    save_ckpt(model, opt, step, final_path)
    writer.close()
    print(f"[done] training finished at step {step}. Final checkpoint: {final_path}")

if __name__ == "__main__":
    main()
