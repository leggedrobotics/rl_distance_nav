# This file includes code adapted from [Ma et al., 2023], originally
# licensed under CC BY-NC 4.0:
# https://github.com/facebookresearch/vip/blob/main/LICENSE
# Modifications have been made; see git history for details.
# These portions remain under CC BY-NC 4.0.
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

import os
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ['MUJOCO_GL'] = 'egl'

from pathlib import Path
import hydra
import numpy as np
import math
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from trainer import Trainer
from utils import utils
from utils.data_loaders import DataBuffer
from utils.logger import Logger
import time
from omegaconf import OmegaConf

# Enable optimized cudnn
torch.backends.cudnn.benchmark = True

def init_distributed():
    '''
    Initialize distributed environment (called under torchrun).
    '''
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    return local_rank

def make_network(cfg, local_rank):
    '''
    Instantiate and wrap the model for DDP on the assigned GPU.
    '''
    model = hydra.utils.instantiate(cfg)
    model.cuda(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    return model

class Workspace:
    def __init__(self, cfg, local_rank, logging=True):
        self.work_dir = Path.cwd()
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if rank == 0:
            print(f'Workspace directory: {self.work_dir}')

        self.cfg = cfg
        # Seed differently per rank for randomized IterableDataset
        utils.set_seed_everywhere(cfg.seed + rank)
        self.device = torch.device(f'cuda:{local_rank}')
        self.local_rank = local_rank

        if logging and rank == 0:
            self.setup()

        if rank == 0:
            print('Creating DataLoaders (IterableDataset — no sampler)')

        # IterableDataset handles infinite random sampling, no DistributedSampler
        train_dataset = DataBuffer(
            cfg=cfg,
            datapath=cfg.datapath,
            rank=rank,
            world_size=world_size,
            eval=False,
        )
        self.train_loader = iter(
            DataLoader(
                train_dataset,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                pin_memory=True
            )
        )

        val_dataset = DataBuffer(
            cfg=cfg,
            datapath=cfg.valpath,
            rank=rank,
            world_size=world_size,
            eval=True,
        )
        self.val_batch = cfg.batch_size * 8
        self.val_loader = iter(
            DataLoader(
                val_dataset,
                batch_size=self.val_batch,
                num_workers=cfg.num_workers,
                pin_memory=True
            )
        )

        if rank == 0:
            print('Initializing model with DDP')
        self.model = make_network(cfg.agent, local_rank)

        self.timer = utils.Timer()
        self._global_step = 0
        self.best_loss = math.inf

        if cfg.load_snap and rank == 0:
            print('Loading snapshot:', cfg.load_snap)
        if cfg.load_snap:
            self.load_snapshot(cfg.load_snap)

    def setup(self):
        self.logger = Logger(self.work_dir, use_tb=False, cfg=self.cfg)

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_frame(self):
        return self.global_step

    def train(self):
        train_until_step = utils.Until(self.cfg.train_steps, 1)
        eval_freq = self.cfg.eval_freq
        eval_every_step = utils.Every(eval_freq, 1)
        trainer = Trainer(
            self.cfg.device,
            eval_freq,
            max_dist=self.cfg.max_dist,
            data_type=self.cfg.datatype,
            is_quasimetric=self.cfg.is_quasimetric,
            confidence_params=self.cfg.confidence_params
        )

        if dist.get_rank() == 0:
            print('Begin Training')

        ## Training Loop
        while train_until_step(self.global_step):
            ## Sample Batch
            t0 = time.time()
            batch = next(self.train_loader)
            t1 = time.time()
            metrics, st = trainer.update(self.model, batch, self.global_step)
            t2 = time.time()
            
            metrics_sum = {}
            metrics_count = {}
            for key in metrics:
                metrics_sum[key] = metrics[key] * self.cfg.batch_size
                metrics_count[key] = self.cfg.batch_size

            reduced_sum = self.reduce_metrics(metrics_sum, self.device)
            reduced_count = self.reduce_metrics(metrics_count, self.device)

            if dist.get_rank() == 0:
                averaged = {k: reduced_sum[k] / reduced_count[k] for k in reduced_sum}
                self.logger.log_metrics(averaged, self.global_frame, ty='train')

                if self.global_step % 20 == 0:
                    print(self.global_step, averaged)
                    print(f'Sample time {t1-t0}, Update time {t2-t1}')
                
            if eval_every_step(self.global_step):
                with torch.no_grad():
                    batch = next(self.val_loader)
                    metrics, st = trainer.update(
                        self.model,
                        batch,
                        self.global_step,
                        eval=True
                    )

                    metrics_sum = {}
                    metrics_count = {}
                    for key in metrics:
                        metrics_sum[key] = metrics[key] * self.val_batch
                        metrics_count[key] = self.val_batch

                    reduced_sum = self.reduce_metrics(metrics_sum, self.device)
                    reduced_count = self.reduce_metrics(metrics_count, self.device)

                    if dist.get_rank() == 0:
                        averaged = {k: reduced_sum[k] / reduced_count[k] for k in reduced_sum}
                        self.logger.log_metrics(averaged, self.global_frame, ty='eval')
                        print('EVAL', self.global_step, averaged)

                        if self.cfg.always_save:
                            self.save_snapshot(True)
                        else:
                            if self.best_loss > averaged['loss']:
                                self.best_loss = averaged['loss']
                                self.save_snapshot()
                            elif self.global_step % 200_000 == 0:
                                self.save_snapshot(True)

                    if self.model.module.scheduler:
                        self.model.module.scheduler.step()
                        if dist.get_rank() == 0:
                            lr = self.model.module.scheduler.get_last_lr()[0]
                            print(f'Step {self.global_step:,} - lr = {lr:.3e}')

            self._global_step += 1

    def save_snapshot(self, save_per_step=False):
        if dist.get_rank() == 0:
            model_name = f'model_{self._global_step}.pt' if save_per_step else 'model.pt'
            snapshot = self.work_dir / model_name
            state = {
                'model': self.model.state_dict(),
                'opt': self.model.module.opt.state_dict(),
                'global_step': self._global_step
            }
            if self.model.module.scheduler is not None:
                state['scheduler'] = self.model.module.scheduler.state_dict()
            torch.save(state, snapshot)
            print('Saved snapshot at:', snapshot)

    def load_snapshot(self, path):
        payload = torch.load(path, map_location=self.device, weights_only=False)
        result = self.model.load_state_dict(payload['model'], strict=False)
        if dist.get_rank() == 0:
            if result.missing_keys:
                print('Missing keys in checkpoint:', result.missing_keys)
            else:
                print('Checkpoint loaded successfully.')

        # Restore optimizer state
        if 'opt' in payload and hasattr(self.model.module, "opt"):
            self.model.module.opt.load_state_dict(payload['opt'])
            print('Optimizer loaded successfully.')
        if 'scheduler' in payload and hasattr(self.model.module, "scheduler") and self.model.module.scheduler is not None:
            self.model.module.scheduler.load_state_dict(payload['scheduler'])
            print('Scheduler loaded successfully.')
        try:
            self._global_step = payload['global_step']
        except KeyError:
            pass

    @staticmethod
    def reduce_metrics(metrics, device):
        reduced = {}
        for key, value in metrics.items():
            # Convert to tensor (float), move to cuda
            t = torch.tensor([value], device=device, dtype=torch.float32)
            # All-reduce (sum) across all ranks
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            reduced[key] = t.item()
        return reduced


@hydra.main(config_path='cfgs', config_name='config')
def main(cfg):
    OmegaConf.register_new_resolver('eval', eval)

    # Initialize distributed and set device
    local_rank = init_distributed()
    world_size = dist.get_world_size()
    # Scale batch size linearly with number of processes
    if hasattr(cfg, 'batch_size'):
        cfg.batch_size = cfg.batch_size // world_size
    cfg.device = f'cuda:{local_rank}'

    workspace = Workspace(cfg, local_rank)
    snapshot = Path.cwd() / 'model.pt'
    if snapshot.exists() and dist.get_rank() == 0:
        print('Resuming from snapshot:', snapshot)
        workspace.load_snapshot(snapshot)
    workspace.train()

    # Clean up the distributed environment
    dist.destroy_process_group()

if __name__ == '__main__':
    main()