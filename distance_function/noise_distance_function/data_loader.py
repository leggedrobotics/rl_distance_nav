# Copyright (c) Meta Platforms, Inc. and affiliates.
# Adapted from VIP (Ma et al., 2023) under CC BY-NC 4.0.
# https://github.com/facebookresearch/vip/blob/main/LICENSE
import warnings

import torchvision
warnings.filterwarnings('ignore', category=DeprecationWarning)

import os
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ['MUJOCO_GL'] = 'egl'

from pathlib import Path
from PIL import Image
from transformers import CLIPTokenizer
from torchvision.utils import save_image
from torchvision import transforms
from torch.utils.data import IterableDataset

import math
import cv2
import glob
import numpy as np
import torch
import torch.distributed as dist
import pandas as pd
import json
import time
import pickle
import json
import random
import io
import zipfile
import av

from vint_based import load_distance_model
from camera_utils import projection_success_ratio, relative_cam_T, sym_log

## Data Loader
class DataBuffer(IterableDataset):
    def __init__(self, cfg, datapath, rank, world_size):
        """
        negative_mining (float): 0 no negative mining, 1 every example negative mining
        """
        self.datapath = datapath
        self.video_paths = glob.glob(f"{self.datapath}/*")

        self.doaug = cfg.doaug
        self.max_dist = cfg.max_dist
        self.step_size_dist = cfg.step_size_dist
        self.step_size_conf = cfg.step_size_conf

        self.dist_bins = torch.arange(0, self.max_dist, self.step_size_dist, dtype=torch.float32)
        self.conf_bins = torch.arange(0, 1, self.step_size_conf, dtype=torch.float32)
        
        # Augmentations
        self.preprocess = torch.nn.Sequential(
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            )

        if self.doaug in ["rctraj"]:
            self.aug = torch.nn.Sequential(
                transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
            )
        else:
            self.aug = lambda a : a

        # multithreading
        self.rank = rank
        self.world_size = world_size

    def _sample(self):
        # Sample a video from datasource
        num_vid = len(self.video_paths)

        video_id = np.random.randint(0, num_vid)
        video_id += self.rank - video_id % self.world_size
        video_id = max(min(video_id, num_vid - 1), 0)

        vid = f"{self.video_paths[video_id]}"

        loaded_video, _, _ = torchvision.io.read_video(f"{vid}/trajectory.mp4", pts_unit='sec', output_format='TCHW')
        loaded_video = loaded_video.to(torch.float32).div(255.0)
        vidlen = len(loaded_video)

        assert vidlen > 0, f"Vid len is 0: {vid}"

        start_ind = np.random.randint(0, vidlen-1)
        end_ind = np.random.randint(start_ind, min(vidlen, start_ind + self.max_dist + 1))

        assert(loaded_video is not None)
        im0 = loaded_video[start_ind] 
        imG = loaded_video[end_ind]

        # prepare image tensors and predict distance
        im0, imG = [self.preprocess(im) for im in [im0, imG]]

        with open(f"{vid}/fov_points.pkl", 'rb') as file:
            fov_points = pickle.load(file)

        curr_depth = fov_points[start_ind]['depth']
        world_T_cam_curr = fov_points[start_ind]['se3']
        K_curr = fov_points[start_ind]['K']

        goal_depth = fov_points[end_ind]['depth']
        world_T_cam_goal = fov_points[end_ind]['se3']
        K_goal = fov_points[end_ind]['K']

        # 1) get success rate
        ratio = projection_success_ratio(
            goal_depth, K_goal, world_T_cam_goal,
            curr_depth, K_curr, world_T_cam_curr,
            depth_thresh=0.2, sample_every=1
        )

        # 2) relative SE3 (goal -> current) in +Z basis
        R_rel, t_rel = relative_cam_T(world_T_cam_goal, world_T_cam_curr)

        # 3) symmetric log on translation
        t_rel_enc = sym_log(t_rel, alpha=1.0)

        # 4) final 13-D feature for the policy / model
        feat_13 = np.concatenate([[ratio], R_rel.reshape(-1), t_rel_enc], axis=0)

        # Ground truth distance
        gt_dist = end_ind - start_ind
        
        # Find the index of the bin gt falls into
        gt_dist_idx = torch.bucketize(gt_dist, self.dist_bins) - 1

        # Clamp indices to valid range (in case pred == max bin edge)
        gt_dist_idx = torch.clamp(gt_dist_idx, 0, len(self.dist_bins) - 1)

        # Create one-hot encodings
        gt_dist_one_hot = torch.nn.functional.one_hot(gt_dist_idx, num_classes=len(self.dist_bins)).float()

        return (feat_13, im0, imG, gt_dist_one_hot)

    def __iter__(self):
        while True:
            yield self._sample()


class TemporalDistance:
    def __init__(self, rep, max_dist, step_size_dist, step_size_conf):
        self.rep = rep
        self.max_dist = max_dist
        self.step_size_dist = step_size_dist
        self.step_size_conf = step_size_conf

        self.dist_bins = torch.arange(0, self.max_dist, self.step_size_dist, dtype=torch.float32).cuda()
        self.conf_bins = torch.arange(0, 1, self.step_size_conf, dtype=torch.float32).cuda()

        self.distance_model = load_distance_model(modelid=rep)
        self.distance_model.eval()

    @torch.no_grad()
    def get_temporal_distance(self, im0, imG):
        if self.rep.startswith("dist_vld"):
            temporal_dist, conf = self.distance_model(im0.cuda(), goal_image=imG.cuda())
        else:
            temporal_dist, conf = self.distance_model(im0.cuda(), imG.cuda())

        # Find the index of the bin each prediction falls into
        dist_idx = torch.bucketize(temporal_dist, self.dist_bins) - 1
        conf_idx = torch.bucketize(conf, self.conf_bins) - 1

        # Clamp indices to valid range (in case pred == max bin edge)
        dist_idx = torch.clamp(dist_idx, 0, len(self.dist_bins) - 1)
        conf_idx = torch.clamp(conf_idx, 0, len(self.conf_bins) - 1)

        # Create one-hot encodings
        dist_one_hot = torch.nn.functional.one_hot(dist_idx, num_classes=len(self.dist_bins)).float()
        conf_one_hot = torch.nn.functional.one_hot(conf_idx, num_classes=len(self.conf_bins)).float()

        return dist_one_hot, conf_one_hot
