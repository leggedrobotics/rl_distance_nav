# This file includes code adapted from [Ma et al., 2023], originally
# licensed under CC BY-NC 4.0:
# https://github.com/facebookresearch/vip/blob/main/LICENSE
# Modifications have been made; see git history for details.
# These portions remain under CC BY-NC 4.0.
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
from utils.utils import generate_navigation_prompt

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


## Data Loader
class DataBuffer(IterableDataset):
    EXTS = (".jpg", ".jpeg", ".png")

    def __init__(self, cfg, datapath, rank, world_size, eval=False):
        """
        negative_mining (float): prob for for negative mining (0, 1)
        """
        self._num_workers = max(1, cfg.num_workers)
        self.datasource = cfg.dataset
        self.datapath = datapath
        self.data_type = cfg.datatype
        assert(self.datapath is not None)
        assert(self.data_type is not None)
        self.doaug = cfg.doaug
        self.n_prev = cfg.n_prev
        self.max_dist = cfg.max_dist
        if self.max_dist == -1:
            self.max_dist = math.inf 
        self.next_max_dist = cfg.next_max_dist
        self.negative_mining = cfg.negative_mining
        self.eval = eval

        # multithreading
        self.rank = rank
        self.world_size = world_size

        # data paths
        if self.data_type == '.mp4&.txt':
            self.video_paths = glob.glob(f"{self.datapath}/*.zip")[rank::world_size]
        elif self.data_type == '.mp4':
            self.video_paths = glob.glob(f"{self.datapath}/*.zip")[rank::world_size] + glob.glob(f"{self.datapath}/*.mp4")[rank::world_size]
        elif self.data_type.startswith('mixed'):
            self.video_paths = {
                'habitat': glob.glob(f"{self.datapath}/habitat/*.zip")[rank::world_size],
                'real_world': glob.glob(f"{self.datapath}/real_world/*")[rank::world_size],
                'robots': glob.glob(f"{self.datapath}/robots/*")[rank::world_size],
                'negative': glob.glob(f"{self.datapath}/negative/*")[rank::world_size],
            }

            self.num_files = {
                'habitat': [1] * len(self.video_paths['habitat']),
                'real_world': [
                    sum(1 for entry in os.scandir(d) if entry.is_file())
                    if os.path.isdir(d) else (
                        (_ for _ in ()).throw(
                            NotADirectoryError(f"Expected a directory, but got: {d}")
                        )
                    )
                    for d in self.video_paths['real_world']
                ],
                'robots': [
                    sum(1 for entry in os.scandir(d) if entry.is_file())
                    if os.path.isdir(d) else (
                        (_ for _ in ()).throw(
                            NotADirectoryError(f"Expected a directory, but got: {d}")
                        )
                    )
                    for d in self.video_paths['robots']
                ],
            }

            self.weights = {key: np.array(self.num_files[key], dtype=float) / sum(self.num_files[key]) for key in self.num_files}
            self.num_files['negative'] = len(self.video_paths['negative'])
        else:
            raise ValueError(f'Expected data types are: ".mp4", ".mp4&.txt", or "mixed" but {self.data_type} given.')
        
        # Augmentations
        if cfg.normalize_img:
            self.preprocess = torch.nn.Sequential(
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            )
        else:
            self.preprocess = torch.nn.Sequential(
                transforms.Resize(256),
                transforms.CenterCrop(224),
            )
        
        if self.data_type in ['.mp4&.txt', "mixed_text"]:
            self.clip_processor = CLIPTokenizer.from_pretrained(cfg.agent.clip_version)
            self.text_tokens_len = cfg.agent.text_tokens_len

        if self.doaug in ["rctraj"]:
            self.aug = torch.nn.Sequential(
                transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
            )
        else:
            self.aug = lambda a : a

    def _sample(self):
        if self.data_type.startswith("mixed"):
            if self.data_type == "mixed_text":
                return self._sample_mixed() + self._sample_text_goal()
            return self._sample_mixed()
        elif self.data_type.startswith('.mp4'):
            return self._sample_mp4()
        else:
            raise ValueError(f'Expected data types are: ".mp4", ".mp4&.txt", "mixed", or "mixed_text" but {self.data_type} given.')

    def _sample_mp4(self):        
        # Sample a video from datasource
        num_vid = len(self.video_paths)

        video_id = np.random.randint(0, num_vid)
        vid = f"{self.video_paths[video_id]}"

        loaded_video, goal_description = self._read_from_zip(vid)
        loaded_video = loaded_video.to(torch.float32).div(255.0)
        vidlen = len(loaded_video)

        if self.data_type == '.mp4&.txt':
            start_ind = np.random.randint(max(vidlen - self.max_dist, 0), vidlen)
            end_ind = vidlen - 1
        else:
            start_ind = np.random.randint(0, vidlen-1)
            end_ind = np.random.randint(start_ind, min(vidlen, start_ind + self.max_dist + 1))

        if self.data_type == '.mp4&.txt':
            next_ind = np.random.randint(start_ind, min(vidlen, start_ind + self.max_dist + 1))
        else:
            if end_ind == start_ind:
                next_ind = end_ind
            else:
                next_ind = np.random.randint(start_ind + 1, min(end_ind + 1, start_ind + self.next_max_dist + 1))
                next_ind = min(next_ind, end_ind)

        prev_ind = [max(0, start_ind - i) for i in range(self.n_prev, 0, -1)]

        next_dist = float(next_ind - start_ind)
        global_dist = float(end_ind - start_ind)

        prompt = ""
        assert(loaded_video is not None)
        im0 = loaded_video[start_ind] 
        img1 = loaded_video[next_ind]
        imgG = loaded_video[end_ind]
        prevs = [loaded_video[i] for i in prev_ind]

        if self.data_type == '.mp4&.txt':
            assert end_ind == vidlen - 1
            obj, descr = goal_description.split('\n')
            prompt = generate_navigation_prompt(obj.strip(), descr.strip())

        if random.random() < self.negative_mining:
            # find a goal image from a trajectory from a different scene
            neg_id = np.random.randint(0, int(num_vid))
            while abs(neg_id - video_id) < num_vid / 10:
                neg_id = np.random.randint(0, int(num_vid))
            neg_vid = f"{self.video_paths[neg_id]}"
            
            # load negative goal image
            loaded_video, goal_description = self._read_from_zip(neg_vid)
            loaded_video = loaded_video.to(torch.float32).div(255.0)
            imgG = loaded_video[-1]

            if self.data_type == '.mp4&.txt':
                obj, descr = goal_description.split('\n')
                prompt = generate_navigation_prompt(obj.strip(), descr.strip())

            # distance to the goal is maximal in this case
            global_dist = self.max_dist + 1

        if self.doaug == "rctraj":
            ### Encode each image in the video at once the same way
            allims = torch.stack([im0, img1, imgG, *prevs], 0)
            allims_aug = self.aug(allims)

            im0 = allims_aug[0]
            img1 = allims_aug[1]
            imgG = allims_aug[2]
            prevs = [allims_aug[i + 3] for i in range(len(prevs))]

        # prepare image tensors
        im = torch.stack([im0, img1, imgG, *prevs])
        im = self.preprocess(im)
        if self.data_type == '.mp4&.txt':
            # prepare text tensors
            prompt = self.clip_processor(
                text=prompt,
                padding="max_length",
                truncation=True,
                max_length=self.text_tokens_len,
                return_tensors="pt",
            )

            input_ids = prompt["input_ids"][0]
            attention_mask = prompt["attention_mask"][0]
            prompt = torch.stack([input_ids, attention_mask])

            return (im, prompt, global_dist, next_dist)
        else:
            return (im, global_dist, next_dist)
    
    def _sample_mixed(self):
        # add weights due to skewed distribution of trajectories
        vid_type = random.choices(['habitat', 'real_world', 'robots'], weights=[3, 4, 1], k=1)[0]
        video_paths = self.video_paths[vid_type]

        # Sample a video from datasource
        video_id = np.random.choice(len(self.weights[vid_type]), p=self.weights[vid_type])
        vid = f"{video_paths[video_id]}"

        if vid_type == 'habitat':
            loaded_video, _ = self._read_from_zip(vid)
            loaded_video = loaded_video.to(torch.float32).div(255.0)
            vidlen = len(loaded_video)
        elif vid_type in ['real_world', 'robots']:
            vidlen = self.num_files[vid_type][video_id]

        start_ind = np.random.randint(0, vidlen-1)
        end_ind = np.random.randint(start_ind, min(vidlen, start_ind + self.max_dist + 1))

        if end_ind == start_ind:
            next_ind = end_ind
        else:
            next_ind = np.random.randint(start_ind + 1, min(end_ind + 1, start_ind + self.next_max_dist + 1))
            next_ind = min(next_ind, end_ind)

        prev_ind = [max(0, start_ind - i) for i in range(self.n_prev, 0, -1)]

        next_dist = float(next_ind - start_ind)
        global_dist = float(end_ind - start_ind)

        if vid_type in ['real_world', 'robots']:
            im0 = self._get_img(vid, start_ind).to(torch.float32).div(255.0) 
            img1 = self._get_img(vid, next_ind).to(torch.float32).div(255.0) 
            imgG = self._get_img(vid, end_ind).to(torch.float32).div(255.0) 
            prevs = [self._get_img(vid, i).to(torch.float32).div(255.0)  for i in prev_ind]
        else:
            assert(loaded_video is not None)
            im0 = loaded_video[start_ind] 
            img1 = loaded_video[next_ind]
            imgG = loaded_video[end_ind]
            prevs = [loaded_video[i] for i in prev_ind]

        if random.random() < self.negative_mining:
            # find a goal image from a trajectory from a different scene
            neg_type = random.choices(['habitat', 'real_world', 'robots', 'negative'], k=1)[0]
            while neg_type == vid_type:
                neg_type = random.choices(['habitat', 'real_world', 'robots', 'negative'], k=1)[0]

            if neg_type == "negative":
                neg_vid = f"{self.datapath}/negative"
            else:
                neg_video_paths = self.video_paths[neg_type]
                neg_num_vid = len(neg_video_paths)
                neg_id = np.random.randint(0, int(neg_num_vid))
                neg_vid = f"{neg_video_paths[neg_id]}"

            # load negative goal image
            if neg_type == 'habitat':
                loaded_video, _ = self._read_from_zip(neg_vid)
                loaded_video = loaded_video.to(torch.float32).div(255.0)
                vidlen = len(loaded_video)
            elif neg_type == 'negative':
                vidlen = self.num_files['negative']
            elif neg_type in ['real_world', 'robots']:
                vidlen = self.num_files[neg_type][neg_id]

            neg_goal_ind = np.random.randint(0, vidlen-1)
            if neg_type == 'negative':
                imgG = torchvision.io.read_image(self.video_paths['negative'][neg_goal_ind]).div(255.0)
            elif neg_type in ['real_world', 'robots']:
                imgG = self._get_img(neg_vid, neg_goal_ind).to(torch.float32).div(255.0)
            else:
                imgG = loaded_video[neg_goal_ind]

            # distance to the goal is maximal in this case
            global_dist = self.max_dist + 1

        if self.doaug == "rctraj":
            ### Encode each image in the video at once the same way
            allims_aug = [self.aug(img) for img in [im0, img1, imgG, *prevs]]

            im0 = allims_aug[0]
            img1 = allims_aug[1]
            imgG = allims_aug[2]
            prevs = [allims_aug[i + 3] for i in range(len(prevs))]

        # prepare image tensors
        im = [self.preprocess(img) for img in [im0, img1, imgG, *prevs]]
        im = torch.stack(im)

        return (im, global_dist, next_dist)

    def _sample_text_goal(self):
        # add weights due to skewed distribution of trajectories
        video_paths = self.video_paths['habitat']

        # Sample a video from datasource
        video_id = np.random.choice(len(self.video_paths['habitat']))
        vid = f"{video_paths[video_id]}"

        loaded_video, goal_description = self._read_from_zip(vid)
        loaded_video = loaded_video.to(torch.float32).div(255.0)
        vidlen = len(loaded_video)

        prompt = ""
        text_start_ind = np.random.randint(max(vidlen - self.max_dist, 0), vidlen)
        text_end_ind = vidlen - 1
        assert goal_description is not None
        obj, descr = goal_description.split('\n')
        prompt = generate_navigation_prompt(obj.strip(), descr.strip())
        
        assert loaded_video is not None
        text_im0 = loaded_video[text_start_ind] 
        text_imgG = loaded_video[text_end_ind]

        text_prev_ind = [max(0, text_start_ind - i) for i in range(self.n_prev, 0, -1)]
        text_prevs = [loaded_video[i] for i in text_prev_ind]

        global_dist = float(text_end_ind - text_start_ind)

        if self.doaug == "rctraj":
            ### Encode each image in the video at once the same way
            text_allims_aug = [self.aug(img) for img in [text_im0, text_imgG, *text_prevs]]

        text_im0 = text_allims_aug[0]
        text_imgG = text_allims_aug[1]
        text_prevs = [text_allims_aug[i + 2] for i in range(len(text_prevs))]

        # prepare image tensors
        text_im = [self.preprocess(img) for img in [text_im0, text_imgG, *text_prevs]]
        text_im = torch.stack(text_im)

        # prepare text tensors
        assert len(prompt) > 1
        prompt = self.clip_processor(
            text=prompt,
            padding="max_length",
            truncation=True,
            max_length=self.text_tokens_len,
            return_tensors="pt",
        )

        input_ids = prompt["input_ids"][0]
        attention_mask = prompt["attention_mask"][0]
        prompt = torch.stack([input_ids, attention_mask])

        return (text_im, prompt, global_dist)

    def __iter__(self):
        while True:
            yield self._sample()

    @staticmethod
    def _read_from_zip(zip_path: str):
        """
        Load 'trajectory.mp4', 'goal_description.txt'
        Returns: (video_tensor, goal_description)
        - video_tensor: [T, C, H, W] float32
        - goal_description: str
        """
        with zipfile.ZipFile(zip_path) as zf:
            mp4_bytes = zf.read("trajectory.mp4")
            goal_description = zf.read("goal_category.txt")
        
        # Decode video
        with io.BytesIO(mp4_bytes) as f:
            with av.open(f) as container:
                frames = [
                    torch.from_numpy(frame.to_ndarray(format='rgb24')).permute(2, 0, 1)
                    for frame in container.decode(video=0)
                ]
        if not frames:
            raise RuntimeError("No frames found in video")
        video_tensor = torch.stack(frames).float()  # [T, C, H, W]

        goal_description = goal_description.decode('utf-8')

        return video_tensor, goal_description

    @staticmethod
    def _get_img(vid, index):
        base = f"{vid}/{index:06}"
        for ext in DataBuffer.EXTS:
            path = base + ext
            if os.path.exists(path):  # cheap stat check, no exception overhead
                return torchvision.io.read_image(path)
        raise FileNotFoundError(f"No image found for index {index:06} in {vid}")
