# This file includes code adapted from [Ma et al., 2023], originally
# licensed under CC BY-NC 4.0:
# https://github.com/facebookresearch/vip/blob/main/LICENSE
# Modifications have been made; see git history for details.
# These portions remain under CC BY-NC 4.0.
import random
import re
import time
import torch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import distributions as pyd
from torch.distributions.utils import _standard_normal
from transformers import BlipProcessor, BlipForConditionalGeneration

class eval_mode:
    def __init__(self, *models):
        self.models = models

    def __enter__(self):
        self.prev_states = []
        for model in self.models:
            self.prev_states.append(model.training)
            model.train(False)

    def __exit__(self, *args):
        for model, state in zip(self.models, self.prev_states):
            model.train(state)
        return False


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def soft_update_params(net, target_net, tau):
    for param, target_param in zip(net.parameters(), target_net.parameters()):
        target_param.data.copy_(tau * param.data +
                                (1 - tau) * target_param.data)


def to_torch(xs, device):
    return tuple(torch.as_tensor(x, device=device) for x in xs)


def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        gain = nn.init.calculate_gain('relu')
        nn.init.orthogonal_(m.weight.data, gain)
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)

def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(1.0 / batch_size))
    return res


def load_and_generate_navigation_prompt(path: str, use_description_prob: float = 0.8):
    with open(f"{path}/goal_category.txt", "r") as f:
        lines = f.readlines()
        assert len(lines) == 2, f"Number of lines in the goal description file must be two\
                                 (object category and its description) but {len(lines)} given."

        obj = lines[0].strip()
        descr = lines[1].strip()

    return generate_navigation_prompt(obj, descr)

def generate_navigation_prompt(object_name: str,
                               object_description: str,
                               use_description_prob: float = 1.0) -> str:
    """
    Generate a random navigation prompt for finding an object.

    Args:
        object_name: The name of the object (e.g. "bed").
        object_description: A short descriptor (e.g. "made with a canopy and a floral bed cover").
        use_description_prob: Probability [0.0-1.0] of including the description.

    Returns:
        A prompt string, e.g. "Go find the bed made with a canopy and a floral bed cover."
    """
    # Templates that include both object and description
    full_templates = [
        "{object} {description}",
    ]

    # Templates that use only the object
    object_only_templates = [
        "{object}",
    ]

    # Decide whether to include the description
    if object_description and random.random() < use_description_prob:
        template = random.choice(full_templates)
        return template.format(object=object_name, description=object_description)
    else:
        template = random.choice(object_only_templates)
        return template.format(object=object_name)

class Until:
    def __init__(self, until, action_repeat=1):
        self._until = until
        self._action_repeat = action_repeat

    def __call__(self, step):
        if self._until is None:
            return True
        until = self._until // self._action_repeat
        return step < until


class Every:
    def __init__(self, every, action_repeat=1):
        self._every = every
        self._action_repeat = action_repeat

    def __call__(self, step):
        if self._every is None:
            return False
        every = self._every // self._action_repeat
        if step % every == 0:
            return True
        return False


class Timer:
    def __init__(self):
        self._start_time = time.time()
        self._last_time = time.time()

    def reset(self):
        elapsed_time = time.time() - self._last_time
        self._last_time = time.time()
        total_time = time.time() - self._start_time
        return elapsed_time, total_time

    def total_time(self):
        return time.time() - self._start_time


class TruncatedNormal(pyd.Normal):
    def __init__(self, loc, scale, low=-1.0, high=1.0, eps=1e-6):
        super().__init__(loc, scale, validate_args=False)
        self.low = low
        self.high = high
        self.eps = eps

    def _clamp(self, x):
        clamped_x = torch.clamp(x, self.low + self.eps, self.high - self.eps)
        x = x - x.detach() + clamped_x.detach()
        return x

    def sample(self, clip=None, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape,
                               dtype=self.loc.dtype,
                               device=self.loc.device)
        eps *= self.scale
        if clip is not None:
            eps = torch.clamp(eps, -clip, clip)
        x = self.loc + eps
        return self._clamp(x)


class ImageDescriber(nn.Module):
    def __init__(self, device=None, prompt_template="there is"):
        super().__init__()

        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.prompt_template = prompt_template
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
        self.model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

        # fully used for evaluation
        self.eval()
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, images):
        return self.describe_images(images)
    
    @torch.no_grad()
    def describe_image(self, image, max_length=150):
        inputs = self.processor(image, self.prompt_template, return_tensors="pt").to(self.device)
        
        output = self.model.generate(**inputs, max_length=max_length)
        
        # Full generated tokens including prompt and new text
        generated_text = self.processor.decode(output[0], skip_special_tokens=True).lower()
        
        # Remove prompt fragment from generated_text safely
        generated_text = generated_text.split(self.prompt_template, 1)[-1].strip()
        
        return generated_text

    @torch.no_grad()
    def describe_images(self, images, max_length=64):
        B = len(images)
        inputs = self.processor(images, [self.prompt_template] * B, return_tensors="pt").to(self.device)
        
        outputs = self.model.generate(**inputs, max_length=max_length)
        
        generated_texts = [
            self.processor.decode(outputs[i], skip_special_tokens=True)
            .lower()
            .split(self.prompt_template, 1)[-1]
            .strip()
            for i in range(B)
        ]        
        return generated_texts