# This file includes code adapted from [Ma et al., 2023], originally
# licensed under CC BY-NC 4.0:
# https://github.com/facebookresearch/vip/blob/main/LICENSE
# Modifications have been made; see git history for details.
# These portions remain under CC BY-NC 4.0.
import numpy as np
from numpy.core.numeric import full
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import time
import math
import copy
import torchvision.transforms as T

from pathlib import Path
from torchvision.utils import save_image
from typing import Optional, Dict, Union
from vint_based.models.vld import VLD

class GradMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, mult: Union[float, torch.Tensor]) -> torch.Tensor:
        ctx.mult_is_tensor = isinstance(mult, torch.Tensor)
        if ctx.mult_is_tensor:
            assert not mult.requires_grad
            ctx.save_for_backward(mult)
        else:
            ctx.mult = mult
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.mult_is_tensor:
            mult, = ctx.saved_tensors
        else:
            mult = ctx.mult
        return grad_output * mult, None


def grad_mul(x: torch.Tensor, mult: Union[float, torch.Tensor]) -> torch.Tensor:
    if not isinstance(mult, torch.Tensor) and mult == 0:
        return x.detach()
    return GradMul.apply(x, mult)

MAX_DIST = 200

class Trainer():
    def __init__(self, device, eval_freq, max_dist=-1, data_type='.mp4', is_quasimetric=False, confidence_params=None):
        self.device = device
        self.epsilon = 0.5
        self.eval_freq = eval_freq
        if max_dist == -1:
            self.max_dist = MAX_DIST
        else:
            self.max_dist = max_dist

        self.data_type = data_type
        self.is_quasimetric = is_quasimetric
        self.confidence_params = confidence_params
        if self.is_quasimetric:
            # Parameter for the QRL constrained optimization
            self.raw_lagrange_multiplier = nn.Parameter(
                torch.tensor(self._softplus_inv_float(0.01), dtype=torch.float32))
            self.lambda_opt = torch.optim.AdamW([self.raw_lagrange_multiplier], lr=0.1)

    @staticmethod
    def _softplus_inv_float(y: float) -> float:
        threshold: float = 20.  # https://pytorch.org/docs/stable/generated/torch.nn.functional.softplus.html#torch-nn-functional-softplus
        if y > threshold:
            return y
        else:
            return np.log(np.expm1(y))

    def update(self, model, batch, step, eval=False):
        if eval:
            model.eval()
        else:
            model.train()

        if self.is_quasimetric:
            return self._quasimetric_update(model, batch, step, eval)
        else:
            if self.confidence_params:
                if self.data_type == '.mp4&.txt':
                    return self._mse_mixed_conf_update(model, batch, step, eval, self.confidence_params)
                elif self.data_type == "mixed_text":
                    return self._mse_mixed_conf_update2(model, batch, step, eval, self.confidence_params)
                else:
                    return self._mse_conf_update(model, batch, step, eval, self.confidence_params)
            else:
                if self.data_type == '.mp4&.txt':
                    return self._mse_mixed_update(model, batch, step, eval)
                return self._mse_update(model, batch, step, eval)

    def _quasimetric_update(self, model, batch, step, eval):
        metrics = dict()

        t1 = time.time()
        ## Batch
        b_im, b_dist, n_dist = batch
        b_im = b_im.to(self.device)
        t2 = time.time()

        ## Prepare Start and End Frames
        bs = b_im.shape[0]
        img_stack_size = b_im.shape[1]
        H = b_im.shape[-2]
        W = b_im.shape[-1]
        img0 = b_im[:, 0] # initial, o_0
        img1 = b_im[:, 1] # next, o_1
        imgG = b_im[:, 2] # final, o_g

        dist_global_pred = model(img0, imgG)
        dist_next_pred = model(img0, img1)
        dist_global_label = b_dist.to(dist_global_pred.device).float()
        dist_next_label = n_dist.to(dist_next_pred.device).float()

        self.raw_lagrange_multiplier.data = (
                self.raw_lagrange_multiplier.data.to(dist_global_pred.device)
            )

        tsfm_dist = F.softplus(self.max_dist - dist_global_pred, beta=0.1).mean()
        metrics['global_loss'] = tsfm_dist.item()
        metrics['avg_dist'] =  dist_global_pred.mean().item()

        reg_loss = F.mse_loss(dist_global_pred, dist_global_label)
        metrics['dist_mse'] = reg_loss.item()
        
        lagrange_mult = torch.clamp(F.softplus(self.raw_lagrange_multiplier), min=None, max=5.0)
        lagrange_mult = grad_mul(lagrange_mult, -1)

        sq_deviation = (dist_next_pred - dist_next_label).relu().square().mean()
        violation = (sq_deviation - self.epsilon ** 2)
        loss = violation * lagrange_mult
        metrics['transition_loss'] = loss.item()
        metrics['lagrange_mult'] = lagrange_mult.item()

        dist_loss = tsfm_dist + loss + 0.1 * reg_loss

        metrics['loss'] = dist_loss.item()
        t3 = time.time()
        
        if not eval:
            model.module.opt.zero_grad()
            self.lambda_opt.zero_grad()

            dist_loss.backward(retain_graph=True)
            dist_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=2.0)
            model.module.opt.step()
            self.lambda_opt.step()

        t4 = time.time()    

        st = f"Batch time {t2-t1}, Forward pass time {t3-t2}, Backprop time {t4-t3}"
        return metrics, st

    def _mse_update(self, model, batch, step, eval):
        metrics = dict()

        t1 = time.time()
        ## Batch
        b_im, b_dist, _ = batch
        b_im = b_im.to(self.device)
        t2 = time.time()

        ## Prepare Start and End Frames
        bs = b_im.shape[0]
        img_stack_size = b_im.shape[1]
        H = b_im.shape[-2]
        W = b_im.shape[-1]
        img0 = b_im[:, 0] # initial, o_0
        img1 = b_im[:, 1] # next, o_1
        imgG = b_im[:, 2] # final, o_g
        prev = b_im[:, 3:] # prev obs

        ## Loss 
        dist_pred = model(img0, imgG, prev)
        dist_label = b_dist.to(dist_pred.device).float()
        dist_loss = F.mse_loss(dist_pred, dist_label)

        metrics['loss'] = dist_loss.item()
        t3 = time.time()

        if not eval:
            model.module.opt.zero_grad()
            dist_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=2.0)
            model.module.opt.step()

        t4 = time.time()    

        st = f"Batch time {t2-t1}, Forward pass time {t3-t2}, Backprop time {t4-t3}"
        return metrics, st

    def _mse_mixed_update(self, model, batch, step, eval):
        metrics = dict()

        t1 = time.time()
        ## Batch
        b_im, b_prompt, b_dist_text, b_dist_img = batch
        b_im = b_im.to(self.device)
        b_prompt = b_prompt.to(b_im.device)
        t2 = time.time()

        ## Prepare Start and End Frames
        bs = b_im.shape[0]
        img_stack_size = b_im.shape[1]
        H = b_im.shape[-2]
        W = b_im.shape[-1]
        img0 = b_im[:, 0] # initial, o_0
        imgG = b_im[:, 1] # final, o_g image goal randomly selected
        imgG_with_text = b_im[:, 2] # final, o_g aligned with the text prompt
        prev = b_im[:, 3:] # prev obs

        ## Prepare the goal prompt
        input_ids, attn_mask = b_prompt[:, 0], b_prompt[:, 1]
        b_prompt = {"input_ids": input_ids, "attention_mask": attn_mask}

        ## Loss
        dist_pred_text = model(img0, goal_text=b_prompt, prev=prev)
        dist_pred_img = model(img0, goal_image=imgG, prev=prev)
        dist_pred_both = model(img0, goal_text=b_prompt, goal_image=imgG_with_text, prev=prev)
        dist_pred = torch.cat([dist_pred_text, dist_pred_img, dist_pred_both])
        
        dist_label_text = b_dist_text.to(dist_pred.device).float()
        dist_label_image = b_dist_img.to(dist_pred.device).float()
        dist_label = torch.cat([dist_label_text, dist_label_image, dist_label_text])
        
        dist_loss = F.mse_loss(dist_pred, dist_label)

        metrics['loss'] = dist_loss.item()
        t3 = time.time()

        if not eval:
            model.module.opt.zero_grad()
            dist_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=2.0)
            model.module.opt.step()

        t4 = time.time()    

        st = f"Batch time {t2-t1}, Forward pass time {t3-t2}, Backprop time {t4-t3}"
        return metrics, st
    
    def _mse_conf_update(self, model, batch, step, eval, confidence_params):
        assert len(confidence_params) == 2, f"There must be two confidence coefficients given: [sigma_good, sigma_bad] but {len(confidence_params)} found."

        metrics = dict()

        t1 = time.time()
        ## Batch
        b_im, b_dist, _ = batch
        b_im = b_im.to(self.device)
        t2 = time.time()

        ## Prepare Start and End Frames
        bs = b_im.shape[0]
        img_stack_size = b_im.shape[1]
        H = b_im.shape[-2]
        W = b_im.shape[-1]
        img0 = b_im[:, 0] # initial, o_0
        img1 = b_im[:, 1] # next, o_1
        imgG = b_im[:, 2] # final, o_g
        prev = b_im[:, 3:] # prev obs

        ## Loss 
        if isinstance(getattr(model, "module", model), VLD):
            dist_pred, conf = model(img0, goal_image=imgG, prev=prev)
        else:
            dist_pred, conf = model(img0, imgG, prev=prev)
        dist_label = b_dist.to(dist_pred.device).float()

        sigma_good = torch.tensor(confidence_params[0]).to(dist_pred.device)
        sigma_bad  = torch.tensor(confidence_params[1]).to(dist_pred.device)

        # likelihoods -----------------------------------------------------
        err = dist_pred - dist_label
        ll_good = self._gaussian_log_likelihood(err, sigma_good)
        ll_bad = self._gaussian_log_likelihood(err, sigma_bad)

        log_likelihood = torch.logaddexp(
                torch.log(conf)   + ll_good,
                torch.log1p(-conf) + ll_bad
        )
        dist_loss = -log_likelihood.mean()

        metrics['loss'] = torch.square(err).mean().item()
        metrics['total_loss'] = dist_loss.item()
        metrics['avg_conf'] = conf.mean().item()
        t3 = time.time()

        if not eval:
            model.module.opt.zero_grad()
            dist_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=2.0)
            model.module.opt.step()

        t4 = time.time()    

        st = f"Batch time {t2-t1}, Forward pass time {t3-t2}, Backprop time {t4-t3}"
        return metrics, st

    def _mse_mixed_conf_update(self, model, batch, step, eval, confidence_params):

        """
        Performs one update step using a two-component Gaussian mixture:
        p(x) = conf * N(0, sigma_good^2) + (1 - conf) * N(0, sigma_bad^2).

        Returns:
        metrics: {
            'total_loss': negative log-likelihood,
            'mse': mean squared error,
            'avg_conf': average model confidence
        }
        timing: human-readable string of timings
        """
        assert len(confidence_params) == 2, f"There must be two confidence coefficients given: [sigma_good, sigma_bad] but {len(confidence_params)} found."

        metrics = dict()

        t1 = time.time()
        ## Batch
        b_im, b_prompt, b_dist_text, b_dist_img = batch
        b_im = b_im.to(self.device)
        b_prompt = b_prompt.to(b_im.device)
        t2 = time.time()

        ## Prepare Start and End Frames
        bs = b_im.shape[0]
        img_stack_size = b_im.shape[1]
        H = b_im.shape[-2]
        W = b_im.shape[-1]
        img0 = b_im[:, 0] # initial, o_0
        imgG = b_im[:, 1] # final, o_g image goal randomly selected
        imgG_with_text = b_im[:, 2] # final, o_g aligned with the text prompt
        prev = b_im[:, 3:] # prev obs

        ## Prepare the goal prompt
        input_ids, attn_mask = b_prompt[:, 0], b_prompt[:, 1]
        b_prompt = {"input_ids": input_ids, "attention_mask": attn_mask}

        ## Loss 
        
        dist_pred_text, conf_text = model(img0, goal_text=b_prompt, prev=prev)
        dist_pred_img, conf_img = model(img0, goal_image=imgG, prev=prev)
        dist_pred_both, conf_both = model(img0, goal_text=b_prompt, goal_image=imgG_with_text, prev=prev)
        dist_pred = torch.cat([dist_pred_text, dist_pred_img, dist_pred_both])
        conf = torch.cat([conf_text, conf_img, conf_both])

        dist_label_text = b_dist_text.to(dist_pred.device).float()
        dist_label_img = b_dist_img.to(dist_pred.device).float()
        dist_label = torch.cat([dist_label_text, dist_label_img, dist_label_text])

        sigma_good = torch.tensor(confidence_params[0]).to(dist_pred.device)
        sigma_bad  = torch.tensor(confidence_params[1]).to(dist_pred.device)

        # likelihoods -----------------------------------------------------
        err = dist_pred - dist_label
        ll_good = self._gaussian_log_likelihood(err, sigma_good)
        ll_bad = self._gaussian_log_likelihood(err, sigma_bad)

        log_likelihood = torch.logaddexp(
                torch.log(conf)   + ll_good,
                torch.log1p(-conf) + ll_bad
        )
        dist_loss = -log_likelihood.mean()

        metrics['loss'] = torch.square(err).mean().item()
        metrics['total_loss'] = dist_loss.item()
        metrics['avg_conf'] = conf.mean().item()
        t3 = time.time()

        if not eval:
            model.module.opt.zero_grad()
            dist_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=2.0)
            model.module.opt.step()

        t4 = time.time()    

        st = f"Batch time {t2-t1}, Forward pass time {t3-t2}, Backprop time {t4-t3}"
        return metrics, st

    def _mse_mixed_conf_update2(self, model, batch, step, eval, confidence_params):

        """
        Performs one update step using a two-component Gaussian mixture:
        p(x) = conf * N(0, sigma_good^2) + (1 - conf) * N(0, sigma_bad^2).

        Returns:
        metrics: {
            'total_loss': negative log-likelihood,
            'mse': mean squared error,
            'avg_conf': average model confidence
        }
        timing: human-readable string of timings
        """
        assert len(confidence_params) == 2, f"There must be two confidence coefficients given: [sigma_good, sigma_bad] but {len(confidence_params)} found."

        metrics = dict()

        t1 = time.time()
        ## Batch
        b_im, b_dist, _, b_im_text, b_text, b_dist_text = batch
        b_im = b_im.to(self.device)
        b_im_text.to(b_im.device)
        b_text = b_text.to(b_im.device)
        t2 = time.time()

        ## Prepare Start and End Frames
        bs = b_im.shape[0]
        img_stack_size = b_im.shape[1]
        H = b_im.shape[-2]
        W = b_im.shape[-1]
        img0 = b_im[:, 0] # initial, o_0
        imgG = b_im[:, 1] # final, o_g image goal randomly selected
        prev = b_im[:, 2:] # prev obs
        
        # Prepare text goals
        text_bs = bs // 4
        assert text_bs > 0, "Text batch size must be greater than 0"
        b_dist_text = b_dist_text[:text_bs]

        b_im_text = b_im_text[:text_bs]
        img0_text = b_im_text[:, 0] # initial, o_0
        imgG_text = b_im_text[:, 1] # final, o_g image goal randomly selected
        prev_text = b_im_text[:, 2:] # prev obs


        ## Prepare the goal prompt
        b_text = b_text[:text_bs]
        input_ids, attn_mask = b_text[:, 0], b_text[:, 1]
        b_text = {"input_ids": input_ids, "attention_mask": attn_mask}

        ## Loss 
        
        dist_pred_img, conf_img = model(img0, goal_image=imgG, prev=prev)
        dist_pred_text, conf_text = model(img0_text, goal_text=b_text, prev=prev_text)
        dist_pred_both, conf_both = model(img0_text, goal_text=b_text, goal_image=imgG_text, prev=prev_text)
        dist_pred = torch.cat([dist_pred_img, dist_pred_text, dist_pred_both])
        conf = torch.cat([conf_img, conf_text, conf_both])

        dist_label_img = b_dist.to(dist_pred.device).float()
        dist_label_text = b_dist_text.to(dist_pred.device).float()
        dist_label = torch.cat([dist_label_img, dist_label_text, dist_label_text])

        sigma_good = torch.tensor(confidence_params[0]).to(dist_pred.device)
        sigma_bad  = torch.tensor(confidence_params[1]).to(dist_pred.device)

        # likelihoods -----------------------------------------------------
        err = dist_pred - dist_label
        ll_good = self._gaussian_log_likelihood(err, sigma_good)
        ll_bad = self._gaussian_log_likelihood(err, sigma_bad)

        log_likelihood = torch.logaddexp(
                torch.log(conf)   + ll_good,
                torch.log1p(-conf) + ll_bad
        )
        dist_loss = -log_likelihood.mean()

        metrics['loss'] = torch.square(err).mean().item()
        metrics['total_loss'] = dist_loss.item()
        metrics['avg_conf'] = conf.mean().item()
        t3 = time.time()

        if not eval:
            model.module.opt.zero_grad()
            dist_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=2.0)
            model.module.opt.step()

        t4 = time.time()    

        st = f"Batch time {t2-t1}, Forward pass time {t3-t2}, Backprop time {t4-t3}"
        return metrics, st

    @staticmethod
    def _gaussian_log_likelihood(err: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """
        Compute the element-wise log-likelihood of error under N(0, sigma^2).
        """
        return -0.5 * (err / sigma)**2 - torch.log(sigma)