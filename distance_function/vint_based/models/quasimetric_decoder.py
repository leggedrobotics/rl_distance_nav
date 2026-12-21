import torch
import torch.nn as nn
import torchqmet

from PIL import Image
from torchvision import transforms, models
from transformers import AutoModel, AutoImageProcessor
from typing import Optional, Dict, Union
from warmup_scheduler import GradualWarmupScheduler
from efficientnet_pytorch import EfficientNet


class QuasimetricDistanceDecoder(nn.Module):
    def __init__(
        self,
        device: str = "cuda",
        encoder_type: str = "dinov2-base",
        freeze_encoder: bool = False,
        decoder_layers: int = 4,
        nhead: int = 8,
        distance_type: str = "iqe",
        distance_kwargs: Optional[Dict] = None,
        lr: float = 1e-4,
        scheduler_config=None,
    ):
        """
        encoder_type: one of "dinov2-base", "resnet50", or "efficientnet-{b0,...}"
        pretrained: if True, loads pretrained weights (HF for DINO; torchvision/EfficientNet for others)
        freeze_encoder: whether to freeze encoder weights
        distance_type: one of "iqe" or "mrn"
        distance_kwargs: params for the chosen torchqmet module
        """
        super().__init__()
        self.device = torch.device(device)
        self.encoder_type = encoder_type.lower()

        # 1) Setup preprocessing and encoder
        if self.encoder_type.startswith("dinov2"):
            # DINOv2 via HF
            hf_model_id = f"facebook/{self.encoder_type}"
            self.processor = AutoImageProcessor.from_pretrained(hf_model_id, use_fast=False)
            self.tensor_proc = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            self.encoder = AutoModel.from_pretrained(hf_model_id).to(self.device)
            if freeze_encoder:
                for p in self.encoder.parameters():
                    p.requires_grad = False
            self.embed_dim = self._get_embed_dim()
        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")

        # 2) decoders 
        self.decoder_blks_obs = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=self.embed_dim,
                nhead=nhead,
                activation="gelu"
            ) for _ in range(decoder_layers)
        ])

        self.decoder_blks_goal = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=self.embed_dim,
                nhead=nhead,
                activation="gelu"
            ) for _ in range(decoder_layers)
        ])

        # 3) instantiate the quasimetric
        dt = distance_type.lower()
        kwargs = distance_kwargs or {}
        if dt == "iqe":
            self.qdist = torchqmet.IQE(self.embed_dim, **kwargs)
        elif dt == "mrn":
            self.qdist = torchqmet.MRN(self.embed_dim, **kwargs)
        else:
            raise ValueError(f"Unsupported distance_type: {distance_type}")

        self.to(self.device)

        # 4) optimizer & scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr)
        self.scheduler = self._get_scheduler(scheduler_config)

    def _get_scheduler(self, config):
        scheduler = None
        if config and config.get("scheduler"):
            sched = config["scheduler"].lower()
            if sched == "cosine":
                print("Using cosine annealing with T_max", config["epochs"])
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.opt, T_max=config["epochs"]
                )
            elif sched == "linear":
                print("Using linear scheduler with total_iters", config["total_iters"])
                scheduler = torch.optim.lr_scheduler.LinearLR(
                    self.opt,
                    total_iters=config["total_iters"],
                    start_factor=config["start_factor"],
                )
            else:
                raise ValueError(f"Scheduler {sched} not supported")

            if config.get("warmup", False):
                print("Using warmup scheduler")
                scheduler = GradualWarmupScheduler(
                    self.opt,
                    multiplier=1,
                    total_epoch=config["warmup_epochs"],
                    after_scheduler=scheduler,
                )
        return scheduler

    def _get_embed_dim(self) -> int:
        # only for DINO
        dummy = torch.randn(1, 3, 224, 224, device=self.device)
        with torch.no_grad():
            tokens = self.encoder(dummy)["last_hidden_state"]
        return tokens.shape[-1]

    def preprocess(self, images: Union[Image.Image, torch.Tensor, list]) -> torch.Tensor:
        if self.encoder_type.startswith("dinov2"):
            if torch.is_tensor(images):
                return self.tensor_proc(images.float() / 255.0).to(self.device)
            out = self.processor(images=images, return_tensors="pt")
            return out["pixel_values"].to(self.device)
        else:
            if torch.is_tensor(images):
                return images.to(self.device)
            if isinstance(images, list):
                tensors = [self.tensor_proc(img) for img in images]
                return torch.stack(tensors).to(self.device)
            return self.tensor_proc(images).unsqueeze(0).to(self.device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder_type.startswith("dinov2"):
            tokens = self.encoder(x)["last_hidden_state"]
            return tokens

    def forward(self, image_I: torch.Tensor, image_G: torch.Tensor, prev=None):
        B = image_I.shape[0]
        imgs = torch.cat([image_I, image_G], dim=0)
        imgs_encoded = self.encode(imgs)
        tokens_I = imgs_encoded[:B]
        tokens_G = imgs_encoded[B:]

        tokens_I = tokens_I.transpose(0, 1)
        tokens_G = tokens_G.transpose(0, 1)

        for blk1, blk2 in zip(self.decoder_blks_obs, self.decoder_blks_goal):
            tokens_I_out = blk1(tokens_I, tokens_G)
            tokens_G_out = blk2(tokens_G, tokens_I)

            tokens_I = tokens_I_out
            tokens_G = tokens_G_out
        
        z1 = tokens_I[0]
        z2 = tokens_G[0]

        return self.qdist(z1, z2)
