import torch
import torch.nn as nn
import torchqmet

from PIL import Image
from torchvision import transforms, models
from transformers import AutoModel, AutoImageProcessor
from typing import Optional, Dict, Union
from warmup_scheduler import GradualWarmupScheduler
from efficientnet_pytorch import EfficientNet


class QuasimetricDistanceModel(nn.Module):
    def __init__(
        self,
        device: str = "cuda",
        encoder_type: str = "dinov2-base",
        pretrained: bool = True,
        freeze_encoder: bool = False,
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

        elif self.encoder_type == "resnet50":
            self.processor = None
            self.tensor_proc = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            resnet = models.resnet50(pretrained=pretrained).to(self.device)
            if pretrained and freeze_encoder:
                for p in resnet.parameters():
                    p.requires_grad = False
            fc_in = resnet.fc.in_features
            modules = list(resnet.children())[:-1]
            
            self.encoder = nn.Sequential(*modules)
            self.embed_dim = fc_in

        elif self.encoder_type.startswith("efficientnet-"):
            self.processor = None
            self.tensor_proc = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            if pretrained:
                enet = EfficientNet.from_pretrained(self.encoder_type).to(self.device)
            else:
                enet = EfficientNet.from_name(self.encoder_type, in_channels=3).to(self.device)

            if pretrained and freeze_encoder:
                for p in enet.parameters():
                    p.requires_grad = False
            self.encoder = enet
            self.embed_dim = enet._fc.in_features
        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")

        # 2) instantiate the quasimetric
        dt = distance_type.lower()
        kwargs = distance_kwargs or {}
        if dt == "iqe":
            self.qdist = torchqmet.IQE(self.embed_dim, **kwargs)
        elif dt == "mrn":
            self.qdist = torchqmet.MRN(self.embed_dim, **kwargs)
        else:
            raise ValueError(f"Unsupported distance_type: {distance_type}")

        self.to(self.device)

        # 3) optimizer & scheduler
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
            return tokens[:, 0]
        elif self.encoder_type == "resnet50":
            feats = self.encoder(x)  # B, C, 1, 1
            return feats.view(feats.size(0), -1)
        else:
            # EfficientNet
            feats = self.encoder.extract_features(x)
            pooled = self.encoder._avg_pooling(feats)
            return pooled.view(pooled.size(0), -1)

    def forward(self, tokens_I: torch.Tensor, tokens_G: torch.Tensor, prev=None):
        z1 = self.encode(tokens_I)
        z2 = self.encode(tokens_G)
        return self.qdist(z1, z2)
