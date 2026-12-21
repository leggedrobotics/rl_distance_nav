import torch
import torch.nn as nn

from warmup_scheduler import GradualWarmupScheduler
from transformers import AutoImageProcessor, AutoModel
from torchvision import transforms
from typing import Union, List
from PIL import Image

from vint_based.models.classic_decoder import DistanceModel
from vint_based.models.utils import LearnedPositionalEncoding

class LateFusionDistanceModel(DistanceModel):
    """
    Extends DistanceModel for late-fusion of context, current, and goal views via
    a TransformerEncoder followed by an MLP head.
    """
    def __init__(
        self,
        device: str = "cuda",
        dino_model_name: str = 'dinov2-base',
        freeze_encoder: bool = False,
        decoder_layers: int = 2,
        nhead: int = 8,
        context_size: int = 5,
        lr: float = 1e-4,
        scheduler_config = None,
    ):
        # initialize backbone (processor, dino, scheduler)
        super().__init__(
            device=device,
            dino_model_name=dino_model_name,
            freeze_encoder=freeze_encoder,
            decoder_layers=0,  # we override decoder with TransformerEncoder
            nhead=nhead,
            lr=lr,
            scheduler_config=scheduler_config,
        )

        # positional encoding for sequence
        self.pos_encoder = LearnedPositionalEncoding(self.embed_dim, context_size + 2)

        # override decoder: use TransformerEncoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=nhead,
            activation="gelu",
        )
        self.decoder = nn.TransformerEncoder(enc_layer, num_layers=decoder_layers)

        # late-fusion head
        self.context_size = context_size
        self.dist_proj = nn.Sequential(
            nn.Linear(self.embed_dim * (context_size + 2), 1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Linear(512, 1)
        )

        # rebuild optimizer and scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr)
        self.scheduler = self.get_scheduler(scheduler_config)

    def forward(
        self,
        image_I: torch.Tensor,
        image_G: torch.Tensor,
        prev: torch.Tensor
    ) -> torch.Tensor:
        """
        image_I: (B,3,H,W), image_G: (B,3,H,W), prev: (B, N, 3, H, W)
        returns: (B,) distance predictions
        """
        imgs = torch.cat([prev, image_I.unsqueeze(1), image_G.unsqueeze(1)], dim=1)
        B, Vq = imgs.shape[:2]
        
        # encode each image via pooler_output
        imgs = imgs.view(B * Vq, *imgs.shape[2:])
        tokens_I = self.encode(imgs, output_type='pooler_output') # [B*V, D]
        # reshape to sequence: (B, Vq, E)
        tokens_I = tokens_I.view(Vq, B, -1)

        # positional encoding + transformer encoder
        tokens_I = self.pos_encoder(tokens_I)
        enc_out = self.decoder(tokens_I)  # (Vq, B, E)

        # flatten sequence dimension and project
        flat = enc_out.transpose(0, 1).contiguous().view(B, -1)  # (B, Vq*E)
        dist = self.dist_proj(flat)
        return dist.squeeze(-1)
