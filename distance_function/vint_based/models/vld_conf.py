import torch
import torch.nn as nn
from typing import Union, Dict, Optional
from transformers import CLIPTextModel, CLIPTokenizer

from vint_based.models.vld import VLD

class VLDConfidence(VLD):
    """
    Extends VLD to output both distance prediction and confidence score,
    reusing VLD.forward for encoding and decoding.
    """
    def __init__(
        self,
        device: str = "cuda",
        dino_model_name: str = 'dinov2-base',
        clip_version: str = "openai/clip-vit-base-patch32",
        freeze_encoder: bool = True,
        freeze_clip: bool = True,
        freeze_decoder: bool = False,
        decoder_layers: int = 4,
        nhead: int = 8,
        use_relu: bool = False,
        text_tokens_len: int = 32,
        lr: float = 1e-4,
        scheduler_config = None,
        use_positional: bool = True,
        use_modality: bool = True,
    ):
        # Initialize base VLD
        super().__init__(
            device=device,
            dino_model_name=dino_model_name,
            clip_version=clip_version,
            freeze_encoder=freeze_encoder,
            freeze_clip=freeze_clip,
            decoder_layers=decoder_layers,
            nhead=nhead,
            use_relu=use_relu,
            text_tokens_len=text_tokens_len,
            lr=lr,
            scheduler_config=scheduler_config,
            use_positional=use_positional,
            use_modality=use_modality,
        )

        # Confidence head to predict confidence from CLS embedding
        self.confidence_head = nn.Sequential(
            nn.Linear(self.embed_dim, 1),
            nn.Sigmoid(),
        )

        # Optionally freeze decoder
        if freeze_decoder:
            for param in self.decoder.parameters():
                param.requires_grad = False

        # Rebuild optimizer and scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr)
        self.scheduler = self.get_scheduler(scheduler_config)

    def forward(
        self,
        image_I: torch.Tensor,
        goal_text: Optional[Dict[str, torch.Tensor]] = None,
        goal_image: Optional[torch.Tensor] = None,
        prev=None,
        return_last_hidden_state: bool = False
    ) -> Union[torch.Tensor, tuple]:
        """
        Forward pass producing both distance and confidence.
        """
        # Use VLD to compute distance and get CLS token embedding
        dist, cls_embed = super().forward(
            image_I,
            goal_text,
            goal_image,
            prev=prev,
            return_last_hidden_state=True
        )

        # Compute confidence
        conf = self.confidence_head(cls_embed).squeeze(-1)

        if return_last_hidden_state:
            return dist, conf, decoder_out
        return dist, conf
