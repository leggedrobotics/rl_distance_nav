import torch
import torch.nn as nn
from contextlib import nullcontext

from vint_based.models.classic_decoder import DistanceModel


class DistanceConfidenceModel(DistanceModel):
    """
    Extends DistanceModel to also output a confidence score for distance predictions.
    Adds a confidence head and optional freezing of decoder parameters.
    """
    def __init__(
        self,
        device: str = "cuda",
        dino_model_name: str = 'dinov2-base',
        freeze_encoder: bool = True,
        freeze_decoder: bool = True,
        decoder_layers: int = 2,
        nhead: int = 8,
        use_relu: bool = False,
        lr: float = 1e-4,
        scheduler_config = None,
    ):
        # Initialize base DistanceModel
        super().__init__(
            device=device,
            dino_model_name=dino_model_name,
            freeze_encoder=freeze_encoder,
            decoder_layers=decoder_layers,
            nhead=nhead,
            use_relu=use_relu,
            lr=lr,
            scheduler_config=scheduler_config,
        )

        # Confidence head on top of the same decoder output
        self.confidence_head = nn.Sequential(
            nn.Linear(self.embed_dim, 1),
            nn.Sigmoid()
        )

        # Optionally freeze decoder and distance head
        self.freeze_decoder = freeze_decoder
        if freeze_decoder:
            for param in self.decoder.parameters():
                param.requires_grad = False

        # rebuild optimizer and scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr)
        self.scheduler = self.get_scheduler(scheduler_config)

    def decode(self, tokens_I: torch.Tensor, tokens_G: torch.Tensor):
        """
        Overrides decode to return both distance and confidence.
        """
        # Transformer expects [seq_len, batch, embed_dim]
        tokens_I = tokens_I.transpose(0, 1)
        tokens_G = tokens_G.transpose(0, 1)

        context = torch.no_grad() if self.freeze_decoder else nullcontext()
        with context:
            decoder_out = self.decoder(tgt=tokens_I, memory=tokens_G)

        # Use first token output (CLS-like) for predictions
        output = decoder_out[0]
        dist = self.dist_proj(output)
        conf = self.confidence_head(output)
        return dist, conf, output

    def forward(self, image_I: torch.Tensor, image_G: torch.Tensor, prev=None, return_last_hidden_state=False):
        """
        Forward pass producing distance and confidence.
        """
        B = image_I.shape[0]
        imgs = torch.cat([image_I, image_G], dim=0)
        imgs_encoded = self.encode(imgs)
        tokens_I, tokens_G = imgs_encoded[:B], imgs_encoded[B:]

        dist, conf, last_hidden_state = self.decode(tokens_I, tokens_G)
        dist = dist.squeeze(-1)
        conf = conf.squeeze(-1)
        if return_last_hidden_state:
            return dist, conf, last_hidden_state
        return dist, conf
