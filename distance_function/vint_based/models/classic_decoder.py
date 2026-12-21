import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from transformers import AutoModel, AutoImageProcessor
from typing import Union, List
from warmup_scheduler import GradualWarmupScheduler
from contextlib import nullcontext

class DistanceModel(nn.Module):
    def __init__(
        self,
        device: str = "cuda",
        dino_model_name: str = 'dinov2-base',
        freeze_encoder: bool = False,
        decoder_layers: int = 2,
        nhead: int = 8,
        use_relu: bool = False,
        lr: float = 1e-4,
        scheduler_config = None,
    ):
        """
        Initializes the DistanceModel with an encoder (DINOv2) and a Transformer decoder.
        
        Args:
            device (str): Device to run the model.
            dino_model_name (str): Name of the DINOv2 model variant.
            freeze_encoder (bool): Whether to freeze the encoder parameters.
            decoder_layers (int): Number of layers in the Transformer decoder.
            nhead (int): Number of attention heads in the decoder.
            lr (float): Learning rate for optimizers.
        """
        super().__init__()
        
        # Load the image processor and the DINO model from Hugging Face.
        hf_model_id = f"facebook/{dino_model_name}"
        self.processor = AutoImageProcessor.from_pretrained(hf_model_id, use_fast=False)
        self.tensor_processor = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.img_size = 224
        self.dino = AutoModel.from_pretrained(hf_model_id)
        
        # Optionally freeze the encoder's (DINO's) parameters.
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for param in self.dino.parameters():
                param.requires_grad = False

        # Determine the embedding dimension using a dummy forward pass.
        self.image_tokens_len, self.embed_dim = self._get_embed_dim()
        
        # Build the Transformer decoder.
        decoder_layer = nn.TransformerDecoderLayer(d_model=self.embed_dim, nhead=nhead, activation="gelu")
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_layers)
        
        # Build the prediction head.
        if use_relu:
            self.dist_proj = nn.Sequential(
                    nn.Linear(self.embed_dim, 1),
                    nn.ReLU()
                )
        else:
            self.dist_proj = nn.Sequential(nn.Linear(self.embed_dim, 1))

        # AdamW optimizer.
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr)
        self.scheduler = self.get_scheduler(scheduler_config)

    def get_scheduler(self, config):
        scheduler = None
        if config is not None and config["scheduler"] is not None:
            config["scheduler"] = config["scheduler"].lower()
            if config["scheduler"] == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.opt, T_max=config["epochs"], eta_min=config["eta_min"]
                )
            elif config["scheduler"] == "linear":
                scheduler = torch.optim.lr_scheduler.LinearLR(
                    self.opt, total_iters=config["total_iters"], start_factor=config["start_factor"]
                )
            else:
                raise ValueError(f"Scheduler {config['scheduler']} not supported")

            if config["warmup"]:
                scheduler = GradualWarmupScheduler(
                    self.opt,
                    multiplier=1,
                    total_epoch=config["warmup_epochs"],
                    after_scheduler=scheduler,
                )

        return scheduler

    def _get_embed_dim(self) -> int:
        """
        Pass a dummy image through the DINO encoder to determine the embedding dimension.
        The encoder output is assumed to be a dictionary with key 'last_hidden_state'
        of shape [B, num_tokens, embed_dim].
        """
        dummy = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            tokens = self.dino(dummy)['last_hidden_state']
        return tokens.shape[-2], tokens.shape[-1]
    
    def preprocess(self, images: Union[list, Image.Image, torch.Tensor]) -> torch.Tensor:
        """
        Preprocess the input images using either a list of images or tensors.
        
        Args:
            images (Union[list, PIL.Image.Image, torch.Tensor]): One or more images.
        
        Returns:
            torch.Tensor: A batch of processed images.
        """
        if torch.is_tensor(images):
            if images.shape[-1] == 3:
                if images.ndim == 4:
                    images = images.permute(0, 3, 1, 2) # → [B, 3, H, W]
                elif images.ndim == 3:
                    images = images.permute(2, 0, 1) # → [3, H, W]

            return self.tensor_processor(images.to(torch.float32).div(255.0))
        elif isinstance(images, list) or isinstance(images, Image.Image):
            processed = self.processor(images=images, return_tensors="pt")
            return processed["pixel_values"]
        raise ValueError("Unrecognized image type given for processing.")
    
    def encode(self, image: torch.Tensor, output_type='last_hidden_state') -> torch.Tensor:
        """
        Encodes an image using the DINO encoder.
        
        Args:
            image (torch.Tensor): Image tensor of shape [B, 3, H, W].
        
        Returns:
            torch.Tensor: Encoder output tokens of shape [B, num_tokens, embed_dim] or [B, embed_dim].
        """
        context = torch.no_grad() if self.freeze_encoder else nullcontext()
        with context:
            return self.dino(image)[output_type]

    def decode(self, tokens_I: torch.Tensor, tokens_G: torch.Tensor, return_last_hidden_state=False) -> torch.Tensor:
        """
        Decodes the tokens using a Transformer decoder.
        
        Args:
            tokens_I (torch.Tensor): Encoder tokens from the query image; shape [B, num_tokens, embed_dim].
            tokens_G (torch.Tensor): Encoder tokens from the key/value image; shape [B, num_tokens, embed_dim].
        
        Returns:
            torch.Tensor: The output prediction (typically using the CLS token after decoding).
        """
        # Transformer expects input shape [sequence_length, batch_size, embed_dim].
        tokens_I = tokens_I.transpose(0, 1)
        tokens_G = tokens_G.transpose(0, 1)
        
        decoder_out = self.decoder(tgt=tokens_I, memory=tokens_G)
        output = decoder_out[0]  # shape: [B, embed_dim]
        dist = self.dist_proj(output)
        if return_last_hidden_state:
            return dist, output
        return dist

    def forward(self, image_I: torch.Tensor, image_G: torch.Tensor, prev=None, return_last_hidden_state=False) -> torch.Tensor:
        """
        Forward pass that processes two images: first encode then decode.
        
        Args:
            image_I (torch.Tensor): Query image tensor; shape: [B, 3, H, W].
            image_G (torch.Tensor): Key/Value image tensor; shape: [B, 3, H, W].
        
        Returns:
            torch.Tensor: The final output prediction.
        """
        # Encode both images.
        B = image_I.shape[0]
        imgs = torch.cat([image_I, image_G], dim=0)
        imgs_encoded = self.encode(imgs)
        tokens_I = imgs_encoded[:B]
        tokens_G = imgs_encoded[B:]
        
        # Now decode the tokens.
        if return_last_hidden_state:
            distance, last_hidden = self.decode(tokens_I, tokens_G, return_last_hidden_state=True)
            return distance.squeeze(-1), last_hidden

        output = self.decode(tokens_I, tokens_G, return_last_hidden_state=False)
        return output.squeeze(-1)
