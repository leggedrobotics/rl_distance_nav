import torch
import torch.nn as nn
from transformers import CLIPTextModel, CLIPTokenizer
from contextlib import nullcontext
from typing import Union, List, Dict, Optional

from vint_based.models.utils import LearnedPositionalEncoding
from vint_based.models.classic_decoder import DistanceModel

class VLD(DistanceModel):
    def __init__(
        self,
        device: str = "cuda",
        dino_model_name: str = 'dinov2-base',
        clip_version: str = "openai/clip-vit-base-patch32",
        freeze_encoder: bool = True,
        freeze_clip: bool = True,
        decoder_layers: int = 4,
        nhead: int = 8,
        use_relu: bool = False,
        text_tokens_len: int = 32,
        lr: float = 1e-4,
        scheduler_config = None,
        use_positional: bool = True,
        use_modality: bool = True,
    ):
        """
        Args:
            device (str): torch device, e.g. "cuda"
            dino_model_name (str): DINO vision backbone name
            clip_version (str): which CLIP version for text
            freeze_encoder (bool): whether to freeze vision encoder
            freeze_clip (bool): whether to freeze CLIP text encoder
            decoder_layers (int): number of transformer decoder layers
            nhead (int): transformer decoder nhead
            use_relu (bool): use relu or gelu in decoder
            text_tokens_len (int): number of text tokens
            lr (float): learning rate
            scheduler_config: optional scheduler configuration
            use_positional (bool): use learned positional encoding for memory tokens
            use_modality (bool): use learned modality embedding for memory tokens
        """
        # 1) Initialize the vision side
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
        
        # 1) Initialize the text side
        self.text_tokens_len = text_tokens_len
        self.clip_processor = CLIPTokenizer.from_pretrained(clip_version, use_fast=False)
        self.clip_text_encoder = CLIPTextModel.from_pretrained(clip_version)
        
        self.freeze_clip = freeze_clip
        if freeze_clip:
            for p in self.clip_text_encoder.parameters():
                p.requires_grad = False

        self.text_embed_dim = self._get_text_embed_dim()
        self.text_token_projection = nn.Linear(self.text_embed_dim, self.embed_dim)

        # 3) Positional and modality embedding flags and modules ---
        self.use_positional = use_positional
        self.use_modality = use_modality
        self.pos_text = LearnedPositionalEncoding(self.embed_dim, max_len=self.text_tokens_len)
        self.pos_img  = LearnedPositionalEncoding(self.embed_dim, max_len=self.image_tokens_len)
        self.modality_embed = nn.Embedding(2, self.embed_dim)  # 0=text, 1=image

        # Rebuild optimizer and scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=lr)
        self.scheduler = self.get_scheduler(scheduler_config)

    def _get_text_embed_dim(self) -> int:
        """
        Determines the output dimension of the CLIP text encoder, by running a dummy forward pass.
        Returns:
            int: the last_hidden_state dim
        """
        dummy = ["This is a dummy sentence."]
        tokens = self.clip_processor(dummy,
                                     padding="max_length",
                                     truncation=True,
                                     max_length=self.text_tokens_len,
                                     return_tensors="pt",
        )
        with torch.no_grad():
            out = self.clip_text_encoder(**tokens)
            # last_hidden_state.shape = [B, seq_len, hidden_dim]
            return out.last_hidden_state.shape[-1]

    def preprocess_text(self, text: Union[str, List[str]]):
        """
        Tokenizes a string or list of strings for CLIP input.
        Args:
            text: string or list of strings
        Returns:
            dict with 'input_ids', 'attention_mask' as torch.Tensors
        """
        return self.clip_processor(
            text=text,
            padding="max_length",
            truncation=True,
            max_length=self.text_tokens_len,
            return_tensors="pt",
        )
    
    def encode_text(self, text: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Encodes an text using the CLIPText encoder.
        
        Args:
            text (Dict[str, torch.Tensor])
        
        Returns:
            torch.Tensor: Encoder output tokens of shape [B, text_tokens_len, embed_dim].
        """
        context = torch.no_grad() if self.freeze_clip else nullcontext()
        with context:
            return self.clip_text_encoder(**text)['last_hidden_state']

    def encode_goal(
        self,
        B: int,
        device: torch.device,
        goal_text: Optional[Dict[str, torch.Tensor]],
        goal_image: Optional[torch.Tensor],
    ) -> (torch.Tensor, torch.Tensor):
        """
        Returns:
            tokens_G: [B, total_mem_len, embed_dim]
            key_padding_mask: [B, total_mem_len]
        """
        tokens_G_list = []
        key_padding_mask_list = []

        # --- Text tokens ---
        if goal_text is not None:
            txt_out = self.clip_text_encoder(**goal_text).last_hidden_state  # [B, text_tokens_len, text_embed_dim]
            tokens_text = self.text_token_projection(txt_out)  # [B, text_tokens_len, embed_dim]
            if self.use_positional:
                tokens_text = tokens_text + self.pos_text.pe[:self.text_tokens_len].squeeze(1)
            if self.use_modality:
                pos_ids_text = torch.arange(self.text_tokens_len, device=tokens_text.device).unsqueeze(0).repeat(B, 1)
                tokens_text = tokens_text + self.modality_embed(torch.zeros_like(pos_ids_text))
            tokens_G_list.append(tokens_text)
            key_padding_mask_list.append(goal_text['attention_mask'] == 0)
        else:
            tokens_text = torch.zeros(B, self.text_tokens_len, self.embed_dim, device=device)
            if self.use_positional:
                tokens_text = tokens_text + self.pos_text.pe[:self.text_tokens_len].squeeze(1)
            if self.use_modality:
                pos_ids_text = torch.arange(self.text_tokens_len, device=device).unsqueeze(0).repeat(B, 1)
                tokens_text = tokens_text + self.modality_embed(torch.zeros_like(pos_ids_text))
            tokens_G_list.append(tokens_text)
            key_padding_mask_list.append(torch.ones(B, self.text_tokens_len, dtype=torch.bool, device=device))

        # --- Image tokens ---
        image_tokens_len = self.image_tokens_len
        if goal_image is not None:
            tokens_img = self.encode(goal_image)  # [B, image_tokens_len, embed_dim]
            if self.use_positional:
                tokens_img = tokens_img + self.pos_img.pe[:image_tokens_len].squeeze(1)
            if self.use_modality:
                pos_ids_img = torch.arange(image_tokens_len, device=tokens_img.device).unsqueeze(0).repeat(B, 1)
                tokens_img = tokens_img + self.modality_embed(torch.ones_like(pos_ids_img))
            tokens_G_list.append(tokens_img)
            key_padding_mask_list.append(torch.zeros(B, image_tokens_len, dtype=torch.bool, device=device))
        else:
            tokens_img = torch.zeros(B, image_tokens_len, self.embed_dim, device=device)
            if self.use_positional:
                tokens_img = tokens_img + self.pos_img.pe[:image_tokens_len].squeeze(1)
            if self.use_modality:
                pos_ids_img = torch.arange(image_tokens_len, device=device).unsqueeze(0).repeat(B, 1)
                tokens_img = tokens_img + self.modality_embed(torch.ones_like(pos_ids_img))
            tokens_G_list.append(tokens_img)
            key_padding_mask_list.append(torch.ones(B, image_tokens_len, dtype=torch.bool, device=device))

        tokens_G = torch.cat(tokens_G_list, dim=1)
        key_padding_mask = torch.cat(key_padding_mask_list, dim=1)
        return tokens_G, key_padding_mask

    def forward(
        self,
        image_I: torch.Tensor,
        goal_text: Optional[Dict[str, torch.Tensor]] = None,
        goal_image: Optional[torch.Tensor] = None,
        prev=None,
        return_last_hidden_state: bool = False
    ) -> torch.Tensor:
        """
        Args:
            image_I: batch of query images  [B, 3, H, W]
            goal_text: tokenized text dict, with 'input_ids' and 'attention_mask', or None
            goal_image: batch of goal images [B, 3, H, W], or None
            return_last_hidden_state (bool): If True, also return the final hidden state.

        Returns:
            dist (torch.Tensor): Distance predictions of shape [B]
            (optional) last_hidden_state (torch.Tensor): Raw CLS output embeddings [B, embed_dim]
        """
        B = image_I.shape[0]
        tokens_G, key_padding_mask = self.encode_goal(
            B, device=image_I.device, goal_text=goal_text, goal_image=goal_image
        )

        # --- vision side (query image) ---
        tokens_I = self.encode(image_I)  # [B, num_tokens, embed_dim]
        tokens_I_t = tokens_I.transpose(0, 1)
        tokens_G_t = tokens_G.transpose(0, 1)
        decoder_out = self.decoder(
            tgt=tokens_I_t,
            memory=tokens_G_t,
            memory_key_padding_mask=key_padding_mask
        )  # [seq_len, B, embed_dim]
        output = decoder_out[0]  # [B, embed_dim]
        dist = self.dist_proj(output)
        if return_last_hidden_state:
            return dist.squeeze(-1), output

        return dist.squeeze(-1)
