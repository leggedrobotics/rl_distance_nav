import torch
import torch.nn as nn
from typing import Union, Dict, Optional, List

from vint_based.models.utils import ViewAttention, _TokenAggregationMixin
from vint_based.models.vld import VLD

class MultiViewVLD(_TokenAggregationMixin, VLD):
    """
    MultiView version of VLD: processes multiple query views per sample.
    """

    def __init__(
        self,
        *args,
        use_view_attention: bool = False,
        use_view_positional: bool = False,
        view_att_nhead: int = 8,
        view_att_layers: int = 1,
        temporal_only: bool = False,
        max_views: int = 5,
        **kwargs,
    ):
        _TokenAggregationMixin.__init__(self)
        VLD.__init__(self, *args, **kwargs)
        self.max_views = max_views
        self.context_size = max_views - 1

        self.use_view_positional = use_view_positional
        if use_view_positional:
            self.view_pos = nn.Embedding(max_views, self.embed_dim)

        self.use_view_attention = use_view_attention
        if use_view_attention:
            self.view_att = ViewAttention(self.embed_dim,
                                          nhead=view_att_nhead,
                                          num_layers=view_att_layers,
                                          temporal_only=temporal_only)

        # rebuild optimizer and scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=kwargs['lr'])
        self.scheduler = self.get_scheduler(kwargs.get('scheduler_config', None))

    def forward(
        self,
        image_I: torch.Tensor,               # [B, Vq, 3, H, W]
        goal_text: Optional[Dict[str, torch.Tensor]] = None,
        goal_image: Optional[torch.Tensor] = None,
        prev: Optional[torch.Tensor] = None, # [B, V_prev, 3, H, W]
        return_last_hidden_state: bool = False
    ) -> Union[torch.Tensor, tuple]:
        """
        Args:
            image_I: [B, Vq, 3, H, W] or [B, 3, H, W] (if single view)
            prev: [B, V_prev, 3, H, W] (optional context views)
        """
        # Support prev context
        if prev is not None:
            # prev: [B, V_prev, 3, H, W], image_I: [B, 3, H, W] or [B, 1, 3, H, W]
            image_I = torch.cat([prev, image_I.unsqueeze(1) if image_I.ndim == 4 else image_I], dim=1)  # [B, V, 3, H, W]
        B, Vq = image_I.shape[:2]

        # ---- Encode query views ---------------------------------------
        tokens_I = self.encode(image_I.reshape(B * Vq, *image_I.shape[2:]))  # [B*V, T, D]
        T = tokens_I.shape[1]

        # ---- Add view‑positional bias (per patch) ---------------------
        if self.use_view_positional:
            view_ids = torch.arange(Vq, device=tokens_I.device).repeat_interleave(T)
            view_ids = view_ids.unsqueeze(0).repeat(B, 1)                   # [B, V*T]
            bias = self.view_pos(view_ids).view(B * Vq, T, -1)              # [B*V, T, D]
            tokens_I = tokens_I + bias

        # ---- Optional view attention ----------------------------------
        if self.use_view_attention:
            # Spatial mean per view → [B, V, T, D]
            tokens_I = tokens_I.view(B, Vq, T, -1)
            tokens_I = self.view_att(tokens_I).contiguous()          # [B, V, T, D]
            tokens_I = tokens_I.view(B * Vq, T, -1)

        tokens_I = self._aggregate_tokens(tokens_I, B, Vq)  # [B, T, D]

        # ----- Goal tokens (text+image) -----
        B = tokens_I.shape[0]
        B = image_I.shape[0]
        tokens_G, key_padding_mask = self.encode_goal(
            B, device=image_I.device, goal_text=goal_text, goal_image=goal_image
        )

        # ----- Decode -----
        tokens_I_t = tokens_I.transpose(0, 1)
        tokens_G_t = tokens_G.transpose(0, 1)
        decoder_out = self.decoder(
            tgt=tokens_I_t,
            memory=tokens_G_t,
            memory_key_padding_mask=key_padding_mask
        )
        output = decoder_out[0]  # [B, embed_dim]
        dist = self.dist_proj(output)
        if return_last_hidden_state:
            return dist.squeeze(-1), output

        return dist.squeeze(-1)


class MultiViewVLDConfidence(MultiViewVLD):
    """
    MultiView version of VLDConfidence: outputs both distance and confidence score.
    """

    def __init__(
        self,
        *args,
        freeze_decoder: bool = False,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.confidence_head = nn.Sequential(
            nn.Linear(self.embed_dim, 1),
            nn.Sigmoid(),
        )
        if freeze_decoder:
            for p in self.decoder.parameters():
                p.requires_grad = False

        # Rebuild optimizer and scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=kwargs['lr'])
        self.scheduler = self.get_scheduler(kwargs.get('scheduler_config', None))

    def forward(
        self,
        image_I: torch.Tensor,
        goal_text: Optional[Dict[str, torch.Tensor]] = None,
        goal_image: Optional[torch.Tensor] = None,
        prev: Optional[torch.Tensor] = None,
        return_last_hidden_state: bool = False
    ) -> Union[torch.Tensor, tuple]:
        dist, cls_embed = super().forward(
            image_I,
            goal_text,
            goal_image,
            prev=prev,
            return_last_hidden_state=True
        )
        conf = self.confidence_head(cls_embed).squeeze(-1)
        if return_last_hidden_state:
            return dist, conf, cls_embed
        return dist, conf

