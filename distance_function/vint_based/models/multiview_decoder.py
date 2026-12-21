import torch
import torch.nn as nn

from vint_based.models.classic_decoder import DistanceModel
from vint_based.models.utils import ViewAttention, _TokenAggregationMixin


class MultiViewDistanceModel(_TokenAggregationMixin, DistanceModel):
    """DistanceModel with optional ViewAttention across the *V* query views."""

    def __init__(self, *args,
                 use_view_attention: bool = False,
                 use_view_positional: bool = False,
                 view_att_nhead: int = 8,
                 view_att_layers: int = 1,
                 temporal_only: bool = False,
                 max_views: int = 5,
                 **kwargs):
        _TokenAggregationMixin.__init__(self)
        DistanceModel.__init__(self, *args, **kwargs)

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
        if 'scheduler_config' in kwargs:
            self.scheduler = self.get_scheduler(kwargs['scheduler_config'])
        else:
            self.scheduler = None

    # ------------------------------------------------------------------
    def forward(self, image_I: torch.Tensor, image_G: torch.Tensor, prev: torch.Tensor, return_last_hidden_state=False) -> torch.Tensor:
        image_I = torch.cat([prev, image_I.unsqueeze(1)], dim=1)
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

        # ---- Encode single goal image -------------------------------
        tokens_G = self.encode(image_G)                      # [B, T, D]

        # ---- Decode & predict ---------------------------------------
        if return_last_hidden_state:
            dist, last_hidden = self.decode(tokens_I, tokens_G, return_last_hidden_state=True)
            return dist.squeeze(-1), last_hidden
 
        dist = self.decode(tokens_I, tokens_G)
        return dist.squeeze(-1)


class MultiViewDistanceConfidenceModel(MultiViewDistanceModel):
    def __init__(self, *args, freeze_decoder=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.confidence_head = nn.Sequential(
            nn.Linear(self.embed_dim, 1),
            nn.Sigmoid()
        )
        self.freeze_decoder = freeze_decoder
        if freeze_decoder:
            for param in self.decoder.parameters():
                param.requires_grad = False

        # rebuild optimizer and scheduler
        self.opt = torch.optim.AdamW(self.parameters(), lr=kwargs['lr'])
        if 'scheduler_config' in kwargs:
            self.scheduler = self.get_scheduler(kwargs['scheduler_config'])
        else:
            self.scheduler = None

    def forward(self, image_I, image_G, prev, return_last_hidden_state=False):
        # Call base class forward, always requesting last_hidden_state
        dist, last_hidden = super().forward(
            image_I, image_G, prev, return_last_hidden_state=True
        )  # dist: [B], last_hidden: [B, D]

        conf = self.confidence_head(last_hidden).squeeze(-1)  # [B]
        if return_last_hidden_state:
            return dist, conf, last_hidden
        return dist, conf
