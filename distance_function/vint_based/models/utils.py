import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence length dim=1."""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(1))  # shape (max_len, 1, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Tensor, shape (seq_len, batch, d_model)
        """
        seq_len = x.size(0)
        return x + self.pe[:seq_len]

class LearnedPositionalEncoding(nn.Module):
    """Absolute (learned) positional embeddings for sequences."""
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Args:
            d_model: embedding dimension
            max_len: maximum sequence length supported
        """
        super().__init__()
        # shape: (max_len, 1, d_model) so it broadcasts over batch
        self.pe = nn.Parameter(torch.zeros(max_len, 1, d_model))
        # initialize with small random values
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)
        Returns:
            x + positional embeddings (same shape)
        """
        seq_len = x.size(0)
        return x + self.pe[:seq_len]  # broadcasts over batch


class _TokenAggregationMixin:
    """Collapse *V* view‑tokens into a single set with mean‑ or CLS‑pooling."""

    def __init__(self) -> None:
        super().__init__()

    # ------------------------------------------------------------------
    def _aggregate_tokens(self, tokens: torch.Tensor, B: int, V: int) -> torch.Tensor:
        """tokens: [B*V, T, D] → [B, T, D] (or [B, 1, D] for 'cls')."""
        tokens = tokens.view(B, V, *tokens.shape[1:])  # [B, V, T, D]
        return tokens.mean(dim=1)                 # [B, T, D]


class ViewAttention(nn.Module):
    def __init__(self, embed_dim, nhead=8, num_layers=1, temporal_only=False):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.temporal_only = temporal_only

    def forward(self, x):  # x: [B, V, T, D]
        if self.temporal_only:
            return self._forward_temporal(x)
        
        return self._forward_mixed(x)

    def _forward_mixed(self, x):
        B, V, T, D = x.shape
        x = x.view(B, V*T, D).transpose(0, 1)   # → [V*T, B, D]
        x = self.encoder(x)
        return x.transpose(0, 1).view(B, V, T, D)
    
    def _forward_temporal(self, x):
        B, V, T, D = x.shape
        x = x.view(B * T, V, D).transpose(0, 1)   # → [V, B * T, D]
        x = self.encoder(x)
        return x.transpose(0, 1).contiguous().view(B, V, T, D)  
