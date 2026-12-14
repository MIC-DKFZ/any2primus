import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryAttentionPooling(nn.Module):
    """
    Permutation-invariant slice aggregation via a learnable task query.

    Given slice embeddings H ∈ R^(B×S×D) and query q ∈ R^D:
        a = softmax(H q / sqrt(D))   ∈ R^(B×S)
        v = Hᵀ a                     ∈ R^(B×D)

    This is the primary contribution for temporal/slice aggregation in the paper,
    outperforming average pooling, median pooling, LSTM, and Transformer alternatives
    while using minimal parameters.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.scale = embed_dim**-0.5

    def forward(
        self,
        H: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            H:    (B, S, D) — slice embeddings
            mask: (B, S)    — True for valid slices, False for padding

        Returns:
            v:       (B, D) — volume embedding
            weights: (B, S) — attention weights (for heatmap generation)
        """
        # (B, S, D) × (D,) → (B, S)
        scores = torch.einsum("bsd,d->bs", H, self.query) * self.scale
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)  # (B, S)
        v = torch.einsum("bs,bsd->bd", weights, H)  # (B, D)
        return v, weights
