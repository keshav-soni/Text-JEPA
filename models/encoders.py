"""Observation and Action Encoders for Text-JEPA.

Architecture:
- Frozen Transformer backbone (RoBERTa-base or ModernBERT-base, hidden size 768).
- Observation Head (psi_O): Attention Pooling -> Linear(1024) -> BatchNorm -> GELU -> Linear(64).
- Action Head (psi_A): Attention Pooling -> Linear(1024) -> LayerNorm -> GELU -> Linear(64).
"""

from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class LearnedAttentionPooling(nn.Module):
    """Learned attention pooling over sequence of token embeddings.

    Computes a learned query vector q that scores each token embedding,
    applying attention masking to exclude padding tokens.

    alpha_i = softmax(q^T h_i / sqrt(D'))
    output = sum_i alpha_i * h_i
    """

    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.embed_dim = embed_dim
        # Learnable query vector q
        self.query = nn.Parameter(torch.randn(embed_dim) * (1.0 / (embed_dim ** 0.5)))

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Args:

            token_embeddings: Tensor of shape [B, N, D'].
            attention_mask: Optional binary tensor [B, N] (1 for valid token, 0 for pad).

        Returns:
            Pooled vector of shape [B, D'].
        """
        # Inner product with query: [B, N, D'] @ [D'] -> [B, N]
        scores = torch.matmul(token_embeddings, self.query) / (self.embed_dim ** 0.5)

        if attention_mask is not None:
            # Mask out padding tokens with large negative value before softmax
            mask = attention_mask.bool()
            scores = scores.masked_fill(~mask, -1e9)

        weights = F.softmax(scores, dim=-1)  # [B, N]
        weights = weights.unsqueeze(-1)      # [B, N, 1]

        # Weighted sum of token embeddings: [B, D']
        pooled = torch.sum(token_embeddings * weights, dim=1)
        return pooled


class ProjectionHead(nn.Module):
    """Action pooling -> Linear -> optional hidden LayerNorm -> GELU -> Linear."""

    def __init__(
        self,
        embed_dim: int = 768,
        latent_dim: int = 64,
        use_layer_norm: bool = True,
        hidden_dim: int = 1024,
    ):
        super().__init__()
        self.pooler = LearnedAttentionPooling(embed_dim=embed_dim)
        self.proj = nn.Linear(embed_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity()
        self.activation = nn.GELU()
        self.output_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pooled = self.pooler(token_embeddings, attention_mask=attention_mask)
        hidden = self.activation(self.ln(self.proj(pooled)))
        return self.output_proj(hidden)


class ObservationProjectionHead(nn.Module):
    """Attention pooling -> Linear -> BatchNorm1d -> GELU -> unnormalized Linear."""

    def __init__(self, embed_dim: int = 768, latent_dim: int = 64, hidden_dim: int = 1024):
        super().__init__()
        self.pooler = LearnedAttentionPooling(embed_dim=embed_dim)
        self.proj = nn.Linear(embed_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.activation = nn.GELU()
        self.output_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pooled = self.pooler(token_embeddings, attention_mask=attention_mask)
        out = self.proj(pooled)
        if self.bn.training and out.shape[0] == 1:
            # Preserve singleton batches (including a final training remainder).
            # Batch variance is undefined here; use stored running statistics
            # without updating them, while keeping affine/projection gradients.
            out = F.batch_norm(
                out, self.bn.running_mean, self.bn.running_var,
                self.bn.weight, self.bn.bias, training=False, eps=self.bn.eps,
            )
        else:
            out = self.bn(out)
        return self.output_proj(self.activation(out))


class MaskedMeanPooling(nn.Module):
    """Average final-layer features over every non-padding token."""

    def forward(self, features, attention_mask=None):
        if attention_mask is None:
            return features.mean(dim=1)
        mask = attention_mask.bool()
        total = features.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1)
        return total / mask.sum(dim=1, keepdim=True).clamp_min(1)


class TextJEPAEncoders(nn.Module):
    """Shared frozen text backbone with dedicated observation and action heads.

    Sharing the frozen backbone saves significant GPU/RAM memory (~500MB)
    while maintaining separate trainable projection heads psi_O and psi_A.
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        latent_dim: int = 64,
        use_layer_norm: bool = True,
        action_dim: Optional[int] = None,
        observation_pooling: str = "learned",
    ):
        super().__init__()
        self.model_name = model_name
        self.latent_dim = latent_dim
        self.action_dim = latent_dim if action_dim is None else action_dim

        # Load backbone and strictly freeze all parameters
        self.backbone = AutoModel.from_pretrained(model_name)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        embed_dim = self.backbone.config.hidden_size  # 768 for roberta-base

        if observation_pooling == "masked_mean":
            if latent_dim != embed_dim:
                raise ValueError("Masked mean state width must equal the backbone hidden size")
            self.obs_head = MaskedMeanPooling()
        elif observation_pooling == "learned":
            self.obs_head = ObservationProjectionHead(embed_dim=embed_dim, latent_dim=latent_dim)
        else:
            raise ValueError(f"Unknown observation pooling: {observation_pooling}")

        # Action Head (psi_A)
        self.action_head = ProjectionHead(
            embed_dim=embed_dim,
            latent_dim=self.action_dim,
            use_layer_norm=use_layer_norm,
        )

    def extract_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Extracts token embeddings from the frozen backbone without grad."""
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            # outputs.last_hidden_state: [B, N, D']
            return outputs.last_hidden_state.detach()

    def encode_observation(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encodes observation/dialogue history H_t into state latent z_t.

        Returns:
            z_t: [B, latent_dim]
        """
        feats = self.extract_features(input_ids, attention_mask)
        return self.obs_head(feats, attention_mask=attention_mask)

    def encode_action(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encodes textual action a_t into action latent vector a_t.

        Returns:
            a_t: [B, action_dim]
        """
        feats = self.extract_features(input_ids, attention_mask)
        return self.action_head(feats, attention_mask=attention_mask)
