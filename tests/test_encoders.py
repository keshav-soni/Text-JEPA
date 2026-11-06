"""Unit tests for Encoders and Attention Pooling."""

import pytest
import torch
from models.encoders import LearnedAttentionPooling, ProjectionHead, TextJEPAEncoders


def test_learned_attention_pooling_shape():
    batch_size = 4
    seq_len = 16
    embed_dim = 768
    pooler = LearnedAttentionPooling(embed_dim=embed_dim)

    token_embeds = torch.randn(batch_size, seq_len, embed_dim)
    mask = torch.ones(batch_size, seq_len)
    mask[:, 10:] = 0  # Last 6 tokens are padding

    out = pooler(token_embeds, attention_mask=mask)
    assert out.shape == (batch_size, embed_dim)


def test_learned_attention_pooling_masking():
    """Verify that padding tokens do NOT affect the pooled output."""
    pooler = LearnedAttentionPooling(embed_dim=128)
    token_embeds = torch.randn(2, 8, 128)

    # First sample has 4 valid tokens; second has 4 valid tokens but different pad tokens
    mask = torch.tensor([
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0]
    ])
    token_embeds_modified = token_embeds.clone()
    token_embeds_modified[0, 4:, :] = 999.0  # Put huge values in pad positions

    out1 = pooler(token_embeds, attention_mask=mask)
    out2 = pooler(token_embeds_modified, attention_mask=mask)

    assert torch.allclose(out1[0], out2[0], atol=1e-5)


def test_projection_head():
    head = ProjectionHead(embed_dim=768, latent_dim=64, use_layer_norm=True)
    assert head.proj.in_features == 768 and head.proj.out_features == 1024
    assert isinstance(head.ln, torch.nn.LayerNorm) and head.ln.normalized_shape == (1024,)
    assert isinstance(head.activation, torch.nn.GELU)
    assert head.output_proj.in_features == 1024 and head.output_proj.out_features == 64
    assert not any(isinstance(module, torch.nn.BatchNorm1d) for module in head.modules())
    feats = torch.randn(4, 12, 768)
    out = head(feats)
    assert out.shape == (4, 64)


def test_action_projection_is_independent_of_batch_and_train_eval_mode():
    torch.manual_seed(23)
    head = ProjectionHead(embed_dim=24, latent_dim=8)
    features = torch.randn(4, 7, 24)
    mask = torch.ones(4, 7, dtype=torch.long)
    mask[:, -2:] = 0
    head.train()
    output = head(features, mask)
    singleton = head(features[:1], mask[:1])
    torch.testing.assert_close(output[:1], singleton, atol=1e-6, rtol=1e-5)
    changed = features.clone()
    changed[1:] = torch.randn_like(changed[1:]) * 100
    changed[0, -2:] = 1000  # Padding must remain irrelevant through the MLP.
    torch.testing.assert_close(head(changed, mask)[:1], singleton, atol=1e-6, rtol=1e-5)
    head.eval()
    torch.testing.assert_close(head(features, mask), output)
    torch.testing.assert_close(head(features[:1], mask[:1]), singleton)


def test_frozen_backbone():
    encoders = TextJEPAEncoders(model_name="roberta-base", latent_dim=64)

    # Backbone parameters must be strictly frozen
    for name, param in encoders.backbone.named_parameters():
        assert not param.requires_grad, f"Parameter {name} is not frozen!"

    # Observation and action heads must be trainable
    assert encoders.obs_head.proj.weight.requires_grad
    assert encoders.action_head.proj.weight.requires_grad
