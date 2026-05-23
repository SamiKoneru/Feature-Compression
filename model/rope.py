"""Rotary position embeddings (RoPE).

Applied to queries and keys inside attention. Replaces learned absolute
position embeddings, which impede induction-head formation on synthetic
recall tasks (the empirical reason the associative-recall task wouldn't
train past 4 keys with absolute PE).
"""
import torch


def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    """Returns (cos, sin), each (seq_len, head_dim)."""
    assert head_dim % 2 == 0, "RoPE needs an even head_dim"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)            # (seq_len, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)     # (seq_len, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """x: (B, H, T, head_dim); cos, sin: (T, head_dim). Returns rotated x."""
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + _rotate_half(x) * sin
