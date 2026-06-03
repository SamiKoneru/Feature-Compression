"""
GPT model for the memory-revival experiments.

A small nanoGPT-style GPT-2 with two added knobs on GPTConfig:

- `use_rope`: rotary position embeddings instead of learned absolute. Off
  when loading pretrained GPT-2 (which uses absolute PE); see pretrained.py.

- `use_memory_attention`: when False the model is a standard GPT; when True
  the attention layers are MemoryAugmentedAttention, which supports per-token
  low-rank KV compression (the experimental hook). With no fidelity mask set
  it is mathematically identical to standard attention, so a pretrained model
  loaded with it on reproduces GPT-2's outputs.

The dataclass defaults are small (for quick local runs); pretrained.py
overrides them with the real GPT-2 config when loading weights.
"""
import math
import inspect
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F

from .rope import build_rope_cache, apply_rope


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 100
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    use_rope: bool = True                  # rotary pos emb; if False, learned absolute

    # --- memory-revival experiment knobs (see model/memory_attn.py) ---
    use_memory_attention: bool = False
    compression_scheme: str = "none"      # "none" | "fsq" | "lowrank"
    n_compress_levels: int = 8             # for FSQ quantization
    n_bits: int = 4                        # for "quant" scheme (int-n_bits K/V)
    lowrank_dim: int = 8                   # KEY rank r for "lowrank" scheme (< head_dim)
    val_lowrank_dim: int = 0               # VALUE rank; 0 => same as lowrank_dim (symmetric)
    key_qaware: bool = False               # query-aware key basis (preserve score, not key MSE)


class CausalSelfAttention(nn.Module):
    """Standard causal self-attention, with optional RoPE."""
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.scale_init = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.use_rope = config.use_rope
        if self.use_rope:
            cos, sin = build_rope_cache(config.block_size, config.n_embd // config.n_head)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.use_rope:
            q = apply_rope(q, self.rope_cos[:T], self.rope_sin[:T])
            k = apply_rope(k, self.rope_cos[:T], self.rope_sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.scale_init = 1

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        if config.use_memory_attention:
            # Local import to avoid circular dep (memory_attn imports nothing from here,
            # but keeping the dependency one-directional is tidier).
            from .memory_attn import MemoryAugmentedAttention
            self.attn = MemoryAugmentedAttention(config)
        else:
            self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        transformer = dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        )
        if not config.use_rope:
            # Learned absolute position embedding only when RoPE is off.
            transformer["wpe"] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(transformer)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'scale_init'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, (
            f"sequence length {T} exceeds block_size {self.config.block_size}"
        )
        x = self.transformer.wte(idx)
        if not self.config.use_rope:
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            x = x + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            # targets uses -100 as ignore_index (the cross_entropy default).
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizer(self, weight_decay, learn_rate, device):
        params = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for n, p in params.items() if p.dim() >= 2]
        nondecay_params = [p for n, p in params.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nondecay_params, 'weight_decay': 0.0},
        ]
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and 'cuda' in device
        return torch.optim.AdamW(
            optim_groups, lr=learn_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )

    # Convenience: iterate over the memory-augmented attention modules for
    # the experiment script to read/write per-layer state.
    def memory_layers(self):
        from .memory_attn import MemoryAugmentedAttention
        for block in self.transformer.h:
            if isinstance(block.attn, MemoryAugmentedAttention):
                yield block.attn
