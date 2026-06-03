"""
Load pretrained GPT-2 weights into the memory-augmented fork.

The fork's GPTConfig with use_rope=False reproduces the original GPT-2
architecture (learned absolute position embeddings, biased Linear layers,
weight-tied head). HuggingFace stores the attention/MLP projections as
Conv1D, whose weight is the transpose of an nn.Linear weight, so those four
weight tensors per block are transposed on load. Everything else maps by
identical name.

With use_memory_attention=True the attention layers are
MemoryAugmentedAttention (manual attention path), which is mathematically
identical to standard attention when no fidelity mask is set — so a freshly
loaded model reproduces GPT-2's outputs. Verify via the sanity loss in
experiment_pretrained.py.
"""
import torch

from model import GPT, GPTConfig

_CONFIGS = {
    "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),
    "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
    "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280),
    "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600),
}

# HF Conv1D weights are transposed relative to nn.Linear.
_TRANSPOSED = (".c_attn.weight", ".c_proj.weight", ".c_fc.weight")


def load_gpt2(
    name: str = "gpt2",
    use_memory_attention: bool = True,
    compression_scheme: str = "lowrank",
    lowrank_dim: int = 16,
    val_lowrank_dim: int = 0,
    key_qaware: bool = False,
    n_bits: int = 4,
    device: str = "cpu",
):
    """Returns (model, n_copied). model is a GPT with pretrained weights."""
    from transformers import GPT2LMHeadModel

    cfg = GPTConfig(
        block_size=1024,
        vocab_size=50257,
        use_rope=False,                     # GPT-2 uses learned absolute PE
        use_memory_attention=use_memory_attention,
        compression_scheme=compression_scheme,
        lowrank_dim=lowrank_dim,
        val_lowrank_dim=val_lowrank_dim,
        key_qaware=key_qaware,
        n_bits=n_bits,
        **_CONFIGS[name],
    )
    model = GPT(cfg)
    sd = model.state_dict()

    hf = GPT2LMHeadModel.from_pretrained(name)
    hf_sd = hf.state_dict()

    copied = 0
    for k, v in hf_sd.items():
        # HF causal-mask buffers; we build the mask on the fly.
        if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
            continue
        if k not in sd:
            continue
        w = v.t() if k.endswith(_TRANSPOSED) else v
        assert sd[k].shape == w.shape, f"shape mismatch at {k}: {sd[k].shape} vs {w.shape}"
        with torch.no_grad():
            sd[k].copy_(w)
        copied += 1

    return model.to(device), copied
