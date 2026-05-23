"""
Memory-augmented causal self-attention.

Drop-in for CausalSelfAttention (same constructor + forward signature).
With the defaults (compression_scheme="none", no fidelity_mask) it behaves
identically to standard attention.

Two compression schemes
------------------------
"fsq"     : per-dim quantization of KEYS only. Lossy in value, but NOT
            cheaper in compute (compressed keys are still head_dim-wide).
            Kept for comparison / the earlier experiments.

"lowrank" : rank-r PCA approximation of KEYS and VALUES. This is the scheme
            that corresponds to a real compute saving. A compressed token's
            key/value is replaced by its rank-r reconstruction; a dot product
            against it is equivalent to an r-dimensional dot product, which
            an efficient kernel computes at cost r instead of head_dim.

            *Accuracy* here is computed via the rank-r reconstruction in the
            full head_dim space (so the math is exact and the eval is
            batched). The *FLOP saving* is reported separately by
            attention_flops(), which counts what a split-bank kernel would
            actually cost. Realizing that saving in wall-clock requires a
            custom kernel (see note at bottom) — out of scope for v0, but the
            FLOP number is the honest metric for the mechanism claim.

Experiment state (set externally, not by training)
--------------------------------------------------
  self.fidelity_mask : (B, T) bool. True = compress this token. None = all rich.
  self.last_attn_totals : (B, T). Per-key attention summed over heads+queries.
  self.access_count : (B, T). Running counter the revival policy maintains.

Calibration (lowrank only)
--------------------------
The PCA projections must be fit on real key/value statistics before use.
Set self.stash_kv = True, run some forward passes to collect k/v, then call
fit_lowrank(). utils.calibrate_lowrank() does this for a whole model.
Until fit, the projections are random-orthonormal (functional but weak).
"""
import math
import torch
import torch.nn as nn
from torch.nn import functional as F

from .rope import build_rope_cache, apply_rope


class MemoryAugmentedAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.scale_init = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.compression_scheme = config.compression_scheme
        self.n_compress_levels = config.n_compress_levels
        self.lowrank_dim = min(getattr(config, "lowrank_dim", 8), self.head_dim)

        self.use_rope = config.use_rope
        if self.use_rope:
            cos, sin = build_rope_cache(config.block_size, self.head_dim)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        # --- low-rank projection buffers (per head) ---
        # key/val_proj: (H, head_dim, r) orthonormal columns.
        # Initialized random-orthonormal so the layer is functional pre-calibration.
        r = self.lowrank_dim
        self.register_buffer("key_proj", self._random_orthonormal(self.n_head, self.head_dim, r))
        self.register_buffer("val_proj", self._random_orthonormal(self.n_head, self.head_dim, r))
        self.register_buffer("key_mean", torch.zeros(self.n_head, self.head_dim))
        self.register_buffer("val_mean", torch.zeros(self.n_head, self.head_dim))
        self.register_buffer("lowrank_fitted", torch.zeros(1, dtype=torch.bool))

        # --- experiment state (not buffers; per-run scratch) ---
        self.fidelity_mask = None
        self.last_attn_weights = None
        self.last_attn_totals = None
        self.access_count = None
        # Storing the full (B,H,T,T) attention map for every layer is heavy at
        # GPT-2 scale; only the oracle policy needs it, so it's opt-in.
        self.store_attn_weights = False

        # --- calibration state ---
        self.stash_kv = False
        self._stashed_k = None
        self._stashed_v = None

    @staticmethod
    def _random_orthonormal(n_head, d, r):
        """(n_head, d, r) with orthonormal columns per head."""
        out = torch.zeros(n_head, d, r)
        for h in range(n_head):
            a = torch.randn(d, r)
            q, _ = torch.linalg.qr(a)
            out[h] = q[:, :r]
        return out

    # ------------------------------------------------------------------
    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        hd = self.head_dim
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)  # (B, H, T, hd)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)

        if self.stash_kv:
            self._stashed_k = k.detach()
            self._stashed_v = v.detach()

        # Apply compression on RAW (un-rotated) keys/values, so the PCA
        # projection fit during calibration (also on raw keys) is consistent.
        if self.fidelity_mask is not None and self.compression_scheme != "none":
            if self.compression_scheme == "fsq":
                k = self._apply_fsq(k, self.fidelity_mask)
            elif self.compression_scheme == "lowrank":
                k, v = self._apply_lowrank(k, v, self.fidelity_mask)
            else:
                raise NotImplementedError(self.compression_scheme)

        # RoPE applied AFTER compression, to q and the mixed-fidelity k.
        if self.use_rope:
            q = apply_rope(q, self.rope_cos[:T], self.rope_sin[:T])
            k = apply_rope(k, self.rope_cos[:T], self.rope_sin[:T])

        # Manual attention so we can capture weights.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.c_proj(y)

        if self.store_attn_weights:
            self.last_attn_weights = attn.detach()
        self.last_attn_totals = attn.detach().sum(dim=(1, 2))  # (B, T)
        return out

    # ------------------------------------------------------------------
    # FSQ (keys only) — lossy but not cheaper. Unchanged from before.
    # ------------------------------------------------------------------
    def _apply_fsq(self, k, mask):
        bounded = torch.tanh(k)
        L = self.n_compress_levels
        idx = torch.round((bounded + 1) / 2 * (L - 1))
        k_comp = (idx / (L - 1)) * 2 - 1
        m = mask.bool()[:, None, :, None]
        return torch.where(m, k_comp, k)

    # ------------------------------------------------------------------
    # Low-rank (keys AND values) — the compute-relevant scheme.
    # ------------------------------------------------------------------
    def _apply_lowrank(self, k, v, mask):
        k_recon = self._reconstruct(k, self.key_proj, self.key_mean)
        v_recon = self._reconstruct(v, self.val_proj, self.val_mean)
        m = mask.bool()[:, None, :, None]  # (B, 1, T, 1)
        k_eff = torch.where(m, k_recon, k)
        v_eff = torch.where(m, v_recon, v)
        return k_eff, v_eff

    def _reconstruct(self, x, proj, mean):
        """Rank-r reconstruction of x in head_dim space.
        x: (B, H, T, hd); proj: (H, hd, r); mean: (H, hd).
        Returns (B, H, T, hd). Dot products against this are equivalent to
        r-dim dot products (that's what makes it cheap with a real kernel)."""
        xc = x - mean[None, :, None, :]
        low = torch.einsum("bhtd,hdr->bhtr", xc, proj)   # project to rank r
        rec = torch.einsum("bhtr,hdr->bhtd", low, proj)  # lift back to hd
        return rec + mean[None, :, None, :]

    def fit_lowrank(self, k_samples, v_samples):
        """Fit per-head PCA projections from collected key/value samples.
        k_samples, v_samples: (N, H, hd) tensors (N pooled token observations)."""
        r = self.lowrank_dim
        for h in range(self.n_head):
            for samples, proj_buf, mean_buf in (
                (k_samples, self.key_proj, self.key_mean),
                (v_samples, self.val_proj, self.val_mean),
            ):
                xh = samples[:, h, :].float()         # (N, hd)
                mean = xh.mean(dim=0)
                xc = xh - mean
                # top-r right singular vectors = principal directions
                _, _, Vt = torch.linalg.svd(xc, full_matrices=False)
                proj_buf[h] = Vt[:r].T.to(proj_buf.dtype)  # (hd, r)
                mean_buf[h] = mean.to(mean_buf.dtype)
        self.lowrank_fitted[0] = True

    # ------------------------------------------------------------------
    # FLOP accounting. Reports what a split-bank kernel would cost for a
    # given fidelity mask, vs. the all-rich baseline. Counts scores + value
    # aggregation + projection overhead, summed over heads, for causal
    # attention (query t attends to keys 0..t).
    # ------------------------------------------------------------------
    def attention_flops(self, mask):
        """mask: (B, T) bool, True = compressed. Returns (mean_flops, baseline_flops)."""
        return attention_flops(mask, self.n_head, self.head_dim, self.lowrank_dim)

    # ------------------------------------------------------------------
    def reset_state(self, batch_size, seq_len, device):
        self.access_count = torch.zeros(batch_size, seq_len, device=device)
        self.fidelity_mask = None
        self.last_attn_weights = None
        self.last_attn_totals = None

    def update_access_count(self, decay: float = 1.0):
        if self.last_attn_totals is None:
            return
        if self.access_count is None:
            self.access_count = self.last_attn_totals.clone()
        else:
            self.access_count = decay * self.access_count + self.last_attn_totals


def attention_flops(mask, n_head, head_dim, lowrank_dim):
    """Theoretical attention FLOPs for a fidelity mask under a split-bank
    low-rank kernel, vs. the all-rich baseline.

    mask: (B, T) bool. True = compressed (cost lowrank_dim), False = rich
          (cost head_dim).

    For causal attention, key position j is attended to by queries t >= j,
    i.e. by (T - j) queries. Cost of a (query, key) pair = the key's
    dimension. Scores and value-aggregation each incur this. Plus a small
    projection overhead for the low-rank path (project each query to rank r,
    and each compressed key was projected once at store time).

    Returns (mean_flops_per_sequence, baseline_flops_per_sequence).
    """
    B, T = mask.shape
    device = mask.device
    j = torch.arange(T, device=device).float()
    pairs_per_key = (T - j)  # (T,) number of queries that attend to key j

    dim_per_key = torch.where(
        mask.bool(),
        torch.full_like(mask, lowrank_dim, dtype=torch.float),
        torch.full_like(mask, head_dim, dtype=torch.float),
    )  # (B, T)

    # scores + values, summed over heads
    core = 2 * n_head * (pairs_per_key[None, :] * dim_per_key).sum(dim=1)  # (B,)

    # projection overhead (low-rank path): per head, project each query to r
    # (head_dim * r each), and each compressed key was projected once.
    # Only incurred when there is at least one compressed token — an all-rich
    # sequence runs the plain attention path with no projection at all.
    n_compressed = mask.bool().sum(dim=1).float()  # (B,)
    has_compressed = (n_compressed > 0).float()     # (B,)
    proj = has_compressed * n_head * head_dim * lowrank_dim * (T + n_compressed)

    flops = core + proj
    baseline = 2 * n_head * head_dim * pairs_per_key.sum()
    return float(flops.mean().item()), float(baseline.item())


# ----------------------------------------------------------------------
# Note on wall-clock vs FLOPs:
# This module computes correct *accuracy* via rank-r reconstruction in the
# full head_dim space (batched, exact). It does NOT actually run cheaper —
# the reconstruction path costs the same as full attention. attention_flops()
# reports what a split-bank kernel (separate matmuls for rich tokens in
# head_dim and compressed tokens in r-dim) would cost. To get real wall-clock
# speedup you'd implement that kernel (group tokens by fidelity level, one
# matmul per group). For the v0 mechanism claim, FLOPs is the right metric.
# ----------------------------------------------------------------------
