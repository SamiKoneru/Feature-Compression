"""
Compression + revival on a pretrained GPT-2's KV cache.

Proof of concept: does attention-targeted low-rank compression of the KV
cache preserve language-modeling quality better than random compression, at
matched compute? This sidesteps the from-scratch-training problem entirely —
GPT-2 already has the induction/retrieval circuits we couldn't grow from
scratch — and tests the mechanism on a real model.

Setup
-----
- Load pretrained GPT-2 into the memory-augmented fork (manual attention so
  we can read attention weights and apply per-token low-rank KV compression).
- Calibrate per-head low-rank PCA projections on text.
- Take length-L windows. The first M tokens are "memory" (their KV may be
  compressed); the last L-M are "continuation", always rich. We measure
  next-token loss on the continuation — which depends on the model still
  being able to use the (possibly compressed) memory.

Policies (over the M memory tokens; budget = fraction kept rich)
  all_rich       : no compression. Baseline loss, 1.0x attention FLOPs.
  all_compressed : every memory token compressed.
  random         : random subset of memory tokens kept rich.
  oracle_attn    : keep rich the memory tokens most attended-to by the
                   continuation queries (read from a rich pre-pass). This is
                   the attention-driven fidelity allocation hypothesis, with
                   an oracle attention signal.

Reading the result
------------------
At matched budget (=> matched FLOPs), lower continuation loss is better. If
oracle_attn < random at each budget, attention-based fidelity allocation
preserves LM quality better than random — the mechanism transfers to a real
pretrained model, and the synthetic result wasn't an artifact of the toy
setup. Compare oracle at low budget to all-rich to read off the
quality/compute tradeoff.

Run:
    python experiment_pretrained.py
    python experiment_pretrained.py --lowrank_dim 24 --seq_len 512 --memory_len 384
"""
import argparse
import os

import torch
import torch.nn.functional as F

from pretrained import load_gpt2
from textdata import TextData
from model import attention_flops
from utils import (
    get_device,
    set_fidelity_on_all_layers,
    clear_fidelity_on_all_layers,
    calibrate_lowrank,
)


def continuation_loss(model, x, y, M):
    """Mean next-token loss over continuation positions [M, T). Fidelity mask
    must already be set on the model."""
    logits, _ = model(x)
    V = logits.size(-1)
    cont_logits = logits[:, M:, :].reshape(-1, V)
    cont_targets = y[:, M:].reshape(-1)
    return F.cross_entropy(cont_logits, cont_targets).item()


def run_policy(model, eval_batches, M, policy_fn, nh, hd, r):
    """Returns (mean continuation loss, mean FLOP ratio vs all-rich).
    Scores on a FIXED set of eval batches so policies are directly comparable
    (no confound from different text windows per policy)."""
    model.eval()
    losses, flops = [], []
    with torch.no_grad():
        for x, y in eval_batches:
            mask = policy_fn(x)
            set_fidelity_on_all_layers(model, mask)
            losses.append(continuation_loss(model, x, y, M))
            f, base = attention_flops(mask, nh, hd, r)
            flops.append(f / base)
    clear_fidelity_on_all_layers(model)
    return sum(losses) / len(losses), sum(flops) / len(flops)


# ---- policies. Continuation tokens [M, T) are always rich. ----

def make_all_rich():
    return lambda x: torch.zeros_like(x, dtype=torch.bool)


def make_all_compressed(M):
    def fn(x):
        m = torch.zeros_like(x, dtype=torch.bool)
        m[:, :M] = True
        return m
    return fn


def make_random(M, n_rich):
    def fn(x):
        B, T = x.shape
        m = torch.zeros(B, T, dtype=torch.bool, device=x.device)
        m[:, :M] = True
        for b in range(B):
            keep = torch.randperm(M, device=x.device)[:n_rich]
            m[b, keep] = False
        return m
    return fn


def make_oracle_attn(model, M, n_rich):
    def fn(x):
        B, T = x.shape
        # Rich pre-pass with attention-weight capture enabled.
        for attn in model.memory_layers():
            attn.store_attn_weights = True
        set_fidelity_on_all_layers(model, torch.zeros(B, T, dtype=torch.bool, device=x.device))
        with torch.no_grad():
            model(x)
        # Attention each memory key [0,M) receives from continuation queries [M,T),
        # summed over heads and layers.
        totals = torch.zeros(B, M, device=x.device)
        for attn in model.memory_layers():
            w = attn.last_attn_weights            # (B, H, T, T)
            totals += w[:, :, M:, :M].sum(dim=1).sum(dim=1)
            attn.store_attn_weights = False
            attn.last_attn_weights = None         # free memory
        m = torch.zeros(B, T, dtype=torch.bool, device=x.device)
        m[:, :M] = True
        top = totals.topk(min(n_rich, M), dim=1).indices
        for b in range(B):
            m[b, top[b]] = False
        return m
    return fn


def main():
    parser = argparse.ArgumentParser()
    default_text = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_text.txt")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--text", default=default_text)
    parser.add_argument("--seq_len", type=int, default=384)
    parser.add_argument("--memory_len", type=int, default=256)
    parser.add_argument("--lowrank_dim", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--n_eval_batches", type=int, default=8)
    parser.add_argument("--calib_batches", type=int, default=8)
    parser.add_argument("--budgets", type=float, nargs="+",
                        default=[0.1, 0.25, 0.5, 0.75])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    assert args.memory_len < args.seq_len, "memory_len must be < seq_len"
    torch.manual_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    model, copied = load_gpt2(
        args.model, compression_scheme="lowrank",
        lowrank_dim=args.lowrank_dim, device=device,
    )
    nh = model.config.n_head
    hd = model.config.n_embd // nh
    r = args.lowrank_dim
    print(f"loaded {args.model}: copied {copied} weight tensors  "
          f"(head_dim={hd}, lowrank_dim={r}, compressed ~{hd/r:.1f}x cheaper)")

    data = TextData(args.text, args.seq_len, device=device, seed=args.seed)
    M = args.memory_len

    # Fixed eval set: sample once, reuse for every policy so comparisons
    # aren't confounded by different text windows.
    eval_batches = [data.sample_batch(args.batch_size) for _ in range(args.n_eval_batches)]

    # Sanity: clean LM loss before calibration. Should be a sane GPT-2 number
    # (single-digit), confirming the weights loaded correctly.
    clean, _ = run_policy(model, eval_batches[:4], M, make_all_rich(), nh, hd, r)
    print(f"sanity: clean continuation loss (all rich) = {clean:.3f}  "
          f"(ppl {torch.tensor(clean).exp().item():.1f})")

    print("calibrating low-rank projections on text...")
    calibrate_lowrank(model, data, n_batches=args.calib_batches, batch_size=args.batch_size)

    l_rich, f_rich = run_policy(model, eval_batches, M, make_all_rich(), nh, hd, r)
    l_cmp, f_cmp = run_policy(model, eval_batches, M, make_all_compressed(M), nh, hd, r)
    print()
    print(f"Baselines (continuation loss; lower = better):    loss     FLOPs")
    print(f"  all-rich       : {l_rich:6.3f}    {f_rich:.2f}x")
    print(f"  all-compressed : {l_cmp:6.3f}    {f_cmp:.2f}x")
    print()
    print(f"  {'Budget':>7}  {'n_rich':>7}  {'Random (loss/FLOPs)':>22}  {'Oracle (loss/FLOPs)':>22}")
    print(f"  {'-'*7}  {'-'*7}  {'-'*22}  {'-'*22}")
    for budget in args.budgets:
        n_rich = int(round(budget * M))
        if n_rich <= 0 or n_rich >= M:
            continue
        lr, fr = run_policy(model, eval_batches, M, make_random(M, n_rich), nh, hd, r)
        lo, fo = run_policy(model, eval_batches, M, make_oracle_attn(model, M, n_rich), nh, hd, r)
        print(f"  {int(budget*100):>6}%  {n_rich:>7d}  "
              f"{lr:>9.3f} / {fr:>4.2f}x       {lo:>9.3f} / {fo:>4.2f}x")

    print()
    print("Lower loss at matched FLOPs = better. Oracle < Random at each budget")
    print("=> attention-targeted compression preserves LM quality better than random.")


if __name__ == "__main__":
    main()
