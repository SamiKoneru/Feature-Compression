"""
Revival mechanism test on a repeated-sequence (induction) task with GPT-2.

Isolates the *revival* mechanism — restoring a compressed memory to full
fidelity when it is re-accessed — which is what distinguishes this from
eviction (H2O) and static/uniform compression.

Task (recurrence GPT-2-small can do; verified via induction):
    [ segment A | long gap of unrelated text | segment A again ]
Predicting the second copy requires attending back to the first copy. The
first copy is introduced, goes dormant through the gap, then is re-accessed
during the second copy. We measure next-token loss on the second copy.

The sequence is processed in chunks. The first-copy KV is treated as the
"memory". Policies decide its fidelity per phase:

    all_rich  : first copy always full rank.            (quality upper bound)
    evict     : first copy dropped from attention.       (H2O-style; gone)
    compress  : first copy low-rank, never restored.     (static/uniform compression)
    revive    : first copy low-rank during the dormant gap, RESTORED to full
                rank during the re-access phase.         (the proposed mechanism)

Re-access detection here is *scripted* (the gap vs. re-access phase is known) —
this isolates the value of the revival *mechanism*, exactly as the main
experiment used an oracle attention signal to isolate fidelity allocation.
That online detection is feasible is established separately by the causal
policy in experiment_pretrained.py (attention identifies relevant memory using
only the past). Online revival additionally pays off only under *repeated*
access, since detecting a first access is inherently one step late.

What to look for:
    revive should match all_rich's second-copy loss, at attention FLOPs close
    to compress/evict — because the first copy is only full-rank briefly (the
    re-access phase), not through the long dormant gap. compress should be
    mediocre (degraded), evict should fail (first copy gone).

Run:
    python experiment_revival.py
"""
import argparse
import os

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from pretrained import load_gpt2
from textdata import TextData
from utils import (
    get_device,
    set_fidelity_on_all_layers,
    set_evict_on_all_layers,
    clear_masks_on_all_layers,
    calibrate_lowrank,
)


def make_induction_batch(tokens, seg_len, gap_len, batch_size, rng, device):
    """B sequences of [A | gap | A]; returns (x, second_start, T)."""
    n = len(tokens)
    seqs = []
    for _ in range(batch_size):
        s = rng.integers(0, n - seg_len - 1)
        A = list(tokens[s:s + seg_len])
        g = rng.integers(0, n - gap_len - 1)
        gap = list(tokens[g:g + gap_len])
        seqs.append(A + gap + A)
    x = torch.tensor(seqs, dtype=torch.long, device=device)
    return x, seg_len + gap_len, x.shape[1]


def run_policy(model, x, second_start, seg_len, chunk, policy, r, head_dim, n_head):
    """Chunked pass with phase-scripted first-copy fidelity.
    Returns (mean second-copy loss, total attention FLOPs)."""
    B, T = x.shape
    dev = x.device
    total_flops = 0.0
    loss_sum, loss_cnt = 0.0, 0
    q_lo_target = second_start - 1   # first query position predicting the second copy

    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        in_reaccess = e > q_lo_target    # this chunk has queries that re-access the first copy

        # Build per-key fidelity/evict for keys [0, e). Only the first-copy
        # region [0, seg_len) is ever compressed; recent context stays rich.
        fid = torch.zeros(B, e, dtype=torch.bool, device=dev)
        evi = torch.zeros(B, e, dtype=torch.bool, device=dev)
        fa = slice(0, min(seg_len, e))
        if policy == "all_rich":
            pass
        elif policy == "compress":
            fid[:, fa] = True                         # always compressed
        elif policy == "evict":
            evi[:, fa] = True                         # always evicted
        elif policy == "revive":
            if not in_reaccess:
                fid[:, fa] = True                     # compressed during dormant gap
            # during re-access: leave rich (restored)

        if policy == "all_rich":
            clear_masks_on_all_layers(model)
        else:
            set_fidelity_on_all_layers(model, fid)
            if policy == "evict":
                set_evict_on_all_layers(model, evi)

        with torch.no_grad():
            logits, _ = model(x[:, :e])

        lo, hi = max(s, q_lo_target), min(e, T - 1)
        if hi > lo:
            lg = logits[:, lo:hi]
            tg = x[:, lo + 1:hi + 1]
            loss_sum += F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1),
                                        reduction="sum").item()
            loss_cnt += tg.numel()

        # attention FLOPs this chunk: queries [s,e) attend to keys [0,e);
        # key k cost = its dim (0 evicted / r compressed / head_dim rich).
        dims = torch.where(evi, torch.zeros(B, e, device=dev),
                           torch.where(fid, torch.full((B, e), float(r), device=dev),
                                       torch.full((B, e), float(head_dim), device=dev)))
        kk = torch.arange(e, device=dev)
        attended = (e - torch.maximum(torch.full_like(kk, s), kk)).clamp(min=0).float()
        total_flops += (2 * n_head * (attended[None, :] * dims).sum(dim=1)).mean().item()

    clear_masks_on_all_layers(model)
    return loss_sum / max(1, loss_cnt), total_flops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--seg_len", type=int, default=40)
    parser.add_argument("--gap_len", type=int, default=200)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lowrank_dim", type=int, default=16)
    parser.add_argument("--calib_batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    model, _ = load_gpt2(args.model, compression_scheme="lowrank",
                         lowrank_dim=args.lowrank_dim, device=device)
    nh = model.config.n_head
    hd = model.config.n_embd // nh
    r = args.lowrank_dim
    print(f"{args.model}: head_dim={hd}, lowrank_dim={r}")

    text_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_text.txt")
    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode(open(text_path).read())

    print("calibrating low-rank projections...")
    calib = TextData(text_path, seq_len=256, device=device, seed=args.seed)
    calibrate_lowrank(model, calib, n_batches=args.calib_batches, batch_size=args.batch_size)

    rng = np.random.default_rng(args.seed)
    x, second_start, T = make_induction_batch(tokens, args.seg_len, args.gap_len,
                                               args.batch_size, rng, device)
    print(f"task: seg_len={args.seg_len} gap_len={args.gap_len} seq_len={T} "
          f"(second copy at {second_start}); chunk={args.chunk}")
    print()

    results = {}
    for policy in ["all_rich", "evict", "compress", "revive"]:
        results[policy] = run_policy(model, x, second_start, args.seg_len,
                                     args.chunk, policy, r, hd, nh)

    base = results["all_rich"][1]
    print(f"  {'policy':>9}  {'2nd-copy loss':>14}  {'attn FLOPs':>11}")
    print(f"  {'-'*9}  {'-'*14}  {'-'*11}")
    for policy in ["all_rich", "evict", "compress", "revive"]:
        loss, flops = results[policy]
        print(f"  {policy:>9}  {loss:>14.3f}  {flops/base:>10.2f}x")

    print()
    print("revive ~ all_rich loss at FLOPs near compress/evict => revival recovers")
    print("the quality that static compression degrades and eviction loses, while")
    print("keeping the memory cheap through the dormant gap.")


if __name__ == "__main__":
    main()
