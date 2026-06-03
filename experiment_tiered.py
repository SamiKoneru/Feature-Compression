"""
Tiered forgetting + revival on a long sequence with pretrained GPT-2.

Demonstrates bounded-memory KV management: as the sequence grows, the
KVTierController keeps the most-accessed tokens RICH, demotes the rest to a
COMPRESSED tier, and DROPS the coldest — so live KV stays bounded regardless
of length, while revival keeps re-accessed memories useful.

The GPT-2 driver here is the model-specific adapter (chunked loop reading
attention + applying the controller's masks). The controller (tier_controller.py)
is model-agnostic; transplanting to another model = a new adapter, same
controller.

Configs compared (at MATCHED live-KV memory):
    all_rich     no management. Memory grows with length. Quality ceiling.
    evict_only   keep top-K by attention RICH, DROP the rest (H2O-style; no
                 middle tier). compressed_budget = 0.
    tiered       keep top-K RICH, next-M COMPRESSED, drop the rest, with
                 revival. Budgets chosen so live memory == evict_only.

Because compressed tokens are cheaper, the tiered config retains *more* of the
past (some at low rank) for the same memory budget. If that lowers loss vs
evict_only at equal memory, graded tiers + revival beat plain eviction.

Run:
    python experiment_tiered.py
"""
import argparse
import os

import torch
import torch.nn.functional as F

from pretrained import load_gpt2
from textdata import TextData
from tier_controller import KVTierController
from utils import (
    get_device,
    set_fidelity_on_all_layers,
    set_evict_on_all_layers,
    clear_masks_on_all_layers,
    calibrate_lowrank,
)


def run(model, x, chunk, r, hd, nh, nl, warmup, controller=None):
    """Chunked online pass. controller=None means all-rich (no management).
    Returns (mean loss over [warmup,T), total attn FLOPs, mean live-KV dims)."""
    B, T = x.shape
    dev = x.device
    fid = torch.zeros(B, T, dtype=torch.bool, device=dev)
    evi = torch.zeros(B, T, dtype=torch.bool, device=dev)
    total_flops, loss_sum, loss_cnt, mem_sum, mem_steps = 0.0, 0.0, 0, 0.0, 0

    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        if controller is not None:
            set_fidelity_on_all_layers(model, fid[:, :e])
            set_evict_on_all_layers(model, evi[:, :e])
            for a in model.memory_layers():
                a.store_attn_weights = True
        else:
            clear_masks_on_all_layers(model)

        with torch.no_grad():
            logits, _ = model(x[:, :e])

        lo, hi = max(s, warmup), min(e, T - 1)
        if hi > lo:
            lg = logits[:, lo:hi]
            tg = x[:, lo + 1:hi + 1]
            loss_sum += F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1),
                                        reduction="sum").item()
            loss_cnt += tg.numel()

        # attention FLOPs this chunk (dims: 0 dropped / r compressed / hd rich)
        dims = torch.where(evi[:, :e], torch.zeros(B, e, device=dev),
                           torch.where(fid[:, :e], torch.full((B, e), float(r), device=dev),
                                       torch.full((B, e), float(hd), device=dev)))
        kk = torch.arange(e, device=dev)
        attended = (e - torch.maximum(torch.full_like(kk, s), kk)).clamp(min=0).float()
        total_flops += (2 * nh * (attended[None, :] * dims).sum(dim=1)).mean().item()

        if controller is not None:
            recv = torch.zeros(B, e, device=dev)
            for a in model.memory_layers():
                w = a.last_attn_weights
                recv += w[:, :, s:e, :e].sum(dim=1).sum(dim=1)
                a.store_attn_weights = False
                a.last_attn_weights = None
            fm, em = controller.step(recv, e)
            fid[:, :e] = fm
            evi[:, :e] = em
            mem_sum += controller.live_dims(hd, r, e)
            mem_steps += 1
        else:
            mem_sum += e * hd      # all rich
            mem_steps += 1

    clear_masks_on_all_layers(model)
    return loss_sum / max(1, loss_cnt), total_flops, mem_sum / max(1, mem_steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lowrank_dim", type=int, default=16)
    parser.add_argument("--protect_recent", type=int, default=16)
    parser.add_argument("--decay", type=float, default=0.99,
                        help="PER-TOKEN score decay (chunk-invariant).")
    parser.add_argument("--calib_batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    model, _ = load_gpt2(args.model, compression_scheme="lowrank",
                         lowrank_dim=args.lowrank_dim, device=device)
    nh = model.config.n_head
    nl = model.config.n_layer
    hd = model.config.n_embd // nh
    r = args.lowrank_dim
    print(f"{args.model}: head_dim={hd}, lowrank_dim={r}")

    text_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_text.txt")
    calib = TextData(text_path, seq_len=256, device=device, seed=args.seed)
    print("calibrating low-rank projections...")
    calibrate_lowrank(model, calib, n_batches=args.calib_batches, batch_size=args.batch_size)

    data = TextData(text_path, seq_len=args.seq_len, device=device, seed=args.seed + 1)
    x, _ = data.sample_batch(args.batch_size)
    warmup = args.seq_len // 2

    pr = args.protect_recent
    # Matched live-KV memory: evict keeps (pr + 96) rich; tiered keeps (pr + 64)
    # rich + 128 compressed.  (pr+96)*hd  ==  (pr+64)*hd + 128*r  when hd=64,r=16.
    configs = {
        "all_rich":        None,
        "evict_only":      dict(rich_budget=96, compressed_budget=0),
        "tiered":          dict(rich_budget=64, compressed_budget=128),
        "tiered_norevive": dict(rich_budget=64, compressed_budget=128, revive=False),
    }

    print(f"task: LM loss on positions [{warmup},{args.seq_len}) of a {args.seq_len}-token "
          f"stream; chunk={args.chunk}, protect_recent={pr}, decay={args.decay}")
    print()
    print(f"  {'config':>11}  {'loss':>7}  {'live KV (dims)':>14}  {'attn FLOPs':>11}")
    print(f"  {'-'*11}  {'-'*7}  {'-'*14}  {'-'*11}")

    base_flops = None
    for name, cfg in configs.items():
        ctrl = None
        if cfg is not None:
            ctrl = KVTierController(args.batch_size, args.seq_len, device=device,
                                    protect_recent=pr, decay=args.decay, **cfg)
        loss, flops, mem = run(model, x, args.chunk, r, hd, nh, nl, warmup, controller=ctrl)
        if base_flops is None:
            base_flops = flops
        tiers = ""
        if ctrl is not None:
            c = ctrl.tier_counts(args.seq_len)
            tiers = f"   [rich {c['rich']:.0f} / comp {c['compressed']:.0f} / drop {c['dropped']:.0f}]"
        print(f"  {name:>11}  {loss:>7.3f}  {mem:>13.0f}  {flops/base_flops:>10.2f}x{tiers}")

    print()
    print("evict_only and tiered are matched on live-KV memory. If tiered has lower")
    print("loss, the compressed middle tier + revival retains more useful context")
    print("than dropping outright, at the same memory budget.")


if __name__ == "__main__":
    main()
