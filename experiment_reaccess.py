"""
Re-access workload — the test that revival actually needs to win.

Existing experiments are run on flat text (`experiment_tiered.py`) or single-
segment induction (`experiment_revival.py`, where revival timing is *scripted*).
Neither cleanly exposes the design point of an online attention-driven tier
controller with revival: a memory that goes dormant, gets revisited, goes
dormant again, gets revisited again — across multiple competing memories that
fight for the rich budget.

This experiment builds that workload and runs every relevant policy on it.

Sequence
--------
    A1 | f1 | B1 | f2 | A2 | f3 | B2 | f4 | A3 | f5 | B3

A, B are two short segments. Each is introduced (A1, B1), goes dormant during
intervening filler, gets re-accessed (A2, B2), goes dormant again, gets
re-accessed once more (A3, B3). Loss is measured ONLY at the re-access
positions — those are the predictions that require attending back to a
previous copy of the same segment. Filler positions are not scored.

Policies (all use the same online tier controller adapter except where noted)
----------------------------------------------------------------------------
  all_rich         no compression, no eviction. Quality ceiling.
  evict_only       attention-driven top-K kept rich, REST DROPPED.
                   H2O-equivalent at this granularity. compressed_budget=0.
  static_compress  uniform low-rank for every token outside the protected
                   recent window. No tier dynamics. Palu / Eigen-Attention -
                   uniform shape. Uses more memory than the matched-budget
                   configs (no dropping); reported transparently.
  tiered_norevive  tier controller, REVIVAL DISABLED. Fidelity may only
                   decrease (rich -> compressed -> dropped). This is the
                   ablation that isolates revival's contribution.
  tiered_revive    tier controller, revival enabled. The proposed system.

evict_only, tiered_norevive, tiered_revive share matched live-KV budget so
their numbers are directly comparable. static_compress runs separately.

What "viable" means here
------------------------
The proposed system is viable iff:
  (1) tiered_revive's re-access loss is close to all_rich,
  (2) tiered_revive < tiered_norevive (revival is the load-bearing piece),
  (3) tiered_revive < evict_only (graded fidelity beats binary eviction),
  (4) tiered_revive <= static_compress at less memory.

If (2) collapses, revival isn't the contribution — graded fidelity is.
If (3) collapses, just use H2O.
If (4) collapses, uniform compression suffices — no need for a controller.
All four together is the win condition for the headline claim.

Run:
    python experiment_reaccess.py
    python experiment_reaccess.py --n_seeds 5 --seg_len 24 --filler_len 60
"""
import argparse
import os
import time
from dataclasses import dataclass

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F


def _device_sync(dev):
    """Block until queued device work finishes, so wall-clock timing is real
    (CUDA/MPS dispatch is async)."""
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()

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


# ----------------------------------------------------------------------
# Sequence construction
# ----------------------------------------------------------------------

@dataclass
class ReAccessLayout:
    """Where each segment copy lives in the constructed sequence.
    Score positions are the indices we measure next-token loss at."""
    seq_len: int
    n_repeats: int         # copies of each segment (A1..A_R, B1..B_R)
    a_positions: list      # [(start, end), ...] for A1..A_R
    b_positions: list      # [(start, end), ...] for B1..B_R
    score_positions: list  # token indices to score (re-access copies only)
    copy_of_pos: dict      # position -> copy index (2..R) for per-copy breakdown


def make_reaccess_batch(tokens, seg_len, filler_len, n_repeats, batch_size, rng, device,
                        score_all=False):
    """Build a batch of interleaved re-access sequences:
        A1 | f | B1 | f | A2 | f | B2 | f | ... | A_R | f | B_R
    with `n_repeats` (R) copies of each of two segments A, B, separated by
    fillers. Each batch item gets its own A, B, and fillers (no cross-item
    content sharing). Loss is scored only on copies 2..R (the re-accesses).

    Returns (x, layout). x is (B, T) long.
    """
    n = len(tokens)
    R = n_repeats
    seqs = []
    a_positions, b_positions, score_positions = [], [], []
    copy_of_pos = {}

    layout_built = False
    for _ in range(batch_size):
        sA = rng.integers(0, n - seg_len - 1); A = list(tokens[sA:sA + seg_len])
        sB = rng.integers(0, n - seg_len - 1); B = list(tokens[sB:sB + seg_len])
        n_fillers = 2 * R - 1
        fillers = []
        for _ in range(n_fillers):
            sF = rng.integers(0, n - filler_len - 1)
            fillers.append(list(tokens[sF:sF + filler_len]))

        # Interleave: A1 f B1 f A2 f B2 f ... A_R f B_R  (no trailing filler)
        seq = []
        fi = 0
        for rep in range(R):
            seq += A
            seq += fillers[fi]; fi += 1
            seq += B
            if fi < n_fillers:
                seq += fillers[fi]; fi += 1
        seqs.append(seq)

        if not layout_built:
            cur = 0
            a_pos, b_pos = [], []
            def take(L, store=None):
                nonlocal cur
                start = cur
                cur += L
                if store is not None:
                    store.append((start, cur))
            fi2 = 0
            for rep in range(R):
                take(seg_len, a_pos)          # A_{rep+1}
                take(filler_len); fi2 += 1
                take(seg_len, b_pos)          # B_{rep+1}
                if fi2 < n_fillers:
                    take(filler_len); fi2 += 1
            assert cur == len(seq), (cur, len(seq))
            a_positions, b_positions = a_pos, b_pos
            if score_all:
                # ADVERSARIAL: score EVERY next-token position (re-access copies
                # AND first occurrences AND filler). Revival helps the re-access
                # positions but its demotions may hurt the rest — full-sequence
                # loss shows the NET effect with no cherry-picking.
                for p in range(0, cur - 1):
                    score_positions.append(p)
                    copy_of_pos[p] = 1
            else:
                # FAVORABLE: score only copies 2..R of A and B (where revival acts).
                # Position i predicts token i+1, so score [start, end-1).
                for copy_idx in range(1, R):   # 0-based copy index; 1 == "2nd appearance"
                    for (s, e) in (a_pos[copy_idx], b_pos[copy_idx]):
                        for p in range(s, e - 1):
                            score_positions.append(p)
                            copy_of_pos[p] = copy_idx + 1   # human label: 2..R
            layout_built = True

    x = torch.tensor(seqs, dtype=torch.long, device=device)
    layout = ReAccessLayout(
        seq_len=x.shape[1],
        n_repeats=R,
        a_positions=a_positions,
        b_positions=b_positions,
        score_positions=sorted(set(score_positions)),
        copy_of_pos=copy_of_pos,
    )
    return x, layout


# ----------------------------------------------------------------------
# Policy adapters
# ----------------------------------------------------------------------

def run_chunked(model, x, chunk, hd, key_r, val_r, nh, layout, policy, *,
                controller=None, protect_recent=0, kv_budget=None):
    """Single online chunked pass. Returns dict(loss, per-copy loss, flops, mem).

    Every policy is held to the SAME hard KV budget `kv_budget` (in full-rank-
    token-equivalent slots per head), except `all_rich`, which is the UNBOUNDED
    reference ceiling. All policies keep the most-recent `protect_recent` tokens
    RICH (the active working set nobody compresses); they differ only in how
    they spend the remaining budget:

      all_rich        unbounded, everything RICH. Reference ceiling (more memory).
      recent_window   budget spent on RICH tokens, most-recent first (drop older).
                      = full-rank sliding window / StreamingLLM-style.
      evict_only      budget spent on RICH tokens, highest-attention first (H2O).
      static_compress budget spent on COMPRESSED tokens (hd/r x more of them),
                      most-recent first. All low-rank, no tiering / revival.
      tiered_norevive controller: mix of RICH + COMPRESSED, no promotion.
      tiered_revive   controller: mix of RICH + COMPRESSED, with revival.

    Because compressed tokens cost r instead of hd, the same budget spans a far
    longer history for static/tiered than for the rich-only policies — that is
    the whole point in the stress regime (gap > rich budget).
    """
    B, T = x.shape
    dev = x.device
    fid = torch.zeros(B, T, dtype=torch.bool, device=dev)   # persistent controller masks
    evi = torch.zeros(B, T, dtype=torch.bool, device=dev)
    losses, mem_steps, mem_sum, total_flops = [], 0, 0.0, 0.0
    mem_peak = 0.0
    fwd_time, ctrl_time = 0.0, 0.0       # wall-clock: model forward vs controller overhead
    seg_label = layout.copy_of_pos                    # position -> copy index (2..R)
    copy_indices = sorted(set(seg_label.values()))
    seg_losses = {k: [] for k in copy_indices}
    score_set = set(layout.score_positions)

    uses_controller = policy in ("evict_only", "tiered_norevive", "tiered_revive")
    # Total KV dims per token: rich stores full K+V (2*hd); compressed stores a
    # rank-key_r key + rank-val_r value (key_r+val_r). Attention cost per pair is
    # also key_dim+val_dim (score uses key dim, value-agg uses val dim), so the
    # same per-token figure drives both FLOPs and memory.
    RICH_KV = 2 * hd
    COMP_KV = key_r + val_r
    # budget for COMPRESSED-only policy: how many low-rank tokens fit in the budget
    n_comp_static = int((kv_budget - protect_recent) * RICH_KV / COMP_KV) if kv_budget else 0

    for s in range(0, T, chunk):
        e = min(s + chunk, T)

        # ---- build the applied (fid_now, evi_now) mask for this chunk ----
        fid_now = torch.zeros(B, e, dtype=torch.bool, device=dev)
        evi_now = torch.zeros(B, e, dtype=torch.bool, device=dev)
        if policy == "all_rich":
            pass                                            # everything rich, nothing dropped
        elif policy == "recent_window":
            keep = min(kv_budget, e)
            if e > keep:
                evi_now[:, : e - keep] = True               # drop all but the most-recent budget
        elif policy == "static_compress":
            n_rich = min(protect_recent, e)
            older = e - n_rich
            if older > 0:
                comp_keep = min(n_comp_static, older)
                fid_now[:, e - n_rich - comp_keep : e - n_rich] = True   # compress the budgeted window
                if older > comp_keep:
                    evi_now[:, : older - comp_keep] = True               # drop the rest
        else:                                               # controller policies
            fid_now = fid[:, :e].clone()
            evi_now = evi[:, :e].clone()

        if policy == "all_rich":
            clear_masks_on_all_layers(model)
        else:
            set_fidelity_on_all_layers(model, fid_now)
            set_evict_on_all_layers(model, evi_now)
        if uses_controller:
            for a in model.memory_layers():
                a.store_attn_weights = True

        _device_sync(dev); _t0 = time.perf_counter()
        with torch.no_grad():
            logits, _ = model(x[:, :e])
        _device_sync(dev); fwd_time += time.perf_counter() - _t0

        # ---- score ONLY at re-access positions (i predicts i+1) ----
        positions_this_chunk = [p for p in range(s, min(e - 1, T - 1)) if p in score_set]
        if positions_this_chunk:
            idx = torch.tensor(positions_this_chunk, device=dev)
            lg = logits[:, idx, :]
            tg = x[:, idx + 1]
            losses.append(F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                                          tg.reshape(-1), reduction="mean").item())
            per_pos = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1),
                                      reduction="none").view(B, len(positions_this_chunk)).mean(dim=0)
            for j, p in enumerate(positions_this_chunk):
                seg_losses[seg_label[p]].append(float(per_pos[j].item()))

        # ---- FLOPs from the ACTUALLY APPLIED mask (what compute was spent) ----
        # kvdim = key_dim + val_dim per token (0 dropped / COMP_KV comp / RICH_KV rich)
        dim_applied = torch.where(
            evi_now, torch.zeros(B, e, device=dev),
            torch.where(fid_now, torch.full((B, e), float(COMP_KV), device=dev),
                        torch.full((B, e), float(RICH_KV), device=dev)),
        )
        kk = torch.arange(e, device=dev)
        attended = (e - torch.maximum(torch.full_like(kk, s), kk)).clamp(min=0).float()
        total_flops += (nh * (attended[None, :] * dim_applied).sum(dim=1)).mean().item()

        # ---- advance the controller for the NEXT chunk ----
        if uses_controller:
            _device_sync(dev); _t0 = time.perf_counter()
            recv = torch.zeros(B, e, device=dev)
            for a in model.memory_layers():
                w = a.last_attn_weights
                if w is None:
                    continue
                recv += w[:, :, s:e, :e].sum(dim=1).sum(dim=1)
                a.store_attn_weights = False
                a.last_attn_weights = None
            fm, em = controller.step(recv, e)
            fid[:, :e] = fm
            evi[:, :e] = em
            _device_sync(dev); ctrl_time += time.perf_counter() - _t0
            committed_fid, committed_evi = fm, em           # post-decision footprint
        else:
            committed_fid, committed_evi = fid_now, evi_now

        # ---- live-KV footprint from the COMMITTED (post-decision) mask ----
        # This removes the controller's one-chunk apply-lag so all matched
        # policies are compared on the cache they actually commit to. We track
        # the PEAK (steady-state ceiling = the real budget) and the average.
        dim_committed = torch.where(
            committed_evi, torch.zeros(B, e, device=dev),
            torch.where(committed_fid, torch.full((B, e), float(COMP_KV), device=dev),
                        torch.full((B, e), float(RICH_KV), device=dev)),
        )
        live = dim_committed.sum(dim=1).mean().item()       # total K+V dims/head this chunk
        mem_sum += live
        mem_peak = max(mem_peak, live)
        mem_steps += 1

    clear_masks_on_all_layers(model)
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "loss_by_seg": {k: float(np.mean(v)) if v else float("nan")
                         for k, v in seg_losses.items()},
        "n_scored": len(losses),
        "flops": total_flops,
        "mean_live_dims": mem_sum / max(1, mem_steps),
        "peak_live_dims": mem_peak,
        "fwd_time": fwd_time,
        "ctrl_time": ctrl_time,
    }


# ----------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------

def memory_bytes(dims, n_layers, dtype_bytes=2):
    """Convert per-sequence average live-KV dims to bytes.
    dims is the K- (or V-) side dim count summed across all positions, per head
    actually -- here we follow tier_controller.live_dims which gives a single
    head's dim count, so we multiply by n_head externally if desired. Multiply
    by 2 (K and V) and n_layers to get per-sequence bytes per head.
    """
    return dims * 2 * n_layers * dtype_bytes


def fmt_row(name, runs):
    losses = np.array([r["loss"] for r in runs])
    flops = np.array([r["flops"] for r in runs])
    dims = np.array([r["mean_live_dims"] for r in runs])
    return (f"  {name:>17}  {losses.mean():>6.3f} ± {losses.std():.3f}    "
            f"{dims.mean():>7.0f}    {flops.mean()/runs[0]['_baseline_flops']:>4.2f}x")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--seg_len", type=int, default=24)
    p.add_argument("--filler_len", type=int, default=60)
    p.add_argument("--n_repeats", type=int, default=3,
                   help="Copies of each segment (A1..A_R). More repeats = more "
                        "revival opportunities; the per-copy table shows whether "
                        "revival's benefit compounds over successive revisits.")
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lowrank_dim", type=int, default=16, help="KEY compression rank")
    p.add_argument("--val_lowrank_dim", type=int, default=0,
                   help="VALUE compression rank; 0 = same as --lowrank_dim (symmetric). "
                        "Set lower than lowrank_dim to compress values harder while "
                        "keeping keys matchable (preserves the re-access trigger).")
    p.add_argument("--key_qaware", action="store_true",
                   help="Query-aware KEY basis: fit the key PCA in the query-whitened "
                        "space (preserve score q.k, not key-reconstruction MSE), so keys "
                        "stay matchable at lower rank. Targets the re-access trigger.")
    p.add_argument("--compression_scheme", default="lowrank", choices=["lowrank", "quant"],
                   help="How the COMPRESSED tier is realized: low-rank PCA (drops dims) "
                        "or quantization (keeps all dims at n_bits precision).")
    p.add_argument("--n_bits", type=int, default=4, help="bits for --compression_scheme quant")
    p.add_argument("--score_all", action="store_true",
                   help="ADVERSARIAL: score EVERY position (not just re-access copies), "
                        "so revival's churn-harm on non-re-accessed tokens shows in the net.")
    p.add_argument("--protect_recent", type=int, default=16)
    p.add_argument("--kv_budget", type=int, default=0,
                   help="Hard KV budget shared by all policies, in full-rank-"
                        "token-equivalent slots per head. 0 = auto (~T/5). When "
                        "the inter-copy gap (seg+2*filler) exceeds this, rich-only "
                        "policies are forced to drop the dormant copy = STRESS regime.")
    p.add_argument("--decay", type=float, default=0.99,
                   help="PER-TOKEN score decay (chunk-invariant). ~0.99 keeps "
                        "memories alive across a few-hundred-token gap.")
    p.add_argument("--hysteresis", type=float, default=0.0,
                   help="Anti-churn stickiness for the tiered controllers, in "
                        "units of score std. A rich incumbent resists demotion "
                        "unless a challenger beats it by ~this many std. 0 = off.")
    p.add_argument("--rich_frac", type=float, default=0.5,
                   help="Fraction of the leftover KV budget (in dims) given to "
                        "the RICH tier; the rest goes to COMPRESSED. Memory stays "
                        "matched for any value. Lower => fewer rich, longer "
                        "compressed tail (natural at low rank).")
    p.add_argument("--block_size", type=int, default=0,
                   help="Revival/tiering granularity for the tiered controllers. "
                        "0/1 = per-token (re-access promotes single tokens). >1 = "
                        "block-granular: re-accessing any part of a block revives "
                        "the WHOLE block (the coherent-block mechanism).")
    p.add_argument("--calib_batches", type=int, default=8)
    p.add_argument("--n_seeds", type=int, default=3)
    p.add_argument("--calib_text", default=None,
                   help="Optional separate text for calibration (default: use eval text)")
    args = p.parse_args()

    device = get_device()
    print(f"device: {device}")
    text_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_text.txt")
    calib_path = args.calib_text or text_path
    if calib_path == text_path:
        print("WARNING: calibrating on the same corpus used for evaluation.")

    enc = tiktoken.get_encoding("gpt2")
    with open(text_path) as f:
        tokens = enc.encode(f.read())

    # ---- model + calibration (done ONCE across seeds; PCA basis is data-dependent,
    # not seed-dependent in any consequential way) ----
    torch.manual_seed(0)
    model, _ = load_gpt2(args.model, compression_scheme=args.compression_scheme,
                         lowrank_dim=args.lowrank_dim, val_lowrank_dim=args.val_lowrank_dim,
                         key_qaware=args.key_qaware, n_bits=args.n_bits, device=device)
    nh = model.config.n_head
    nl = model.config.n_layer
    hd = model.config.n_embd // nh
    RICH_KV = 2 * hd
    if args.compression_scheme == "quant":
        # quant keeps all head_dim dims at n_bits each: fp16-equivalent K+V cost.
        COMP_KV = max(2, int(round(2 * hd * args.n_bits / 16)))
        key_r, val_r = COMP_KV // 2, COMP_KV - COMP_KV // 2   # accounting split only
        print(f"{args.model}: head_dim={hd}, QUANT int{args.n_bits} -> COMP_KV={COMP_KV} "
              f"K+V dims-equiv; n_head={nh}, n_layer={nl}")
    else:
        key_r = args.lowrank_dim
        val_r = args.val_lowrank_dim or args.lowrank_dim
        COMP_KV = key_r + val_r
        print(f"{args.model}: head_dim={hd}, key_r={key_r}, val_r={val_r}, n_head={nh}, n_layer={nl}")

    if args.compression_scheme == "lowrank":
        print("calibrating low-rank projections...")
        calib_data = TextData(calib_path, seq_len=256, device=device, seed=42)
        calibrate_lowrank(model, calib_data, n_batches=args.calib_batches, batch_size=args.batch_size)
    else:
        print(f"compression_scheme={args.compression_scheme}: no PCA calibration needed.")

    # ---- task geometry + the SINGLE hard KV budget all policies share ----
    R = args.n_repeats
    expected_T = 2 * R * args.seg_len + (2 * R - 1) * args.filler_len
    pr = args.protect_recent

    # kv_budget = total full-rank-token-equivalent slots per head that EVERY
    # deployable policy may use (all_rich is the unbounded reference). Default:
    # tight, ~20% of the sequence. The gap between consecutive copies of a
    # segment is (seg_len + 2*filler_len); when that exceeds the rich budget,
    # rich-only policies (recent_window, evict_only) are FORCED to drop the
    # first copy before it is revisited — the stress regime.
    kv_budget = args.kv_budget if args.kv_budget else max(pr + 16, expected_T // 5)
    gap_tokens = args.seg_len + 2 * args.filler_len
    rich_budget = kv_budget - pr                              # rich slots beyond protected window
    # Tiered split: rich_frac of the leftover budget (in DIMS) goes to rich, the
    # rest to compressed (x hd/r more tokens). Memory stays matched to
    # kv_budget*hd exactly for any rich_frac. Lower rich_frac => fewer rich, a
    # longer cheap compressed tail (sensible at low rank, where compressed is
    # cheap; sweepable to find the workload-dependent optimum).
    tiered_rich = max(4, int(rich_budget * args.rich_frac))
    # freed rich dims (in total K+V) -> compressed slots, each costing COMP_KV
    tiered_comp = int((rich_budget - tiered_rich) * RICH_KV / COMP_KV)
    matched_dims = kv_budget * RICH_KV
    n_comp_static = int((kv_budget - pr) * RICH_KV / COMP_KV)
    regime = "STRESS (gap > rich budget: evict forced to drop)" if gap_tokens > kv_budget \
             else "generic (gap <= budget: evict can keep the memory)"

    configs = {
        # name              policy            controller kwargs (None = no controller)
        "all_rich":        ("all_rich",        None),                               # reference ceiling
        "recent_window":   ("recent_window",   None),                               # full-rank sliding window
        "evict_only":      ("evict_only",      dict(rich_budget=rich_budget, compressed_budget=0, revive=True)),
        "static_compress": ("static_compress", None),                               # all low-rank, budgeted
        "tiered_norevive": ("tiered_norevive", dict(rich_budget=tiered_rich, compressed_budget=tiered_comp, revive=False, hysteresis=args.hysteresis, block_size=args.block_size)),
        "tiered_revive":   ("tiered_revive",   dict(rich_budget=tiered_rich, compressed_budget=tiered_comp, revive=True, hysteresis=args.hysteresis, block_size=args.block_size)),
    }

    print(f"task: T≈{expected_T} (seg={args.seg_len}, filler={args.filler_len}, "
          f"{R} copies each of A,B); chunk={args.chunk}; decay={args.decay}/token")
    print(f"regime: {regime}  (inter-copy gap={gap_tokens} tokens)")
    print(f"HARD KV BUDGET = {kv_budget} tokens-equiv = {matched_dims} dims/head, "
          f"shared by all policies except all_rich (unbounded reference).")
    print(f"  protect_recent={pr};  rich-only policies keep {kv_budget} rich;  "
          f"static keeps {pr}+{n_comp_static} comp;  tiered keeps "
          f"{pr}+{tiered_rich} rich + {tiered_comp} comp "
          f"(= {(pr+tiered_rich)*RICH_KV + tiered_comp*COMP_KV} of {matched_dims} K+V dims).")
    print()

    # ---- run all configs across seeds ----
    results = {name: [] for name in configs}
    for seed in range(args.n_seeds):
        rng = np.random.default_rng(seed)
        x, layout = make_reaccess_batch(tokens, args.seg_len, args.filler_len,
                                        args.n_repeats, args.batch_size, rng, device,
                                        score_all=args.score_all)

        for name, (policy, ctrl_kw) in configs.items():
            ctrl = None
            if ctrl_kw is not None:
                ctrl = KVTierController(
                    args.batch_size, layout.seq_len, device=device,
                    protect_recent=pr, decay=args.decay, **ctrl_kw
                )
            out = run_chunked(
                model, x, args.chunk, hd, key_r, val_r, nh, layout,
                policy=policy, controller=ctrl, protect_recent=pr, kv_budget=kv_budget,
            )
            results[name].append(out)

    # Establish a per-seed baseline FLOPs (all_rich) for ratio reporting
    for i in range(args.n_seeds):
        baseline_flops = results["all_rich"][i]["flops"]
        for name in results:
            results[name][i]["_baseline_flops"] = baseline_flops

    ORDER = ["all_rich", "recent_window", "evict_only", "static_compress",
             "tiered_norevive", "tiered_revive"]

    # ---- print table ----
    print(f"  {'config':>17}  {'re-access loss':>14}    "
          f"{'live dims':>9}    {'FLOPs':>5}")
    print(f"  {'-'*17}  {'-'*14}    {'-'*9}    {'-'*5}")
    for name in ORDER:
        print(fmt_row(name, results[name]))

    # ---- per-copy breakdown ----
    # Each column is one re-access copy (2nd appearance, 3rd, ..., Rth), pooled
    # over A and B. Revival's benefit should COMPOUND over later copies: each
    # successive revisit gives the controller another attention spike to revive
    # the dormant memory, so the gap tiered_norevive - tiered_revive should grow
    # left-to-right if revival is doing real work.
    copy_indices = sorted({k for r in results["tiered_revive"] for k in r["loss_by_seg"]})
    print()
    print("Per-copy re-access loss (lower = better); columns = appearance # (pooled over A,B):")
    hdr = "  ".join(f"{'#'+str(c):>6}" for c in copy_indices)
    print(f"  {'config':>17}  {hdr}")
    print(f"  {'-'*17}  " + "  ".join('-'*6 for _ in copy_indices))
    for name in ORDER:
        vals = {c: np.mean([r["loss_by_seg"][c] for r in results[name]]) for c in copy_indices}
        row = "  ".join(f"{vals[c]:>6.3f}" for c in copy_indices)
        print(f"  {name:>17}  {row}")
    # Revival gap per copy (the compounding signal)
    rev_gap = {c: np.mean([r["loss_by_seg"][c] for r in results["tiered_norevive"]])
                  - np.mean([r["loss_by_seg"][c] for r in results["tiered_revive"]])
               for c in copy_indices}
    gaprow = "  ".join(f"{rev_gap[c]:>+6.3f}" for c in copy_indices)
    print(f"  {'revival gap':>17}  {gaprow}   (norevive - revive; >0 = revival helps)")

    # ---- memory check: the matched policies must hit the SAME peak budget ----
    # Peak (steady-state) live KV == the hard cache threshold each policy commits
    # to. (Average over the sequence is depressed equally by the warmup region
    # where everything still fits, so peak is the honest "same threshold" check.)
    peak = {k: np.mean([r["peak_live_dims"] for r in results[k]]) for k in results}
    avg = {k: np.mean([r["mean_live_dims"] for r in results[k]]) for k in results}
    matched = ["recent_window", "evict_only", "static_compress",
               "tiered_norevive", "tiered_revive"]
    mp = [peak[k] for k in matched]
    spread = (max(mp) - min(mp)) / np.mean(mp)
    print()
    print(f"Live-KV footprint (dims/head). PEAK = the hard cache threshold; the 5 "
          f"matched policies should agree. all_rich is the unbounded reference:")
    print(f"  {'config':>17}  {'peak':>7}  {'avg':>7}")
    for name in ORDER:
        tag = "  <- reference (unbounded)" if name == "all_rich" else ""
        print(f"  {name:>17}  {peak[name]:>7.0f}  {avg[name]:>7.0f}{tag}")
    print(f"  matched-policy PEAK spread = {spread*100:.1f}%  "
          f"({'OK, same threshold' if spread < 0.05 else 'WARNING: not matched'})")

    # ---- viability verdict (right comparisons at matched memory) ----
    loss = {k: np.mean([r["loss"] for r in results[k]]) for k in results}
    print()
    print("Viability checks (at matched memory; revival is the headline):")
    check = lambda b, msg: print(f"  [{'PASS' if b else 'FAIL'}] {msg}")
    revival_gain = loss["tiered_norevive"] - loss["tiered_revive"]
    eviction_gain = loss["evict_only"] - loss["tiered_revive"]
    window_gain = loss["recent_window"] - loss["tiered_revive"]
    static_gain = loss["static_compress"] - loss["tiered_revive"]
    check(spread < 0.05,        f"(0) matched policies hit same threshold (peak spread={spread*100:.1f}%)")
    check(revival_gain > 0.02,  f"(1) revival > no-revival ablation        (gain={revival_gain:+.3f})")
    check(eviction_gain > 0.05, f"(2) tiered_revive beats eviction (H2O)   (gain={eviction_gain:+.3f})")
    check(window_gain > 0.05,   f"(3) tiered_revive beats recent window    (gain={window_gain:+.3f})")
    check(static_gain > 0.0,    f"(4) tiered_revive >= all-compressed      (gain={static_gain:+.3f})")

    # ---- wall-clock timing analysis ----
    # The model forward is identical work for every policy in this POC (the
    # low-rank path RECONSTRUCTS in full head_dim, so attention is always dense
    # — the theoretical FLOP savings need a split-bank kernel, which we don't
    # have). So wall-clock differences isolate the CONTROLLER overhead. The
    # revive-vs-norevive gap is the real extra time revival costs.
    print()
    print("Wall-clock per pass (mean over seeds): forward (same for all) vs "
          "controller overhead:")
    print(f"  {'config':>17}  {'forward(s)':>10}  {'controller(s)':>13}  {'ctrl % of fwd':>13}")
    for name in ORDER:
        ft = np.mean([r["fwd_time"] for r in results[name]])
        ct = np.mean([r["ctrl_time"] for r in results[name]])
        pct = (ct / ft * 100) if ft > 0 else 0.0
        print(f"  {name:>17}  {ft:>10.3f}  {ct:>13.4f}  {pct:>12.2f}%")
    rev_ct = np.mean([r["ctrl_time"] for r in results["tiered_revive"]])
    nor_ct = np.mean([r["ctrl_time"] for r in results["tiered_norevive"]])
    fwd_ref = np.mean([r["fwd_time"] for r in results["tiered_revive"]])
    print(f"  revival's extra controller time vs no-revive: {rev_ct - nor_ct:+.4f}s "
          f"({(rev_ct-nor_ct)/fwd_ref*100:+.2f}% of one forward pass)")
    print(f"  (theoretical attention FLOPs already reported above reflect what a "
          f"split-bank kernel would save; revive==norevive there.)")

    print()
    print("In the STRESS regime, evict/window are forced to drop the dormant copy")
    print("while tiered keeps it compressed -> (2),(3) should open up; (1) isolates")
    print("the extra value of promoting it back to rich on re-access.")


if __name__ == "__main__":
    main()
