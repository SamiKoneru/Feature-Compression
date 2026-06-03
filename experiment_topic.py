"""
Related-information-block recurrence on GPT-2 (training-free) — the conversational
/ topical version of the re-access test.

Unlike the verbatim task (A2 is an exact copy of A1, a position-by-position
SWEEP), here a coherent TOPIC appears, goes dormant while OTHER topics intervene,
then the SAME topic RECURS in DIFFERENT words. Predicting the recurrence benefits
DIFFUSELY from the earlier related block (shared subject/vocabulary), with no
one-to-one correspondence. This is:
  - the conversation / long-document structure (topics recur, flow through
    related material), and
  - the HIGHER-HEADROOM case for revival: compression blurs diffuse semantic
    content more than it blurs an exact token, so restoring the block to rich
    (revival) should help more than it did on verbatim recall.

Sequence per episode:
    [ topic T, passage 1 ]  [ passages from OTHER topics ]  [ topic T, passage 2 ]
        the related block        dormancy (T goes cold)         the recurrence

We score next-token loss ONLY on passage 2 (the recurrence). The whole earlier
block (passage 1 of T) is the persistent, collectively-relevant memory.

GATING CHECK (run first): does all_rich beat evict on the recurrence? If the
earlier block is not actually used (passage 2 predictable on its own), there is
no headroom and the task must be hardened before testing revival.

Run:
    python experiment_topic.py
    python experiment_topic.py --block_size 32 --kv_budget 96
"""
import argparse
from dataclasses import dataclass

import numpy as np
import tiktoken
import torch

from pretrained import load_gpt2
from textdata import TextData
from tier_controller import KVTierController
from utils import get_device, calibrate_lowrank
from experiment_reaccess import run_chunked


# ---------------------------------------------------------------------------
# Distinct topics, two RELATED (not verbatim) passages each. Hand-written to be
# coherent and topically separable; real-corpus (Wikipedia/conversation)
# validation is the follow-up. Passage 2 shares subject + vocabulary with
# passage 1 but is different text — so the dependency is diffuse, not a copy.
# ---------------------------------------------------------------------------
TOPICS = {
    "tides": (
        "The ocean tides rise and fall because the moon's gravity pulls on the "
        "seas. As the earth turns, each coast passes through a bulge of water, so "
        "high tide and low tide arrive about twice a day along the shore.",
        "Because the moon orbits while the earth spins, the tidal bulge of the "
        "sea tracks the moon across the sky. Coastal waters swell at high tide "
        "and drain at low tide, and the gravity of the sun shifts their range."
    ),
    "press": (
        "The printing press let a single workshop copy a book many times. Movable "
        "metal type was arranged into pages, inked, and pressed onto paper, so "
        "ideas spread faster than scribes could ever write them by hand.",
        "With movable type set into a press and inked onto paper, a workshop "
        "could print pages of a book in great numbers. This copying of ideas "
        "spread reading widely, far beyond what hand scribes had managed."
    ),
    "bees": (
        "A bee colony works as one. Worker bees gather nectar from flowers, the "
        "queen lays the eggs, and the hive stores honey in wax combs to feed the "
        "young bees through the cold season when few flowers bloom.",
        "Inside the hive the queen bee lays eggs while worker bees fly to flowers "
        "for nectar. The colony packs honey into wax comb, a store that feeds the "
        "young through winter when the flowers are gone."
    ),
    "volcano": (
        "A volcano forms where hot molten rock rises through the crust. Pressure "
        "builds until magma erupts as lava, ash, and gas, and over many eruptions "
        "the cooled rock piles into a mountain above the vent.",
        "Where magma pushes up through the crust, a volcano grows. Eruptions throw "
        "out lava and ash, and the rock cools and stacks around the vent, raising "
        "a mountain over long spans of time."
    ),
    "jazz": (
        "Jazz music grew from blues and ragtime in American cities. Players "
        "improvise melodies over a swinging rhythm, trading solos so that a tune "
        "is reinvented a little differently at every performance.",
        "Rooted in blues and ragtime, jazz lets musicians improvise over a "
        "swinging beat. Soloists trade phrases and bend the melody, so each "
        "performance of a tune comes out a little different."
    ),
    "immune": (
        "The immune system defends the body from germs. White blood cells "
        "recognize invaders, antibodies latch onto them, and the body remembers "
        "past infections so it can fight the same germ faster next time.",
        "To defend against germs, white blood cells and antibodies in the immune "
        "system attack invaders. The body keeps a memory of past infections, so a "
        "returning germ is cleared more quickly."
    ),
}


@dataclass
class TopicLayout:
    seq_len: int
    score_positions: list
    copy_of_pos: dict      # all recurrence positions -> 1 (single "copy")


def make_topic_batch(enc, topics, gap_topics, batch_size, rng, device, block_pad=0):
    """Each item: [T.p1] [other topics' p1] [T.p2]; score only T.p2 (recurrence).
    All items in the batch use the SAME layout (same target topic + same gap
    topics) so positions line up; content is identical across the batch here
    (GPT-2 is deterministic) — batch_size>1 only averages nothing new, so use 1.
    Returns (x, layout)."""
    names = list(topics.keys())
    seqs, layout = [], None
    for _ in range(batch_size):
        target = names[rng.integers(0, len(names))]
        others = [n for n in names if n != target]
        rng.shuffle(others)
        gap = others[:gap_topics]

        toks, score_pos = [], []
        # block: passage 1 of the target topic
        toks += enc.encode(topics[target][0])
        # dormancy gap: passage 1 of several OTHER topics
        for g in gap:
            toks += enc.encode(" " + topics[g][0])
        # recurrence: passage 2 of the target topic (score these)
        rec_start = len(toks)
        rec_toks = enc.encode(" " + topics[target][1])
        toks += rec_toks
        rec_end = len(toks)
        # score positions predict the next token within the recurrence
        score_pos = list(range(rec_start, rec_end - 1))
        seqs.append(toks)
        if layout is None:
            layout = TopicLayout(
                seq_len=len(toks),
                score_positions=score_pos,
                copy_of_pos={p: 1 for p in score_pos},
            )

    # pad to equal length (left content identical-length here; guard anyway)
    T = max(len(s) for s in seqs)
    for s in seqs:
        s += [enc.eot_token] * (T - len(s)) if hasattr(enc, "eot_token") else [0] * (T - len(s))
    x = torch.tensor(seqs, dtype=torch.long, device=device)
    return x, layout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--gap_topics", type=int, default=4, help="other topics in the dormancy gap")
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--lowrank_dim", type=int, default=16)
    p.add_argument("--protect_recent", type=int, default=16)
    p.add_argument("--kv_budget", type=int, default=64,
                   help="hard KV budget (full-rank-token-equiv slots/head), shared by all policies")
    p.add_argument("--rich_frac", type=float, default=0.5)
    p.add_argument("--block_size", type=int, default=32, help="block-granular revival; 0=token")
    p.add_argument("--decay", type=float, default=0.99)
    p.add_argument("--hysteresis", type=float, default=0.0)
    p.add_argument("--revive_boost", type=float, nargs="+", default=[0.0],
                   help="extra weight(s) on current-chunk attention for promotion "
                        "(re-reference/surge trigger; needed for diffuse re-access). "
                        "Accepts multiple values — swept in one process (model loaded once).")
    p.add_argument("--n_episodes", type=int, default=6, help="distinct target topics to average over")
    p.add_argument("--calib_batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = get_device()
    torch.manual_seed(args.seed)
    enc = tiktoken.get_encoding("gpt2")
    print(f"device: {device}")

    model, _ = load_gpt2(args.model, compression_scheme="lowrank",
                         lowrank_dim=args.lowrank_dim, device=device)
    nh, nl = model.config.n_head, model.config.n_layer
    hd, r = model.config.n_embd // nh, args.lowrank_dim
    print(f"{args.model}: head_dim={hd}, lowrank_dim={r}")

    import os
    text_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_text.txt")
    calib = TextData(text_path, seq_len=256, device=device, seed=args.seed)
    print("calibrating low-rank projections...")
    calibrate_lowrank(model, calib, n_batches=args.calib_batches, batch_size=4)

    pr = args.protect_recent
    kv_budget = args.kv_budget
    rich_budget = kv_budget - pr
    tiered_rich = max(4, int(rich_budget * args.rich_frac))
    tiered_comp = int((rich_budget - tiered_rich) * hd / r)

    # Pre-build the episodes ONCE (model load + calibration already done once);
    # the revive_boost sweep below reuses them, so each boost value only rebuilds
    # the cheap controllers — no model reload. Robust to mid-sweep interruption.
    names = list(TOPICS.keys())
    episodes = []
    for ep in range(args.n_episodes):
        target = names[ep % len(names)]
        sub = {target: TOPICS[target], **{k: v for k, v in TOPICS.items() if k != target}}
        episodes.append(make_topic_batch(enc, sub, args.gap_topics, 1,
                                         np.random.default_rng(1000 + ep), device))

    def configs_for(rb):
        return {
            "all_rich":        ("all_rich", None),
            "recent_window":   ("recent_window", None),
            "evict_only":      ("evict_only", dict(rich_budget=rich_budget, compressed_budget=0, revive=True)),
            "static_compress": ("static_compress", None),
            "tiered_norevive": ("tiered_norevive", dict(rich_budget=tiered_rich, compressed_budget=tiered_comp,
                                                        revive=False, hysteresis=args.hysteresis,
                                                        block_size=args.block_size, revive_boost=rb)),
            "tiered_revive":   ("tiered_revive", dict(rich_budget=tiered_rich, compressed_budget=tiered_comp,
                                                      revive=True, hysteresis=args.hysteresis,
                                                      block_size=args.block_size, revive_boost=rb)),
        }

    for rb in args.revive_boost:
        configs = configs_for(rb)
        results = {name: [] for name in configs}
        for (x, layout) in episodes:
            for name, (policy, ckw) in configs.items():
                ctrl = None
                if ckw is not None:
                    ctrl = KVTierController(1, layout.seq_len, device=device,
                                            protect_recent=pr, decay=args.decay, **ckw)
                out = run_chunked(model, x, args.chunk, hd, r, r, nh, layout,
                                  policy=policy, controller=ctrl, protect_recent=pr, kv_budget=kv_budget)
                results[name].append(out["loss"])

        L = {k: np.mean(results[k]) for k in results}
        headroom = L["evict_only"] - L["all_rich"]
        rev_gain = L["tiered_norevive"] - L["tiered_revive"]
        print()
        print(f"=== revive_boost={rb}  (block_size={args.block_size}, budget={kv_budget}, "
              f"gap={args.gap_topics}, decay={args.decay}) ===")
        for name in ["all_rich", "evict_only", "tiered_norevive", "tiered_revive"]:
            arr = np.array(results[name])
            print(f"  {name:>17}  {arr.mean():>7.3f} ± {arr.std():.3f}")
        print(f"  headroom (evict-allrich): {headroom:+.3f}   "
              f"tiered_revive vs evict: {L['evict_only']-L['tiered_revive']:+.3f}   "
              f"REVIVAL GAIN (norevive-revive): {rev_gain:+.3f}")


if __name__ == "__main__":
    main()
