"""
Associative recall with a dormancy gap and repeated distant queries — the
minimal testbed with genuine FIXED-MEMORY PERSISTENT DWELL.

Why this task (and not verbatim copy)
-------------------------------------
The LLM verbatim-copy tests failed to validate revival because they are either
a SWEEP (copying a re-appearing segment makes the needed memory move through the
source, one token at a time) or admit a LOCAL SHORTCUT (the answer is recently
visible, so the distant memory isn't needed). Neither is the world-model
scenario, where revisiting a location makes ONE FIXED memory hot and it STAYS
hot for many frames.

This task isolates exactly that structure:

    [ k1 v1 k2 v2 ... kK vK ]  [ long distractor gap ]  [ kj . kj . kj . ... ]
       pair phase (the "map")     kj goes dormant          repeated queries to kj

  - The (kj, vj) pair is a FIXED memory.
  - During the gap it is dormant -> the controller compresses / drops it.
  - The query phase hammers kj REPEATEDLY; the target value vj is NEVER shown,
    so each query must recall vj from the distant pair (no local shortcut), and
    it is the SAME pair every time (no sweep). => fixed-memory persistent dwell.
  - Dwell length (query phase, in tokens) is set >> chunk (revival latency), so
    revival has room to fire on the first query and pay off on later ones.

World-model analogy: the pair table is the map (locations -> contents); the
dormancy gap is wandering elsewhere; the repeated queries are dwelling at /
re-observing a location; predicting vj is predicting what is there.

This file (stage 1): data generator + a small trainable world model + a sanity
check that the model CAN learn distant recall. The matched-memory policy
comparison (revival ablation) is added on top once recall is confirmed.

Run:
    python maze_recall.py --train_steps 3000
"""
import argparse

import numpy as np
import torch

from model import GPT, GPTConfig
from utils import get_device


# ---------------------------------------------------------------------------
# Vocabulary layout: disjoint id ranges for keys / values / distractors, plus
# one MASK token used as the query placeholder (so the value is never fed).
# ---------------------------------------------------------------------------
class Vocab:
    def __init__(self, n_keys, n_vals, n_dist):
        self.n_keys, self.n_vals, self.n_dist = n_keys, n_vals, n_dist
        self.key0 = 0
        self.val0 = n_keys
        self.dist0 = n_keys + n_vals
        self.mask = n_keys + n_vals + n_dist     # query placeholder
        self.size = self.mask + 1

    def keys(self):  return np.arange(self.key0, self.key0 + self.n_keys)
    def vals(self):  return np.arange(self.val0, self.val0 + self.n_vals)
    def dists(self): return np.arange(self.dist0, self.dist0 + self.n_dist)


def make_batch(vocab, batch_size, n_pairs, gap_len, n_queries, query_gap, rng, device):
    """Build a batch of associative-recall episodes with a dormancy gap and
    repeated distant queries to ONE key. Returns (x, targets, query_pos).

    targets uses -100 (ignore) everywhere except the query positions, where the
    target is the queried key's value vj. query_pos[b] lists the token indices
    of the queries (the dwell positions), in order, for the per-query-index
    breakdown later.
    """
    seqs, tgts, qpos = [], [], []
    L_query = n_queries * (1 + query_gap)
    for _ in range(batch_size):
        keys = rng.choice(vocab.keys(), size=n_pairs, replace=False)
        vals = rng.choice(vocab.vals(), size=n_pairs, replace=True)
        # pair phase: k1 v1 k2 v2 ...
        seq = []
        for k, v in zip(keys, vals):
            seq += [int(k), int(v)]
        # dormancy gap: random distractors (the target pair goes cold here)
        seq += list(rng.choice(vocab.dists(), size=gap_len).astype(int))
        # query phase: repeatedly query ONE key; value is NEVER emitted.
        j = rng.integers(0, n_pairs)
        kj, vj = int(keys[j]), int(vals[j])
        target = [-100] * len(seq)
        q_positions = []
        for _q in range(n_queries):
            q_positions.append(len(seq))         # position of this kj query
            seq.append(kj)
            target.append(vj)                    # predict vj AT the kj position
            for _g in range(query_gap):
                seq.append(int(rng.choice(vocab.dists())))
                target.append(-100)              # distractors: ignored
        seqs.append(seq)
        tgts.append(target)
        qpos.append(q_positions)

    x = torch.tensor(seqs, dtype=torch.long, device=device)
    y = torch.tensor(tgts, dtype=torch.long, device=device)
    return x, y, qpos


def build_model(vocab, n_layer, n_head, n_embd, block_size, lowrank_dim, device):
    cfg = GPTConfig(
        block_size=block_size,
        vocab_size=vocab.size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        use_rope=True,                  # from-scratch model; RoPE is fine here
        use_memory_attention=True,
        compression_scheme="lowrank",
        lowrank_dim=lowrank_dim,
    )
    return GPT(cfg).to(device)


@torch.no_grad()
def recall_accuracy(model, vocab, args, rng, device, n_batches=4):
    """Fraction of query positions where argmax prediction == vj (all-rich)."""
    model.eval()
    correct, total = 0, 0
    for _ in range(n_batches):
        x, y, qpos = make_batch(vocab, args.batch_size, args.n_pairs, args.gap_len,
                                args.n_queries, args.query_gap, rng, device)
        logits, _ = model(x)
        pred = logits.argmax(dim=-1)            # (B, T): prediction AT each position
        for b, positions in enumerate(qpos):
            for p in positions:
                correct += int(pred[b, p].item() == y[b, p].item())
                total += 1
    return correct / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pairs", type=int, default=8)
    ap.add_argument("--gap_len", type=int, default=64)
    ap.add_argument("--n_queries", type=int, default=8)
    ap.add_argument("--query_gap", type=int, default=7, help="distractors between queries")
    ap.add_argument("--n_keys", type=int, default=40)
    ap.add_argument("--n_vals", type=int, default=40)
    ap.add_argument("--n_dist", type=int, default=40)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=128)
    ap.add_argument("--lowrank_dim", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--train_steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="maze_recall_ckpt.pt")
    args = ap.parse_args()

    device = get_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vocab = Vocab(args.n_keys, args.n_vals, args.n_dist)

    seq_len = 2 * args.n_pairs + args.gap_len + args.n_queries * (1 + args.query_gap)
    block_size = seq_len + 8
    print(f"device: {device}")
    print(f"task: {args.n_pairs} pairs | gap {args.gap_len} | {args.n_queries} queries "
          f"(gap {args.query_gap}) -> seq_len {seq_len}; vocab {vocab.size}")
    print(f"dwell (query phase) = {args.n_queries*(1+args.query_gap)} tokens "
          f"(must exceed the chunk/revival latency used at eval)")

    model = build_model(vocab, args.n_layer, args.n_head, args.n_embd,
                        block_size, args.lowrank_dim, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.n_layer}L/{args.n_head}H/{args.n_embd}d  ({n_params/1e6:.2f}M params)")

    opt = model.configure_optimizer(weight_decay=0.1, learn_rate=args.lr, device=device)

    print("training (loss is on query positions only; chance ≈ "
          f"{np.log(args.n_vals):.2f} nats)...")
    model.train()
    for step in range(1, args.train_steps + 1):
        x, y, _ = make_batch(vocab, args.batch_size, args.n_pairs, args.gap_len,
                             args.n_queries, args.query_gap, rng, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == 1:
            acc = recall_accuracy(model, vocab, args, rng, device, n_batches=2)
            print(f"  step {step:5d}  loss {loss.item():.3f}  recall_acc {acc:.1%}")
            model.train()

    acc = recall_accuracy(model, vocab, args, rng, device, n_batches=8)
    print(f"\nfinal recall accuracy (all-rich): {acc:.1%}")
    if acc > 0.9:
        print("PASS: the model learned distant associative recall — the testbed is valid.")
    else:
        print("WEAK: recall < 90%. Train longer / larger before running policies.")

    torch.save({"model": model.state_dict(), "args": vars(args)}, args.ckpt)
    print(f"saved checkpoint -> {args.ckpt}")


if __name__ == "__main__":
    main()
