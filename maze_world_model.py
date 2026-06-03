"""
Maze world-model testbed — STAGE 1: environment + a learnable Transformer world
model + a recall sanity check.

This is the world-model analog of the LLM re-access task, and the setting the
novelty check identified as OPEN (token-Transformer world models + revival, vs
WorldKV's permanent-compression video-diffusion). The structural advantage over
LLM text: revisiting a location is a PERSISTENT, often PREDICTABLE re-access
(many frames; you can see it coming) — exactly where revival should pay off and
where its retrieval cost can be hidden by prefetch.

Task
----
An agent random-walks a GxG grid. Each cell has a random COLOR, assigned fresh
PER EPISODE (so the map must be remembered IN CONTEXT, not learned in weights).
The token stream interleaves (position, color):

    pos_0 color_0  pos_1 color_1  ...  pos_T color_T

The world model predicts the COLOR at each step GIVEN the position (target placed
at the position token). First visit to a cell: the color is novel -> unpredictable
(exploration). Revisit: the color was seen before -> predictable IFF the model
still remembers it. We score recall loss ONLY at revisit steps — that is the
memory metric, and the place KV compression / revival will be stress-tested in
stage 2.

Why this is learnable (unlike the earlier associative-recall attempt): the color
IS emitted at first visit (it's an observation, not hidden), so on revisit the
model just does induction over the position key ("saw this cell -> that color").
No "don't-feed-the-answer" conflict. Positions are structured keys.

STAGE 1 (this file): confirm a small frozen WM can do distant recall (>~80% on
revisits). STAGE 2 (next): apply the tier controller (quant / low-rank compressed
tier + revival, block-granular) over the stream and measure revisit-prediction
loss per policy at matched KV memory — plus the low-rank-vs-quant comparison
(does quant's LLM dominance flip for low-rank visual/spatial state?) and the
revival retrieval/prefetch cost.

Run:
    python maze_world_model.py --train_steps 5000
"""
import argparse

import numpy as np
import torch

from model import GPT, GPTConfig
from utils import get_device


class MazeVocab:
    """Disjoint token ranges: positions [0,G^2), colors [G^2, G^2+n_colors)."""
    def __init__(self, grid, n_colors):
        self.grid = grid
        self.n_cells = grid * grid
        self.n_colors = n_colors
        self.pos0 = 0
        self.col0 = self.n_cells
        self.size = self.n_cells + n_colors

    def pos_tok(self, cell):  return self.pos0 + cell
    def col_tok(self, color): return self.col0 + color


def random_walk(grid, length, rng):
    """A random walk on the GxG grid (4-connected). Returns a list of cell ids.
    Naturally revisits cells, with longer dormancy for cells left behind."""
    cell = rng.integers(0, grid * grid)
    path = [int(cell)]
    for _ in range(length - 1):
        r, c = divmod(int(cell), grid)
        moves = []
        if r > 0: moves.append((r - 1) * grid + c)
        if r < grid - 1: moves.append((r + 1) * grid + c)
        if c > 0: moves.append(r * grid + (c - 1))
        if c < grid - 1: moves.append(r * grid + (c + 1))
        cell = moves[rng.integers(0, len(moves))]
        path.append(int(cell))
    return path


def make_maze_batch(vocab, path_len, batch_size, rng, device):
    """Returns (x, targets, revisit_mask).
    x: (B, 2*path_len) interleaved pos,color tokens.
    targets: (B, 2*path_len) color target at each POSITION slot (predict color
             given position), -100 elsewhere.
    revisit_mask: (B, 2*path_len) bool, True at position slots whose cell was
                  seen earlier in the SAME episode (the scored recall positions)."""
    seqs, tgts, revis = [], [], []
    for _ in range(batch_size):
        colors = rng.integers(0, vocab.n_colors, size=vocab.n_cells)  # per-episode map
        path = random_walk(vocab.grid, path_len, rng)
        toks, tg, rv = [], [], []
        seen = set()
        for cell in path:
            color = int(colors[cell])
            # position slot: predict the color (target = color token)
            toks.append(vocab.pos_tok(cell)); tg.append(vocab.col_tok(color))
            rv.append(cell in seen)                 # revisit if cell seen before
            # color slot: the observed color is emitted; ignore its next-token target
            toks.append(vocab.col_tok(color)); tg.append(-100); rv.append(False)
            seen.add(cell)
        seqs.append(toks); tgts.append(tg); revis.append(rv)
    x = torch.tensor(seqs, dtype=torch.long, device=device)
    y = torch.tensor(tgts, dtype=torch.long, device=device)
    m = torch.tensor(revis, dtype=torch.bool, device=device)
    return x, y, m


def build_model(vocab, n_layer, n_head, n_embd, block_size, device,
                compression_scheme="lowrank", lowrank_dim=16):
    cfg = GPTConfig(
        block_size=block_size, vocab_size=vocab.size,
        n_layer=n_layer, n_head=n_head, n_embd=n_embd,
        use_rope=True, use_memory_attention=True,
        compression_scheme=compression_scheme, lowrank_dim=lowrank_dim,
    )
    return GPT(cfg).to(device)


@torch.no_grad()
def recall_accuracy(model, vocab, args, rng, device, n_batches=4):
    """Argmax color-prediction accuracy at REVISIT positions (the memory metric).
    Also report first-visit accuracy (should be ~chance) as a control."""
    model.eval()
    rev_ok = rev_n = first_ok = first_n = 0
    for _ in range(n_batches):
        x, y, m = make_maze_batch(vocab, args.path_len, args.batch_size, rng, device)
        logits, _ = model(x)
        pred = logits.argmax(dim=-1)
        scored = (y != -100)
        correct = (pred == y) & scored
        rev_ok += int((correct & m).sum()); rev_n += int((scored & m).sum())
        firstpos = scored & (~m)
        first_ok += int((correct & firstpos).sum()); first_n += int(firstpos.sum())
    return (rev_ok / max(1, rev_n)), (first_ok / max(1, first_n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--n_colors", type=int, default=12)
    ap.add_argument("--path_len", type=int, default=80)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--lowrank_dim", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--train_steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="maze_wm_ckpt.pt")
    args = ap.parse_args()

    device = get_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vocab = MazeVocab(args.grid, args.n_colors)
    seq_len = 2 * args.path_len
    block_size = seq_len + 8

    print(f"device: {device}")
    print(f"maze: {args.grid}x{args.grid}={vocab.n_cells} cells, {args.n_colors} colors, "
          f"path_len={args.path_len} -> seq_len {seq_len}; vocab {vocab.size}")
    print(f"chance color acc = {1/args.n_colors:.1%}; first-visit acc should be ~chance, "
          f"revisit acc should climb (that's recall).")

    model = build_model(vocab, args.n_layer, args.n_head, args.n_embd, block_size,
                        device, lowrank_dim=args.lowrank_dim)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.n_layer}L/{args.n_head}H/{args.n_embd}d ({n_params/1e6:.2f}M params)")

    opt = model.configure_optimizer(weight_decay=0.1, learn_rate=args.lr, device=device)
    model.train()
    for step in range(1, args.train_steps + 1):
        x, y, _ = make_maze_batch(vocab, args.path_len, args.batch_size, rng, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 500 == 0 or step == 1:
            rev, first = recall_accuracy(model, vocab, args, rng, device, n_batches=2)
            print(f"  step {step:5d}  loss {loss.item():.3f}  "
                  f"revisit_acc {rev:.1%}  first_visit_acc {first:.1%}")
            model.train()

    rev, first = recall_accuracy(model, vocab, args, rng, device, n_batches=8)
    print(f"\nfinal: revisit recall {rev:.1%}  (first-visit control {first:.1%}, "
          f"chance {1/args.n_colors:.1%})")
    if rev > 0.8:
        print("PASS: WM does distant spatial recall -> valid testbed for stage-2 KV policies.")
    else:
        print("WEAK: revisit recall < 80%. Train longer / bigger, or ease the maze.")
    torch.save({"model": model.state_dict(), "args": vars(args)}, args.ckpt)
    print(f"saved -> {args.ckpt}")


if __name__ == "__main__":
    main()
