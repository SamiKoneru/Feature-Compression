# Memory Revival: attention-targeted KV-cache compression

A proof of concept for **graded-fidelity memory compression**: instead of
dropping old context or compressing it uniformly, keep the memories the model
actually uses at full fidelity and compress the rest with a cheap low-rank
representation — using the model's own attention as the signal for which is
which.

The hypothesis (motivated by long-context LLMs and world models that revisit
earlier states): most stored memories are rarely attended to, so compressing
them costs little *if* you keep the frequently-attended ones rich. A policy
that allocates fidelity by access should preserve quality at a fraction of the
attention compute, and beat compressing memories at random.

## What's here

Two experiments, from cheapest to most realistic:

### 1. Synthetic mechanism test — `experiment_v3.py`

Pure NumPy, no model. A bank of cluster-structured vectors, a Zipfian query
stream, and PCA-based low-rank compression. Compares retrieval accuracy under
a per-query compute budget for several fidelity-allocation policies:

- **all-compressed / all-rich** — lower / upper bounds.
- **random** — random subset kept rich (control).
- **revival** — online policy: promote the most-frequently-retrieved memories
  to rich (the hypothesis).
- **oracle** — keep the truly most-frequent memories rich (upper bound for any
  frequency-based picker).

Result: revival tracks the oracle and clearly beats random at moderate budgets
— evidence the access signal carries useful information.

```
python experiment_v3.py
```

### 2. Pretrained GPT-2 KV-cache compression — `experiment_pretrained.py`

The real test. Loads pretrained GPT-2 weights into a small fork whose
attention layers support per-token low-rank compression of keys **and** values.
On windows of text, the first `M` tokens are "memory" (their KV may be
compressed) and the rest is "continuation", where we measure next-token loss.

Per-head low-rank PCA projections are calibrated on text, then a policy decides
which memory tokens to compress:

- **all-rich / all-compressed** — bounds.
- **random** — random subset of memory tokens kept rich.
- **oracle-attn** — keep rich the memory tokens most attended-to by the
  continuation queries (read from an all-rich pre-pass).

Representative result (`gpt2`, tinyshakespeare, `lowrank_dim=16`, fixed eval
windows; continuation loss, lower = better; FLOPs = attention dot-product FLOPs
vs all-rich):

```
  all-rich       :  4.21    1.00x
  all-compressed :  4.84    0.40x

   Budget   Random (loss/FLOPs)   Oracle-attn (loss/FLOPs)
     10%     4.77 / 0.47x          4.13 / 0.45x
     25%     4.73 / 0.56x          4.10 / 0.55x
     50%     4.55 / 0.72x          4.14 / 0.71x
     75%     4.32 / 0.88x          4.18 / 0.88x
```

Reading: oracle-attn stays pinned near the all-rich loss at **every** budget,
while random degrades sharply as the budget drops — keeping only the top ~10%
most-attended memories rich recovers near-full quality at ~45% of the attention
FLOPs, and beats random compression even at 75% budget. (Exact numbers vary
with seed/text.)

```
python experiment_pretrained.py
python experiment_pretrained.py --lowrank_dim 24      # milder (≈2.7x cheaper)
python experiment_pretrained.py --lowrank_dim 8       # aggressive (8x cheaper)
python experiment_pretrained.py --memory_len 384 --seq_len 512
```

## How compression works

A compressed token's key/value is replaced by its **rank-`r` PCA
reconstruction** (per head, `r = lowrank_dim`, calibrated on data). A dot
product against a rank-`r` key is equivalent to an `r`-dimensional dot product,
so a split-bank kernel would compute it at cost `r` instead of `head_dim` —
that's the compute saving. Linearity matters: cheap attention requires a linear
decoder, and PCA is the MSE-optimal one, which is why the compressor is linear
rather than a nonlinear autoencoder.

## Setup

```
pip install -r requirements.txt
```

`sample_text.txt` (tinyshakespeare, public domain) is bundled so the pretrained
experiment runs out of the box; GPT-2 weights download automatically via
`transformers` on first run. Runs on CPU/MPS/CUDA (auto-detected).

## Repo layout

```
model/
  gpt.py          GPT fork (GPT-2 compatible; RoPE optional, off for GPT-2)
  memory_attn.py  low-rank KV compression, PCA calibration, FLOP accounting
  rope.py         rotary position embeddings (unused when loading GPT-2)
  __init__.py
utils.py                 device select, fidelity-mask helpers, calibrate_lowrank
pretrained.py            load HuggingFace GPT-2 weights into the fork
textdata.py              text batches for calibration + eval
experiment_pretrained.py the pretrained-model proof of concept
experiment_v3.py         the synthetic mechanism test
sample_text.txt          bundled corpus (tinyshakespeare)
```

## Limitations / honest scope

This is a proof of concept, not a finished method:

- **The pretrained experiment uses an *oracle* attention signal** — it reads
  attention from an all-rich pre-pass to decide what to compress. That's the
  *upper bound* for an attention-driven policy, not a deployable one. The next
  step is an online/causal policy that estimates the signal from already-seen
  tokens (and a threshold + cooldown loop for actual revival).
- **FLOPs are theoretical** (counted from the operations a split-bank kernel
  would use), not wall-clock. Realizing the speedup needs a custom mixed-rank
  attention kernel.
- **Continuation loss is a diluted metric** — much of the continuation is
  predictable from local context, so the measured effect understates the
  importance of the compressed memory. Effect sizes are conservative.
- The dip of oracle-attn slightly *below* all-rich is consistent with a mild
  denoising effect, but the margin is near the noise floor; the robust claim is
  that oracle-attn stays near all-rich while random collapses.
