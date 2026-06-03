# Memory Revival — Research Plan

Graded-fidelity KV-cache management with **attention-driven bidirectional
revival**, validated training-free, targeting **physical world models** as the
primary domain.

This document is the research roadmap: the idea, what we've learned (including
negative results), the methodology we've locked in, and the large-scale
world-model experiment we're building toward.

---

## 1. The idea

Under a fixed KV-cache budget, instead of *dropping* old tokens (eviction), keep
them at **graded fidelity** and let the model's own attention decide who sits
where:

- **RICH** — full-rank K/V, in attention. The hot working set + most-accessed memories.
- **COMPRESSED** — rank-`r` PCA approximation, in attention at cost `r`. Cheap, lossy.
- **DROPPED** — freed (or, in the archive extension, offloaded to CPU).

A decaying **access score** (attention received, decayed per token) drives tier
transitions. The distinguishing move is **revival**: a COMPRESSED token that is
re-accessed is promoted back to RICH — a *bidirectional* transition, paid for by
demoting a colder rich token (memory-neutral within the fixed budget).

Compression is **linear PCA** (per head, calibrated on text), chosen so a
dot-product against a rank-`r` key is equivalent to an `r`-dim dot product — i.e.
a split-bank kernel could compute it at cost `r` instead of `head_dim`. Linearity
is what makes cheap attention possible; it's why the compressor is PCA, not a
nonlinear autoencoder.

Everything is **training-free**: frozen pretrained model + calibrated PCA basis +
a runtime controller. No model fine-tuning.

---

## 2b. Novelty re-check (June 2026, against the REFINED idea)

Re-ran novelty search once the methodology was defined (quantized tiered KV +
attention-driven BIDIRECTIONAL revival + block-granular; world-model target).
Confirmed collisions (abstracts verified):
- **ARKV** (arXiv ~2602/2603, Feb 2026) — STRUCTURAL TWIN on the LLM side: 3 tiers
  (Original/Quantized/Evicted), attention-stat-driven, training-free. BUT one-way
  (no promotion back) and per-token. Our only LLM gap vs it: bidirectional revival
  of the quantized tier + block granularity. Reviewers will demand head-to-head.
- **"Quantization Dominates Rank Reduction for KV-Cache"** (arXiv 2604.11501,
  Salfati, Apr 2026) — VERIFIED. Publishes our trigger finding WITH A FORMAL PROOF
  ("removing a dimension can flip which token is attended; quantization noise is
  bounded and preserves score ordering"; Fisher bound: projection damage >
  quant damage by 3*2^(2b)/direction; quant > low-rank by 4-364 PPL). So our LLM
  mechanistic insight is fully claimed — NOT ours. BUT it is a strong HOOK for the
  world model: it proves quant>low-rank *for language KV*; our open question is
  whether that REVERSES for world-model state (visual dynamics intrinsically
  low-rank). Challenging a freshly-proven result in a new domain is a clean framing.
  ARKV (2603.08727) and WorldKV (2605.22718) also re-verified real (ARKV has code).
- **WorldKV** (arXiv 2605.22718, May 2026) — closest world-model work: KV mgmt for
  autoregressive VIDEO-DIFFUSION world models, retrieval-on-revisit by camera/action.
  BUT compression is PERMANENT (retrieves which chunks, never restores fidelity),
  and it's video-diffusion, not RL/token-Transformer.
- Revival methods (ClusterKV 2412.03213, FreeKV 2505.13109, KVReviver 2512.17917)
  revive from FULL-fidelity offload, not by upgrading a resident lossy/quantized tier.

VERDICT: LLM version is NEARLY TAKEN (ARKV twin + trigger already published) — thin,
crowded, risky to lead with. WORLD-MODEL version is OPEN on two axes: (1) revival
(restore fidelity on re-access) is unexplored in world models — all do permanent
compression; (2) graded-fidelity KV on RL/token-Transformer world models is empty
(WorldKV is video-diffusion). Plus an open, publishable comparison: does low-rank
WIN for world models (visual state more low-rank — Dieleman 2025) where it LOST for
LLMs (2604.11501)? Benchmarks exist: Memory Maze (2210.13383), LoopNav (2505.22976);
Genie (2402.15391) names revisitation as its failure mode.

SHARPEST FRAMING: revival-augmented graded-fidelity KV for Transformer world models
(restore a compressed memory to full fidelity when a revisited location re-accesses
it), on spatial-revisitation benchmarks, INCLUDING the rank-vs-quant comparison that
may flip the LLM result for visual state. Differentiate from ARKV (LLM, one-way,
per-token) and WorldKV (video-diffusion, permanent, retrieval-not-revival). The LLM
results become the controlled-mechanism backstory, not the headline.

## 2. Novelty positioning (verified against the literature)

The high-level "compress instead of drop, beat eviction at matched memory" framing
is **not** novel — it's the standard motivation of the LESS family. The surviving,
defensible novelty is narrow and specific:

| Prior work | What it does | What it lacks vs. us |
|---|---|---|
| **LESS** (ICML 2024, [2402.09398](https://arxiv.org/abs/2402.09398)) | evicted tokens accumulated into ONE merged low-rank kernel state | no per-token identity; no revival; merged blob, not addressable; needs trained kernels |
| **OjaKV** ([2509.21623](https://arxiv.org/abs/2509.21623)) | online-PCA hybrid: positional full-rank + low-rank rest | allocation is *positional*, not attention-driven; no revival |
| **KVReviver** ([2512.17917](https://arxiv.org/abs/2512.17917)) | reversible sketch-based compression | sketch, not linear-attention-compatible; no attention-driven allocation; not multi-tier |
| **ArkVale** (NeurIPS 2024) | recalls evicted *pages* to full fidelity by digest score | page granularity; no persistent in-attention compressed tier |
| **ShadowKV** ([2410.21465](https://arxiv.org/abs/2410.21465)) | low-rank keys on GPU + values offloaded + select | low-rank is a selection crutch, not an answering tier; no promotion |
| **H2O / SnapKV / Quest / LAVa** | attention-driven eviction | one-way; no compressed tier; binary keep/drop |
| **Palu / Eigen Attention / xKV / KQ-SVD / ReCalKV** | static linear/SVD KV compression | uniform; no attention-driven allocation; no revival; no tiering |

**Surviving novelty:** a *persistent, per-token, in-attention low-rank tier* with
*attention-gated bidirectional promotion*, training-free. No prior method has all
three. Plus a sharper **attribution + scoping** contribution (below).

**Sharpest framing:** not "compress instead of drop" (that's LESS), but —
> *We isolate when revival actually pays off. Revival's value is governed by
> re-access persistence relative to controller latency; it fails on one-shot
> re-access (LLM facts) and succeeds on persistent re-access (physical world
> models, where slow dynamics smear a scene across many frames).*

This is a precise, falsifiable principle that prior work has not articulated.

---

## 3. Methodology (locked in)

Established and enforced in `experiment_reaccess.py` + `tier_controller.py`:

- **Single hard KV budget** (`--kv_budget`, in full-rank-token-equivalent dims/head)
  shared by every deployable policy. They differ only in *how they spend it*:
  - `recent_window` — full-rank sliding window (StreamingLLM-style)
  - `evict_only` — full-rank, attention-selected (H2O analog)
  - `static_compress` — all low-rank, holds `hd/r`× more tokens
  - `tiered_norevive` — graded fidelity, **no promotion** (the revival ablation)
  - `tiered_revive` — the full method
  - `all_rich` — **unbounded reference ceiling** (not budget-matched by definition)
- **Peak live-KV memory is asserted equal** across matched policies (spread < 5%);
  the revival ablation is memory-matched *by construction* (promotion is paid for
  by a compensating demotion).
- **Two regimes**, auto-detected from inter-copy gap vs. budget:
  - *generic* — gap ≤ budget; eviction can keep the memory.
  - *stress* — gap > budget; rich-only policies are **forced** to drop the dormant
    copy, while tiered keeps it compressed. This is where the mechanism matters.
- **Controller knobs** (all swept, none hidden): `--lowrank_dim` (rank),
  `--rich_frac` (rich/compressed split), `--decay` (per-token, chunk-invariant),
  `--hysteresis` (anti-churn stickiness).
- **Timing** separates the model forward (identical across policies in this POC —
  the low-rank path reconstructs densely; FLOP savings need a real kernel) from
  controller overhead (the only policy-specific cost). Revival's extra wall-clock
  is ~0 (it's pure reallocation).

---

## 4. What we've learned (empirical, GPT-2, tinyshakespeare)

Findings after the methodology was made rigorous (matched memory, fixed
chunk-invariant decay, memory-matched ablation):

1. **Graded fidelity beats eviction — but only at mild compression.** In stress,
   `tiered` beats H2O eviction at rank 32 (≈2× compression); at aggressive ranks
   (4/8/16) the compressed copies are too lossy and tiered *loses* to eviction.
   **There is a high fidelity floor for verbatim-recall tasks** — more lossy items
   lose to fewer good items, overturning the naive "16× capacity" intuition.

2. **Revival is net-negative on one-shot LLM re-access, at every rank.** With the
   ablation memory-matched, `tiered_norevive` ≥ `tiered_revive` everywhere. The
   harm *compounds* across re-accesses (the churn signature: each promote/demote
   thrash destabilizes the rich tier).

3. **No hysteresis sweet spot.** Even 0.25-std stickiness fully suppresses revival
   (it never fires) rather than making it selective — because the re-access spike
   is < 0.25 std over incumbents. The re-access is *marginal*, never decisive.

4. **Revival is compute-free** (confirmed): controller overhead is 1.5–2% of one
   forward pass, and revive is actually *cheaper* than no-revive. "Free but
   useless" on this task.

5. **The governing principle (the key insight):**
   > **Revival pays off iff re-access *duration* > revival *latency*.**

   LLM verbatim facts are *one-shot* (a fact appears once, ~1 chunk): revival fires
   one chunk late, after the re-access is over — pays the demotion, gets no benefit.
   This explains *why* (2)–(3) happen, and predicts the opposite in domains with
   *persistent* re-access.

6. **Block-granular revival flips the result (the mechanism fix).** Every prior
   negative used TOKEN-granular revival — promoting single tokens, which churns
   chasing the sweep. Making revival operate on coherent BLOCKS (max-pool the
   access score within fixed blocks; re-accessing any part promotes the whole
   block — `block_size` in the controller, ArkVale-style) changes the picture
   (matched memory, stress, seg_len=24, block_size=24, 3 seeds):
   - token-granular: revival gap −0.089 / −0.154 (copy #2 / #3), tiered loses to
     eviction (−0.15), harm compounds on later copies.
   - block-granular: revival gap −0.028 / **+0.013**, tiered **beats eviction
     (+0.30)**, and the compounding REVERSES (copy #3 improves, not worsens).
   Two tiers of confidence: (a) ROBUST — block-granularity ≫ token-granularity
   for the whole tiered approach (~0.3–0.45 nats, both with/without revival), and
   block-revival beats H2O eviction (+0.44 at 8 seeds); (b) DIRECTIONAL — the
   revival-vs-no-revival benefit COMPOUNDS across re-accesses: at 8 seeds / 4
   repeats the per-copy gap is −0.019 → +0.018 → +0.038 (copies #2/#3/#4),
   monotonically increasing = the predicted persistence payoff. The *aggregate*
   gap (+0.031) is still within seed noise; the per-copy TREND is the evidence,
   not the aggregate. Verbatim is the LOW-HEADROOM case (exact-token recall, rank-
   16 compressed already decent), so a modest size is expected — the large effect
   is expected in related-information / world-model settings (diffuse info hurt
   more by compression; re-access persists over many more steps). Rationale (per
   the locality prior):
   continuous data (conversation, world-model frames) has relevance clustered in
   contiguous regions, so reviving the block matches the true relevance structure.
   `block_size` should track the domain's coherence length; boundary-aware
   blocking (surprise-based, à la EM-LLM) is the refinement.

7. **Topical-recurrence (conversational) test, GPT-2, training-free.** A coherent
   topic appears, goes dormant while other topics intervene, then RECURS in
   different words (`experiment_topic.py`). Results:
   - **Large headroom:** all_rich beats evict on the recurrence by **+1.0 nats**
     (tight budget) — GPT-2 genuinely uses the earlier related block. Far more
     signal than diluted verbatim continuation.
   - **Graded fidelity beats eviction (+0.45) in the tight regime**, but LOSES
     (−0.14) when the budget is ample (evict keeps the block rich anyway). So the
     graded-fidelity win is specific to the stress regime.
   - **Revival never fires (gap = 0.000):** attention from the recurrence back to
     the old block is DIFFUSE/weak (related, not verbatim → no sharp induction),
     so the attention-sum promotion signal never lifts the block over incumbents.
     This is the case with the MOST headroom, yet revival can't capitalize — a
     *trigger/signal* limitation, not a value limitation.

**Synthesis — revival needs THREE things at once:** (a) a re-access sharp enough
to trigger promotion, (b) headroom (rich ≫ compressed in usefulness), (c)
persistence (dwell > latency). Verbatim has (a) only; topical has (b) only; the
**world model is the one setting predicted to have all three** (revisiting a
location = sharp visual re-access + lossy-when-compressed frames + many-frame
persistence). This explains why neither LLM test fully demonstrated revival, and
why the world model is the right target. Open mechanism issue: the promotion
TRIGGER (attention-sum) fires on sharp re-access but not diffuse — a better
"this memory is relevant again" signal may be needed.

8. **Re-reference trigger + retention test (topical, GPT-2).** Adding a surge
   trigger (`revive_boost` — weight current-chunk attention extra) did NOT make
   revival fire on the topical task: gain stayed *exactly* 0.000 across boosts
   0–50, because the dormant block decayed to DROPPED (sticky, unrecoverable)
   before the recurrence. Forcing a large compressed tier so the block stays
   COMPRESSED (budget 120) flipped the gain to *nonzero* (+0.006) — confirming
   (a) drop was the blocker, and (b) once retained, revival fires but its
   *specific* benefit is tiny.

**THE TWO-HEADROOM SYNTHESIS (the key result).** Two distinct quantities:
  - *block-vs-dropped* headroom (≈ +0.45 to +1.0): having the memory at all.
    **Graded fidelity (compress-not-drop) captures almost all of this.**
  - *rich-vs-compressed* headroom (≈ +0.006 topical, +0.038 verbatim compounding):
    what REVIVAL specifically adds. Tiny for diffuse content (rank-16 preserves
    the gist); larger only under aggressive compression or exact-recall content.

**HONEST BOTTOM LINE.** After extensive matched-memory testing:
  - ROBUST: block-granular graded-fidelity KV (compress-instead-of-drop) beats
    eviction at tight budgets, verbatim AND topical; block-granular ≫ token.
  - SMALL/CONDITIONAL: revival (rich↔compressed promotion) — the headline novelty
    — is consistently a small effect, sized by the rich-vs-compressed gap, and
    requires sharp re-access + retention.
  - ESTABLISHED: long-gap revival needs the ARCHIVE (in-attention drops first).
The defensible core is GRADED FIDELITY; revival is a minor conditional add-on
unless a regime with a large rich-vs-compressed gap (aggressive compression +
archive + sharp/persistent re-access, e.g. world-model frames) changes that.

**Strategic fork (open):** (a) reframe around graded fidelity (robust, LESS/OjaKV-
adjacent, differentiate via block-granular + attention-driven + matched-memory
rigor); (b) chase revival's best case — aggressive compression + archive + world
model (sharp visual re-access, lossy frames, long persistence) — to see if the
rich-vs-compressed gap (hence revival) becomes large; (c) consolidate/write up.

9. **Aggressive-compression hypothesis DISCONFIRMED (chicken-and-egg trigger).**
   Block-granular revival, retained, rank 4 vs 16: revival gain is +0.055
   (compounding) at rank 16 (MILD, 4x) but **−0.000 (doesn't fire) at rank 4**
   (aggressive, 16x). Reason: at rank 4 the compressed KEYS are too degraded for
   the query to match, so the dormant block is NOT re-attended, so the re-access
   trigger never fires — the exact compression that would make revival valuable
   (big rich-vs-compressed gap) destroys the key fidelity needed to DETECT the
   re-access that triggers it. Revival lives in a NARROW MIDDLE regime: compressed
   enough to create headroom, not so aggressive the keys become unmatchable.
   - Corrected world-model lever: **persistence, not aggression** — mild
     compression (trigger fires) + sharp visual re-access + MANY revisit frames
     (compounding accumulates). Use rank ~16, not rank 4.
   - Design fix suggested: **compress VALUES aggressively, keep KEYS higher-
     fidelity** — decouples memory savings (values) from the re-access trigger
     (keys must stay matchable). Directly attacks the chicken-and-egg.

10. **Asymmetric key/value test (matched memory, block-granular, stress).**
    Revival gap by copy #4: (key4,val4) −0.000 (no fire), (key16,val16) +0.055,
    (key16,val4) +0.044. CONFIRMED: keys carry the re-access trigger — crushing
    values to rank 4 does NOT break revival (fires +0.044) as long as keys stay
    at rank 16; aggressive symmetric (4,4) still doesn't fire. The asymmetric
    scheme gets ~the same revival benefit at LOWER per-token memory (20 vs 32
    dims) = efficiency win. NOT confirmed: aggressive values do NOT amplify
    revival (+0.044 ≈ +0.055, within noise) — revival's magnitude is gated by
    the key trigger + a modest value-content term, not value rank. Net: revival
    is SMALL-BUT-REAL (~+0.04–0.05 compounding by the 4th re-access); asymmetric
    K/V is the efficient operating point, not an amplifier.

**Untested lever (most relevant):** a QUERY-AWARE key basis — fit the key PCA to
minimize SCORE error (q·k) over the query distribution, not key-reconstruction
error. [TESTED — see finding 11: it did NOT help.] Other strong axes: quantization
(TESTED — the big win), online basis (OjaKV), cross-layer sharing (xKV).

11. **QUANTIZATION beats low-rank decisively — and is where revival shines (the
    pivotal result).** Compressed tier via int-n_bits quantization (per-token
    min-max, all head_dim dims kept) vs low-rank, at MATCHED memory, block-
    granular, stress:
    - **quant int4 (≈rank-16 memory): tiered_revive = 1.63 — ~all-rich ceiling**,
      vs low-rank-16's ~3.34. ~1.7 nats better at the same bytes, because quant
      keeps all 64 dims at 4-bit while low-rank-16 discards 48 of 64 dims. Beats
      eviction by **+2.11** (near-lossless block >> dropping it).
    - **quant int2 (≈rank-8 memory): revival gap −0.057 → +0.156 → +0.181** across
      re-accesses — strongest, cleanest compounding observed (~3–4× any low-rank
      config; +0.128 aggregate). Quant uniquely gives BOTH revival ingredients:
      preserves the trigger (all dims matchable even at 2-bit) AND a large restore
      gap (2-bit content is lossy). The low-rank chicken-and-egg is gone.
    - **query-aware low-rank: BUST** — didn't rescue rank-4 (−0.002, still dead),
      slightly worse at rank-8. Drop it.
    CAVEAT: quant saves MEMORY/bandwidth, not attention-FLOP count (dot product
    still head_dim-wide). Low-rank's edge was cutting the O(N²·d) compute. Since
    KV serving is memory-bound, quant is the more practical substrate — and it's
    where revival is real.

12. **Quant revival-vs-aggressiveness curve (8 seeds) + retrieval cost.**
    Confirmed at 8 seeds (block-granular, stress), revival gap by copy #4:
    int4 +0.037, int3 −0.008 (noisy), int2 **+0.132** — revival's benefit GROWS
    with quant aggressiveness, and fires at every bit-width (trigger preserved).
    Quant near-lossless (int4 tiered=1.68≈ceiling), beats eviction +2.0. BUT the
    int2 aggregate gain (+0.060) is borderline at 8 seeds — the per-copy
    compounding is the robust signal, the aggregate is modest. int2 had a 5.8%
    memory-match slip (budget rounding) to fix.
    RETRIEVAL-COST CAVEAT (important): our experiments give revival FREE retrieval
    (forward recompute makes full K/V always available). In deployment, true
    fidelity revival must FETCH the full K/V from a CPU/disk archive (~5µs/token,
    ~160µs/32-token block, ~8ms decode step for Llama-8B) — negligible if sparse/
    small/prefetched, but a tail-latency risk on the reactive critical path, and
    revival is only worth it if gain > fetch cost. WORLD-MODEL ADVANTAGE: revisits
    are spatially PREDICTABLE -> prefetchable -> latency hidden (LLM topic
    recurrence is not). Measure prefetch-hidden vs on-path latency in stage 2.

**WORLD-MODEL SCAFFOLD (in progress):** `maze_world_model.py` stage 1 — a GxG maze
with per-episode-random cell colors; agent random-walks; Transformer WM predicts
color-given-position; recall scored at REVISIT steps. Learnable (color emitted at
first visit -> revisit is induction over position keys; no don't-feed conflict).
Gate: >80% revisit recall = valid testbed. Stage 2: tier controller (quant/low-
rank compressed tier + block-granular revival) over the stream at matched KV
memory; the rank-vs-quant comparison (does 2604.11501's quant>low-rank FLIP for
spatial state?); revival's prefetch-hidden retrieval cost.

13. **Adversarial / unfavorable-scenario tests (does revival HURT when not
    favorable?).** Concern: prior tests scored only re-access positions in the
    stress regime (max-favorable). Tested: (a) GENERIC regime (gap<budget, memory
    retained without needing revival): revival still +0.10 (helps, doesn't churn);
    (b) FULL-SEQUENCE scoring (score EVERY token so revival's demotion-harm on
    non-re-accessed tokens counts): net revival gap +0.017 (stress) / +0.055
    (generic) — still NET-POSITIVE. VERDICT: under block-granular quant, revival
    is harmless-to-helpful, NEVER net-negative. (The earlier net-negative churn
    was TOKEN-granular LOW-RANK; block+quant resolves it.) Magnitude is small/
    within-noise on full-sequence (marginal but not harmful); the benefit is real
    and concentrated on re-access positions. So revival is SAFE TO ADD — the
    world-model bet is that persistence amplifies the marginal-positive into
    significant, with LLMs as the safe-but-marginal control.

14. **Maze world-model testbed PASSES stage-1 gate.** `maze_world_model.py`:
    6L/8H/256d (4.75M) WM, GxG maze, per-episode-random cell colors, random walk.
    Result: **revisit recall 99.9%** (distant spatial recall) with **first-visit
    acc = chance (8.4% vs 8.3%)** — pure memory, no leakage, ~lossless ceiling =
    maximal headroom for compression/revival. Saved maze_wm_ckpt.pt (frozen).
    STAGE 2 (make-or-break) ready: run the frozen WM stream through the tier
    controller at matched KV budget; compare eviction / quant-tiered-norevive /
    quant-tiered-revive on revisit recall; the rank-vs-quant comparison; prefetch-
    able retrieval cost. If tiered_revive >> tiered_norevive HERE (vs +0.06 on
    LLMs), revival is a real world-model contribution.

**REFRAMED THESIS:** the compressed tier should be QUANTIZED, not low-rank.
Quantized graded fidelity is near-lossless and crushes eviction (+2.1 at int4);
and under aggressive quantization (int2) REVIVAL is a clear, compounding win
(+0.13–0.18) because quant preserves the re-access trigger while creating a
restore gap. This is the strongest evidence for the revival thesis in the whole
project. (Best low-rank operating point for reference: key8/val4 block-granular,
revival +0.069, beats eviction +0.50 — good if COMPUTE savings are the goal.)

---

## 5. Confirming the principle cheaply (precursor, in progress)

Before building the world-model harness, confirm the duration-vs-latency principle
on the cheap GPT-2 testbed by **lengthening the repeated segment** (= re-access
duration) against fixed `chunk` (= revival latency):

```
python experiment_reaccess.py --seg_len {16,32,64,96} --chunk 16 \
    --n_repeats 3 --lowrank_dim 16 --decay 0.999 --filler_len 60 --kv_budget 96
```

**Result (NOT confirmed — flawed proxy).** Revival stayed net-negative at every
segment length, and *worsened* on later copies as length grew:

| seg_len | revival gap #2 | #3 |
|---|---|---|
| 16 | +0.003 | −0.109 |
| 32 | −0.068 | −0.173 |
| 64 | −0.019 | −0.184 |
| 96 | −0.038 | −0.267 |

**Diagnosis — why the proxy was wrong.** A longer verbatim segment is a *moving
hotspot*, not persistent dwell on a fixed memory: copying A2 sweeps attention
through A1 (position i attends to A1[i]), so each source token is hot only briefly
and the hotspot moves. Lengthening the segment adds *more one-shot accesses*, not
longer dwell — which is why revival got *worse* (more churn chasing a moving
target). This is the opposite of the world-model scenario (one fixed memory stays
hot across many frames).

**Deeper problem:** LLM text cannot cleanly exhibit *fixed-memory persistent dwell*
— copying sweeps, facts are one-shot, repeated queries admit local shortcuts. The
structure revival needs (one distant memory required continuously across many steps,
no local shortcut) is intrinsic to spatial navigation and essentially absent from
text. **So the duration-vs-latency principle remains an UNCONFIRMED HYPOTHESIS; it
likely cannot be validated on LLMs and must be tested in the world-model domain
directly.**

**Risk to name plainly:** revival's cost (immediate, certain demotion) vs. benefit
(delayed, uncertain promotion) may be *fundamental*. Persistent dwell is the best
hope of tipping it positive, but nothing measured so far proves dwell is sufficient.

**Revised go/no-go.** The cheap pre-confirmation failed (flawed proxy) and a clean
LLM proxy appears infeasible. Options before committing to the full world-model
build: (a) a *synthetic* fixed-memory-dwell task (key queried repeatedly with no
local shortcut — artificial but tests dwell directly); (b) a *minimal* world-model
slice (small maze, §6 in miniature) as the real go/no-go; (c) reconsider whether
revival's demotion cost is fundamental and pivot to graded-fidelity-only.

---

## 6. The large-scale world-model experiment (the target)

### Claim to prove
> At matched KV budget, attention-driven graded fidelity + revival predicts
> revisited scenes more accurately and yields better agent behavior than eviction
> or static compression — and the advantage grows precisely with re-access
> persistence.

### Environment
**Memory Maze** ([2210.13383](https://arxiv.org/abs/2210.13383)) — purpose-built
for long-term spatial memory in 3D; the agent must remember object/wall locations
seen thousands of steps earlier. Revisitation is intrinsic; episodes are long
enough that the KV cache *must* be bounded; slow dynamics + high framerate give the
*persistent* re-access revival needs. Add a 2nd env (DMLab-30 memory tasks /
MiniWorld / Habitat nav) for generalization.

### Model
An **IRIS-class Transformer world model** (VQ-VAE/VQGAN frame tokenizer + GPT-style
dynamics predicting next-frame tokens + reward), ≥100M params, real frames.
**Trained normally, then frozen** — KV management is inference-only (training-free).
Must be Transformer-based (RSSM/Dreamer/diffusion WMs have no KV cache to manage).

### Headline figure — the dormancy curve
Next-frame prediction error (token accuracy; frame-quality via LPIPS/PSNR) **at
revisitation events**, vs. **dormancy gap** (steps since the location was last
observed), at matched KV budget, one line per policy. Expected shape:
- short gap: all policies tie (still cached)
- gap > cache size: eviction error explodes, static degrades, **tiered+revive stays
  flat**. The crossover at the cache size and revive's flatness beyond it *is* the
  result.

### Persistence sweep — proving the mechanism
Vary framerate / dwell-time (frames per physical event) and show revival's
advantage grows monotonically with persistence — the direct, real-domain version
of §5, demonstrating the duration-vs-latency law rather than one operating point.

### Downstream metric — does it change behavior?
Agent reward / navigation efficiency / success rate on Memory Maze under each
bounded-KV policy (WM used for model-based planning or as policy memory). If the
revive-WM agent solves memory-dependent mazes the eviction-WM agent fails, at equal
memory, that's the "it matters" result.

### Ablations & baselines (carry over §3 rigor)
- revive vs no-revive (headline; memory-matched) — *this domain is where they should
  finally separate.*
- vs `recent_window` (recency), `evict_only` (H2O), `static_compress`, `all_rich` ceiling.
- knob sweeps: rank, rich/compressed split, hysteresis, decay.
- multiple seeds + ≥2 environments + error bars.

### Credibility bar
| Requirement | Why |
|---|---|
| Memory Maze (recognized benchmark) | not a dismissible toy |
| Real-scale Transformer WM | GPT-2-scale alone won't fly |
| Matched-memory comparison | kills the "more memory" confound |
| Downstream reward, not just prediction loss | shows it matters |
| Dormancy + persistence curves | demonstrates the *mechanism* |
| ≥2 environments, seeds, error bars | statistical credibility |
| Wall-clock / throughput (or honest FLOP+bandwidth) | efficiency claim; kernel = future work |

### Threats to validity (preempt these)
1. "It just has more memory" → matched budget, asserted. ✅
2. "A recency window suffices" → recent-window baseline must be beaten. ✅
3. "Is the WM even using long-term memory?" → all-rich ceiling + no-memory floor bracket it.
4. "Does it generalize?" → ≥2 environments.
5. "Revival or just graded fidelity?" → the no-revive ablation separates them.

### Why the throughline is convincing
The §5 LLM `seg_len` sweep is a scale model of this exact experiment (vary re-access
duration, watch revival appear as duration passes latency). Same mechanism, same
metric, toy → real, with persistence *intrinsic and large* in the world-model
domain — which is precisely why revival should succeed here after failing on
one-shot LLM facts.

---

## 7. The archive extension (future work, designed not built)

For *unbounded* effective memory at bounded compute: replace permanent DROP with an
**archive** — offload cold tokens' full K/V to CPU, keep only their rank-`r` key on
GPU. That key does **double duty**: it's the compressed-tier attention rep *and* the
retrieval scorer. Revival = fetch full K/V from CPU when the rank-`r` score crosses
threshold. Cluster the archived keys for sublinear retrieval.

**Cost accounting** (Llama-3-8B, ~128 KB KV/token): CPU↔GPU is ~80× slower than HBM,
but a single-token revival is ~7 µs (~0.1% of an 8 ms decode step). The danger is
high-frequency/high-volume fetching (the PCIe bandwidth wall). Mitigations: async
prefetch, fetch only scored winners (ShadowKV-style), pinned-memory batching. Keep
revival sparse → stays in the negligible regime. The core in-attention compressed
tier (§1) needs none of this.

---

## 8. Strategic notes / open questions

- **Honest fallback:** if revival never separates from no-revive even in the
  world-model domain, the paper becomes "graded-fidelity KV for world models" (a
  scoped, novel-domain version of LESS/OjaKV) — weaker but still publishable. The
  revival result, positive or negative, is a contribution if the *principle* is
  characterized.
- **Multiple compression levels** (nested PCA — rank-8 is the first 8 components of
  rank-32, so free) could make revival *incremental* (rank-8→16→32) rather than
  all-or-nothing, a gentler reallocation that may avoid churn. Test if §5 motivates it.
- **GQA** changes per-head PCA calibration (shared K across query groups); handle
  explicitly when scaling beyond GPT-2 (cf. KQ-SVD's GQA treatment).
- **Wall-clock realization** needs a split-bank mixed-rank attention kernel; out of
  scope for the mechanism claim, required for the efficiency claim at MLSys-tier venues.

---

## Repo map

```
experiment_reaccess.py   re-access workload; matched-budget policy comparison (the main rig)
tier_controller.py       model-agnostic rich/compressed/dropped controller + revival + hysteresis
experiment_pretrained.py one-shot attention-targeted compression on GPT-2 (oracle vs causal vs random)
experiment_revival.py    scripted-revival induction probe
experiment_tiered.py     online tiered forgetting on a flat stream
test_controller.py       controller unit tests (revival, sticky drop, bounded memory)
model/memory_attn.py     low-rank KV compression, PCA calibration, FLOP accounting
```
