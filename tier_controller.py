"""
Model-agnostic KV tier controller: rich / compressed / dropped, with revival.

This is the reusable core of the tiered-memory system. It knows nothing about
any specific model — it only tracks, per memory token, a decaying access score
and a tier, and on each step returns which tokens should be compressed and
which dropped. A thin model adapter feeds it "attention received per token" and
applies the masks it returns.

Tiers (bounded by budgets, so total live KV memory stays bounded as the
sequence grows):
    RICH       full-rank KV, in attention. The most-accessed memories.
    COMPRESSED low-rank KV, in attention. Cheaper, lossy.
    DROPPED    removed from attention (KV freed). Gone (until an archive tier
               retrieves it — see experiment notes).

Transitions, driven by a decaying access score (access reinforces, time decays):
    RICH <-> COMPRESSED   reversible. Falling out of the rich budget demotes;
                          a rising score promotes back (this is REVIVAL).
    {RICH,COMPRESSED} -> DROPPED   one-way; the KV is freed. Sticky: a dropped
                          token cannot re-enter attention (its KV is gone), so
                          it never regains score. Bringing it back requires the
                          archive/retrieval tier.

Budget model (what bounds memory):
    protect_recent  most recent tokens are always RICH (active working set).
    rich_budget     among older tokens, the top-scored this many are RICH.
    compressed_budget   the next this many are COMPRESSED.
    everything older beyond that is DROPPED.
So live KV <= (protect_recent + rich_budget) full + compressed_budget low-rank,
regardless of sequence length.
"""
import torch

RICH, COMPRESSED, DROPPED = 0, 1, 2


class KVTierController:
    def __init__(self, batch_size, max_positions, device="cpu",
                 rich_budget=64, compressed_budget=128, protect_recent=16, decay=0.99,
                 revive=True, hysteresis=0.0, block_size=0, revive_boost=0.0):
        self.B = batch_size
        self.N = max_positions
        self.device = device
        self.rich_budget = rich_budget
        self.compressed_budget = compressed_budget
        self.protect_recent = protect_recent
        # hysteresis: stickiness bonus (in units of the score std) added to
        # CURRENTLY-RICH tokens when ranking for the rich tier. A challenger must
        # beat an incumbent by ~hysteresis std to displace it, so boundary tokens
        # stop flip-flopping rich<->compressed each chunk (anti-churn). Only a
        # decisive re-access overcomes it -> revival becomes selective. 0 = off.
        self.hysteresis = hysteresis
        # revive_boost: extra weight on CURRENT-chunk attention in the promotion
        # ranking. A dormant memory being re-accessed NOW has a small accumulated
        # score but a fresh-attention surge; boosting that surge lets it win a
        # rich slot (revival fires) even when plain attention-sum would leave it
        # buried under recent incumbents. This is the re-reference trigger needed
        # for DIFFUSE re-access (topical recurrence), where sharp induction is
        # absent. 0 = off (rank by accumulated score only).
        self.revive_boost = revive_boost
        # block_size: if > 1, tiers are assigned at BLOCK granularity — a token's
        # ranking score is max-pooled over its fixed block, so whole contiguous
        # blocks are promoted/demoted together. Re-accessing ANY part of a block
        # revives the WHOLE block (ArkVale-style page recall), which is the right
        # unit for coherent re-access (a re-encountered topic / a revisited
        # location). 0 or 1 = token granularity (the original behavior).
        self.block_size = block_size
        # decay is PER-TOKEN. Each step() applies decay**(tokens added since the
        # last step), so the score schedule is invariant to how the sequence is
        # chunked. (Previously decay was applied once per step() call, so the
        # effective forgetting rate silently depended on chunk size — halving
        # the chunk doubled the number of decays per token and could suppress
        # revival entirely. This reparameterization removes that footgun.)
        self.decay = decay
        self.revive = revive        # if False, a token's fidelity only ever decreases (ablation)
        self.score = torch.zeros(batch_size, max_positions, device=device)
        self.dropped = torch.zeros(batch_size, max_positions, dtype=torch.bool, device=device)
        self.floor = torch.zeros(batch_size, max_positions, dtype=torch.long, device=device)  # lowest fidelity reached
        self.tier = torch.full((batch_size, max_positions), DROPPED, dtype=torch.long, device=device)
        self._prev_n = 0            # positions seen at the previous step (for per-token decay)

    def _block_pool(self, x, n):
        """Max-pool scores within fixed blocks of size self.block_size, so every
        token in a block shares its block's hottest score and whole blocks rank
        together. x: (B, n). Returns (B, n). -inf (dropped) entries are ignored
        by max unless the whole block is dropped."""
        bs = self.block_size
        B = x.shape[0]
        nfull = (n // bs) * bs
        parts = []
        if nfull > 0:
            blk = x[:, :nfull].reshape(B, nfull // bs, bs)
            bmax = blk.max(dim=2, keepdim=True).values            # (B, nb, 1)
            parts.append(bmax.expand(B, nfull // bs, bs).reshape(B, nfull))
        if nfull < n:
            rmax = x[:, nfull:].max(dim=1, keepdim=True).values   # (B, 1)
            parts.append(rmax.expand(B, n - nfull))
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    def step(self, attn_received, n_now):
        """attn_received: (B, n_now) attention each currently-live token received
        this chunk (summed over heads/layers/queries). n_now: positions seen so far.

        Returns (fidelity_mask, evict_mask), each (B, n_now) bool:
            fidelity_mask[b,i] True  -> compress token i
            evict_mask[b,i]   True  -> drop token i from attention
        """
        B, dev = self.B, self.device
        # Per-token decay: raise the per-token rate to the number of tokens
        # added since the last step, so chunk size does not change the schedule.
        chunk = max(1, n_now - self._prev_n)
        self._prev_n = n_now
        effective_decay = self.decay ** chunk
        s = self.score[:, :n_now]
        s.mul_(effective_decay).add_(attn_received)
        # dropped tokens are gone: force their score so they never get re-selected.
        s[self.dropped[:, :n_now]] = float("-inf")

        tier = torch.full((B, n_now), DROPPED, dtype=torch.long, device=dev)

        recent_start = max(0, n_now - self.protect_recent)
        tier[:, recent_start:] = RICH                      # protect recent working set

        if recent_start > 0:
            older = s[:, :recent_start]                     # (B, recent_start)
            otier = torch.full((B, recent_start), DROPPED, dtype=torch.long, device=dev)
            rb = min(self.rich_budget, recent_start)
            cb = min(self.compressed_budget, max(0, recent_start - rb))
            neg = torch.full_like(older, float("-inf"))

            # Re-reference (surge) trigger: weight this chunk's fresh attention
            # extra so a dormant memory being re-accessed NOW ranks high enough to
            # be promoted, even though its accumulated (decayed) score is small.
            # Within the older region, current attention cleanly flags re-access
            # (dormant filler ≈ 0, re-accessed block spikes).
            older_rankraw = older
            if self.revive_boost > 0:
                older_rankraw = older + self.revive_boost * attn_received[:, :recent_start]

            # Block granularity: max-pool the ranking score within fixed blocks so
            # whole contiguous blocks are tiered together — re-accessing ANY part
            # of a block lifts the whole block's rank, reviving it as a unit. With
            # block_size <= 1 this is identity (token granularity).
            rank_base = older_rankraw
            if self.block_size and self.block_size > 1:
                rank_base = self._block_pool(older_rankraw, recent_start)

            # Hysteresis: add a stickiness bonus to currently-RICH tokens so a
            # challenger must decisively outscore an incumbent to displace it.
            # Scaled by the spread of live scores so it is unit-free.
            rank_rich = rank_base
            if self.hysteresis > 0:
                finite = older[older > float("-inf")]
                if finite.numel() > 1:
                    scale = finite.std()
                    prev_rich = (self.tier[:, :recent_start] == RICH).float()
                    rank_rich = rank_base + self.hysteresis * scale * prev_rich

            if self.revive:
                # Promotion allowed: the top-scored older tokens take RICH, the
                # next take COMPRESSED. A compressed token (or whole block) that is
                # re-accessed rises in rank and returns to RICH.
                order = rank_rich.argsort(dim=1, descending=True)
                otier.scatter_(1, order[:, :rb], RICH)
                comp_score = torch.where(otier == RICH, neg, rank_base)
                comp_order = comp_score.argsort(dim=1, descending=True)
                otier.scatter_(1, comp_order[:, :cb], COMPRESSED)
            else:
                # No-revive ablation, MEMORY-MATCHED. A token ever demoted below
                # RICH (floor != RICH) is barred from reclaiming a RICH slot — but
                # the RICH budget is still filled by eligible tokens (incumbents +
                # freshly-aged), so live KV equals the revive controller exactly.
                # The barred high-scorers fall into the COMPRESSED pool. This
                # isolates *promotion* as the only difference from revive.
                ofloor = self.floor[:, :recent_start]
                rich_score = torch.where(ofloor == RICH, rank_rich, neg)
                rich_order = rich_score.argsort(dim=1, descending=True)
                otier.scatter_(1, rich_order[:, :rb], RICH)
                # guard: if fewer than rb tokens are rich-eligible, don't mark the
                # ineligible -inf entries RICH.
                otier = torch.where((otier == RICH) & (ofloor != RICH),
                                    torch.full_like(otier, DROPPED), otier)
                # COMPRESSED: highest scorers among the not-already-RICH older tokens.
                comp_score = torch.where(otier == RICH, neg, rank_base)
                comp_order = comp_score.argsort(dim=1, descending=True)
                otier.scatter_(1, comp_order[:, :cb], COMPRESSED)
            tier[:, :recent_start] = otier

        # enforce sticky drop, then record newly-dropped as sticky
        tier[self.dropped[:, :n_now]] = DROPPED
        self.dropped[:, :n_now] |= (tier == DROPPED)
        # track lowest fidelity (highest tier id) ever reached, for the no-revive
        # eligibility test. RICH=0 < COMPRESSED=1 < DROPPED=2, so max == worst.
        self.floor[:, :n_now] = torch.maximum(self.floor[:, :n_now], tier)
        self.tier[:, :n_now] = tier

        return (tier == COMPRESSED), (tier == DROPPED)

    def live_dims(self, head_dim, lowrank_dim, n_now):
        """Average per-sequence live KV size in 'dims' (rich=head_dim,
        compressed=lowrank_dim, dropped=0). A proxy for KV-cache memory
        (multiply by 2 for K&V and by n_layers externally)."""
        t = self.tier[:, :n_now]
        rich = (t == RICH).sum().item()
        comp = (t == COMPRESSED).sum().item()
        return (rich * head_dim + comp * lowrank_dim) / self.B

    def tier_counts(self, n_now):
        t = self.tier[:, :n_now]
        return {
            "rich": (t == RICH).float().mean(0).sum().item(),
            "compressed": (t == COMPRESSED).float().mean(0).sum().item(),
            "dropped": (t == DROPPED).float().mean(0).sum().item(),
        }
