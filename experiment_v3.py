"""
Memory revival hypothesis: v3 — fixed similarity calibration.

What broke in v2
----------------
v2 normalized rich and compressed memories in their own respective spaces
(D-dim for rich, D_C-dim for compressed) and used cosine similarity within
each. But cosine similarities in D-dim vs D_C-dim have very different
"noise floors" — for unrelated vectors, |cos| ≈ 1/sqrt(d), so compressed
scores for *wrong* memories systematically run higher than rich scores for
wrong memories (1/sqrt(16) ≈ 0.25 vs 1/sqrt(128) ≈ 0.09).

In mixed-fidelity retrieval, that gap means wrong-compressed scores easily
beat true-rich scores. Oracle (which makes the most-queried memories rich)
gets hit hardest because its "good" allocation routes the most queries
through the broken cross-fidelity comparison. That's how oracle ended up
the worst policy — calibration bug, not a finding.

The fix
-------
Keep compressed memories in D-dim by computing the rank-D_C PCA
reconstruction (project to D_C dims, then back to D dims). All similarities
are now D-dim dot products against a unit-normalized query. sim_rich and
sim_cmp are on the same numerical scale, so np.where(mask, sim_rich,
sim_cmp).argmax() is a sound operation.

Compute model is unchanged conceptually. In a real system you'd skip the
back-projection and do (q_low · M_low) in D_C-dim, which is rank-equivalent
to (q · M_cmp_reconstructed) up to a constant query-dependent offset. The
reconstruction here is just a numerical convenience for the experiment.

Diagnostic
----------
The script prints the mean and std of true-vs-wrong similarities under both
fidelities. The wrong-rich and wrong-compressed means should be comparable;
the true-compressed mean should be slightly below the true-rich mean. If
those don't hold, the calibration is off and the rest of the table is
meaningless.
"""
import numpy as np

# ---- config ----
N_MEM = 1000
D = 128
D_C = 32                  # 4x cheaper per dot product (conceptually)
K_CLUSTERS = 20
WITHIN_CLUSTER_STD = 0.4
N_QUERIES = 20000
NOISE_STD = 0.15
ZIPF_S = 1.1
BUDGETS = [0.30, 0.40, 0.60, 0.80]
SEED = 0


def retrieval_acc(sim_rich, sim_cmp, true_idx, mask_fn, update_fn=None):
    hits = 0
    for t in range(sim_rich.shape[0]):
        mask = mask_fn(t)
        sims = np.where(mask, sim_rich[t], sim_cmp[t])
        pred = int(sims.argmax())
        correct = pred == true_idx[t]
        hits += int(correct)
        if update_fn is not None:
            update_fn(t, pred, correct)
    return hits / sim_rich.shape[0]


def main():
    rng = np.random.default_rng(SEED)

    # --- cluster-structured memories ---
    centers = rng.standard_normal((K_CLUSTERS, D))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    cluster_assign = rng.integers(0, K_CLUSTERS, size=N_MEM)
    M_raw = centers[cluster_assign] + rng.standard_normal((N_MEM, D)) * WITHIN_CLUSTER_STD
    M_rich = M_raw / np.linalg.norm(M_raw, axis=1, keepdims=True)

    # --- compressed: rank-D_C PCA reconstruction in D-dim (no extra normalize) ---
    mean = M_rich.mean(0)
    M_centered = M_rich - mean
    _, _, Vt = np.linalg.svd(M_centered, full_matrices=False)
    V_top = Vt[:D_C]                            # (D_C, D)
    M_cmp_low = M_centered @ V_top.T            # (N, D_C)
    M_cmp = M_cmp_low @ V_top + mean             # (N, D) — rank-D_C approximation

    # Fidelity check
    cos_fidelity = (
        (M_rich * M_cmp).sum(1)
        / (np.linalg.norm(M_rich, axis=1) * np.linalg.norm(M_cmp, axis=1) + 1e-9)
    ).mean()

    # --- queries: Zipfian over a random permutation of indices ---
    ranks = np.arange(1, N_MEM + 1)
    probs = 1.0 / (ranks ** ZIPF_S); probs /= probs.sum()
    perm = rng.permutation(N_MEM)
    raw_idx = rng.choice(N_MEM, size=N_QUERIES, p=probs)
    true_idx = perm[raw_idx]
    true_freq = np.bincount(true_idx, minlength=N_MEM)

    q_raw = M_rich[true_idx] + rng.standard_normal((N_QUERIES, D)) * NOISE_STD
    q = q_raw / np.linalg.norm(q_raw, axis=1, keepdims=True)

    # --- similarities: both D-dim dot products, same scale ---
    sim_rich = q @ M_rich.T
    sim_cmp = q @ M_cmp.T

    # --- calibration diagnostic ---
    rows = np.arange(N_QUERIES)
    true_sim_rich = sim_rich[rows, true_idx]
    true_sim_cmp = sim_cmp[rows, true_idx]
    wrong_idx = (true_idx + rng.integers(1, N_MEM, size=N_QUERIES)) % N_MEM
    wrong_sim_rich = sim_rich[rows, wrong_idx]
    wrong_sim_cmp = sim_cmp[rows, wrong_idx]

    # --- budget -> n_rich ---
    cost_ratio = D_C / D
    def n_rich_for_budget(B):
        if B <= cost_ratio: return 0
        if B >= 1.0:        return N_MEM
        return int(round(N_MEM * (B - cost_ratio) / (1 - cost_ratio)))

    # --- baselines ---
    acc_all_cmp = retrieval_acc(sim_rich, sim_cmp, true_idx,
                                lambda t: np.zeros(N_MEM, dtype=bool))
    acc_all_rich = retrieval_acc(sim_rich, sim_cmp, true_idx,
                                 lambda t: np.ones(N_MEM, dtype=bool))

    top10_share = true_freq[np.argsort(-true_freq)[: N_MEM // 10]].sum() / N_QUERIES

    print(f"Memory: {N_MEM} vectors in {D}-d from {K_CLUSTERS} clusters "
          f"(within-cluster std {WITHIN_CLUSTER_STD})")
    print(f"Compression: rank-{D_C} PCA approximation in {D}-d  "
          f"(conceptual cost {D//D_C}x cheaper)")
    print(f"Compression fidelity: mean cos(rich, compressed) = {cos_fidelity:.3f}")
    print(f"Skew: top-10% of memories absorb {top10_share:.1%} of queries")
    print()
    print(f"Similarity calibration (these tell you if the experiment is sound):")
    print(f"  True-rich:   {true_sim_rich.mean():+.3f} ± {true_sim_rich.std():.3f}")
    print(f"  True-cmp:    {true_sim_cmp.mean():+.3f} ± {true_sim_cmp.std():.3f}    "
          f"(should be slightly below True-rich)")
    print(f"  Wrong-rich:  {wrong_sim_rich.mean():+.3f} ± {wrong_sim_rich.std():.3f}")
    print(f"  Wrong-cmp:   {wrong_sim_cmp.mean():+.3f} ± {wrong_sim_cmp.std():.3f}    "
          f"(should be ≈ Wrong-rich)")
    print()
    print(f"Baselines:")
    print(f"  All-compressed (B={cost_ratio:.3f}):  {acc_all_cmp:.1%}")
    print(f"  All-rich       (B=1.000):           {acc_all_rich:.1%}")
    print()
    print(f"  {'Budget':>8}  {'n_rich':>7}  {'Random':>8}  {'Revival':>8}  {'Oracle':>8}")
    print(f"  {'-'*8}  {'-'*7}  {'-'*8}  {'-'*8}  {'-'*8}")

    for B in BUDGETS:
        k = n_rich_for_budget(B)
        if k == 0 or k == N_MEM:
            continue

        rand_mask = np.zeros(N_MEM, dtype=bool)
        rand_mask[rng.choice(N_MEM, size=k, replace=False)] = True
        acc_rand = retrieval_acc(sim_rich, sim_cmp, true_idx,
                                 lambda t, m=rand_mask: m)

        ac = np.zeros(N_MEM, dtype=np.int64)
        rich_mask = np.zeros(N_MEM, dtype=bool)
        def rev_mask(t, ac=ac, m=rich_mask, k_=k):
            top = np.argpartition(-ac, k_ - 1)[:k_]
            m[:] = False
            m[top] = True
            return m
        def rev_update(t, pred, correct, ac=ac):
            ac[pred] += 1
        acc_rev = retrieval_acc(sim_rich, sim_cmp, true_idx, rev_mask, rev_update)

        oracle_mask = np.zeros(N_MEM, dtype=bool)
        oracle_mask[np.argpartition(-true_freq, k - 1)[:k]] = True
        acc_oracle = retrieval_acc(sim_rich, sim_cmp, true_idx,
                                   lambda t, m=oracle_mask: m)

        print(f"  {B:>8.3f}  {k:>7d}  "
              f"{acc_rand:>7.1%}  {acc_rev:>7.1%}  {acc_oracle:>7.1%}")


if __name__ == "__main__":
    main()
