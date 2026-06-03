"""Small shared helpers."""
import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_fidelity_on_all_layers(model, fidelity_mask: torch.Tensor) -> None:
    """Apply a (B, T) bool mask to every MemoryAugmentedAttention layer in `model`.
    True positions get compressed; False stay rich.
    """
    for attn in model.memory_layers():
        attn.fidelity_mask = fidelity_mask


def clear_fidelity_on_all_layers(model) -> None:
    for attn in model.memory_layers():
        attn.fidelity_mask = None


def set_evict_on_all_layers(model, evict_mask) -> None:
    """Apply a (B, T) bool evict mask (True = dropped from attention) to all layers."""
    for attn in model.memory_layers():
        attn.evict_mask = evict_mask


def clear_masks_on_all_layers(model) -> None:
    for attn in model.memory_layers():
        attn.fidelity_mask = None
        attn.evict_mask = None


def calibrate_lowrank(model, task, n_batches: int = 8, batch_size: int = 64) -> None:
    """Fit per-head PCA projections for every low-rank memory layer.

    Runs the model all-rich on a few batches, collects each layer's keys and
    values, and calls fit_lowrank() on each layer. Must be done before the
    'lowrank' compression scheme produces good reconstructions — otherwise the
    projections are random-orthonormal and compression is needlessly lossy.
    """
    layers = list(model.memory_layers())
    if not layers:
        return
    for L in layers:
        L.stash_kv = True

    samples_k = [[] for _ in layers]
    samples_v = [[] for _ in layers]
    samples_q = [[] for _ in layers]

    model.eval()
    with torch.no_grad():
        for _ in range(n_batches):
            x, _ = task.sample_batch(batch_size)
            clear_fidelity_on_all_layers(model)  # all rich during calibration
            model(x)
            for i, L in enumerate(layers):
                # (B, H, T, hd) -> (B*T, H, hd)
                k = L._stashed_k.permute(0, 2, 1, 3).reshape(-1, L.n_head, L.head_dim)
                v = L._stashed_v.permute(0, 2, 1, 3).reshape(-1, L.n_head, L.head_dim)
                samples_k[i].append(k)
                samples_v[i].append(v)
                if L._stashed_q is not None:
                    q = L._stashed_q.permute(0, 2, 1, 3).reshape(-1, L.n_head, L.head_dim)
                    samples_q[i].append(q)

    for i, L in enumerate(layers):
        q_cat = torch.cat(samples_q[i], dim=0) if samples_q[i] else None
        L.fit_lowrank(torch.cat(samples_k[i], dim=0), torch.cat(samples_v[i], dim=0), q_cat)
        L.stash_kv = False
        L._stashed_k = None
        L._stashed_v = None
        L._stashed_q = None
