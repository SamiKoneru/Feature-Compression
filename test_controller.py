"""
Unit tests for the KV tier controller — the quickest way to verify revival.

Run:
    python test_controller.py

Checks, with PASS/FAIL:
  1. Revival: a memory demoted to COMPRESSED during dormancy is restored to
     RICH when decisively re-accessed (revive=True), but stays COMPRESSED
     forever when revival is disabled (revive=False).
  2. Sticky drop: a DROPPED memory never returns (its KV is freed).
  3. Bounded memory: live KV stays within the configured budget as the
     sequence grows arbitrarily long.
"""
import torch
from tier_controller import KVTierController, RICH, COMPRESSED, DROPPED


def _drive(revive, n=10, spike_step=8, spike=5000.0):
    """token0 introduced, made dormant while token1 holds the rich slot, then
    re-accessed hard at spike_step. Returns token0's tier per step."""
    c = KVTierController(1, n, rich_budget=1, compressed_budget=8,
                         protect_recent=1, decay=0.9, revive=revive)
    trace = []
    for step in range(1, n + 1):
        attn = torch.zeros(1, step)
        if step >= 2:
            attn[0, 1] = 100.0          # token1 occupies the single rich slot
        if step == 1:
            attn[0, 0] = 10.0           # token0 introduced
        if step == spike_step:
            attn[0, 0] = spike          # token0 re-accessed
        c.step(attn, step)
        trace.append(int(c.tier[0, 0].item()))
    return trace


def test_revival():
    on = _drive(revive=True)
    off = _drive(revive=False)
    print(f"  revive=True : {on}")
    print(f"  revive=False: {off}")
    # with revival, token0 must demote to COMPRESSED and then return to RICH
    assert COMPRESSED in on, "expected token0 to be demoted at some point"
    assert on[-1] == RICH, "expected token0 to be REVIVED to rich after re-access"
    # without revival, once compressed it must stay compressed (never rich again)
    first_comp = off.index(COMPRESSED)
    assert all(t != RICH for t in off[first_comp:]), \
        "without revival, a compressed token must never return to rich"
    print("  PASS: revival restores fidelity on re-access; ablation suppresses it.")


def test_sticky_drop():
    # tiny budgets so cold tokens get dropped; a dropped token must never return
    c = KVTierController(1, 30, rich_budget=1, compressed_budget=2,
                         protect_recent=1, decay=0.5, revive=True)
    dropped_once = None
    for step in range(1, 31):
        attn = torch.zeros(1, step)
        if step >= 2:
            attn[0, step - 1] = 10.0    # only the newest token is hot -> token0 goes cold fast
        if step == 1:
            attn[0, 0] = 10.0
        if step == 25:
            attn[0, 0] = 9999.0         # try to "revive" token0 long after it was dropped
        c.step(attn, step)
        if c.tier[0, 0].item() == DROPPED and dropped_once is None:
            dropped_once = step
    assert dropped_once is not None, "expected token0 to be dropped"
    assert c.tier[0, 0].item() == DROPPED, \
        "a dropped token must stay dropped (its KV is gone) even if re-accessed"
    print(f"  PASS: token0 dropped at step {dropped_once} and stayed dropped despite re-access.")


def test_bounded_memory():
    rb, cb, pr, hd, r = 8, 16, 4, 64, 16
    c = KVTierController(1, 500, rich_budget=rb, compressed_budget=cb,
                         protect_recent=pr, decay=0.9, revive=True)
    max_dims = 0.0
    for step in range(1, 501):
        attn = torch.rand(1, step)
        c.step(attn, step)
        max_dims = max(max_dims, c.live_dims(hd, r, step))
    cap = (rb + pr) * hd + cb * r
    print(f"  max live KV dims = {max_dims:.0f}, budget cap = {cap}  (seq grew to 500)")
    assert max_dims <= cap + 1e-6, "live KV exceeded the budget"
    print("  PASS: live KV stayed bounded regardless of sequence length.")


if __name__ == "__main__":
    print("test_revival:");        test_revival()
    print("test_sticky_drop:");    test_sticky_drop()
    print("test_bounded_memory:"); test_bounded_memory()
    print("\nall controller tests passed.")
