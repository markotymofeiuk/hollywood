"""Exact shortcuts for numpy's legacy RandomState (same values, same generator state).

legacy_choice_without_replacement(rng, n, size) == rng.choice(n, size=size, replace=False)

numpy keeps the legacy stream: choice(n, size, replace=False) with p=None returns
permutation(n)[:size], a Fisher-Yates shuffle of arange(n) (steps i = n-1 .. 1, swap a[i]
and a[j], j = random_interval(i): a 32-bit draw masked with the smallest all-ones mask >= i,
drawn again while > i; all i here are < 2**32) of which only the first `size` entries are
kept. For the graph's cold edge store (1.4e9 company-person edges at SF10) that is an 11 GB
array and 1.4e9 random swaps per call (~90 s); the year boundary makes several such calls.

Here: (1) the swap targets j_i for i = n-1 .. T are computed from the raw 32-bit stream
(rng.randint(0, 2**32, dtype=uint32) yields exactly the generator's next 32-bit outputs) with
the same rejection rule, in chunks, and the generator is then put exactly after the draws
those steps use; (2) the remaining steps i = T-1 .. 1 only touch positions < T: numpy itself
shuffles arange(T) for them (same draws, so the generator ends where the full shuffle leaves
it); (3) each returned position is traced back through steps T .. n-1 (a value at position q
came from position i at the first later step i whose target j_i is q) to the original index.
"""
from __future__ import annotations

import math

import numpy as np

_MAX_UINT32 = 0xFFFFFFFF


def legacy_choice_without_replacement(
    rng: np.random.RandomState,
    n: int,
    size: int,
    *,
    tail: int = 1 << 16,
    min_n: int = 1 << 24,
    max_size: int = 4096,
) -> np.ndarray:
    n = int(n)
    size = int(size)
    if (
        type(rng) is not np.random.RandomState
        or n < max(int(min_n), int(tail) + 1)
        or n - 1 > _MAX_UINT32
        or size < 0
        or size > int(max_size)
        or size > int(tail)
    ):
        return rng.choice(n, size=size, replace=False)
    T = int(tail)
    js = _swap_targets(rng, n, T)          # js[i - T] = j_i for i = T .. n-1; rng after those draws
    idx = np.arange(T)
    rng.shuffle(idx)                       # steps T-1 .. 1 (positions < T only)
    return _trace_back(js, T, idx[:size])


def _swap_targets(rng: np.random.RandomState, n: int, T: int) -> np.ndarray:
    js = np.empty(n - T, dtype=np.uint32)
    i_cur = n - 1                          # next step to assign
    chunk = 1 << 20
    raw = np.empty(0, dtype=np.uint32)
    off = 0
    state_before_raw = None
    aranges: dict[int, np.ndarray] = {}
    while i_cur >= T:
        bits = int(i_cur).bit_length()
        mask = (1 << bits) - 1             # smallest all-ones mask >= i_cur
        seg_lo = max(1 << (bits - 1), T)   # steps i_cur .. seg_lo use this mask
        need = i_cur - seg_lo + 1
        if off >= raw.size:
            state_before_raw = rng.get_state()
            raw = rng.randint(0, 1 << 32, size=chunk, dtype=np.uint32)
            off = 0
        # window: few elements whose acceptance depends on earlier acceptances in it
        width = min(raw.size - off, max(256, math.isqrt(64 * (mask + 1))))
        x = (raw[off:off + width] & np.uint32(mask)).astype(np.int64)
        t = aranges.get(width)
        if t is None:
            t = aranges[width] = np.arange(width, dtype=np.int64)
        # step at window element k is i_cur - (acceptances before k) >= i_cur - k
        acc = x <= (i_cur - t)             # accepted whatever came before
        amb = np.flatnonzero((~acc) & (x <= i_cur))
        if amb.size:
            sure_before = np.cumsum(acc)   # acc[k] is False at ambiguous k
            extra = 0
            for k in amb.tolist():
                if int(x[k]) <= i_cur - (int(sure_before[k]) + extra):
                    acc[k] = True
                    extra += 1
        hit = np.flatnonzero(acc)
        if hit.size >= need:               # segment (mask) ends inside the window
            hit = hit[:need]
            used = int(hit[-1]) + 1
        else:
            used = width
        got = hit.size
        if got:
            js[i_cur - got + 1 - T:i_cur + 1 - T] = x[hit][::-1]
            i_cur -= got
        off += used
    # put the generator right after the draws used: replay the last raw chunk's used part
    rng.set_state(state_before_raw)
    if off:
        rng.randint(0, 1 << 32, size=off, dtype=np.uint32)
    return js


def _trace_back(js: np.ndarray, T: int, positions: np.ndarray) -> np.ndarray:
    out = np.empty(len(positions), dtype=np.int64)
    if len(positions) == 0:
        return out
    pos_to_slot = {int(q): k for k, q in enumerate(positions.tolist())}
    low = (1 << 22) - 1
    table = np.zeros(low + 1, dtype=bool)  # low bits of tracked positions (prefilter)
    table[np.fromiter(pos_to_slot, dtype=np.int64, count=len(pos_to_slot)) & low] = True
    step = 1 << 15
    for start in range(0, js.size, step):
        block = js[start:start + step]
        k0 = 0
        while k0 < block.size:
            rest = block[k0:]
            cand = np.flatnonzero(table[rest & low])
            moved = False
            for c, value in zip(cand.tolist(), rest[cand].tolist()):
                slot = pos_to_slot.pop(value, None)
                if slot is None:
                    continue
                k = k0 + c                 # first step whose target is a tracked position
                new_pos = T + start + k    # the value came from position i (this step)
                pos_to_slot[new_pos] = slot
                table[new_pos & low] = True
                k0 = k + 1                 # later steps may target new_pos: filter again
                moved = True
                break
            if not moved:
                break
    for q, k in pos_to_slot.items():
        out[k] = q
    return out
