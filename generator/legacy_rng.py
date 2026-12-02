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

Steps (1) and (3) have a small C version (_C_SOURCE: MT19937 as numpy implements it, run on
a copy of the generator's state, which is then set back) that is ~4x faster than the numpy
version. It is used when generator/_native/legacy_rng_<source hash>.so exists or a C compiler
("$CC" or cc) can build it there, and only after a self-test against rng.choice passes when
it is loaded; otherwise the numpy version runs. DATA_SYS_LEGACY_RNG_NATIVE=0 turns it off.
Build without a system compiler:
    python generator/legacy_rng.py --build --cc "uv run --no-project --with ziglang python -m ziglang cc"
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shlex
import shutil
import subprocess
import sys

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
    native: bool | None = None,
) -> np.ndarray:
    n = int(n)
    size = int(size)
    if (
        type(rng) is not np.random.RandomState
        or int(tail) < 1
        or n < max(int(min_n), int(tail) + 1)
        or n - 1 > _MAX_UINT32
        or size < 0
        or size > int(max_size)
        or size > int(tail)
    ):
        return rng.choice(n, size=size, replace=False)
    T = int(tail)
    lib = _native() if native is None else (_native() if native else None)
    if lib is not None:
        js = _swap_targets_native(lib, rng, n, T)
    else:
        js = _swap_targets(rng, n, T)      # js[i - T] = j_i for i = T .. n-1; rng after those draws
    idx = np.arange(T)
    rng.shuffle(idx)                       # steps T-1 .. 1 (positions < T only)
    if lib is not None:
        return _trace_back_native(lib, js, T, idx[:size])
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


# ---------------------------------------------------------------------------------------
# C version of _swap_targets and _trace_back

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>

#define MT_N 624
#define MT_M 397
#define MATRIX_A 0x9908b0dfU
#define UPPER_MASK 0x80000000U
#define LOWER_MASK 0x7fffffffU

/* numpy/random/src/mt19937/mt19937.c: mt19937_gen */
static void mt_gen(uint32_t *key) {
    uint32_t y;
    int i;
    for (i = 0; i < MT_N - MT_M; i++) {
        y = (key[i] & UPPER_MASK) | (key[i + 1] & LOWER_MASK);
        key[i] = key[i + MT_M] ^ (y >> 1) ^ ((0U - (y & 1U)) & MATRIX_A);
    }
    for (; i < MT_N - 1; i++) {
        y = (key[i] & UPPER_MASK) | (key[i + 1] & LOWER_MASK);
        key[i] = key[i + (MT_M - MT_N)] ^ (y >> 1) ^ ((0U - (y & 1U)) & MATRIX_A);
    }
    y = (key[MT_N - 1] & UPPER_MASK) | (key[0] & LOWER_MASK);
    key[MT_N - 1] = key[MT_M - 1] ^ (y >> 1) ^ ((0U - (y & 1U)) & MATRIX_A);
}

/* The next n raw 32-bit outputs (numpy mt19937_next); for the self-test. */
void lr_raw(uint32_t *key, int32_t *pos_io, int64_t n, uint32_t *out) {
    int32_t pos = *pos_io;
    for (int64_t r = 0; r < n; r++) {
        if (pos >= MT_N) { mt_gen(key); pos = 0; }
        uint32_t y = key[pos++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        out[r] = y;
    }
    *pos_io = pos;
}

/* Legacy shuffle steps i = n-1 .. T: js[i - T] = random_interval(i) (masked 32-bit draws,
   drawn again while > i). Returns the number of draws. Needs 1 <= T <= n-1 <= 2^32-1. */
int64_t lr_swap_targets(uint32_t *key, int32_t *pos_io, uint64_t n, uint64_t T, uint32_t *js) {
    int32_t pos = *pos_io;
    int64_t draws = 0;
    uint64_t hi = n - 1;
    while (hi >= T) {
        uint64_t mask = hi;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4;
        mask |= mask >> 8; mask |= mask >> 16; mask |= mask >> 32;
        uint64_t lo = (mask >> 1) + 1;          /* steps hi .. lo use this mask */
        if (lo < T) lo = T;
        uint32_t m32 = (uint32_t)mask;
        uint64_t i = hi;
        while (i >= lo) {
            if (pos >= MT_N) { mt_gen(key); pos = 0; }
            uint32_t y = key[pos++];
            y ^= (y >> 11);
            y ^= (y << 7) & 0x9d2c5680U;
            y ^= (y << 15) & 0xefc60000U;
            y ^= (y >> 18);
            uint32_t v = y & m32;
            draws++;
            js[i - T] = v;                       /* kept once accepted */
            i -= (uint64_t)(v <= i);
        }
        hi = lo - 1;
    }
    *pos_io = pos;
    return draws;
}

/* For each tracked position (positions[k], all < T and distinct): the first later step
   i >= T whose target js[i - T] is the tracked position moves it to i. out[k] = final
   position. Returns 0, or -1 if out of memory. */
int lr_trace_back(const uint32_t *js, uint64_t m, uint64_t T, const int64_t *positions,
                  int64_t size, int64_t *out) {
    uint64_t cap = 1024;
    while (cap < (uint64_t)size * 8) cap <<= 1;
    int shift = 64;
    for (uint64_t c = cap; c > 1; c >>= 1) shift--;
    uint64_t mask = cap - 1;
    uint64_t *keys = (uint64_t *)calloc(cap, sizeof(uint64_t));   /* position + 1; 0 empty */
    int64_t *vals = (int64_t *)malloc(cap * sizeof(int64_t));
    if (!keys || !vals) { free(keys); free(vals); return -1; }
    #define LR_H(p) ((uint64_t)(((uint64_t)(p) * 0x9E3779B97F4A7C15ULL) >> shift))
    for (int64_t k = 0; k < size; k++) {
        uint64_t key1 = (uint64_t)positions[k] + 1, h = LR_H(positions[k]);
        while (keys[h]) h = (h + 1) & mask;
        keys[h] = key1; vals[h] = k;
    }
    for (uint64_t s = 0; s < m; s++) {
        uint64_t v = js[s], h = LR_H(v), key1 = v + 1;
        while (keys[h] && keys[h] != key1) h = (h + 1) & mask;
        if (!keys[h]) continue;
        int64_t slot = vals[h];
        /* delete with backward shift (linear probing) */
        uint64_t hole = h, j = h;
        for (;;) {
            j = (j + 1) & mask;
            if (!keys[j]) break;
            uint64_t home = LR_H(keys[j] - 1);
            if (((j - home) & mask) >= ((j - hole) & mask)) {
                keys[hole] = keys[j]; vals[hole] = vals[j]; hole = j;
            }
        }
        keys[hole] = 0;
        uint64_t np1 = T + s;                    /* the value came from position T + s */
        h = LR_H(np1);
        while (keys[h]) h = (h + 1) & mask;
        keys[h] = np1 + 1; vals[h] = slot;
    }
    for (uint64_t h = 0; h < cap; h++) if (keys[h]) out[vals[h]] = (int64_t)(keys[h] - 1);
    free(keys); free(vals);
    return 0;
}
"""

_NATIVE: object = None                 # None: not tried yet; False: unavailable


def _lib_path() -> str:
    tag = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    base = os.environ.get("DATA_SYS_LEGACY_RNG_NATIVE_DIR", "").strip() or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "_native")
    return os.path.join(base, f"legacy_rng_{tag}.so")


def build_native(cc: str | None = None) -> str:
    """Compile _C_SOURCE to _lib_path() with `cc` (a command line; default $CC or cc)."""
    path = _lib_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    src = path[:-3] + ".c"
    with open(src, "w", encoding="utf-8") as handle:
        handle.write(_C_SOURCE)
    tmp = f"{path}.{os.getpid()}.tmp"
    cmd = shlex.split(cc or os.environ.get("CC", "").strip() or "cc") + ["-O2", "-shared", "-fPIC", "-o", tmp, src]
    subprocess.run(cmd, check=True, capture_output=True)
    os.replace(tmp, path)
    return path


def _open_native(path: str):
    lib = ctypes.CDLL(path)
    u32p = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    i64p = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    lib.lr_raw.argtypes = [u32p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, u32p]
    lib.lr_raw.restype = None
    lib.lr_swap_targets.argtypes = [u32p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint64, ctypes.c_uint64, u32p]
    lib.lr_swap_targets.restype = ctypes.c_int64
    lib.lr_trace_back.argtypes = [u32p, ctypes.c_uint64, ctypes.c_uint64, i64p, ctypes.c_int64, i64p]
    lib.lr_trace_back.restype = ctypes.c_int
    return lib


def _self_test(lib) -> bool:
    """The C version must reproduce numpy on a small case: raw stream, choice, end state."""
    rng = np.random.RandomState(20261202)
    rng.standard_normal()              # has_gauss = 1 in the state
    ref = np.random.RandomState()
    ref.set_state(rng.get_state())
    want_raw = ref.randint(0, 1 << 32, size=1500, dtype=np.uint32)
    name, key, pos, has_gauss, gauss = rng.get_state(legacy=True)
    key = np.array(key, dtype=np.uint32)
    pos_c = ctypes.c_int32(int(pos))
    got_raw = np.empty(1500, dtype=np.uint32)
    lib.lr_raw(key, ctypes.byref(pos_c), 1500, got_raw)
    if not np.array_equal(want_raw, got_raw):
        return False
    for n, size, tail in ((300_007, 37, 1 << 12), (1 << 18, 1, 1 << 10), ((1 << 18) + 1, 500, 1 << 16)):
        a = np.random.RandomState(n)
        b = np.random.RandomState(n)
        want = a.choice(n, size=size, replace=False)
        got = legacy_choice_without_replacement(b, n, size, tail=tail, min_n=0, native=True)
        sa, sb = a.get_state(legacy=True), b.get_state(legacy=True)
        if not (np.array_equal(want, got) and np.array_equal(sa[1], sb[1]) and sa[2:] == sb[2:]):
            return False
    return True


def _native():
    global _NATIVE
    if _NATIVE is None:
        _NATIVE = False
        if str(os.environ.get("DATA_SYS_LEGACY_RNG_NATIVE", "1") or "1").strip() != "0":
            path = _lib_path()
            try:
                if not os.path.exists(path):
                    cc = os.environ.get("CC", "").strip() or "cc"
                    if shutil.which(shlex.split(cc)[0]) is None:
                        return None
                    build_native(cc)
                lib = _open_native(path)
                _NATIVE = lib               # the self-test runs the C version
                if not _self_test(lib):
                    _NATIVE = False
                    print(f"[legacy_rng] {path} failed the self-test; using the numpy version", flush=True)
            except Exception as exc:     # no compiler, build or load error: numpy version
                _NATIVE = False
                print(f"[legacy_rng] C version unavailable ({type(exc).__name__}: {exc}); using numpy", flush=True)
    return _NATIVE or None


def _swap_targets_native(lib, rng: np.random.RandomState, n: int, T: int) -> np.ndarray:
    name, key, pos, has_gauss, gauss = rng.get_state(legacy=True)
    key = np.array(key, dtype=np.uint32)   # a copy, advanced in place
    pos_c = ctypes.c_int32(int(pos))
    js = np.empty(n - T, dtype=np.uint32)
    lib.lr_swap_targets(key, ctypes.byref(pos_c), n, T, js)
    rng.set_state((name, key, int(pos_c.value), has_gauss, gauss))
    return js


def _trace_back_native(lib, js: np.ndarray, T: int, positions: np.ndarray) -> np.ndarray:
    pos = np.ascontiguousarray(positions, dtype=np.int64)
    out = np.empty(pos.size, dtype=np.int64)
    if pos.size == 0:
        return out
    if lib.lr_trace_back(js, js.size, T, pos, pos.size, out) != 0:
        raise MemoryError("lr_trace_back")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build or check the C version of legacy_rng.")
    ap.add_argument("--build", action="store_true", help="compile it to generator/_native/ (or $DATA_SYS_LEGACY_RNG_NATIVE_DIR)")
    ap.add_argument("--cc", default=None, help="compiler command line (default: $CC or cc)")
    args = ap.parse_args()
    if args.build:
        print(build_native(args.cc))
    lib = _native()
    print("C version:", "loaded, self-test passed" if lib is not None else "unavailable", _lib_path())
    sys.exit(0 if lib is not None else 1)
