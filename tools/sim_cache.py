#!/usr/bin/env python3
"""Replay an expert trace (elserv --trace-experts) through cache policies at several sizes.

    python3 tools/sim_cache.py trace.bin --topk 16 --block-mb 1.77

Prints hit rates for LRU, LFU (with aging), and Belady's optimal (the ceiling), so the
cache size and policy can be chosen from the real model's routing instead of guessed.
"""
import argparse, collections, heapq
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--topk", type=int, default=16)
ap.add_argument("--experts", type=int, default=160)
ap.add_argument("--block-mb", type=float, default=1.77)
a = ap.parse_args()

raw = np.fromfile(a.trace, np.uint16).reshape(-1, 1 + a.topk)
seq = [int(r[0]) * a.experts + int(e) for r in raw for e in r[1:]]
n = len(seq)
distinct = len(set(seq))
print(f"{n} requests, {raw.shape[0]} layer-steps, {distinct} distinct experts")

def lru(cap):
    c, h = collections.OrderedDict(), 0
    for k in seq:
        if k in c: h += 1; c.move_to_end(k)
        else:
            c[k] = 1
            if len(c) > cap: c.popitem(last=False)
    return h / n

def lfu(cap, decay_every=4096):
    c, f, h = set(), collections.Counter(), 0
    for i, k in enumerate(seq):
        f[k] += 1
        if i % decay_every == 0:
            for kk in list(f): f[kk] *= 0.5
        if k in c: h += 1; continue
        c.add(k)
        if len(c) > cap: c.remove(min(c, key=lambda x: (f[x], x)))
    return h / n

def belady(cap):
    nxt, last = [0] * n, {}
    for i in range(n - 1, -1, -1):
        nxt[i] = last.get(seq[i], 1 << 60); last[seq[i]] = i
    c, heap, h = {}, [], 0
    for i, k in enumerate(seq):
        if k in c: h += 1
        elif len(c) >= cap:
            while True:
                negn, kk = heapq.heappop(heap)
                if c.get(kk) == -negn: del c[kk]; break
        c[k] = nxt[i]; heapq.heappush(heap, (-nxt[i], k))
    return h / n

print(f"{'slots':>7} {'GB':>6} {'LRU':>7} {'LFU':>7} {'Belady':>7}")
for cap in sorted({64, 128, 256, 512, 1024, 2048, distinct}):
    if cap > distinct: continue
    print(f"{cap:7d} {cap*a.block_mb/1e3:6.2f} {lru(cap)*100:6.1f}% {lfu(cap)*100:6.1f}% {belady(cap)*100:6.1f}%")
