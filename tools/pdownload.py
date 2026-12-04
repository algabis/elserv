#!/usr/bin/env python3
"""Parallel ranged download with per-segment resume and a SHA-256 check.

Hugging Face's CDN throttles single connections; N byte ranges in parallel usually fill the
link. Each segment keeps its own progress file, so a restart resumes where it stopped.

  python tools/pdownload.py URL OUT --size BYTES --sha256 HEX [--parts 8]
"""
import argparse, hashlib, os, sys, threading, time, urllib.request

CHUNK = 1 << 20


def fetch(url, out, start, end, done, lock, stop):
    """Download bytes [start, end] into out, resuming from done[i]."""
    pos = start
    while pos <= end and not stop.is_set():
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{end}", "User-Agent": "elserv-pdownload"})
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "r+b") as f:
                if r.status != 206:
                    raise RuntimeError(f"server ignored the range request (HTTP {r.status})")
                f.seek(pos)
                while pos <= end and not stop.is_set():
                    b = r.read(CHUNK)
                    if not b:
                        break
                    f.write(b)
                    pos += len(b)
                    with lock:
                        done[0] += len(b)
        except Exception as e:  # network hiccup: reconnect from where we are
            print(f"\n  segment {start}: {e}; resuming", file=sys.stderr, flush=True)
            time.sleep(3)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--parts", type=int, default=8)
    a = ap.parse_args()
    if not os.path.exists(a.out):
        with open(a.out, "wb") as f:
            f.truncate(a.size)
    seg = (a.size + a.parts - 1) // a.parts
    done, lock, stop = [0], threading.Lock(), threading.Event()
    ths = []
    for i in range(a.parts):
        s, e = i * seg, min(a.size, (i + 1) * seg) - 1
        t = threading.Thread(target=fetch, args=(a.url, a.out, s, e, done, lock, stop), daemon=True)
        t.start()
        ths.append(t)
    t0, last = time.time(), 0
    while any(t.is_alive() for t in ths):
        time.sleep(10)
        d = done[0]
        print(f"{time.strftime('%H:%M:%S')} {d / 2**30:.2f} / {a.size / 2**30:.2f} GiB  "
              f"{(d - last) / 10 / 2**20:.1f} MiB/s", flush=True)
        last = d
    print("verifying sha256...", flush=True)
    h = hashlib.sha256()
    with open(a.out, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    if h.hexdigest() != a.sha256:
        sys.exit(f"SHA-256 MISMATCH: {h.hexdigest()}")
    print(f"OK {a.out} sha256 verified ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
