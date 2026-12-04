#!/usr/bin/env python3
"""Merge benchmark runs (the .jsonl files bench.py writes) into one comparison table.

Engines can be benchmarked separately (bench.py --only ...), so two model files never compete
for RAM, and compared here afterwards:

  python tools/bench/report.py docs/results/a.jsonl docs/results/b.jsonl --out docs/results/x.md
"""
import argparse, collections, json, statistics, sys


def med(vals, f):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    m = statistics.median(vals)
    return f(m) if len(vals) == 1 else f"{f(m)} ({f(min(vals))}–{f(max(vals))})"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--title", default="benchmark")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    groups = collections.OrderedDict()
    for path in a.runs:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            groups.setdefault((r["prompt"], r["engine"]), []).append(r)
    gib = lambda b: f"{b / 2**30:.2f}"
    f1 = lambda x: f"{x:.1f}"
    f2 = lambda x: f"{x:.2f}"
    out = [f"# {a.title}", ""] + ([a.notes, ""] if a.notes else [])
    out += ["Each cell: median of the runs (min–max); each run a fresh process after an uncounted warm-up. "
            "TTFT = request start to first generated token (load excluded). Working set includes mapped "
            "model pages; private = memory the process allocated itself; VRAM = GPU memory in use minus "
            "the idle baseline.", "",
            "| prompt | engine | runs | threads (decode/prefill) | prompt tok | prefill tok/s | TTFT s | decode tok/s "
            "| load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (prompt, eng), rs in sorted(groups.items(), key=lambda kv: kv[0][0], reverse=True):
        g = lambda k: [r.get(k) for r in rs]
        out.append(f"| {prompt} | {eng} | {len(rs)} | {rs[0]['threads']} | {rs[0]['prompt_tokens']} | "
                   f"{med(g('prefill_tps'), f1)} | {med(g('ttft_s'), f2)} | {med(g('decode_tps'), f2)} | "
                   f"{med(g('load_s'), f2)} | {med(g('first_tok_s'), f2)} | {med(g('peak_wset'), gib)} | "
                   f"{med(g('peak_private'), gib)} | {med(g('vram_used'), gib)} |")
    cmds = collections.OrderedDict((r["engine"], r["cmd"]) for rs in groups.values() for r in rs)
    out += ["", "Commands:", ""] + [f"- `{e}`: `{c}`" for e, c in cmds.items()]
    out += ["", "Raw runs: " + ", ".join(f"`{p.replace(chr(92), '/').split('/')[-1]}`" for p in a.runs)]
    text = "\n".join(out) + "\n"
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
