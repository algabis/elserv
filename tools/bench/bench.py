#!/usr/bin/env python3
"""Engine-neutral benchmark: same prompt, same output length, same metrics for every engine.

Each run launches the engine once as a fresh process and records:
  load_s        model load time, as the engine reports it
  prompt_tokens / prefill_tps
  ttft_s        request start -> first generated token (prefill + first sample)
  first_tok_s   load_s + ttft_s: launch to first token. Compare engines on this too:
                llama.cpp runs a warm-up pass inside its load time, elserv pays its
                first-touch page faults inside the first prompt instead
  decode_tps    generated tokens after the first / their time
  peak_wset     peak working set: what Task Manager shows; includes mapped model pages
  peak_private  peak private bytes (commit): memory the process itself allocated
  vram_used     peak GPU memory in use during the run, minus the idle baseline before it
  wall_s        whole process, launch to exit
  diag          elserv only: its --diag-json report (per-op time/bytes/GB/s, thread-pool
                straggler wait, expert store, memory snapshots), stored in the .jsonl file.
                Put {diag} in the command where the path goes.

Engines (all CLI, plain text completion, greedy, end-of-text ignored):
  elserv  parses its "[metrics] {...}" line
  llama   parses llama.cpp's llama_perf_context_print lines

Runs are grouped per engine (a warm-up run first, not counted) so each engine reads its own
model file from a warm OS cache, and medians are reported with min-max.

  python tools/bench/bench.py --spec tools/bench/laptop_cpu.json --out docs/results/x.md
"""
import argparse, datetime, json, os, platform, re, statistics, subprocess, sys, tempfile, threading, time

import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    _GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # no NVIDIA GPU / driver
    _GPU = None


def gpu_used():
    return pynvml.nvmlDeviceGetMemoryInfo(_GPU).used if _GPU else 0


def run_once(cmd, timeout):
    base_vram = gpu_used()
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    ps = psutil.Process(p.pid)
    peak = {"wset": 0, "private": 0, "vram": 0}
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            try:
                mi = ps.memory_info()
                peak["wset"] = max(peak["wset"], getattr(mi, "peak_wset", mi.rss))
                peak["private"] = max(peak["private"], getattr(mi, "peak_pagefile", getattr(mi, "private", 0)))
            except psutil.Error:
                pass
            peak["vram"] = max(peak["vram"], gpu_used() - base_vram)
            stop.wait(0.05)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        _, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        _, err = p.communicate()
    wall = time.perf_counter() - t0
    stop.set()
    th.join()
    err = err.decode("utf-8", "replace").replace("\r\n", "\n")
    if p.returncode != 0:
        raise RuntimeError(f"exit {p.returncode}: {' '.join(cmd)}\n{err[-3000:]}")
    return err, wall, peak


def parse_elserv(err):
    m = re.search(r"^\[metrics\] (\{.*\})$", err, re.M)
    if not m:
        raise RuntimeError("no [metrics] line:\n" + err[-2000:])
    j = json.loads(m.group(1))
    # decode_tokens/decode_s: single-token forward passes and their time, the same quantity as
    # llama.cpp's "eval time / runs".
    return {"load_s": j["load_s"], "prompt_tokens": j["prefill_tokens"],
            "prefill_tps": j["prefill_tokens"] / j["prefill_s"], "ttft_s": j["ttft_s"],
            "decode_tps": j["decode_tokens"] / j["decode_s"] if j["decode_s"] > 0 else 0,
            "gen_tokens": j["decode_tokens"], "threads": f'{j["threads_decode"]}/{j["threads_prefill"]}', "ctx": j["ctx"]}


def parse_llama(err):
    def grab(label):
        m = re.search(label + r"\s*=\s*([\d.]+) ms(?: /\s*(\d+) (?:tokens|runs))?", err)
        return (float(m.group(1)) / 1e3, int(m.group(2)) if m.group(2) else 0) if m else (None, None)
    load, _ = grab(r"(?:llama_perf_context_print|common_perf_print):\s+load time")
    pp, pn = grab(r"(?:llama_perf_context_print|common_perf_print):\s+prompt eval time")
    ev, en = grab(r"(?:llama_perf_context_print|common_perf_print):\s+eval time")
    if pp is None or ev is None:
        raise RuntimeError("no llama_perf lines:\n" + err[-2000:])
    th = re.search(r"n_threads = (\d+) \(n_threads_batch = (\d+)\)", err)
    ctx = re.search(r"n_ctx\s*=\s*(\d+)", err)
    return {"load_s": load, "prompt_tokens": pn, "prefill_tps": pn / pp, "ttft_s": pp,
            "decode_tps": en / ev if ev else 0, "gen_tokens": en + 1,
            "threads": f"{th.group(1)}/{th.group(2)}" if th else "?", "ctx": int(ctx.group(1)) if ctx else 0}


PARSERS = {"elserv": parse_elserv, "llama": parse_llama}


def fmt_med(vals, f):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    med = statistics.median(vals)
    return f(med) if len(vals) == 1 else f"{f(med)} ({f(min(vals))}–{f(max(vals))})"


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the table uses non-ASCII; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", help="run only engines whose name contains this text (one engine family at a "
                                   "time keeps two model files from competing for RAM)")
    ap.add_argument("--prompt", help="run only this prompt")
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    if a.only:
        spec["engines"] = [e for e in spec["engines"] if a.only in e["name"]]
        if not spec["engines"]:
            sys.exit(f"no engine name contains {a.only!r}")
    here = os.path.dirname(os.path.abspath(a.spec))
    prompts = {k: os.path.normpath(os.path.join(here, v)) for k, v in spec["prompts"].items()
               if not a.prompt or k == a.prompt}
    n = spec.get("n_predict", 128)
    rows, raw = [], []
    jl = open(os.path.splitext(a.out)[0] + ".jsonl", "w")
    for eng in spec["engines"]:
        for pname, ppath in prompts.items():
            diag = os.path.join(tempfile.gettempdir(), f"elserv-bench-diag-{os.getpid()}.json")
            cmd = [c.format(prompt=ppath, n=n, diag=diag) for c in eng["cmd"]]
            cmd[0] = os.path.abspath(cmd[0])  # Windows will not launch "build/x.exe"
            print(f"== {eng['name']} / {pname}: warm-up", flush=True)
            run_once(cmd, spec.get("timeout", 1800))
            res = []
            for r in range(a.reps):
                err, wall, peak = run_once(cmd, spec.get("timeout", 1800))
                m = PARSERS[eng["parser"]](err)
                if "{diag}" in " ".join(eng["cmd"]) and os.path.exists(diag):
                    m["diag"] = json.load(open(diag))
                    os.remove(diag)
                m["first_tok_s"] = (m["load_s"] or 0) + m["ttft_s"]
                m.update(engine=eng["name"], prompt=pname, rep=r, wall_s=wall, peak_wset=peak["wset"],
                         peak_private=peak["private"], vram_used=peak["vram"], cmd=" ".join(cmd))
                res.append(m)
                jl.write(json.dumps(m) + "\n")
                jl.flush()
                print(f"   rep {r}: prompt {m['prompt_tokens']} tok, prefill {m['prefill_tps']:.1f} tok/s, "
                      f"ttft {m['ttft_s']:.2f} s, decode {m['decode_tps']:.2f} tok/s, "
                      f"wset {m['peak_wset']/2**30:.2f} GiB, private {m['peak_private']/2**30:.2f} GiB, "
                      f"vram {m['vram_used']/2**30:.2f} GiB", flush=True)
            rows.append((eng, pname, res))

    gib = lambda b: f"{b / 2**30:.2f}"
    f1 = lambda x: f"{x:.1f}"
    f2 = lambda x: f"{x:.2f}"
    cpu = platform.processor()
    try:
        import cpuinfo  # optional
        cpu = cpuinfo.get_cpu_info()["brand_raw"]
    except Exception:
        pass
    vm = psutil.virtual_memory()
    out = [f"# {spec.get('title', 'benchmark')}", "",
           f"{datetime.date.today()} · {platform.system()} {platform.release()} · {cpu} · "
           f"{psutil.cpu_count(False)} cores / {psutil.cpu_count()} threads · RAM {vm.total / 2**30:.1f} GiB"
           + (f" · GPU {pynvml.nvmlDeviceGetName(_GPU)}" if _GPU else ""), "",
           spec.get("notes", ""), "",
           f"Greedy, end-of-text ignored, {n} generated tokens. Each cell: median of {a.reps} runs "
           "(min–max), each run a fresh process after one uncounted warm-up run. "
           "TTFT = request start to first generated token; load time is separate. "
           "Working set includes mapped model pages; private = memory the process allocated itself; "
           "VRAM = GPU memory in use during the run minus the idle baseline.", "",
           "| engine | prompt | threads (decode/prefill) | ctx | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for eng, pname, res in rows:
        out.append(f"| {eng['name']} | {pname} | {res[0]['threads']} | {res[0]['ctx']} | {res[0]['prompt_tokens']} | "
                   f"{fmt_med([r['prefill_tps'] for r in res], f1)} | {fmt_med([r['ttft_s'] for r in res], f2)} | "
                   f"{fmt_med([r['decode_tps'] for r in res], f2)} | {fmt_med([r['load_s'] for r in res], f2)} | "
                   f"{fmt_med([r['first_tok_s'] for r in res], f2)} | "
                   f"{fmt_med([r['peak_wset'] for r in res], gib)} | {fmt_med([r['peak_private'] for r in res], gib)} | "
                   f"{fmt_med([r['vram_used'] for r in res], gib)} |")
    out += ["", "Commands:", ""] + [f"- `{eng['name']}`: `{' '.join(eng['cmd'])}`" for eng in spec["engines"]]
    out += ["", f"Raw runs: `{os.path.basename(os.path.splitext(a.out)[0])}.jsonl`"]
    open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
