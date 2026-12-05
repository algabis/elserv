# Qwen3.6-35B-A3B, laptop RTX 5050 8 GB: streamed prefill vs llama.cpp

Laptop: Core 7 240H, 32 GB DDR5-5600, RTX 5050 Laptop 8 GB (PCIe 5.0 x8), Windows 11. Model 20.8 GB (elserv: 4-bit experts, 8-bit trunk) vs 22 GB llama.cpp UD-Q4_K_M, b12992; 128 generated tokens, greedy. Prompts: short (24 tokens), long (955), 4k (3326: tools/bench/prompt_4k.txt). Prefill streams the experts the VRAM cache lacks to the GPU (docs/expert-streaming.md). Before this work (commit 1b8ea63): prefill 85-87 tok/s, decode 45 / 47 tok/s. The llama.cpp short-prompt cell is a separate rerun (qwen36-laptop-gpu-stream-llamacpp-short-rerun-2026-12-05.jsonl): in the first pass, right after the elserv runs, the OS had evicted llama.cpp's model pages and it measured 16.6 tok/s decode with 10 s loads, which is not its speed. Both model files do not fit in 32 GB of RAM together; first runs after switching engines read from disk.

Each cell: median of the runs (min–max); each run a fresh process after an uncounted warm-up. TTFT = request start to first generated token (load excluded). Working set includes mapped model pages; private = memory the process allocated itself; VRAM = GPU memory in use minus the idle baseline.

| prompt | engine | runs | threads (decode/prefill) | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short | elserv CUDA (auto, ctx 4096) | 3 | 6/10 | 24 | 56.0 (54.1–60.4) | 0.43 (0.40–0.44) | 48.57 (47.23–49.13) | 2.16 (2.10–2.16) | 2.59 (2.50–2.60) | 19.71 (19.71–19.71) | 7.45 (7.44–7.46) | 6.49 (6.49–6.49) |
| short | elserv CUDA (zero-config default) | 3 | 6/10 | 24 | 55.8 (51.0–56.8) | 0.43 (0.42–0.47) | 49.77 (47.87–50.07) | 1.95 (1.93–1.99) | 2.41 (2.36–2.42) | 19.71 (19.71–19.71) | 7.46 (7.45–7.46) | 6.49 (6.49–6.49) |
| short | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 23 | 31.2 (30.3–31.9) | 0.74 (0.72–0.76) | 30.75 (30.01–31.33) | 3.66 (3.62–4.28) | 4.38 (4.38–5.02) | 14.27 (14.27–14.27) | 7.47 (7.47–7.47) | 6.01 (6.01–6.01) |
| long | elserv CUDA (auto, ctx 4096) | 3 | 6/10 | 955 | 529.7 (503.6–535.8) | 1.80 (1.78–1.90) | 48.22 (47.96–49.83) | 2.08 (2.06–2.16) | 3.86 (3.86–4.05) | 19.71 (19.71–19.71) | 7.46 (7.45–7.46) | 6.49 (6.49–6.49) |
| long | elserv CUDA (zero-config default) | 3 | 6/10 | 955 | 515.9 (511.5–523.9) | 1.85 (1.82–1.87) | 48.52 (48.24–49.84) | 1.98 (1.95–1.98) | 3.81 (3.80–3.85) | 19.71 (19.71–19.71) | 7.46 (7.45–7.46) | 6.49 (6.49–6.49) |
| long | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 954 | 244.9 (241.9–246.8) | 3.90 (3.87–3.94) | 36.64 (36.47–37.82) | 3.59 (3.55–3.91) | 7.45 (7.45–7.86) | 17.32 (17.32–17.32) | 7.51 (7.51–7.51) | 6.01 (6.01–6.01) |
| 4k | elserv CUDA (auto, ctx 4096) | 3 | 6/10 | 3326 | 594.5 (593.0–608.2) | 5.59 (5.47–5.61) | 45.31 (45.26–46.17) | 2.11 (2.08–2.13) | 7.69 (7.59–7.70) | 19.71 (19.71–19.71) | 7.45 (7.45–7.47) | 6.49 (6.49–6.49) |
| 4k | elserv CUDA (zero-config default) | 3 | 6/10 | 3326 | 590.1 (581.9–604.2) | 5.64 (5.51–5.72) | 45.18 (43.64–45.51) | 1.93 (1.93–1.94) | 7.56 (7.44–7.64) | 19.71 (19.71–19.71) | 7.45 (7.44–7.46) | 6.49 (6.49–6.49) |
| 4k | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 3325 | 309.0 (304.2–310.1) | 10.76 (10.72–10.93) | 38.86 (38.28–40.52) | 3.54 (3.52–3.56) | 14.30 (14.24–14.48) | 20.18 (20.18–20.18) | 7.51 (7.51–7.52) | 6.01 (6.01–6.01) |

Commands:

- `elserv CUDA (auto, ctx 4096)`: `D:\projects\MC5-engine\build\elserv-qwen36.exe -m D:/models/elserv/qwen36-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_4k.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-46108.json --ctx 4096`
- `elserv CUDA (zero-config default)`: `D:\projects\MC5-engine\build\elserv-qwen36.exe -m D:/models/elserv/qwen36-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_4k.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-87208.json`
- `llama.cpp CUDA (--fit auto)`: `D:\tools\llama.cpp\b12992\cuda\llama-completion.exe -m D:/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_short.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096`

Raw runs: `qwen36-laptop-gpu-stream-elserv-2026-12-05.jsonl`, `qwen36-laptop-gpu-stream-elserv-zc-2026-12-05.jsonl`, `qwen36-laptop-gpu-stream-llamacpp-2026-12-05.jsonl` (first pass; its short-prompt runs are the disk-bound ones above and are not in the table), `qwen36-laptop-gpu-stream-llamacpp-short-rerun-2026-12-05.jsonl`
