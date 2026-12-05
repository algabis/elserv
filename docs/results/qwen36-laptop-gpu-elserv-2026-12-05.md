# Qwen3.6-35B-A3B, laptop, CPU + GPU (RTX 5050 Laptop 8 GB)

2026-12-05 · Windows 11 · Intel64 Family 6 Model 186 Stepping 2, GenuineIntel · 10 cores / 16 threads · RAM 31.6 GiB · GPU NVIDIA GeForce RTX 5050 Laptop GPU



Greedy, end-of-text ignored, 128 generated tokens. Each cell: median of 3 runs (min–max), each run a fresh process after one uncounted warm-up run. TTFT = request start to first generated token; load time is separate. Working set includes mapped model pages; private = memory the process allocated itself; VRAM = GPU memory in use during the run minus the idle baseline.

| engine | prompt | threads (decode/prefill) | ctx | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| elserv CUDA (auto, ctx 4096) | short | 6/10 | 4096 | 24 | 51.0 (49.0–51.3) | 0.47 (0.47–0.49) | 45.18 (44.15–47.95) | 2.17 (2.10–2.19) | 2.66 (2.57–2.66) | 19.46 (19.46–19.46) | 7.22 (7.21–7.23) | 6.49 (6.49–6.49) |
| elserv CUDA (auto, ctx 4096) | long | 6/10 | 4096 | 955 | 85.5 (85.1–85.7) | 11.17 (11.14–11.22) | 47.34 (46.35–47.44) | 2.13 (2.11–2.13) | 13.29 (13.27–13.33) | 19.46 (19.46–19.46) | 7.22 (7.21–7.23) | 6.49 (6.49–6.49) |
| elserv CUDA (zero-config default) | short | 6/10 | 32768 | 24 | 49.1 (49.0–51.0) | 0.49 (0.47–0.49) | 46.29 (45.58–48.34) | 1.91 (1.89–1.93) | 2.40 (2.37–2.42) | 19.46 (19.46–19.46) | 7.20 (7.20–7.21) | 6.49 (6.49–6.49) |
| elserv CUDA (zero-config default) | long | 6/10 | 32768 | 955 | 81.8 (80.0–82.6) | 11.68 (11.57–11.94) | 45.95 (45.67–47.66) | 1.91 (1.89–1.91) | 13.56 (13.47–13.85) | 19.47 (19.47–19.47) | 7.23 (7.20–7.23) | 6.49 (6.49–6.49) |
| elserv CUDA (trunk on GPU, experts on CPU) | short | 6/10 | 4096 | 24 | 35.3 (34.3–35.6) | 0.68 (0.67–0.70) | 37.49 (35.68–37.49) | 0.81 (0.79–0.82) | 1.49 (1.47–1.52) | 19.21 (19.21–19.21) | 3.03 (3.00–3.04) | 2.56 (2.56–2.56) |
| elserv CUDA (trunk on GPU, experts on CPU) | long | 6/10 | 4096 | 955 | 65.0 (65.0–65.7) | 14.68 (14.54–14.69) | 32.42 (31.87–32.72) | 0.78 (0.78–0.82) | 15.47 (15.32–15.50) | 19.21 (19.21–19.21) | 3.02 (3.01–3.03) | 2.56 (2.56–2.56) |

Commands:

- `elserv CUDA (auto, ctx 4096)`: `build/elserv-qwen36.exe -m D:/models/elserv/qwen36-q4e-q8t.mc5 --raw -f {prompt} -n {n} --temp 0 --ignore-eos --diag-json {diag} --ctx 4096`
- `elserv CUDA (zero-config default)`: `build/elserv-qwen36.exe -m D:/models/elserv/qwen36-q4e-q8t.mc5 --raw -f {prompt} -n {n} --temp 0 --ignore-eos --diag-json {diag}`
- `elserv CUDA (trunk on GPU, experts on CPU)`: `build/elserv-qwen36.exe -m D:/models/elserv/qwen36-q4e-q8t.mc5 --raw -f {prompt} -n {n} --temp 0 --ignore-eos --diag-json {diag} --ctx 4096 --gpu-experts 0`

Raw runs were not kept (written to the same path as this summary by mistake).
