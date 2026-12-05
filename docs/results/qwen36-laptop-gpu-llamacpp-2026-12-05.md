# Qwen3.6-35B-A3B, laptop, CPU + GPU (RTX 5050 Laptop 8 GB)

2026-12-05 · Windows 11 · Intel64 Family 6 Model 186 Stepping 2, GenuineIntel · 10 cores / 16 threads · RAM 31.6 GiB · GPU NVIDIA GeForce RTX 5050 Laptop GPU



Greedy, end-of-text ignored, 128 generated tokens. Each cell: median of 3 runs (min–max), each run a fresh process after one uncounted warm-up run. TTFT = request start to first generated token; load time is separate. Working set includes mapped model pages; private = memory the process allocated itself; VRAM = GPU memory in use during the run minus the idle baseline.

| engine | prompt | threads (decode/prefill) | ctx | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama.cpp CUDA (--fit auto) | short | 10/10 | 4096 | 23 | 30.8 (14.8–31.9) | 0.75 (0.72–1.55) | 29.97 (15.60–32.07) | 22.48 (22.17–44.22) | 23.21 (22.91–45.78) | 14.27 (14.27–14.27) | 7.47 (7.46–7.47) | 6.01 (6.01–6.01) |
| llama.cpp CUDA (--fit auto) | long | 10/10 | 4096 | 954 | 245.4 (245.2–249.6) | 3.89 (3.82–3.89) | 36.66 (35.86–36.90) | 23.53 (22.76–24.03) | 27.36 (26.65–27.92) | 17.32 (17.32–17.32) | 7.51 (7.51–7.51) | 6.01 (6.01–6.01) |
| llama.cpp CUDA (trunk on GPU, experts on CPU) | short | 10/10 | 4096 | 23 | 27.1 (27.1–27.3) | 0.85 (0.84–0.85) | 26.73 (25.56–26.94) | 2.56 (2.51–2.66) | 3.40 (3.35–3.50) | 13.46 (13.46–13.46) | 4.16 (4.16–4.16) | 2.73 (2.73–2.73) |
| llama.cpp CUDA (trunk on GPU, experts on CPU) | long | 10/10 | 4096 | 954 | 193.9 (192.8–197.3) | 4.92 (4.84–4.95) | 32.67 (31.70–33.04) | 2.64 (2.58–2.93) | 7.59 (7.42–7.85) | 17.07 (17.07–17.07) | 4.23 (4.23–4.23) | 2.74 (2.74–2.74) |

Commands:

- `llama.cpp CUDA (--fit auto)`: `D:/tools/llama.cpp/b12992/cuda/llama-completion.exe -m D:/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -f {prompt} -n {n} --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096`
- `llama.cpp CUDA (trunk on GPU, experts on CPU)`: `D:/tools/llama.cpp/b12992/cuda/llama-completion.exe -m D:/models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -f {prompt} -n {n} --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096 -ngl 99 --cpu-moe`

Raw runs were not kept (written to the same path as this summary by mistake).
