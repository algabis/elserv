# MiniCPM5-15B-A2.5B, laptop, CPU + GPU: elserv vs llama.cpp

Core 7 240H (6P+4E), 32 GB DDR5, RTX 5050 Laptop 8 GB (driver 610.71, CUDA 13.5), Windows 11, plugged in. elserv: minicpm5-q4e-q8t.mc5 (q4_0 experts, q8_0 trunk and head, 9.18 GB), first CUDA backend. llama.cpp b12992 (a274a3948) CUDA build: MiniCPM5-15B-A2.5B-Q4_K_M.gguf (9.12 GB). Engines run separately; 128 generated tokens, greedy, end-of-text ignored. Peak private bytes on Windows include the commit charge of GPU allocations (WDDM), not RAM in use.

Each cell: median of the runs (min–max); each run a fresh process after an uncounted warm-up. TTFT = request start to first generated token (load excluded). Working set includes mapped model pages; private = memory the process allocated itself; VRAM = GPU memory in use minus the idle baseline.

| prompt | engine | runs | threads (decode/prefill) | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short | elserv CUDA (auto, ctx 4096) | 3 | 6/10 | 24 | 146.8 (134.8–147.6) | 0.16 (0.16–0.18) | 51.96 (49.22–52.39) | 1.76 (1.75–1.79) | 1.94 (1.91–1.96) | 8.58 (8.58–8.58) | 6.82 (6.81–6.82) | 6.49 (6.49–6.49) |
| short | elserv CUDA (zero-config default) | 3 | 6/10 | 24 | 127.8 (124.8–128.4) | 0.19 (0.19–0.19) | 47.45 (46.32–50.49) | 1.68 (1.67–1.69) | 1.87 (1.85–1.88) | 8.58 (8.58–8.58) | 6.86 (6.85–6.87) | 6.52 (6.52–6.52) |
| short | elserv CUDA (trunk on GPU, experts on CPU) | 3 | 6/10 | 24 | 33.1 (32.9–33.5) | 0.73 (0.72–0.73) | 30.71 (28.35–32.42) | 0.49 (0.47–0.51) | 1.21 (1.19–1.24) | 8.53 (8.53–8.53) | 1.86 (1.85–1.87) | 1.53 (1.53–1.53) |
| short | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 24 | 64.4 (63.3–64.6) | 0.37 (0.37–0.38) | 55.52 (54.80–56.76) | 7.25 (7.12–7.83) | 7.62 (7.50–8.20) | 8.56 (8.56–8.56) | 6.97 (6.97–6.97) | 6.03 (6.03–6.03) |
| short | llama.cpp CUDA (trunk on GPU, experts on CPU) | 3 | 10/10 | 24 | 30.4 (30.1–30.4) | 0.79 (0.79–0.80) | 31.82 (31.26–33.36) | 1.20 (1.20–1.22) | 2.00 (1.99–2.01) | 7.96 (7.96–7.96) | 2.20 (2.20–2.20) | 1.27 (1.27–1.27) |
| long | elserv CUDA (auto, ctx 4096) | 3 | 6/10 | 947 | 155.8 (155.0–157.0) | 6.08 (6.03–6.11) | 46.35 (45.03–47.23) | 1.77 (1.77–1.77) | 7.85 (7.81–7.88) | 8.58 (8.58–8.58) | 6.84 (6.82–6.84) | 6.49 (6.49–6.49) |
| long | elserv CUDA (zero-config default) | 3 | 6/10 | 947 | 136.2 (133.0–136.4) | 6.95 (6.94–7.12) | 46.50 (43.52–46.52) | 1.68 (1.68–1.72) | 8.63 (8.63–8.83) | 8.58 (8.58–8.58) | 6.86 (6.84–6.87) | 6.52 (6.52–6.52) |
| long | elserv CUDA (trunk on GPU, experts on CPU) | 3 | 6/10 | 947 | 71.4 (71.3–72.6) | 13.27 (13.05–13.27) | 32.32 (31.41–32.56) | 0.47 (0.46–0.49) | 13.74 (13.54–13.74) | 8.53 (8.53–8.53) | 1.86 (1.86–1.88) | 1.53 (1.53–1.53) |
| long | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 947 | 766.2 (760.7–769.5) | 1.24 (1.23–1.24) | 58.89 (58.16–60.79) | 7.15 (7.09–7.44) | 8.38 (8.34–8.68) | 8.78 (8.78–8.78) | 6.96 (6.96–6.96) | 6.05 (6.05–6.05) |
| long | llama.cpp CUDA (trunk on GPU, experts on CPU) | 3 | 10/10 | 947 | 355.6 (355.4–356.1) | 2.66 (2.66–2.66) | 37.29 (36.21–37.77) | 1.20 (1.19–1.21) | 3.86 (3.85–3.87) | 8.68 (8.68–8.68) | 2.19 (2.19–2.19) | 1.29 (1.29–1.29) |

Commands:

- `elserv CUDA (auto, ctx 4096)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-89304.json --ctx 4096`
- `elserv CUDA (zero-config default)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-89304.json`
- `elserv CUDA (trunk on GPU, experts on CPU)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-89304.json --ctx 4096 --gpu-experts 0`
- `llama.cpp CUDA (--fit auto)`: `D:\tools\llama.cpp\b12992\cuda\llama-completion.exe -m D:/models/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096`
- `llama.cpp CUDA (trunk on GPU, experts on CPU)`: `D:\tools\llama.cpp\b12992\cuda\llama-completion.exe -m D:/models/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096 -ngl 99 --cpu-moe`

Raw runs: `minicpm5-laptop-gpu-elserv-v1-2026-12-05.jsonl`, `minicpm5-laptop-gpu-llamacpp-2026-12-04.jsonl`
