# MiniCPM5-15B-A2.5B, laptop, CPU + GPU: elserv (adaptive expert cache) vs llama.cpp

Core 7 240H (6P+4E), 32 GB DDR5, RTX 5050 Laptop 8 GB (driver 610.71, CUDA 13.5), Windows 11, plugged in. elserv: minicpm5-q4e-q8t.mc5 (q4_0 experts, q8_0 trunk and head, 9.18 GB) with the adaptive VRAM expert cache, routing on the GPU and one CUDA graph per decode step (commit after 14080da). llama.cpp b12992 (a274a3948) CUDA build: MiniCPM5-15B-A2.5B-Q4_K_M.gguf (9.12 GB). Both engines run the same day, separately; 128 generated tokens, greedy, end-of-text ignored; llama.cpp and the first two elserv rows at the same context (4096). The zero-config elserv row uses the planner's context (32768): its larger KV cache leaves fewer experts in VRAM. Peak private bytes on Windows include the commit charge of GPU allocations (WDDM), not RAM in use.

Each cell: median of the runs (min–max); each run a fresh process after an uncounted warm-up. TTFT = request start to first generated token (load excluded). Working set includes mapped model pages; private = memory the process allocated itself; VRAM = GPU memory in use minus the idle baseline.

| prompt | engine | runs | threads (decode/prefill) | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short | elserv CUDA (auto, ctx 4096) | 3 | 6/10 | 24 | 155.4 (153.6–156.1) | 0.15 (0.15–0.16) | 78.09 (77.35–78.40) | 1.63 (1.63–1.65) | 1.79 (1.78–1.81) | 8.67 (8.67–8.67) | 6.93 (6.90–6.93) | 6.49 (6.49–6.49) |
| short | elserv CUDA (zero-config default) | 3 | 6/10 | 24 | 134.5 (133.3–139.3) | 0.18 (0.17–0.18) | 73.13 (70.85–73.57) | 1.53 (1.53–1.54) | 1.71 (1.70–1.72) | 8.63 (8.62–8.63) | 6.91 (6.91–6.93) | 6.49 (6.49–6.49) |
| short | elserv CUDA (trunk on GPU, experts on CPU) | 3 | 6/10 | 24 | 36.4 (35.3–36.7) | 0.66 (0.65–0.68) | 44.35 (43.90–44.62) | 0.46 (0.46–0.47) | 1.13 (1.12–1.14) | 8.56 (8.56–8.56) | 1.95 (1.95–1.96) | 1.60 (1.60–1.60) |
| short | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 24 | 64.5 (62.6–65.3) | 0.37 (0.37–0.38) | 56.89 (56.00–57.55) | 7.73 (7.16–7.80) | 8.10 (7.54–8.18) | 8.56 (8.56–8.56) | 6.97 (6.97–6.97) | 6.03 (6.03–6.03) |
| short | llama.cpp CUDA (trunk on GPU, experts on CPU) | 3 | 10/10 | 24 | 30.6 (30.6–31.4) | 0.78 (0.76–0.79) | 31.62 (29.91–33.40) | 1.20 (1.19–1.23) | 1.98 (1.97–2.02) | 7.96 (7.96–7.96) | 2.20 (2.20–2.20) | 1.27 (1.27–1.27) |
| long | elserv CUDA (auto, ctx 4096) | 3 | 6/10 | 947 | 149.1 (149.1–150.7) | 6.35 (6.28–6.35) | 73.29 (72.94–75.01) | 1.64 (1.64–1.64) | 7.99 (7.93–7.99) | 8.67 (8.67–8.67) | 6.92 (6.92–6.92) | 6.49 (6.49–6.49) |
| long | elserv CUDA (zero-config default) | 3 | 6/10 | 947 | 125.0 (121.1–126.7) | 7.57 (7.48–7.82) | 66.85 (65.36–67.67) | 1.54 (1.53–1.64) | 9.21 (9.02–9.35) | 8.63 (8.63–8.63) | 6.92 (6.92–6.92) | 6.49 (6.49–6.49) |
| long | elserv CUDA (trunk on GPU, experts on CPU) | 3 | 6/10 | 947 | 59.8 (52.2–60.7) | 15.84 (15.60–18.14) | 32.96 (32.27–34.33) | 0.47 (0.47–0.48) | 16.31 (16.06–18.62) | 8.56 (8.56–8.56) | 1.96 (1.94–1.97) | 1.60 (1.60–1.60) |
| long | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 947 | 773.3 (768.8–773.5) | 1.22 (1.22–1.23) | 60.01 (59.59–61.33) | 7.46 (7.20–7.96) | 8.68 (8.42–9.19) | 8.78 (8.78–8.78) | 6.96 (6.96–6.96) | 6.05 (6.05–6.05) |
| long | llama.cpp CUDA (trunk on GPU, experts on CPU) | 3 | 10/10 | 947 | 352.8 (351.3–355.4) | 2.68 (2.66–2.70) | 36.00 (35.12–36.17) | 1.20 (1.19–1.24) | 3.89 (3.86–3.92) | 8.68 (8.68–8.68) | 2.19 (2.19–2.19) | 1.29 (1.29–1.29) |

Commands:

- `elserv CUDA (auto, ctx 4096)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-51064.json --ctx 4096`
- `elserv CUDA (zero-config default)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-51064.json`
- `elserv CUDA (trunk on GPU, experts on CPU)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-51064.json --ctx 4096 --gpu-experts 0`
- `llama.cpp CUDA (--fit auto)`: `D:\tools\llama.cpp\b12992\cuda\llama-completion.exe -m D:/models/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096`
- `llama.cpp CUDA (trunk on GPU, experts on CPU)`: `D:\tools\llama.cpp\b12992\cuda\llama-completion.exe -m D:/models/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096 -ngl 99 --cpu-moe`

Raw runs: `minicpm5-laptop-gpu-elserv-cache-2026-12-05.jsonl`, `minicpm5-laptop-gpu-llamacpp-2026-12-05.jsonl`
