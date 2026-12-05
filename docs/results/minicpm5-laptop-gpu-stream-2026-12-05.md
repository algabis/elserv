# MiniCPM5-15B-A2.5B, laptop RTX 5050 8 GB: streamed prefill vs llama.cpp

Laptop: Core 7 240H, 32 GB DDR5-5600, RTX 5050 Laptop 8 GB (PCIe 5.0 x8), Windows 11. elserv: 4-bit experts, 8-bit trunk (9.18 GB); llama.cpp b12992: Q4_K_M; 128 generated tokens, greedy. Prompts: short (24 tokens), long (947), 4k (3128, three documents and a question: tools/bench/prompt_4k.txt). Prefill streams the experts the VRAM cache lacks to the GPU (docs/expert-streaming.md). Before this work (commit 1b8ea63, same machine): prefill 152-156 tok/s on the long prompt, decode 78 / 73 tok/s. The zero-config row plans a 32k context, whose KV cache leaves fewer experts in VRAM. Raw runs: the .jsonl files with the same date.

Each cell: median of the runs (min–max); each run a fresh process after an uncounted warm-up. TTFT = request start to first generated token (load excluded). Working set includes mapped model pages; private = memory the process allocated itself; VRAM = GPU memory in use minus the idle baseline.

| prompt | engine | runs | threads (decode/prefill) | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short | elserv CUDA (auto, ctx 4096) | 3 | 16/10 | 24 | 140.0 (139.8–140.0) | 0.17 (0.17–0.17) | 73.98 (73.17–76.36) | 1.69 (1.67–1.72) | 1.87 (1.85–1.90) | 9.10 (9.10–9.10) | 7.36 (7.34–7.36) | 6.49 (6.49–6.49) |
| short | elserv CUDA (zero-config default) | 3 | 16/10 | 24 | 108.1 (108.0–108.8) | 0.22 (0.22–0.22) | 69.91 (68.68–71.86) | 1.60 (1.59–1.61) | 1.83 (1.81–1.83) | 9.06 (9.06–9.06) | 7.35 (7.34–7.36) | 6.49 (6.49–6.49) |
| short | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 24 | 64.3 (63.9–66.4) | 0.37 (0.36–0.38) | 54.97 (51.46–55.13) | 2.48 (2.43–2.49) | 2.84 (2.81–2.87) | 8.56 (8.56–8.56) | 6.97 (6.97–6.97) | 6.03 (6.03–6.03) |
| long | elserv CUDA (auto, ctx 4096) | 3 | 16/10 | 947 | 1140.1 (1015.0–1147.0) | 0.83 (0.83–0.93) | 70.50 (70.12–70.61) | 1.68 (1.68–1.69) | 2.51 (2.51–2.62) | 9.10 (9.10–9.10) | 7.35 (7.35–7.35) | 6.49 (6.49–6.49) |
| long | elserv CUDA (zero-config default) | 3 | 16/10 | 947 | 1114.0 (1112.7–1117.4) | 0.85 (0.85–0.85) | 66.40 (66.33–66.87) | 1.59 (1.56–1.61) | 2.44 (2.42–2.46) | 9.07 (9.07–9.07) | 7.36 (7.34–7.36) | 6.49 (6.49–6.49) |
| long | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 947 | 764.0 (762.9–766.3) | 1.24 (1.24–1.24) | 59.76 (58.95–60.02) | 2.46 (2.46–2.49) | 3.70 (3.70–3.73) | 8.78 (8.78–8.78) | 6.96 (6.96–6.96) | 6.05 (6.05–6.05) |
| 4k | elserv CUDA (auto, ctx 4096) | 3 | 16/10 | 3128 | 1022.2 (1021.0–1022.8) | 3.06 (3.06–3.06) | 60.74 (60.20–61.23) | 1.70 (1.69–1.71) | 4.75 (4.75–4.77) | 9.10 (9.10–9.10) | 7.35 (7.34–7.36) | 6.49 (6.49–6.49) |
| 4k | elserv CUDA (zero-config default) | 3 | 16/10 | 3128 | 971.3 (963.5–994.5) | 3.22 (3.15–3.25) | 57.16 (56.43–57.23) | 1.59 (1.58–1.63) | 4.80 (4.74–4.87) | 9.07 (9.07–9.07) | 7.36 (7.35–7.37) | 6.49 (6.49–6.49) |
| 4k | llama.cpp CUDA (--fit auto) | 3 | 10/10 | 3128 | 991.3 (986.4–991.7) | 3.16 (3.15–3.17) | 55.47 (55.33–57.13) | 2.48 (2.47–2.53) | 5.63 (5.63–5.70) | 9.01 (9.01–9.01) | 6.99 (6.99–7.00) | 6.05 (6.05–6.05) |

Commands:

- `elserv CUDA (auto, ctx 4096)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_4k.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-67604.json --ctx 4096`
- `elserv CUDA (zero-config default)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_4k.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-77960.json`
- `llama.cpp CUDA (--fit auto)`: `D:\tools\llama.cpp\b12992\cuda\llama-completion.exe -m D:/models/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_4k.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096`

Raw runs: `minicpm5-laptop-gpu-stream-elserv-2026-12-05.jsonl`, `minicpm5-laptop-gpu-stream-elserv-zc-2026-12-05.jsonl`, `minicpm5-laptop-gpu-stream-llamacpp-2026-12-05.jsonl`
