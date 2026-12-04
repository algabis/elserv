# MiniCPM5-15B-A2.5B, laptop, CPU only: elserv vs llama.cpp

Core 7 240H (6P+4E), 32 GB DDR5, Windows 11, plugged in. elserv: minicpm5-q4e-q8t.mc5 (q4_0 experts, q8_0 trunk and head, 9.18 GB) at commit 2a5b87e. llama.cpp b12992 (a274a3948) CPU build: MiniCPM5-15B-A2.5B-Q4_K_M.gguf (9.12 GB). Engines were run separately (one model file in RAM at a time); 128 generated tokens, greedy, end-of-text ignored.

Each cell: median of the runs (min–max); each run a fresh process after an uncounted warm-up. TTFT = request start to first generated token (load excluded). Working set includes mapped model pages; private = memory the process allocated itself; VRAM = GPU memory in use minus the idle baseline.

| prompt | engine | runs | threads (decode/prefill) | prompt tok | prefill tok/s | TTFT s | decode tok/s | load s | launch→first token s | peak working set GiB | peak private GiB | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| short | elserv (tuned, ctx 4096) | 3 | 6/10 | 24 | 25.6 (25.4–25.8) | 0.94 (0.93–0.94) | 24.28 (24.17–24.44) | 0.02 (0.02–0.02) | 0.96 (0.95–0.97) | 8.51 (8.51–8.51) | 0.36 (0.36–0.36) | 0.05 (0.01–0.05) |
| short | elserv (zero-config default) | 3 | 6/10 | 24 | 23.6 (23.3–23.9) | 1.02 (1.00–1.03) | 21.76 (21.67–22.00) | 0.15 (0.15–0.15) | 1.16 (1.15–1.18) | 9.28 (9.28–9.28) | 1.13 (1.13–1.13) | 0.02 (0.01–0.05) |
| short | llama.cpp (default threads) | 3 | 10/10 | 24 | 59.5 (58.1–60.3) | 0.40 (0.40–0.41) | 27.77 (27.54–28.41) | 17.12 (15.93–17.34) | 17.52 (16.33–17.75) | 14.73 (14.73–14.73) | 6.95 (6.95–6.95) | 0.00 (0.00–0.00) |
| short | llama.cpp (-t 6 -tb 16) | 3 | 6/16 | 24 | 44.9 (43.1–45.8) | 0.53 (0.52–0.56) | 26.14 (26.11–27.01) | 17.46 (16.30–17.55) | 17.99 (16.86–18.08) | 14.73 (14.73–14.73) | 6.96 (6.96–6.96) | 0.00 (0.00–0.00) |
| long | elserv (tuned, ctx 4096) | 3 | 6/10 | 947 | 50.0 (42.8–50.7) | 18.95 (18.67–22.13) | 21.17 (18.90–21.47) | 0.02 (0.02–0.02) | 18.97 (18.69–22.15) | 8.51 (8.51–8.51) | 0.36 (0.36–0.36) | 0.01 (0.01–0.05) |
| long | elserv (zero-config default) | 3 | 6/10 | 947 | 42.3 (42.2–42.4) | 22.38 (22.34–22.45) | 19.51 (19.06–19.57) | 0.15 (0.15–0.16) | 22.53 (22.48–22.59) | 9.28 (9.28–9.28) | 1.13 (1.13–1.13) | 0.01 (0.01–0.05) |
| long | llama.cpp (default threads) | 3 | 10/10 | 947 | 106.8 (106.7–110.1) | 8.87 (8.60–8.87) | 22.77 (22.67–24.00) | 16.69 (15.77–17.66) | 25.29 (24.64–26.53) | 14.99 (14.99–14.99) | 6.97 (6.97–6.97) | 0.00 (0.00–0.00) |
| long | llama.cpp (-t 6 -tb 16) | 3 | 6/16 | 947 | 101.6 (101.5–101.8) | 9.32 (9.30–9.33) | 21.95 (21.91–22.22) | 16.92 (16.87–17.60) | 26.24 (26.20–26.90) | 14.99 (14.99–14.99) | 6.97 (6.97–6.97) | 0.00 (0.00–0.00) |

Commands:

- `elserv (tuned, ctx 4096)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --ctx 4096 --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-51456.json`
- `elserv (zero-config default)`: `D:\projects\MC5-engine\build\elserv.exe -m D:/models/elserv/minicpm5-q4e-q8t.mc5 --raw -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos --diag-json C:\Users\algab\AppData\Local\Temp\elserv-bench-diag-51456.json`
- `llama.cpp (default threads)`: `D:\tools\llama.cpp\b12992\cpu\llama-completion.exe -m D:/models/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096 -ngl 0`
- `llama.cpp (-t 6 -tb 16)`: `D:\tools\llama.cpp\b12992\cpu\llama-completion.exe -m D:/models/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -f D:\projects\MC5-engine\tools\bench\prompt_long.txt -n 128 --temp 0 --ignore-eos -no-cnv --no-display-prompt -c 4096 -ngl 0 -t 6 -tb 16`

Raw runs: `minicpm5-laptop-cpu-elserv-2026-12-04.jsonl`, `minicpm5-laptop-cpu-llamacpp-default-2026-12-04.jsonl`, `minicpm5-laptop-cpu-llamacpp-t6-2026-12-04.jsonl`
