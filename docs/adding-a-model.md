# Adding a model

elserv is built for one model at a time. Each supported model is an *adapter*: a forward pass,
a converter and a test suite written for that exact architecture, on top of a shared core.
Being specific is the point: every tensor shape, expert size and memory figure is known in
advance, so placement, precision and scheduling can be planned exactly instead of guessed.

Each new model lands as its own commit (or PR) that adds:

| path | what |
|---|---|
| `src/models/<name>/` | config validation, weight binding and the forward pass |
| `tools/<name>/convert.py` | Hugging Face checkpoint → one packed file, each expert one aligned block |
| `tools/<name>/make_reference.py` | small random-weight checkpoint from the official Transformers class |
| `tests/<name>/run_tests.sh` | logits vs Transformers, quantized paths, determinism |
| `docs/models/<name>.md` | architecture notes, pinned revision, measured quality and speed |

Build a given adapter with `make MODEL=<name>` or `cmake -DELSERV_MODEL=<name>`.

## What belongs in the core (`src/core/`)

Anything a second model would reuse unchanged: quantized kernels, the thread pool, the expert
store (streaming, caching, prefetch), the BPE tokenizer, sampling, JSON. When an adapter needs a
new capability (a new quantization format, a new attention variant), add it to the core if it is
generic, to the adapter if it is not.

## Acceptance bar for a model

1. Converter refuses configs it does not understand instead of guessing.
2. f32 logits match Transformers to ~1e-5 on the small reference model.
3. Tokenizer matches Hugging Face on the parity suite, including the real `tokenizer.json`.
4. Output is byte-identical across thread counts, memory budgets and modes.
5. Real-weight run: top-1 and KL vs the bf16 reference, recorded in `docs/models/<name>.md`
   next to llama.cpp at the same file size.
