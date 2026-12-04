#!/usr/bin/env python3
"""Tokenizer parity: train a byte-level BPE with MiniCPM5's exact pre-tokenizer using the
Hugging Face `tokenizers` library, then check the C++ tokenizer produces identical ids.

    python3 tests/tokenizer_parity.py build/test_tokenizer [tokenizer.json]
If a real tokenizer.json is given it is tested instead of the trained one.
"""
import glob, json, os, random, subprocess, sys, tempfile
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, Regex

bin_, real = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
if not os.path.exists(bin_) and os.path.exists(bin_ + ".exe"):
    bin_ += ".exe"  # Windows
bin_ = os.path.abspath(bin_)  # Windows cannot launch "dir/prog" with a forward slash
MAIN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+")

samples = [
    "Hello world", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\r\n\r\nend",
    "I'm sure you're right, we'll see. It's fine; they've DONE it. I'D LIKE THAT",
    "price: $1234567.89 and 3.14159, 2026-12-04 12:30:45", "1 22 333 4444 55555 666666",
    "中文测试：你好，世界！数字１２３和汉字混合", "مرحبا بالعالم ١٢٣", "Привет, мир! Ёжик",
    "emoji 🤖🚀👍🏽 family 👨‍👩‍👧 flags 🇸🇦", "naïve café résumé Ångström", "ſtrange ſ's",
    "def f(x):\n    return x**2  # comment\n\n\n", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "a<think>b</think>c<s></s>", "   \n   \n\t\t  x", "x y z　w", "!!!???...,,,;;;", " !x !!", "\n\n\nabc",
    "مرحباً", "the year ⅫⅢ and ½ ¾ ²", "ＡＢＣ　ｄｅｆ", "\r\r\n\n\r", "' 's 'S 're 'RE 'll", "a'b c'd",
    "", " ", "\n", "x", "🤖", "​ zero​width",
]
random.seed(0)
alphabet = "abcXYZ 019٣中😀'\n\r\t.,!-_é ſ"
samples += ["".join(random.choice(alphabet) for _ in range(random.randint(1, 40))) for _ in range(400)]

if real:
    tj = real
    tk = Tokenizer.from_file(real)
else:
    corpus = []
    for f in sorted(glob.glob(os.path.join(os.path.dirname(json.__file__), "*.py")))[:60]:
        corpus.append(open(f, encoding="utf-8", errors="ignore").read())
    corpus += samples * 3
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\p{N}{1,3}"), behavior="isolated"),
        pre_tokenizers.Split(Regex(MAIN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tk.decoder = decoders.ByteLevel()
    special = ["<s>", "</s>", "<tool_call>", "</tool_call>", "<think>", "</think>", "<|im_start|>", "<|im_end|>"]
    tr = trainers.BpeTrainer(vocab_size=6000, special_tokens=special,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus, tr)
    tj = os.path.join(tempfile.mkdtemp(), "tokenizer.json")
    tk.save(tj)

with tempfile.NamedTemporaryFile("w", delete=False, suffix=".jsonl") as f:
    for s in samples:
        f.write(json.dumps(s) + "\n")
    lines = f.name
out = subprocess.run([bin_, tj, lines], capture_output=True, text=True, check=True).stdout.splitlines()
bad = 0
for s, got in zip(samples, out):
    want = tk.encode(s, add_special_tokens=False).ids
    got = [int(x) for x in got.split()] if got.strip() else []
    if got != want:
        bad += 1
        if bad <= 8:
            print("MISMATCH", repr(s)[:80], "\n  want", want[:20], "\n  got ", got[:20])
print(f"{'PASS' if bad == 0 else 'FAIL'} tokenizer parity: {len(samples) - bad}/{len(samples)} strings identical")
sys.exit(1 if bad else 0)
