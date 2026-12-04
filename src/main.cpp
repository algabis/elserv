// main.cpp - elserv CLI (current adapter: MiniCPM5-MoE, packed as one .mc5 file).
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "model.h"
#include "platform.h"
#include "probe.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace elserv;

static const char* kUsage = R"(usage: elserv -m MODEL.mc5 [options]
       elserv probe [-m MODEL.mc5] [--quick] [--json]   scan and time this machine

modes (default: one chat turn with -p):
  -p, --prompt TEXT     user message (chat) or raw text (--raw)
  -f, --file PATH       read the prompt from a file
  -i, --interactive     multi-turn chat REPL (/reset /think on|off /stats /exit)
  --raw                 plain text completion, no chat template
  --bench N             generate N tokens from a fixed prompt and report speed

generation:
  -n, --n-predict N     max new tokens (default 512)
  --temp F              temperature, 0 = greedy (default 1.0, the model's default)
  --top-p F             nucleus sampling (default 0.95)
  --top-k N             (default 0 = off)
  --repeat-penalty F    (default 1.0 = off)
  --seed N              sampling seed (default 1)
  -s, --system TEXT     system message
  --no-think            disable thinking (MiniCPM5 hybrid mode; default thinks)
  --hide-think          think, but do not print the <think> block

memory and speed:
  --mem SIZE            RAM budget, e.g. 2G, 6G. Streams experts from disk when the
                        file does not fit. Output is identical at every budget.
  --mode auto|mmap|stream
  --ctx N               context length / KV cache size (default 4096)
  -t, --threads N       compute threads (default: all cores)
  --io-threads N        expert read threads in stream mode (default 4)
  --prefetch-depth N    router lookahead layers (default 1, 0 = off)
  --prefetch-extra N    extra speculative experts per layer (default 4)
  --chunk N             prefill batch size (default 64)
  --no-direct           do not bypass the OS page cache for expert reads
  --kv-f32              f32 KV cache (default f16)
  --trace-experts FILE  record routed experts per decode step (for tools/sim_cache.py)

other:
  --tokenizer PATH      tokenizer.json, if not embedded in the .mc5
  --stats               print timing, cache and prefetch statistics
  --tokens a,b,c --dump-logits FILE [--decode]    test hooks
)";

// Prints bytes as they arrive but never splits a UTF-8 sequence.
struct Utf8Out {
    std::string pend;
    void put(const std::string& b) {
        pend += b;
        size_t n = pend.size(), cut = n;
        // find the start of a trailing incomplete sequence
        for (size_t k = 1; k <= 3 && k <= n; k++) {
            unsigned char c = pend[n - k];
            if ((c & 0xC0) == 0x80) continue;
            int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (need > (int)k) cut = n - k;
            break;
        }
        fwrite(pend.data(), 1, cut, stdout);
        fflush(stdout);
        pend.erase(0, cut);
    }
    void flush() { fwrite(pend.data(), 1, pend.size(), stdout); pend.clear(); fflush(stdout); }
};

struct Session {
    Model& m;
    Tokenizer& tk;
    Sampler smp;
    std::vector<int> hist;  // tokens already in the KV cache
    std::vector<float> logits;
    bool think = true, hide_think = false, stats = false;
    int n_predict = 512;
    std::vector<int> stops;
    int think_end = -1;
    double t_prefill = 0, t_decode = 0;
    int n_prefill = 0, n_decode = 0;

    Session(Model& mm, Tokenizer& t) : m(mm), tk(t), logits(mm.cfg().vocab) {
        for (int e : m.cfg().eos) stops.push_back(e);
        int im_end = tk.id_of("<|im_end|>");
        if (im_end >= 0) stops.push_back(im_end);
        think_end = tk.id_of("</think>");
    }
    bool is_stop(int t) const { return std::find(stops.begin(), stops.end(), t) != stops.end(); }

    void feed(const std::vector<int>& toks) {
        if (toks.empty()) return;
        if ((int)(hist.size() + toks.size()) >= m.ctx()) die("context full (%zu tokens); raise --ctx or /reset", hist.size() + toks.size());
        double t0 = now_s();
        m.forward(toks.data(), (int)toks.size(), (int)hist.size(), logits.data());
        t_prefill += now_s() - t0;
        n_prefill += (int)toks.size();
        hist.insert(hist.end(), toks.begin(), toks.end());
    }

    // Generate until a stop token or n_predict. Returns the generated text.
    std::string generate(bool print) {
        Utf8Out out;
        std::string text;
        bool in_think = think;  // the prompt already opened <think>
        std::vector<int> recent;
        for (int i = 0; i < n_predict; i++) {
            int tok = smp.sample(logits.data(), (int)logits.size(), recent);
            recent.push_back(tok);
            if (recent.size() > 64) recent.erase(recent.begin());
            std::string piece = tk.decode(tok);
            bool stop = is_stop(tok);
            if (!stop) text += piece;
            if (print && !stop && !(hide_think && in_think)) out.put(piece);
            if (tok == think_end) in_think = false;
            double t0 = now_s();
            if ((int)hist.size() + 1 >= m.ctx()) { fprintf(stderr, "\n[context full]\n"); break; }
            m.forward(&tok, 1, (int)hist.size(), logits.data());
            t_decode += now_s() - t0;
            n_decode++;
            hist.push_back(tok);
            if (stop) break;
        }
        if (print) { out.flush(); printf("\n"); }
        return text;
    }

    std::vector<int> turn_tokens(const std::string& system, const std::string& user) {
        std::string s;
        std::vector<int> pre;
        if (hist.empty()) {
            pre.push_back(m.cfg().bos);
            if (!system.empty()) s += "<|im_start|>system\n" + system + "<|im_end|>\n";
        } else {
            // the previous assistant turn ended with <|im_end|> (or was cut off)
            if (!is_stop(hist.back())) s += "<|im_end|>";
            s += "\n";
        }
        s += "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
        s += think ? "<think>\n" : "<think>\n\n</think>\n\n";
        std::vector<int> t = tk.encode(s);
        pre.insert(pre.end(), t.begin(), t.end());
        return pre;
    }

    void report() {
        fprintf(stderr, "\n[prefill %d tok in %.2fs = %.1f tok/s | decode %d tok in %.2fs = %.2f tok/s | peak RSS %s]\n",
                n_prefill, t_prefill, n_prefill / std::max(1e-9, t_prefill), n_decode, t_decode,
                n_decode / std::max(1e-9, t_decode), human_bytes(peak_rss_bytes()).c_str());
        if (!stats) return;
        const ExpertStats& s = m.store().stats;
        const RunStats& r = m.run_stats();
        const double req = std::max<double>(1, s.requests);
        fprintf(stderr, "[experts %s: %llu requests | hit %.1f%% | prefetch-hit %.1f%% | late %.1f%% | miss %.1f%% | "
                        "read %s (%s/token) | I/O stall %.2fs]\n",
                m.store().name(), (unsigned long long)s.requests, 100 * s.hits / req, 100 * s.prefetch_hits / req,
                100 * s.late / req, 100 * s.misses / req, human_bytes((double)s.bytes_read).c_str(),
                human_bytes((double)s.bytes_read / std::max(1.0, s.requests / (double)(m.cfg().topk * std::max<size_t>(1, m.moe_layers())))).c_str(), s.wait_s);
        if (r.predicted)
            fprintf(stderr, "[router lookahead recall %.1f%% (%llu/%llu) | prefetches %llu, evicted unused %llu, throttled %llu]\n",
                    100.0 * r.predicted_correct / r.predicted, (unsigned long long)r.predicted_correct,
                    (unsigned long long)r.predicted, (unsigned long long)s.prefetch_loads,
                    (unsigned long long)s.wasted_prefetch, (unsigned long long)r.prefetch_skipped);
        fprintf(stderr, "[time: attention %.2fs, moe %.2fs, dense %.2fs, lm_head %.2fs]\n", r.t_attn, r.t_moe, r.t_dense,
                r.t_head);
    }
};

// elserv probe: detect the hardware, time the kernels on this model's shapes, save the profile.
static int run_probe(int argc, char** argv) {
    std::string model;
    bool quick = false, json = false;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model = argv[++i];
        else if (a == "--quick") quick = true;
        else if (a == "--json") json = true;
        else die("probe: unknown option %s", a.c_str());
    }
    fprintf(stderr, "probing this machine%s...\n", quick ? " (quick)" : "");
    MachineProfile m = detect_machine();
    measure_machine(m, Model::probe_workload(), model, quick);
    const std::string js = m.to_json();
    const std::string path = cache_dir() + "/profile-" + m.fingerprint() + ".json";
    std::ofstream(path, std::ios::binary) << js;
    if (json) fputs(js.c_str(), stdout);
    else fprintf(stdout, "%s", m.summary().c_str());
    fprintf(stderr, "profile saved to %s\n", path.c_str());
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "probe") return run_probe(argc, argv);
    Options opt;
    std::string model, tokens_s, dump, prompt, system, tok_path;
    bool decode = false, raw = false, interactive = false, stats = false, no_think = false, hide_think = false;
    int n_predict = 512, bench = 0, top_k = 0;
    float temp = 1.0f, top_p = 0.95f, rep = 1.0f;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) die("%s needs a value", a.c_str());
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { fputs(kUsage, stdout); return 0; }
        else if (a == "-m" || a == "--model") model = next();
        else if (a == "-p" || a == "--prompt") prompt = next();
        else if (a == "-f" || a == "--file") prompt = read_file(next());
        else if (a == "-s" || a == "--system") system = next();
        else if (a == "-i" || a == "--interactive") interactive = true;
        else if (a == "--raw") raw = true;
        else if (a == "--bench") bench = atoi(next());
        else if (a == "-n" || a == "--n-predict") n_predict = atoi(next());
        else if (a == "--temp") temp = (float)atof(next());
        else if (a == "--top-p") top_p = (float)atof(next());
        else if (a == "--top-k") top_k = atoi(next());
        else if (a == "--repeat-penalty") rep = (float)atof(next());
        else if (a == "--seed") seed = strtoull(next(), nullptr, 10);
        else if (a == "--no-think") no_think = true;
        else if (a == "--hide-think") hide_think = true;
        else if (a == "--stats") stats = true;
        else if (a == "--tokenizer") tok_path = next();
        else if (a == "--tokens") tokens_s = next();
        else if (a == "--dump-logits") dump = next();
        else if (a == "--decode") decode = true;
        else if (a == "--mode") opt.mode = next();
        else if (a == "--mem") opt.mem_budget = parse_bytes(next());
        else if (a == "-t" || a == "--threads") opt.threads = atoi(next());
        else if (a == "--io-threads") opt.io_threads = atoi(next());
        else if (a == "--ctx") opt.ctx = atoi(next());
        else if (a == "--kv-f32") opt.kv_f32 = true;
        else if (a == "--chunk") opt.prefill_chunk = atoi(next());
        else if (a == "--prefetch-depth") opt.prefetch_depth = atoi(next());
        else if (a == "--prefetch-extra") opt.prefetch_extra = atoi(next());
        else if (a == "--no-direct") opt.direct_io = false;
        else if (a == "--trace-experts") opt.trace_path = next();
        else die("unknown option %s (see --help)", a.c_str());
    }
    if (model.empty()) { fputs(kUsage, stderr); return 2; }

    double t0 = now_s();
    Model m(model, opt);
    fprintf(stderr, "%s\n", m.describe().c_str());
    m.print_memory();
    fprintf(stderr, "loaded in %.2fs\n", now_s() - t0);

    // ---- test hook: raw token ids in, logits out
    if (!tokens_s.empty()) {
        std::vector<int> toks;
        for (size_t p = 0; p < tokens_s.size();) {
            size_t q = tokens_s.find(',', p);
            if (q == std::string::npos) q = tokens_s.size();
            toks.push_back(atoi(tokens_s.substr(p, q - p).c_str()));
            p = q + 1;
        }
        const int V = m.cfg().vocab, n = (int)toks.size();
        std::vector<float> logits((size_t)n * V);
        if (decode) for (int i = 0; i < n; i++) m.forward(&toks[i], 1, i, &logits[(size_t)i * V]);
        else m.forward(toks.data(), n, 0, logits.data(), true);
        if (!dump.empty()) {
            FILE* f = fopen(dump.c_str(), "wb");
            if (!f) die("cannot write %s", dump.c_str());
            fwrite(logits.data(), 4, logits.size(), f);
            fclose(f);
        }
        return 0;
    }

    Tokenizer tk;
    std::string tj = tok_path.empty() ? m.blob("tokenizer.json") : read_file(tok_path);
    if (tj.empty()) die("no tokenizer: this .mc5 has none embedded; pass --tokenizer tokenizer.json");
    tk.load_json(tj);

    Session S(m, tk);
    S.smp.temp = temp; S.smp.top_p = top_p; S.smp.top_k = top_k; S.smp.rep_penalty = rep;
    S.smp.seed(seed);
    S.think = !no_think; S.hide_think = hide_think; S.stats = stats; S.n_predict = n_predict;

    if (bench > 0) {
        // Fixed workload: a short chat prompt, then exactly `bench` decode steps (no stop).
        S.stops.clear();
        S.n_predict = bench;
        S.feed(S.turn_tokens("", prompt.empty() ? "Explain how a mixture-of-experts language model works." : prompt));
        m.reset_stats();  // expert/prefetch stats below are decode-only
        S.generate(false);
        S.stats = true;
        S.report();
        return 0;
    }
    if (raw) {
        std::vector<int> t{m.cfg().bos};
        auto e = tk.encode(prompt);
        t.insert(t.end(), e.begin(), e.end());
        S.think = false;
        S.feed(t);
        printf("%s", prompt.c_str());
        S.generate(true);
        S.report();
        return 0;
    }
    if (!interactive) {
        if (prompt.empty()) die("give a prompt with -p, or use -i for chat");
        S.feed(S.turn_tokens(system, prompt));
        if (S.think && !hide_think) printf("<think>\n");
        S.generate(true);
        S.report();
        return 0;
    }
    fprintf(stderr, "chat: /reset, /think on|off, /stats, /exit\n");
    std::string line;
    while (true) {
        printf("\n> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/reset") { S.hist.clear(); printf("[history cleared]\n"); continue; }
        if (line == "/think on") { S.think = true; continue; }
        if (line == "/think off") { S.think = false; continue; }
        if (line == "/stats") { bool s = S.stats; S.stats = true; S.report(); S.stats = s; continue; }
        if (line.empty()) continue;
        S.feed(S.turn_tokens(S.hist.empty() ? system : "", line));
        if (S.think && !hide_think) printf("<think>\n");
        S.generate(true);
    }
    S.report();
    return 0;
}
