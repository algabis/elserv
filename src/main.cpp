// main.cpp - elserv CLI (current adapter: MiniCPM5-MoE, packed as one .mc5 file).
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <sstream>
#include "diag.h"
#include "gpu.h"
#include "model.h"
#include "plan.h"
#include "platform.h"
#include "probe.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace elserv;

static const char* kUsage = R"(usage: elserv -m MODEL.mc5 [options]
       elserv plan -m MODEL.mc5 [--retune] [--no-tune] [--json]   show (and tune) the settings
       elserv probe [-m MODEL.mc5] [--quick] [--json]   scan and time this machine

No flags are needed: the first run on a machine measures it and tunes for a few seconds,
then every run plans memory, context and threads from what is free at that moment.
The memory and speed options below override single choices of that plan.

modes (default: one chat turn with -p):
  -p, --prompt TEXT     user message (chat) or raw text (--raw)
  -f, --file PATH       read the prompt from a file
  -i, --interactive     multi-turn chat REPL (/reset /think on|off /stats /exit)
  --raw                 plain text completion, no chat template
  --bench N             generate N tokens from a fixed prompt and report speed

generation:
  -n, --n-predict N     max new tokens (default 512)
  --temp F              temperature, 0 = greedy (default 1.0, the model's default)
  --ignore-eos          keep generating past end-of-text (fixed-length benchmarks)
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
  --ctx N               context length / KV cache size (default: planned)
  -t, --threads N       decode threads (default: planned)
  --threads-prefill N   prefill threads (default: planned)
  --no-plan             skip planning: defaults are all threads, mmap, context 4096
  --io-threads N        expert read threads in stream mode (default 4)
  --prefetch-depth N    router lookahead layers (default 1, 0 = off)
  --prefetch-extra N    extra speculative experts per layer (default 4)
  --chunk N             prefill batch size (default 64)
  --no-direct           do not bypass the OS page cache for expert reads
  --kv-f32              f32 KV cache (default f16)
  --trace-experts FILE  record routed experts per decode step (for tools/sim_cache.py)

gpu (used automatically when the build has a backend and a device is present):
  --gpu auto|off        off: CPU only
  --gpu-experts N       routed experts to keep in VRAM (default: as many as fit)
  --gpu-cache MODE      adaptive (default: VRAM experts follow the router) or fixed
  --gpu-reserve SIZE    VRAM to leave free (default 512M)
  --gpu-profile         time every GPU kernel on the device (shown by --stats, in --diag-json)

diagnostics:
  --stats               per-op time, bytes and GB/s for prefill and decode, thread-pool
                        straggler wait, expert store, memory snapshots
  --diag-json FILE      the same as JSON (tools/bench stores it with every run)
  --trace FILE          timeline of every op (open in ui.perfetto.dev or chrome://tracing)
  --log LIST            component logs: load,plan,mem,store or all (also ELSERV_LOG=...)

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
    // Time to first token: from the first feed() of a request to the first sampled token.
    double t_request = -1, ttft = -1, load_s = 0;
    std::string diag_json;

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
        if (t_request < 0) t_request = t0;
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
            if (i == 0 && t_request >= 0 && ttft < 0) {
                ttft = now_s() - t_request;
                diag::snapshot("first token");
            }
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
            if (m.cfg().bos >= 0) pre.push_back(m.cfg().bos);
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
        fprintf(stderr, "\n[prefill %d tok in %.2fs = %.1f tok/s | ttft %.0f ms | decode %d tok in %.2fs = %.2f tok/s | peak RSS %s]\n",
                n_prefill, t_prefill, n_prefill / std::max(1e-9, t_prefill), ttft * 1e3, n_decode, t_decode,
                n_decode / std::max(1e-9, t_decode), human_bytes(peak_rss_bytes()).c_str());
        // One machine-readable line for tools/bench (the fields every engine is measured on).
        fprintf(stderr,
                "[metrics] {\"load_s\": %.4f, \"prefill_tokens\": %d, \"prefill_s\": %.4f, \"ttft_s\": %.4f, "
                "\"decode_tokens\": %d, \"decode_s\": %.4f, \"peak_rss\": %.0f, \"threads_decode\": %d, "
                "\"threads_prefill\": %d, \"ctx\": %d}\n",
                load_s, n_prefill, t_prefill, ttft, n_decode, t_decode, peak_rss_bytes(), m.threads_decode(),
                m.threads_prefill(), m.ctx());
        diag::snapshot("report");
        diag::gauge("run.load_s", load_s);
        diag::gauge("run.ttft_s", ttft);
        diag::gauge("run.prefill_tps", n_prefill / std::max(1e-9, t_prefill));
        diag::gauge("run.decode_tps", n_decode / std::max(1e-9, t_decode));
        m.publish_diag();
        if (!diag_json.empty()) {
            FILE* f = fopen(diag_json.c_str(), "wb");
            if (!f) die("cannot write %s", diag_json.c_str());
            fputs(diag::report_json().c_str(), f);
            fputs("\n", f);
            fclose(f);
        }
        diag::write_trace();
        if (!stats) return;
        fputs(diag::report_text().c_str(), stderr);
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

static std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

// Live detection (free RAM and VRAM change between runs) plus the machine's measurements,
// taken once and cached.
static MachineProfile machine_profile(const std::string& model, bool verbose) {
    MachineProfile m = detect_machine();
    if (!merge_measurements(m, slurp(profile_path(m.fingerprint())))) {
        if (verbose) fprintf(stderr, "first run on this machine: measuring memory and kernels (a few seconds)...\n");
        measure_machine(m, Model::probe_workload(), model, true);
        std::ofstream(profile_path(m.fingerprint()), std::ios::binary) << m.to_json();
    }
    return m;
}

// What decides, per prefill step, whether experts missing from VRAM are copied to the GPU or
// run on the CPU (gpu_cache.h): this machine's measured link, RAM and kernel rates.
static StreamRates stream_rates(const MachineProfile& m, const std::string& expert_dtype) {
    StreamRates r;
    if (m.primary_gpu >= 0) r.h2d_bps = m.gpus[m.primary_gpu].h2d_gbs * 1e9;
    for (double g : m.ram_gbs) r.ram_bps = std::max(r.ram_bps, g * 1e9);
    for (const KernelPoint& k : m.kernels)
        if (dtype_name(k.dtype) == expert_dtype) r.cpu_macs = std::max(r.cpu_macs, k.gmacs * 1e9);
    return r;
}

static void describe_tuned_threads(Plan& p) {
    for (auto& r : p.reasons)
        if (r.rfind("decode on", 0) == 0) {
            char b[160];
            snprintf(b, sizeof b, "decode on %d threads, prefill on %d (fastest measured; fewer threads win ties within 3%%)",
                     p.threads_decode, p.threads_prefill);
            r = b;
        }
}

// Plan from live state; reuse thread counts tuned earlier for this machine and file.
static Plan plan_for(const MachineProfile& mp, const Footprint& fp, bool retune) {
    Plan p = make_plan(mp, fp);
    Plan saved;
    if (!retune && saved.from_json(slurp(plan_path(p.fingerprint, p.model_id))) && saved.tuned) {
        p.threads_decode = saved.threads_decode;
        p.threads_prefill = saved.threads_prefill;
        p.tune_decode = saved.tune_decode;
        p.tune_prefill = saved.tune_prefill;
        p.tuned = true;
        describe_tuned_threads(p);
    }
    return p;
}

static int argmax(const std::vector<float>& v) {
    return (int)(std::max_element(v.begin(), v.end()) - v.begin());
}

// Time the real model at each candidate thread count. Two interleaved rounds, best of each,
// after a warm-up that pulls the experts into memory. Fewer threads win ties within 3%:
// same speed, more cores left for the user.
static void tune(Model& m, const Tokenizer& tk, Plan& p, bool verbose) {
    if (verbose) fprintf(stderr, "tuning threads on the real model (one time, ~15 s)...\n");
    std::vector<int> toks;
    if (m.cfg().bos >= 0) toks.push_back(m.cfg().bos);
    auto e = tk.encode("The quick brown fox jumps over the lazy dog while a mixture of experts decides "
                       "which small networks should read each token, and the cache keeps the busy ones close.");
    toks.insert(toks.end(), e.begin(), e.end());
    const int n = std::min<int>((int)toks.size(), 48);
    toks.resize(n);
    std::vector<float> logits(m.cfg().vocab);
    const int tp0 = p.threads_prefill, td0 = p.threads_decode;
    auto prefill = [&](int th) {
        m.set_threads(td0, th);
        double t0 = now_s();
        m.forward(toks.data(), n, 0, logits.data());
        return n / (now_s() - t0);
    };
    auto decode = [&](int th, int steps) {
        // From a fresh prefill each time: models with a recurrent state cannot rewind.
        m.set_threads(td0, tp0);
        m.forward(toks.data(), n, 0, logits.data());
        m.set_threads(th, tp0);
        int tok = argmax(logits), pos = n;
        double t0 = 0;
        for (int i = 0; i < 4 + steps; i++) {
            if (i == 4) t0 = now_s();
            std::vector<float> lg(m.cfg().vocab);
            m.forward(&tok, 1, pos++, lg.data());
            tok = argmax(lg);
        }
        return steps / (now_s() - t0);
    };
    prefill(tp0);
    decode(td0, 24);  // warm-up
    std::vector<double> bd(p.cand_decode.size(), 0), bp(p.cand_prefill.size(), 0);
    for (int round = 0; round < 2; round++) {
        for (size_t i = 0; i < p.cand_prefill.size(); i++) bp[i] = std::max(bp[i], prefill(p.cand_prefill[i]));
        for (size_t i = 0; i < p.cand_decode.size(); i++) bd[i] = std::max(bd[i], decode(p.cand_decode[i], 16));
    }
    auto pick = [](const std::vector<int>& c, const std::vector<double>& v) {
        const double best = *std::max_element(v.begin(), v.end());
        for (size_t i = 0; i < c.size(); i++)
            if (v[i] >= 0.97 * best) return c[i];  // candidates are sorted ascending
        return c.back();
    };
    p.tune_decode.clear();
    p.tune_prefill.clear();
    for (size_t i = 0; i < bd.size(); i++) p.tune_decode.push_back({p.cand_decode[i], bd[i]});
    for (size_t i = 0; i < bp.size(); i++) p.tune_prefill.push_back({p.cand_prefill[i], bp[i]});
    p.threads_decode = pick(p.cand_decode, bd);
    p.threads_prefill = pick(p.cand_prefill, bp);
    p.tuned = true;
    describe_tuned_threads(p);
    m.set_threads(p.threads_decode, p.threads_prefill);
    std::ofstream(plan_path(p.fingerprint, p.model_id), std::ios::binary) << p.to_json();
}

static void apply_plan(const Plan& p, Options& opt, bool user_threads, bool user_tp, bool user_mode, bool user_mem,
                       bool user_ctx) {
    if (!user_mode && !user_mem) {
        opt.mode = p.mode;
        opt.mem_budget = p.mem_budget;
    }
    if (!user_ctx) opt.ctx = p.ctx;
    // Size the pool for every candidate so tuning can try them all without reloading.
    int pool = std::max(p.threads_decode, p.threads_prefill);
    for (int c : p.cand_decode) pool = std::max(pool, c);
    for (int c : p.cand_prefill) pool = std::max(pool, c);
    if (!user_threads) opt.threads = p.tuned ? p.threads_decode : pool;
    if (!user_tp) opt.threads_prefill = p.tuned ? p.threads_prefill : pool;
    opt.prefetch_depth = opt.prefetch_depth < 0 ? p.prefetch_depth : opt.prefetch_depth;
}

// elserv plan: show the plan for this machine and file, tune it if needed, save it.
static int run_plan(int argc, char** argv) {
    std::string model;
    bool retune = false, no_tune = false, json = false;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model = argv[++i];
        else if (a == "--retune") retune = true;
        else if (a == "--no-tune") no_tune = true;
        else if (a == "--json") json = true;
        else die("plan: unknown option %s", a.c_str());
    }
    if (model.empty()) die("plan: give the model with -m");
    const Footprint fp = Model::footprint(model);
    MachineProfile mp = machine_profile(model, true);
    Plan p = plan_for(mp, fp, retune);
    if (!p.tuned && !no_tune) {
        Options opt;
        apply_plan(p, opt, false, false, false, false, false);
        opt.verbose = false;
        Model m(model, opt);
        Tokenizer tk;
        const std::string tj = m.blob("tokenizer.json");
        if (tj.empty()) die("plan: this .mc5 has no tokenizer embedded");
        tk.load_json(tj);
        tune(m, tk, p, true);
    }
    if (json) fputs(p.to_json().c_str(), stdout);
    else fputs(p.summary().c_str(), stdout);
    return 0;
}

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
    // Before anything is timed: a throttled process measures (and runs) up to 5x slower.
    const bool full_speed = prefer_performance_process() && prefer_performance_thread();
    diag::note("power_throttling", full_speed ? "opted out" : "could not opt out");
    if (!full_speed) diag::log("plan", "the OS refused to exempt elserv from power throttling");
    if (argc > 1 && std::string(argv[1]) == "probe") return run_probe(argc, argv);
    if (argc > 1 && std::string(argv[1]) == "plan") return run_plan(argc, argv);
    Options opt;
    opt.prefetch_depth = -1;  // -1: planned
    bool user_threads = false, user_tp = false, user_mode = false, user_mem = false, user_ctx = false, no_plan = false;
    std::string model, tokens_s, dump, prompt, system, tok_path;
    bool decode = false, raw = false, interactive = false, stats = false, no_think = false, hide_think = false;
    bool ignore_eos = false, gpu_profile = false;
    std::string diag_json;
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
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--hide-think") hide_think = true;
        else if (a == "--stats") stats = true;
        else if (a == "--diag-json") diag_json = next();
        else if (a == "--trace") diag::enable_trace(next());
        else if (a == "--log") diag::enable_log(next());
        else if (a == "--tokenizer") tok_path = next();
        else if (a == "--tokens") tokens_s = next();
        else if (a == "--dump-logits") dump = next();
        else if (a == "--decode") decode = true;
        else if (a == "--mode") { opt.mode = next(); user_mode = true; }
        else if (a == "--mem") { opt.mem_budget = parse_bytes(next()); user_mem = true; }
        else if (a == "-t" || a == "--threads") { opt.threads = atoi(next()); user_threads = true; }
        else if (a == "--threads-prefill") { opt.threads_prefill = atoi(next()); user_tp = true; }
        else if (a == "--no-plan") no_plan = true;
        else if (a == "--io-threads") opt.io_threads = atoi(next());
        else if (a == "--ctx") { opt.ctx = atoi(next()); user_ctx = true; }
        else if (a == "--kv-f32") opt.kv_f32 = true;
        else if (a == "--chunk") opt.prefill_chunk = atoi(next());
        else if (a == "--prefetch-depth") opt.prefetch_depth = atoi(next());
        else if (a == "--prefetch-extra") opt.prefetch_extra = atoi(next());
        else if (a == "--no-direct") opt.direct_io = false;
        else if (a == "--trace-experts") opt.trace_path = next();
        else if (a == "--gpu") opt.gpu = next();
        else if (a == "--gpu-experts") opt.gpu_experts = atoi(next());
        else if (a == "--gpu-cache") opt.gpu_adaptive = std::string(next()) != "fixed";
        else if (a == "--gpu-reserve") opt.gpu_reserve = parse_bytes(next());
        else if (a == "--gpu-profile") gpu_profile = true;
        else die("unknown option %s (see --help)", a.c_str());
    }
    if (model.empty()) { fputs(kUsage, stderr); return 2; }

    // Plan unless told not to. The --tokens test hook never plans: tests pin their settings.
    Plan plan;
    const bool planning = !no_plan && tokens_s.empty();
    if (planning) {
        const Footprint fp = Model::footprint(model);
        const MachineProfile mp = machine_profile(model, true);
        plan = plan_for(mp, fp, false);
        apply_plan(plan, opt, user_threads, user_tp, user_mode, user_mem, user_ctx);
        opt.stream_rates = stream_rates(mp, fp.expert_dtype);
        diag::log("plan", "%s", plan.to_json().c_str());
    }
    diag::snapshot("start");
    if (opt.prefetch_depth < 0) opt.prefetch_depth = 1;

    double t0 = now_s();
    Model m(model, opt);
    const double load_s = now_s() - t0;
    gpu::profile(gpu_profile);
    fprintf(stderr, "%s\n", m.describe().c_str());
    m.print_memory();
    fprintf(stderr, "loaded in %.2fs\n", load_s);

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
    if (planning) {
        if (!plan.tuned && !(user_threads && user_tp)) {
            tune(m, tk, plan, true);
            if (user_threads) m.set_threads(opt.threads, plan.threads_prefill);
            if (user_tp) m.set_threads(plan.threads_decode, opt.threads_prefill);
        }
        plan.backend = m.on_gpu() ? gpu::api() : "cpu";
        fputs(plan.summary().c_str(), stderr);
        diag::note("plan.mode", plan.mode);
    }
    diag::reset();  // tuning passes are not part of the request

    Session S(m, tk);
    S.smp.temp = temp; S.smp.top_p = top_p; S.smp.top_k = top_k; S.smp.rep_penalty = rep;
    S.smp.seed(seed);
    S.think = !no_think; S.hide_think = hide_think; S.stats = stats; S.n_predict = n_predict;
    S.load_s = load_s;
    S.diag_json = diag_json;
    if (ignore_eos) S.stops.clear();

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
        std::vector<int> t;
        if (m.cfg().bos >= 0) t.push_back(m.cfg().bos);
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
