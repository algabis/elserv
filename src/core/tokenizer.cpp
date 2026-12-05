// tokenizer.cpp - see tokenizer.h
#include "tokenizer.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include "json.h"
#include "unicode_tables.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#pragma comment(lib, "normaliz.lib")
#endif

namespace elserv {

static bool in_table(const uint32_t (*t)[2], int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (cp < t[m][0]) hi = m - 1;
        else if (cp > t[m][1]) lo = m + 1;
        else return true;
    }
    return false;
}
static bool is_L(uint32_t c) {
    if (c < 128) return (c | 32) >= 'a' && (c | 32) <= 'z';
    return in_table(uni::kLetter, uni::kLetterN, c);
}
static bool is_N(uint32_t c) {
    if (c < 128) return c >= '0' && c <= '9';
    return in_table(uni::kNumber, uni::kNumberN, c);
}
static bool is_M(uint32_t c) { return c >= 0x300 && in_table(uni::kMark, uni::kMarkN, c); }
static bool is_WS(uint32_t c) {  // Unicode White_Space, as Oniguruma's \s
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static bool is_CRLF(uint32_t c) { return c == '\r' || c == '\n'; }

struct CP { uint32_t c; uint32_t off; };

static std::vector<CP> utf8_cps(const std::string& s) {
    std::vector<CP> out;
    const unsigned char* p = (const unsigned char*)s.data();
    size_t n = s.size(), i = 0;
    while (i < n) {
        uint32_t c = p[i];
        int len = 1;
        if (c >= 0xF0 && c < 0xF8 && i + 3 < n && (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 &&
            (p[i + 3] & 0xC0) == 0x80) {
            c = ((c & 7) << 18) | ((p[i + 1] & 63) << 12) | ((p[i + 2] & 63) << 6) | (p[i + 3] & 63);
            len = 4;
        } else if (c >= 0xE0 && i + 2 < n && (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80) {
            c = ((c & 15) << 12) | ((p[i + 1] & 63) << 6) | (p[i + 2] & 63);
            len = 3;
        } else if (c >= 0xC0 && i + 1 < n && (p[i + 1] & 0xC0) == 0x80) {
            c = ((c & 31) << 6) | (p[i + 1] & 63);
            len = 2;
        }
        if (len == 1 && c >= 0x80) c = 0xFFFD;  // stray byte: a non-letter, non-number symbol
        out.push_back({c, (uint32_t)i});
        i += len;
    }
    return out;
}

static void put_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
    else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63));
    } else {
        out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 63));
        out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63));
    }
}

// GPT-2 bytes_to_unicode
static void byte_map(uint32_t fwd[256]) {
    bool used[256] = {};
    for (int b = '!'; b <= '~'; b++) { fwd[b] = b; used[b] = true; }
    for (int b = 0xA1; b <= 0xAC; b++) { fwd[b] = b; used[b] = true; }
    for (int b = 0xAE; b <= 0xFF; b++) { fwd[b] = b; used[b] = true; }
    int n = 0;
    for (int b = 0; b < 256; b++) if (!used[b]) fwd[b] = 256 + n++;
}

static const char* kDigitPat = "\\p{N}{1,3}";
static const char* kMainPat =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char* kQwenPat =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|\\s+";

static std::string nfc(const std::string& s) {
    bool simple = true;  // nothing at or above U+0300: already NFC
    for (unsigned char b : s)
        if (b >= 0xCC) { simple = false; break; }  // lead bytes of U+0300 and up
    if (simple) return s;
#ifdef _WIN32
    const int wn = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(wn, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], wn);
    int n = NormalizeString(NormalizationC, w.data(), wn, nullptr, 0);
    if (n <= 0) return s;
    std::wstring o(n, 0);
    n = NormalizeString(NormalizationC, w.data(), wn, &o[0], n);
    if (n <= 0) return s;
    o.resize(n);
    const int bn = WideCharToMultiByte(CP_UTF8, 0, o.data(), n, nullptr, 0, nullptr, nullptr);
    std::string r(bn, 0);
    WideCharToMultiByte(CP_UTF8, 0, o.data(), n, &r[0], bn, nullptr, nullptr);
    return r;
#else
    static bool warned = false;
    if (!warned) {
        warned = true;
        fprintf(stderr, "tokenizer: NFC normalisation is not implemented on this platform; non-NFC input may "
                        "tokenize differently from Hugging Face\n");
    }
    return s;
#endif
}

void Tokenizer::load_json(const std::string& text) {
    Json j = Json::parse(text.data(), text.size());
    const Json& model = j["model"];
    if (model["type"].str() != "BPE") die("tokenizer: only BPE models are supported");
    if (const Json* im = model.get("ignore_merges")) ignore_merges_ = im->type == Json::Bool && im->b;

    // Validate the pre-tokenizer: exactly the sequence this file implements.
    const Json& pt = j["pre_tokenizer"];
    auto pat = [](const Json& x) -> std::string {
        const Json* p = x.get("pattern");
        if (!p) return "";
        const Json* r = p->get("Regex");
        if (!r) r = p->get("String");
        return r ? r->str() : "";
    };
    const Json* norm = j.get("normalizer");
    const std::string ntype = norm && norm->type == Json::Obj ? (*norm)["type"].str() : "";
    bool ok = pt.type == Json::Obj && pt["type"].str() == "Sequence";
    if (ok && pt["pretokenizers"].size() == 3) {  // MiniCPM5
        const Json& s = pt["pretokenizers"];
        ok = ntype.empty() && s[0]["type"].str() == "Split" && pat(s[0]) == kDigitPat &&
             s[0]["behavior"].str() == "Isolated" && s[1]["type"].str() == "Split" && pat(s[1]) == kMainPat &&
             s[1]["behavior"].str() == "Isolated" && s[2]["type"].str() == "ByteLevel" &&
             !s[2]["add_prefix_space"].boolean();
        pre_ = Pre::MiniCPM5;
    } else if (ok && pt["pretokenizers"].size() == 2) {  // Qwen3.5 / 3.6
        const Json& s = pt["pretokenizers"];
        ok = (ntype.empty() || ntype == "NFC") && s[0]["type"].str() == "Split" && pat(s[0]) == kQwenPat &&
             s[0]["behavior"].str() == "Isolated" && s[1]["type"].str() == "ByteLevel" &&
             !s[1]["add_prefix_space"].boolean();
        pre_ = Pre::Qwen35;
        nfc_ = ntype == "NFC";
    } else ok = false;
    if (!ok && !getenv("ELSERV_TOKENIZER_UNCHECKED"))
        die("tokenizer: pre_tokenizer or normalizer is not one this build knows (MiniCPM5, Qwen3.5); refusing "
            "to tokenize it approximately (set ELSERV_TOKENIZER_UNCHECKED=1 to override)");

    const Json& vocab = model["vocab"];
    int maxid = -1;
    for (auto& kv : vocab.o) maxid = std::max(maxid, (int)kv.second.i64());
    for (auto& a : j["added_tokens"].a) maxid = std::max(maxid, (int)a["id"].i64());
    id_to_tok_.assign(maxid + 1, "");
    id_to_bytes_.assign(maxid + 1, "");
    special_.assign(maxid + 1, 0);

    uint32_t fwd[256];
    byte_map(fwd);
    int rev[512];
    for (int i = 0; i < 512; i++) rev[i] = -1;
    for (int b = 0; b < 256; b++) rev[fwd[b]] = b;

    for (auto& kv : vocab.o) {
        int id = (int)kv.second.i64();
        tok_to_id_[kv.first] = id;
        id_to_tok_[id] = kv.first;
        std::string bytes;
        for (const CP& c : utf8_cps(kv.first)) {
            if (c.c < 512 && rev[c.c] >= 0) bytes += (char)rev[c.c];
            else put_utf8(bytes, c.c);  // not byte-level (should not happen)
        }
        id_to_bytes_[id] = bytes;
    }
    for (int b = 0; b < 256; b++) {
        std::string s;
        put_utf8(s, fwd[b]);
        auto it = tok_to_id_.find(s);
        byte_id_[b] = it == tok_to_id_.end() ? -1 : it->second;
    }
    int rank = 0;
    for (auto& m : model["merges"].a) {
        std::string a, b;
        if (m.type == Json::Str) {
            size_t sp = m.s.find(' ');
            if (sp == std::string::npos) die("tokenizer: bad merge '%s'", m.s.c_str());
            a = m.s.substr(0, sp);
            b = m.s.substr(sp + 1);
        } else {
            a = m[0].str();
            b = m[1].str();
        }
        auto ia = tok_to_id_.find(a), ib = tok_to_id_.find(b), im = tok_to_id_.find(a + b);
        if (ia == tok_to_id_.end() || ib == tok_to_id_.end() || im == tok_to_id_.end()) { rank++; continue; }
        uint64_t key = ((uint64_t)(uint32_t)ia->second << 32) | (uint32_t)ib->second;
        if (!merges_.count(key)) merges_[key] = {rank, im->second};
        rank++;
    }
    for (auto& a : j["added_tokens"].a) {
        Added t{a["content"].str(), (int)a["id"].i64(), a["special"].boolean()};
        added_.push_back(t);
        id_to_tok_[t.id] = t.content;
        id_to_bytes_[t.id] = t.content;
        special_[t.id] = t.special;
        tok_to_id_[t.content] = t.id;
    }
    std::sort(added_.begin(), added_.end(), [](const Added& x, const Added& y) {
        return x.content.size() > y.content.size();
    });
}

std::string Tokenizer::normalize(const std::string& text) const { return nfc_ ? nfc(text) : text; }

int Tokenizer::id_of(const std::string& tok) const {
    auto it = tok_to_id_.find(tok);
    return it == tok_to_id_.end() ? -1 : it->second;
}
bool Tokenizer::is_special(int id) const { return id >= 0 && id < (int)special_.size() && special_[id]; }
std::string Tokenizer::decode(int id) const {
    if (id < 0 || id >= (int)id_to_bytes_.size()) return "";
    return id_to_bytes_[id];
}

// Stage 2 match at position i of cps[0..n): returns the end index.
static size_t match_main(const std::vector<CP>& c, size_t i, size_t n) {
    const uint32_t ch = c[i].c;
    // 's 't 're 've 'm 'll 'd   (case-insensitive; U+017F folds to s)
    if (ch == '\'' && i + 1 < n) {
        uint32_t a = c[i + 1].c;
        uint32_t la = a < 128 ? (a | 32) : a;
        if (la == 's' || la == 't' || la == 'm' || la == 'd' || a == 0x17F) return i + 2;
        if (i + 2 < n) {
            uint32_t b = c[i + 2].c, lb = b < 128 ? (b | 32) : b;
            if ((la == 'r' && lb == 'e') || (la == 'v' && lb == 'e') || (la == 'l' && lb == 'l')) return i + 3;
        }
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    {
        size_t j = i;
        if (!is_L(ch) && !is_N(ch) && !is_CRLF(ch) && i + 1 < n && is_L(c[i + 1].c)) j = i + 1;
        if (is_L(c[j].c)) {
            while (j < n && is_L(c[j].c)) j++;
            return j;
        }
    }
    // \p{N}+
    if (is_N(ch)) {
        size_t j = i;
        while (j < n && is_N(c[j].c)) j++;
        return j;
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    auto sym = [&](uint32_t x) { return !is_WS(x) && !is_L(x) && !is_N(x); };
    {
        size_t j = i;
        if (ch == ' ' && i + 1 < n && sym(c[i + 1].c)) j = i + 1;
        if (sym(c[j].c)) {
            while (j < n && sym(c[j].c)) j++;
            while (j < n && is_CRLF(c[j].c)) j++;
            return j;
        }
    }
    // whitespace alternatives
    size_t w = i;
    while (w < n && is_WS(c[w].c)) w++;
    if (w > i) {
        // \s*[\r\n]+  -> up to and including the last CR/LF in the run
        for (size_t m = w; m > i; m--)
            if (is_CRLF(c[m - 1].c)) return m;
        // \s+(?!\S)
        if (w == n) return w;
        if (w - 1 > i) return w - 1;
        // \s+
        return w;
    }
    return i + 1;  // unreachable for well-formed input; never stall
}

// Qwen3.5's pattern: as match_main, with marks counted with letters and digits one at a time.
static size_t match_qwen(const std::vector<CP>& c, size_t i, size_t n) {
    const uint32_t ch = c[i].c;
    if (ch == '\'' && i + 1 < n) {
        uint32_t a = c[i + 1].c;
        uint32_t la = a < 128 ? (a | 32) : a;
        if (la == 's' || la == 't' || la == 'm' || la == 'd' || a == 0x17F) return i + 2;
        if (i + 2 < n) {
            uint32_t b = c[i + 2].c, lb = b < 128 ? (b | 32) : b;
            if ((la == 'r' && lb == 'e') || (la == 'v' && lb == 'e') || (la == 'l' && lb == 'l')) return i + 3;
        }
    }
    auto LM = [](uint32_t x) { return is_L(x) || is_M(x); };
    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
        size_t j = i;
        if (!is_L(ch) && !is_N(ch) && !is_CRLF(ch) && i + 1 < n && LM(c[i + 1].c)) j = i + 1;
        if (LM(c[j].c)) {
            while (j < n && LM(c[j].c)) j++;
            return j;
        }
    }
    if (is_N(ch)) return i + 1;  // \p{N}
    // ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
    auto sym = [&](uint32_t x) { return !is_WS(x) && !LM(x) && !is_N(x); };
    {
        size_t j = i;
        if (ch == ' ' && i + 1 < n && sym(c[i + 1].c)) j = i + 1;
        if (sym(c[j].c)) {
            while (j < n && sym(c[j].c)) j++;
            while (j < n && is_CRLF(c[j].c)) j++;
            return j;
        }
    }
    size_t w = i;
    while (w < n && is_WS(c[w].c)) w++;
    if (w > i) {
        for (size_t m = w; m > i; m--)
            if (is_CRLF(c[m - 1].c)) return m;
        if (w == n) return w;
        if (w - 1 > i) return w - 1;
        return w;
    }
    return i + 1;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<std::string> out;
    std::vector<CP> cps = utf8_cps(text);
    const size_t n = cps.size();
    auto byte_at = [&](size_t k) { return k < n ? cps[k].off : (uint32_t)text.size(); };
    if (pre_ == Pre::Qwen35) {
        size_t k = 0;
        while (k < n) {
            size_t e = match_qwen(cps, k, n);
            out.push_back(text.substr(byte_at(k), byte_at(e) - byte_at(k)));
            k = e;
        }
        return out;
    }
    // stage 1: \p{N}{1,3}
    std::vector<std::pair<size_t, size_t>> segs;
    size_t s = 0, i = 0;
    while (i < n) {
        if (is_N(cps[i].c)) {
            if (i > s) segs.push_back({s, i});
            size_t j = i;
            while (j < n && j < i + 3 && is_N(cps[j].c)) j++;
            segs.push_back({i, j});
            i = s = j;
        } else i++;
    }
    if (s < n) segs.push_back({s, n});
    // stage 2 within each segment (each is its own string: lookahead stops at its end)
    for (auto& sg : segs) {
        std::vector<CP> sub(cps.begin() + sg.first, cps.begin() + sg.second);
        size_t m = sub.size(), k = 0;
        while (k < m) {
            size_t e = match_main(sub, k, m);
            out.push_back(text.substr(byte_at(sg.first + k), byte_at(sg.first + e) - byte_at(sg.first + k)));
            k = e;
        }
    }
    return out;
}

void Tokenizer::bpe(const std::string& piece, std::vector<int>& out) const {
    auto it = cache_.find(piece);
    if (it != cache_.end()) {
        out.insert(out.end(), it->second.begin(), it->second.end());
        return;
    }
    std::vector<int> w;
    w.reserve(piece.size());
    for (unsigned char b : piece) {
        if (byte_id_[b] < 0) die("tokenizer: byte 0x%02x has no token", b);
        w.push_back(byte_id_[b]);
    }
    bool whole = false;
    if (ignore_merges_) {
        uint32_t fwd[256];
        byte_map(fwd);
        std::string enc;
        for (unsigned char b : piece) put_utf8(enc, fwd[b]);
        auto f = tok_to_id_.find(enc);
        if (f != tok_to_id_.end()) { w.assign(1, f->second); whole = true; }
    }
    while (!whole && w.size() > 1) {
        int best = INT_MAX;
        size_t bi = 0;
        int bid = -1;
        for (size_t k = 0; k + 1 < w.size(); k++) {
            auto m = merges_.find(((uint64_t)(uint32_t)w[k] << 32) | (uint32_t)w[k + 1]);
            if (m != merges_.end() && m->second.first < best) { best = m->second.first; bi = k; bid = m->second.second; }
        }
        if (bid < 0) break;
        w[bi] = bid;
        w.erase(w.begin() + bi + 1);
    }
    if (cache_.size() < 200000) cache_[piece] = w;
    out.insert(out.end(), w.begin(), w.end());
}

std::vector<int> Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int> out;
    size_t start = 0, i = 0;
    auto flush = [&](size_t end) {
        if (end <= start) return;
        const std::string seg = text.substr(start, end - start);
        for (auto& p : pretokenize(nfc_ ? nfc(seg) : seg)) bpe(p, out);
    };
    while (i < text.size()) {
        const Added* hit = nullptr;
        if (allow_special)
            for (const Added& a : added_)
                if (!a.content.empty() && text.compare(i, a.content.size(), a.content) == 0) { hit = &a; break; }
        if (hit) {
            flush(i);
            out.push_back(hit->id);
            i += hit->content.size();
            start = i;
        } else i++;
    }
    flush(text.size());
    return out;
}

}  // namespace elserv
