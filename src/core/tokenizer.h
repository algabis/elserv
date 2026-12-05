// tokenizer.h - byte-level BPE, reading Hugging Face tokenizer.json directly.
//
// Pre-tokenizers are hand-written rather than run through a regex engine. Two are known:
// MiniCPM5's
//   1. Split  \p{N}{1,3}                                   (Isolated)
//   2. Split  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+
//             | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+          (Isolated)
//   3. ByteLevel (no prefix space, no regex)
// and Qwen3.5/3.6's (after an NFC normalizer)
//   1. Split  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//             | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+     (Isolated)
//   2. ByteLevel (no prefix space, no regex)
// The loader compares the patterns against tokenizer.json and refuses a file whose
// pre-tokenizer differs, rather than tokenizing it subtly wrong.
// NFC: text below U+0300 is already NFC; other text is normalised by the OS on Windows, and
// left as is elsewhere (with a warning) for now.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace elserv {

class Tokenizer {
   public:
    void load_json(const std::string& json_text);
    std::vector<int> encode(const std::string& text, bool allow_special = true) const;
    std::string decode(int id) const;  // raw bytes (may be partial UTF-8)
    int id_of(const std::string& tok) const;  // -1 if absent
    std::string normalize(const std::string& text) const;  // the normaliser (NFC or none)
    int vocab_size() const { return (int)id_to_tok_.size(); }
    bool is_special(int id) const;
    // for tests: pre-tokenizer pieces
    std::vector<std::string> pretokenize(const std::string& text) const;

   private:
    void bpe(const std::string& piece, std::vector<int>& out) const;

    std::unordered_map<std::string, int> tok_to_id_;
    std::vector<std::string> id_to_tok_;     // vocab strings (byte-level encoded)
    std::vector<std::string> id_to_bytes_;   // decoded bytes
    std::unordered_map<uint64_t, std::pair<int, int>> merges_;  // (a,b) -> (rank, merged id)
    struct Added { std::string content; int id; bool special; };
    std::vector<Added> added_;               // sorted longest first
    std::vector<uint8_t> special_;
    int byte_id_[256];
    bool ignore_merges_ = false;
    enum class Pre { MiniCPM5, Qwen35 } pre_ = Pre::MiniCPM5;
    bool nfc_ = false;
    mutable std::unordered_map<std::string, std::vector<int>> cache_;
};

}  // namespace elserv
