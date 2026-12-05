// test_tokenizer.cpp - encode each JSON-string line of a file, print ids; also round-trips.
#include <cstdio>
#include <fstream>
#include "json.h"
#include "tokenizer.h"

using namespace elserv;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_tokenizer tokenizer.json lines.jsonl\n"); return 2; }
    Tokenizer tk;
    tk.load_json(read_file(argv[1]));
    std::ifstream in(argv[2]);
    std::string line;
    int roundtrip_bad = 0;
    while (std::getline(in, line)) {
        std::string s = Json::parse(line.data(), line.size()).str();
        auto ids = tk.encode(s);
        std::string back;
        for (size_t i = 0; i < ids.size(); i++) { printf("%s%d", i ? " " : "", ids[i]); back += tk.decode(ids[i]); }
        printf("\n");
        if (back != tk.normalize(s)) roundtrip_bad++;  // decoding gives the normalised text
    }
    if (roundtrip_bad) fprintf(stderr, "decode round-trip failed on %d lines\n", roundtrip_bad);
    return roundtrip_bad ? 1 : 0;
}
