// json.h - a minimal, strict JSON DOM. Enough for the .mc5 header and tokenizer.json.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "common.h"

namespace elserv {

struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;  // insertion order kept

    bool has(const std::string& k) const {
        for (auto& kv : o) if (kv.first == k) return true;
        return false;
    }
    const Json& operator[](const std::string& k) const {
        for (auto& kv : o) if (kv.first == k) return kv.second;
        die("json: missing key '%s'", k.c_str());
    }
    const Json* get(const std::string& k) const {
        for (auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    const Json& operator[](size_t i) const { return a.at(i); }
    size_t size() const { return type == Arr ? a.size() : o.size(); }
    int64_t i64() const {
        if (type != Num) die("json: expected number");
        return (int64_t)n;
    }
    double num() const {
        if (type != Num) die("json: expected number");
        return n;
    }
    const std::string& str() const {
        if (type != Str) die("json: expected string");
        return s;
    }
    bool boolean() const {
        if (type != Bool) die("json: expected bool");
        return b;
    }

    static Json parse(const char* p, size_t n) {
        Parser ps{p, p + n};
        Json j = ps.value();
        ps.ws();
        if (ps.p != ps.e) die("json: trailing data");
        return j;
    }

   private:
    struct Parser {
        const char* p;
        const char* e;
        void ws() {
            while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
        }
        [[noreturn]] void fail(const char* what) { die("json: %s", what); }
        void expect(char c) {
            ws();
            if (p >= e || *p != c) fail("unexpected character");
            p++;
        }
        static void put_utf8(std::string& out, uint32_t cp) {
            if (cp < 0x80) out += (char)cp;
            else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
            else if (cp < 0x10000) {
                out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63));
                out += (char)(0x80 | (cp & 63));
            } else {
                out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 63));
                out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63));
            }
        }
        uint32_t hex4() {
            if (e - p < 4) fail("bad \\u escape");
            uint32_t v = 0;
            for (int i = 0; i < 4; i++) {
                char c = *p++;
                v <<= 4;
                if (c >= '0' && c <= '9') v |= c - '0';
                else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
                else fail("bad hex digit");
            }
            return v;
        }
        std::string string() {
            expect('"');
            std::string out;
            while (true) {
                if (p >= e) fail("unterminated string");
                char c = *p++;
                if (c == '"') break;
                if (c != '\\') { out += c; continue; }
                if (p >= e) fail("bad escape");
                c = *p++;
                switch (c) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = hex4();
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        put_utf8(out, cp);
                        break;
                    }
                    default: fail("bad escape");
                }
            }
            return out;
        }
        Json value() {
            ws();
            if (p >= e) fail("unexpected end");
            Json j;
            char c = *p;
            if (c == '{') {
                p++;
                j.type = Obj;
                ws();
                if (p < e && *p == '}') { p++; return j; }
                while (true) {
                    std::string k = string();
                    expect(':');
                    j.o.emplace_back(std::move(k), value());
                    ws();
                    if (p < e && *p == ',') { p++; continue; }
                    expect('}');
                    break;
                }
            } else if (c == '[') {
                p++;
                j.type = Arr;
                ws();
                if (p < e && *p == ']') { p++; return j; }
                while (true) {
                    j.a.push_back(value());
                    ws();
                    if (p < e && *p == ',') { p++; continue; }
                    expect(']');
                    break;
                }
            } else if (c == '"') {
                j.type = Str;
                j.s = string();
            } else if (c == 't' && e - p >= 4 && !strncmp(p, "true", 4)) { p += 4; j.type = Bool; j.b = true; }
            else if (c == 'f' && e - p >= 5 && !strncmp(p, "false", 5)) { p += 5; j.type = Bool; }
            else if (c == 'n' && e - p >= 4 && !strncmp(p, "null", 4)) { p += 4; }
            else {
                char* end;
                std::string tmp(p, std::min<size_t>(e - p, 64));
                j.n = strtod(tmp.c_str(), &end);
                if (end == tmp.c_str()) fail("bad value");
                p += end - tmp.c_str();
                j.type = Num;
            }
            return j;
        }
    };
};

inline std::string read_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open %s", path.c_str());
    std::string s;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}

}  // namespace elserv
