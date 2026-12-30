// tests/core/exl3_loader_test.cpp - host-only tests for the EXL3 loader/config surface (no GPU, no model download).
//
// Synthetic EXL3 packs (tiny binary containers + config/tokenizer JSON) exercise:
//   * valid load, asset resolution and CLI/env selection precedence against GGUF/native/EXL3 sources;
//   * fail-closed negative controls for manifest/header/type/tile/size/alignment/overlap/family/config/tokenizer
//     errors;
//   * the explicit family-hook refusals (lfm3 implemented; qwen4exp recognised, not implemented yet; unknown).
//
// `exl3_loader_test --check PACK` validates a real pack directory (manifest + headers + metadata) without reading
// weight payloads.
#include "strata/exl3_loader.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::exl3load;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-exl3-loader-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void write_bytes(const fs::path& p, const void* data, size_t n) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    if (!f) throw std::runtime_error("cannot write " + p.string());
}
void write_text(const fs::path& p, const std::string& s) {
    write_bytes(p, s.data(), s.size());
}
void write_sparse_oversize(const fs::path& p, uint64_t size) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.put('{');
    f.seekp(static_cast<std::streamoff>(size));
    f.put(' ');
    if (!f) throw std::runtime_error("cannot write sparse file " + p.string());
}

std::vector<uint8_t> container_bytes(uint32_t version, uint32_t header_bytes, uint32_t flags, uint32_t reserved,
                                     uint64_t payload_bytes, size_t total_size, uint8_t seed) {
    std::vector<uint8_t> b(total_size, 0);
    if (b.size() >= 8) std::memcpy(b.data(), kExl3PackMagic, 8);
    auto put32 = [&](size_t at, uint32_t v) {
        if (at + 4 <= b.size())
            for (int i = 0; i < 4; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i));
    };
    auto put64 = [&](size_t at, uint64_t v) {
        if (at + 8 <= b.size())
            for (int i = 0; i < 8; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i));
    };
    put32(8, version);
    put32(12, header_bytes);
    put32(16, flags);
    put32(20, reserved);
    put64(24, payload_bytes);
    for (size_t i = 64; i < b.size(); ++i) b[i] = static_cast<uint8_t>((seed * 131u + i * 7u) & 0xffu);
    return b;
}

const char* kValidConfig = R"({
  "model_type": "lfm3",
  "hidden_size": 2048,
  "intermediate_size": 7680,
  "num_hidden_layers": 1,
  "num_attention_heads": 16,
  "vocab_size": 128000,
  "norm_eps": 1e-05,
  "layer_types": ["conv"],
  "tie_word_embeddings": true
})";

const char* kValidTokenizer = R"({"version":"1.0","model":{"type":"BPE"},"added_tokens":[]})";

const char* kBaseManifest = R"({
  "format": "exl3-pack",
  "version": 1,
  "family": "lfm3",
  "model_name": "lfm3-test",
  "data_file": "weights.bin",
  "config_path": "config.json",
  "tokenizer_path": "tokenizer",
  "tensors": [
    {
      "name": "blk.0.ffn_gate.weight",
      "kind": "exl3",
      "k": 128,
      "n": 128,
      "K": 4,
      "cb": 2,
      "trellis": {"offset": 64, "bytes": 8192},
      "suh": {"offset": 8256, "bytes": 256},
      "svh": {"offset": 8512, "bytes": 256}
    },
    {
      "name": "blk.0.attn_gate.weight",
      "kind": "dense",
      "dtype": "bf16",
      "shape": [8, 32],
      "dense": {"offset": 8768, "bytes": 512}
    }
  ]
})";

struct Pack {
    fs::path dir;
};

Pack make_valid_pack(const fs::path& root, const std::string& name) {
    const fs::path dir = root / name;
    fs::create_directories(dir / "tokenizer");
    // Fixed layout: 64 B header + 8192 trellis + 256 suh + 256 svh + 512 dense = 9280 bytes.
    const auto container = container_bytes(1, 64, 0, 0, 9280 - 64, 9280, 3);
    write_bytes(dir / "weights.bin", container.data(), container.size());
    write_text(dir / "config.json", kValidConfig);
    write_text(dir / "tokenizer" / "tokenizer.json", kValidTokenizer);
    write_text(dir / "manifest.json", kBaseManifest);
    return {dir};
}

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at == std::string::npos) throw std::runtime_error("test mutation not found: " + from);
    s.replace(at, from.size(), to);
    return s;
}

// Runs load_exl3_pack on a mutated copy of the valid pack and checks that the error contains `needle`.
void negctl_load(const TempDir& tmp, const std::string& name, const std::string& what,
                 const std::function<void(const fs::path&)>& mutate, const std::string& needle) {
    const Pack p = make_valid_pack(tmp.path, name);
    mutate(p.dir);
    Exl3Pack out;
    std::string err;
    const bool ok = load_exl3_pack(p.dir.string(), out, err);
    check(!ok && err.find(needle) != std::string::npos,
          what + (ok ? " (accepted!)" : " [" + err + "]"));
}

void mutate_manifest(const fs::path& dir, const std::function<std::string(std::string)>& fn) {
    std::ifstream f(dir / "manifest.json", std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    write_text(dir / "manifest.json", fn(std::move(s)));
}

void mutate_binary_byte(const fs::path& dir, size_t at, uint8_t value) {
    std::ifstream f(dir / "weights.bin", std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    b.at(at) = value;
    write_bytes(dir / "weights.bin", b.data(), b.size());
}

std::map<std::string, std::string> g_env;
const char* test_env(const char* name) {
    auto it = g_env.find(name);
    return it == g_env.end() ? nullptr : it->second.c_str();
}

int check_pack_cli(const std::string& path) {
    Exl3Pack pack;
    std::string err;
    if (!load_exl3_pack(path, pack, err)) {
        std::fprintf(stderr, "EXL3 pack check FAILED: %s\n", err.c_str());
        return 1;
    }
    std::printf("EXL3 pack OK: %s family=%s exl3_tensors=%zu dense_tensors=%zu exl3_bytes=%llu dense_bytes=%llu\n",
                pack.root_dir.c_str(), pack.manifest.family.c_str(), pack.exl3_tensors, pack.dense_tensors,
                (unsigned long long) pack.exl3_bytes, (unsigned long long) pack.dense_bytes);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--check") return check_pack_cli(argv[2]);
    if (argc != 1) {
        std::fprintf(stderr, "usage: exl3_loader_test [--check PACK_DIR_OR_MANIFEST]\n");
        return 2;
    }
    std::printf("exl3_loader_test\n");
    TempDir tmp;

    {
        // ---- valid load
        const Pack p = make_valid_pack(tmp.path, "valid");
        Exl3Pack pack;
        std::string err;
        const bool ok = load_exl3_pack(p.dir.string(), pack, err);
        check(ok, "valid LFM3 EXL3 pack loads" + (ok ? std::string() : ": " + err));
        if (ok) {
            check(pack.manifest.format == "exl3-pack" && pack.manifest.version == 1 &&
                      pack.manifest.family == "lfm3" && pack.manifest.model_name == "lfm3-test",
                  "manifest fields parsed");
            check(pack.exl3_tensors == 1 && pack.dense_tensors == 1 && pack.exl3_bytes == 8192 + 256 + 256 &&
                      pack.dense_bytes == 512,
                  "tensor counts and exact byte totals");
            check(fs::exists(pack.config_path) && fs::exists(pack.tokenizer_path) &&
                      fs::is_directory(pack.tokenizer_path),
                  "manifest config/tokenizer paths resolved and validated");
            check(pack.manifest_path == (fs::absolute(p.dir) / "manifest.json").lexically_normal().string(),
                  "manifest path normalized absolute");
        }
        Exl3Pack from_manifest;
        check(load_exl3_pack((p.dir / "manifest.json").string(), from_manifest, err),
              "manifest.json path accepted directly");

        // asset overrides: external config/tokenizer files, CLI precedence handled in selection
        const fs::path alt_cfg = tmp.path / "alt-config.json";
        const fs::path alt_tok = tmp.path / "alt-tokenizer.json";
        write_text(alt_cfg, kValidConfig);
        write_text(alt_tok, kValidTokenizer);
        std::string cfg, tok;
        check(resolve_exl3_assets(pack, alt_cfg.string(), alt_tok.string(), cfg, tok, err) &&
                  cfg == fs::absolute(alt_cfg).lexically_normal().string() &&
                  tok == fs::absolute(alt_tok).lexically_normal().string(),
              "config/tokenizer overrides resolve and validate");
        write_text(alt_cfg, R"({"model_type":"qwen4exp","hidden_size":1,"intermediate_size":1,"num_hidden_layers":1,"num_attention_heads":1,"vocab_size":1,"norm_eps":1e-5,"layer_types":["conv"]})");
        check(!resolve_exl3_assets(pack, alt_cfg.string(), alt_tok.string(), cfg, tok, err) &&
                  err.find("expected 'lfm3'") != std::string::npos,
              "config override with wrong model_type refused");

        // ---- CLI parser
        Exl3CliOptions cli;
        const char* args_ok[] = {"--model", "m.gguf", "--exl3-pack", "p", "--exl3-format", "exl3", "--exl3-config",
                                 "c.json", "--exl3-tokenizer", "tok", "--max-new", "8"};
        check(parse_exl3_cli(12, args_ok, cli, err) && cli.pack == "p" && cli.format == "exl3" &&
                  cli.config == "c.json" && cli.tokenizer == "tok" && cli.model == "m.gguf" && cli.saw_pack &&
                  cli.saw_format,
              "CLI parser reads exl3 flags and ignores engine flags");
        Exl3CliOptions bad;
        const char* args_badfmt[] = {"--exl3-format", "safetensors"};
        check(!parse_exl3_cli(2, args_badfmt, bad, err) && err.find("expects exl3, gguf or strata") != std::string::npos,
              "CLI parser refuses unknown --exl3-format");
        const char* args_missing[] = {"--exl3-pack"};
        check(!parse_exl3_cli(1, args_missing, bad, err) && err.find("needs a value") != std::string::npos,
              "CLI parser refuses missing value");

        // ---- family hooks
        const Exl3FamilyHooks* lfm = exl3_family_hooks("lfm3");
        const Exl3FamilyHooks* qfn = exl3_family_hooks("qwen4exp");
        check(lfm && lfm->implemented && exl3_family_refusal("lfm3").empty(), "lfm3 family hook implemented");
        check(qfn && !qfn->implemented &&
                  exl3_family_refusal("qwen4exp").find("recognised but not implemented") != std::string::npos,
              "qwen4exp family recognised, explicit not-implemented refusal");
        check(exl3_family_hooks("llama") == nullptr &&
                  exl3_family_refusal("llama").find("unsupported EXL3 model family") != std::string::npos,
              "unknown family explicit unsupported refusal");

        // ---- selection: env, CLI precedence, auto-detection, GGUF/native coexistence
        const fs::path gguf_file = tmp.path / "tiny.gguf";
        write_text(gguf_file, "GGUF\x03\x00\x00\x00payload");
        const fs::path native_file = tmp.path / "tiny.strata";
        const uint8_t strata_magic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0, 1};
        write_bytes(native_file, strata_magic, sizeof strata_magic);

        g_env.clear();
        g_env["STRATA_EXL3_PACK"] = p.dir.string();
        Exl3SelectRequest req;
        req.env_lookup = &test_env;
        Exl3Selection sel;
        check(select_model_source(req, sel, err) && sel.format == ModelSourceFormat::Exl3Pack &&
                  sel.exl3_validated && sel.family == "lfm3" && sel.pack_manifest == pack.manifest_path,
              "env STRATA_EXL3_PACK selects and validates EXL3 pack");

        g_env["STRATA_EXL3_CONFIG"] = alt_tok.string();  // valid JSON but not an LFM3 config -> should fail
        Exl3Selection sel_bad_env;
        check(!select_model_source(req, sel_bad_env, err), "env config override is validated (wrong config refused)");
        g_env["STRATA_EXL3_CONFIG"] = alt_cfg.string();
        write_text(alt_cfg, kValidConfig);
        check(select_model_source(req, sel, err), "env config override valid again");

        Exl3SelectRequest req_cli;
        req_cli.env_lookup = &test_env;
        req_cli.cli.saw_pack = true;
        req_cli.cli.pack = p.dir.string();
        req_cli.cli.saw_format = true;
        req_cli.cli.format = "exl3";
        req_cli.cli.config = kValidConfig ? (p.dir / "config.json").string() : "";
        g_env.clear();
        check(select_model_source(req_cli, sel, err) && sel.format == ModelSourceFormat::Exl3Pack,
              "CLI --exl3-pack/--exl3-format/--exl3-config selects EXL3 pack");

        req_cli.cli.model = gguf_file.string();
        check(!select_model_source(req_cli, sel, err) && err.find("conflicting model sources") != std::string::npos,
              "conflicting --exl3-pack and --model refused");
        req_cli.cli.model.clear();

        Exl3SelectRequest req_auto;
        req_auto.env_lookup = &test_env;
        req_auto.cli.model = gguf_file.string();
        check(select_model_source(req_auto, sel, err) && sel.format == ModelSourceFormat::Gguf && !sel.exl3_validated,
              "auto-detect GGUF magic");
        req_auto.cli.model = native_file.string();
        check(select_model_source(req_auto, sel, err) && sel.format == ModelSourceFormat::NativeStrata,
              "auto-detect native .strata magic");
        req_auto.cli.model = p.dir.string();
        check(select_model_source(req_auto, sel, err) && sel.format == ModelSourceFormat::Exl3Pack && sel.exl3_validated,
              "auto-detect EXL3 pack directory");
        req_auto.cli.model = (p.dir / "manifest.json").string();
        check(select_model_source(req_auto, sel, err) && sel.format == ModelSourceFormat::Exl3Pack,
              "auto-detect EXL3 pack manifest JSON");

        Exl3SelectRequest req_fmt;
        req_fmt.env_lookup = &test_env;
        req_fmt.cli.saw_format = true;
        req_fmt.cli.format = "exl3";
        check(!select_model_source(req_fmt, sel, err) && err.find("requires --exl3-pack") != std::string::npos,
              "--exl3-format exl3 without pack refused");
        req_fmt.cli.format = "gguf";
        req_fmt.cli.model = native_file.string();
        check(!select_model_source(req_fmt, sel, err) && err.find("does not match the file") != std::string::npos,
              "--exl3-format gguf on a .strata file refused");
        req_fmt.cli.format = "gguf";
        req_fmt.cli.model = gguf_file.string();
        req_fmt.cli.saw_pack = true;
        req_fmt.cli.pack = p.dir.string();
        check(!select_model_source(req_fmt, sel, err) && err.find("conflict") != std::string::npos,
              "--exl3-format gguf with pack path refused");
        Exl3SelectRequest req_none;
        req_none.env_lookup = &test_env;
        check(!select_model_source(req_none, sel, err) && err.find("no model source selected") != std::string::npos,
              "empty selection refused");
    }

    // ---- fail-closed negative controls: manifest / metadata
    negctl_load(tmp, "bad-json", "malformed manifest JSON refused",
                [](const fs::path& d) { write_text(d / "manifest.json", "{\"format\": \"exl3-pack\","); },
                "JSON byte");
    negctl_load(tmp, "deep-json", "deeply nested manifest JSON refused by depth guard (no stack overflow)",
                [](const fs::path& d) { write_text(d / "manifest.json", std::string(10000, '[')); },
                "JSON nesting too deep");
    negctl_load(tmp, "oversize-manifest", "oversized metadata file refused by 64 MiB cap",
                [](const fs::path& d) { write_sparse_oversize(d / "manifest.json", (64ull << 20) + 1); },
                "exceeds 64 MiB cap");
    negctl_load(tmp, "bad-format", "wrong manifest format refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"exl3-pack\"", "\"ggml\""); }); },
                "expected 'exl3-pack'");
    negctl_load(tmp, "bad-version", "manifest version 2 refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"version\": 1", "\"version\": 2"); }); },
                "manifest version 2 is unsupported");
    negctl_load(tmp, "bad-family", "unknown family explicit unsupported refusal",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"lfm3\"", "\"llama\""); }); },
                "unsupported EXL3 model family");
    negctl_load(tmp, "qfn", "qwen4exp family explicit not-implemented refusal",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"lfm3\"", "\"qwen4exp\""); }); },
                "recognised but not implemented");
    negctl_load(tmp, "empty-tensors", "empty tensor array refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    const size_t a = s.find("\"tensors\": [");
                    const size_t b = s.rfind("]");
                    s.replace(a, b + 1 - a, "\"tensors\": []");
                    return s;
                }); },
                "'tensors' must not be empty");
    negctl_load(tmp, "dup-name", "duplicate tensor name refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"blk.0.attn_gate.weight\"", "\"blk.0.ffn_gate.weight\"");
                }); },
                "duplicate tensor name");
    negctl_load(tmp, "bad-kind", "unknown tensor kind refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"kind\": \"dense\"", "\"kind\": \"fp8\""); }); },
                "kind 'fp8' is unsupported");
    negctl_load(tmp, "bad-K0", "K=0 refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"K\": 4", "\"K\": 0"); }); },
                "bitrate K=0 is unsupported");
    negctl_load(tmp, "bad-K9", "K=9 refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"K\": 4", "\"K\": 9"); }); },
                "bitrate K=9 is unsupported");
    negctl_load(tmp, "bad-cb", "cb=3 refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"cb\": 2", "\"cb\": 3"); }); },
                "codebook cb=3 is unsupported");
    negctl_load(tmp, "bad-k", "k not multiple 128 refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"k\": 128", "\"k\": 64"); }); },
                "both axes must be multiples of 128");
    negctl_load(tmp, "bad-trellis", "trellis byte size mismatch refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"trellis\": {\"offset\": 64, \"bytes\": 8192}",
                                        "\"trellis\": {\"offset\": 64, \"bytes\": 8188}");
                }); },
                "trellis bytes");
    negctl_load(tmp, "bad-suh", "suh byte size mismatch refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"suh\": {\"offset\": 8256, \"bytes\": 256}",
                                        "\"suh\": {\"offset\": 8256, \"bytes\": 254}");
                }); },
                "suh bytes");
    negctl_load(tmp, "bad-svh", "svh byte size mismatch refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"svh\": {\"offset\": 8512, \"bytes\": 256}",
                                        "\"svh\": {\"offset\": 8512, \"bytes\": 258}");
                }); },
                "svh bytes");
    negctl_load(tmp, "overlap", "overlapping planes refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"suh\": {\"offset\": 8256, \"bytes\": 256}",
                                        "\"suh\": {\"offset\": 68, \"bytes\": 256}");
                }); },
                "overlapping planes");
    negctl_load(tmp, "misalign", "misaligned plane refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"suh\": {\"offset\": 8256, \"bytes\": 256}",
                                        "\"suh\": {\"offset\": 8257, \"bytes\": 256}");
                }); },
                "is not 2-byte aligned");
    negctl_load(tmp, "past-eof", "plane past container end refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"dense\": {\"offset\": 8768, \"bytes\": 512}",
                                        "\"dense\": {\"offset\": 9000, \"bytes\": 512}");
                }); },
                "extends past file size");
    negctl_load(tmp, "into-header", "plane inside container header refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"dense\": {\"offset\": 8768, \"bytes\": 512}",
                                        "\"dense\": {\"offset\": 0, \"bytes\": 512}");
                }); },
                "points inside the binary container header");
    negctl_load(tmp, "dense-dtype", "unsupported dense dtype refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"dtype\": \"bf16\"", "\"dtype\": \"q8_0\""); }); },
                "dense dtype 'q8_0' is unsupported");
    negctl_load(tmp, "dense-bytes", "dense byte size mismatch refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"dense\": {\"offset\": 8768, \"bytes\": 512}",
                                        "\"dense\": {\"offset\": 8768, \"bytes\": 500}");
                }); },
                "shape*dtype size");
    negctl_load(tmp, "traversal", "config_path traversal refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"config.json\"", "\"../config.json\""); }); },
                "without '..'");
    negctl_load(tmp, "tensor-file-traversal", "tensor file traversal refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"kind\": \"dense\",", "\"file\": \"../weights.bin\",\n      \"kind\": \"dense\",");
                }); },
                "without '..'");
    negctl_load(tmp, "data-file-alias", "manifest data_file './weights.bin' alias refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"data_file\": \"weights.bin\"", "\"data_file\": \"./weights.bin\"");
                }); },
                "normalized relative path");
    negctl_load(tmp, "tensor-file-alias", "tensor file './weights.bin' alias refused",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) {
                    return replace_once(s, "\"kind\": \"dense\",", "\"file\": \"./weights.bin\",\n      \"kind\": \"dense\",");
                }); },
                "normalized relative path");
    negctl_load(tmp, "symlink-config-escape", "config symlink escaping pack root refused",
                [](const fs::path& d) {
                    const fs::path outside = d.parent_path() / "outside-config.json";
                    write_text(outside, kValidConfig);
                    fs::remove(d / "config.json");
                    fs::create_symlink(outside, d / "config.json");
                },
                "escapes the pack directory");
    negctl_load(tmp, "symlink-tokenizer-escape", "tokenizer symlink escaping pack root refused",
                [](const fs::path& d) {
                    const fs::path outside = d.parent_path() / "outside-tokenizer.json";
                    write_text(outside, kValidTokenizer);
                    fs::remove_all(d / "tokenizer");
                    fs::create_symlink(outside, d / "tokenizer");
                },
                "escapes the pack directory");
    negctl_load(tmp, "symlink-manifest-escape", "manifest symlink escaping pack root refused",
                [](const fs::path& d) {
                    const fs::path outside = d.parent_path() / "outside-manifest.json";
                    write_text(outside, kBaseManifest);
                    fs::remove(d / "manifest.json");
                    fs::create_symlink(outside, d / "manifest.json");
                    // point root at directory, manifest symlink resolves outside the root
                },
                "escapes the pack directory");

    // ---- fail-closed negative controls: binary container headers
    negctl_load(tmp, "hdr-magic", "bad container magic refused",
                [](const fs::path& d) { mutate_binary_byte(d, 0, 'X'); }, "invalid magic");
    negctl_load(tmp, "hdr-version", "unsupported container version refused",
                [](const fs::path& d) { mutate_binary_byte(d, 8, 2); }, "header version 2 is unsupported");
    negctl_load(tmp, "hdr-headerbytes", "header_bytes < 32 refused",
                [](const fs::path& d) { mutate_binary_byte(d, 12, 16); }, "header_bytes 16");
    negctl_load(tmp, "hdr-flags", "unsupported container flags refused",
                [](const fs::path& d) { mutate_binary_byte(d, 16, 1); }, "unsupported flags");
    negctl_load(tmp, "hdr-reserved", "non-zero reserved refused",
                [](const fs::path& d) { mutate_binary_byte(d, 20, 1); }, "reserved field is non-zero");
    negctl_load(tmp, "hdr-payload", "payload size mismatch / truncation refused",
                [](const fs::path& d) {
                    std::ifstream f(d / "weights.bin", std::ios::binary);
                    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    b.push_back(0);
                    write_bytes(d / "weights.bin", b.data(), b.size());
                },
                "does not match file_size - header_bytes");
    negctl_load(tmp, "short-header", "container shorter than 32 B refused",
                [](const fs::path& d) { write_text(d / "weights.bin", "EXL3PK01"); }, "shorter than 32 bytes");

    // ---- fail-closed negative controls: config / tokenizer
    negctl_load(tmp, "cfg-missing", "missing config.json refused",
                [](const fs::path& d) { fs::remove(d / "config.json"); }, "config file is missing");
    negctl_load(tmp, "tok-missing", "missing tokenizer path refused",
                [](const fs::path& d) { fs::remove_all(d / "tokenizer"); }, "tokenizer path is missing");
    negctl_load(tmp, "cfg-type", "config model_type mismatch refused",
                [](const fs::path& d) { write_text(d / "config.json", replace_once(kValidConfig, "\"lfm3\"", "\"qwen4exp\"")); },
                "expected 'lfm3'");
    negctl_load(tmp, "cfg-layers", "config layer_types length mismatch refused",
                [](const fs::path& d) {
                    write_text(d / "config.json", replace_once(kValidConfig, "\"num_hidden_layers\": 1", "\"num_hidden_layers\": 2"));
                },
                "'layer_types' has 1 entries");
    negctl_load(tmp, "cfg-key", "config missing required key refused",
                [](const fs::path& d) {
                    write_text(d / "config.json", replace_once(kValidConfig, "\"hidden_size\": 2048,\n", ""));
                },
                "missing required key 'hidden_size'");
    negctl_load(tmp, "tok-json", "malformed tokenizer.json refused",
                [](const fs::path& d) { write_text(d / "tokenizer" / "tokenizer.json", "{\"model\":"); }, "JSON byte");
    negctl_load(tmp, "tok-nonjson-ext", "garbage non-.json tokenizer path refused (content validated regardless of extension)",
                [](const fs::path& d) {
                    write_text(d / "tok.bin", "not json tokenizer garbage");
                    mutate_manifest(d, [](std::string s) {
                        return replace_once(s, "\"tokenizer_path\": \"tokenizer\"", "\"tokenizer_path\": \"tok.bin\"");
                    });
                },
                "JSON byte");
    negctl_load(tmp, "tok-nonjson-bpe", "non-.json tokenizer path with wrong model type refused",
                [](const fs::path& d) {
                    write_text(d / "tok.bin", R"({"version":"1.0","model":{"type":"WordPiece"}})");
                    mutate_manifest(d, [](std::string s) {
                        return replace_once(s, "\"tokenizer_path\": \"tokenizer\"", "\"tokenizer_path\": \"tok.bin\"");
                    });
                },
                "model.type must be 'BPE'");
    negctl_load(tmp, "tok-type", "non-BPE tokenizer refused for LFM3",
                [](const fs::path& d) {
                    write_text(d / "tokenizer" / "tokenizer.json", R"({"version":"1.0","model":{"type":"WordPiece"}})");
                },
                "model.type must be 'BPE'");
    negctl_load(tmp, "tok-no-model", "tokenizer without model object refused",
                [](const fs::path& d) { write_text(d / "tokenizer" / "tokenizer.json", R"({"version":"1.0"})"); },
                "has no 'model' object");

    // selection with an invalid pack fails closed through the same validator
    {
        const Pack p = make_valid_pack(tmp.path, "sel-bad");
        mutate_binary_byte(p.dir, 0, 'X');
        g_env.clear();
        g_env["STRATA_EXL3_PACK"] = p.dir.string();
        Exl3SelectRequest req;
        req.env_lookup = &test_env;
        Exl3Selection sel;
        std::string err;
        check(!select_model_source(req, sel, err) && err.find("invalid magic") != std::string::npos,
              "selection propagates EXL3 pack validation failure");
    }

    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
