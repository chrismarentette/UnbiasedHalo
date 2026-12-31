// tests/core/exl3_loader_test.cpp - host-only tests for the EXL3 loader/config surface (no GPU, no model download).
//
// Synthetic EXL3 packs (tiny binary containers + config/tokenizer JSON) exercise:
//   * valid load, asset resolution and CLI/env selection precedence against GGUF/native/EXL3 sources;
//   * fail-closed negative controls for manifest/header/type/tile/size/alignment/overlap/family/config/tokenizer
//     errors;
//   * the explicit family-hook refusals (lfm3 and qwen4exp implemented; unknown refused).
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

const char* kValidQwen4Config = R"({
  "architectures": ["Qwen4ExpForCausalLM"],
  "model_type": "qwen4exp",
  "hidden_size": 2560,
  "num_hidden_layers": 4,
  "num_attention_heads": 24,
  "num_key_value_heads": 2,
  "head_dim": 256,
  "vocab_size": 248320,
  "rms_norm_eps": 1e-06,
  "moe_intermediate_size": 640,
  "num_experts": 8,
  "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
  "tie_word_embeddings": false
})";

const char* kValidQwen4NestedConfig = R"({
  "architectures": ["Qwen4ExpForConditionalGeneration"],
  "model_type": "qwen4exp",
  "text_config": {
    "hidden_size": 2560,
    "num_hidden_layers": 4,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248320,
    "rms_norm_eps": 1e-06,
    "moe_intermediate_size": 640,
    "num_experts": 8,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "tie_word_embeddings": false
  }
})";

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

std::vector<uint8_t> read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p.string());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
uint64_t t_rd64(const std::vector<uint8_t>& b, size_t at) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(b.at(at + i)) << (8 * i);
    return v;
}
void t_put32(std::vector<uint8_t>& b, size_t at, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.at(at + i) = static_cast<uint8_t>(v >> (8 * i));
}
void t_put64(std::vector<uint8_t>& b, size_t at, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.at(at + i) = static_cast<uint8_t>(v >> (8 * i));
}
uint64_t t_align64(uint64_t v) { return ((v + 63u) / 64u) * 64u; }

std::string canonical_manifest_of(const std::vector<uint8_t>& pack) {
    const uint64_t off = t_rd64(pack, 24);
    const uint64_t bytes = t_rd64(pack, 32);
    return std::string(reinterpret_cast<const char*>(pack.data() + off), static_cast<size_t>(bytes));
}

// Appends a replacement manifest after EOF and patches only manifest/file_bytes header fields.
std::vector<uint8_t> rewrite_canonical_manifest(const std::vector<uint8_t>& good, const std::string& new_manifest) {
    std::vector<uint8_t> out = good;
    const uint64_t off = t_align64(out.size());
    out.resize(static_cast<size_t>(off), 0);
    out.insert(out.end(), new_manifest.begin(), new_manifest.end());
    t_put64(out, 24, off);
    t_put64(out, 32, new_manifest.size());
    t_put64(out, 64, out.size());
    return out;
}

// Minimal canonical single-file pack builder (header 80, data_offset 128, aux blobs, optional tables, manifest).
void write_canonical_pack(
    const fs::path& path, const std::vector<std::pair<std::string, std::string>>& aux,
    const std::function<std::string(const std::map<std::string, std::pair<uint64_t, uint64_t>>&, uint64_t)>&
        manifest_fn,
    const std::vector<uint8_t>& tables = {}) {
    std::map<std::string, std::pair<uint64_t, uint64_t>> offs;
    uint64_t pos = 128;
    std::vector<uint8_t> buf(128, 0);
    for (const auto& a : aux) {
        const uint64_t off = t_align64(pos);
        if (buf.size() < off) buf.resize(static_cast<size_t>(off), 0);
        offs[a.first] = {off, a.second.size()};
        buf.insert(buf.end(), a.second.begin(), a.second.end());
        pos = off + a.second.size();
    }
    const uint64_t tables_off = t_align64(pos);
    if (!tables.empty()) {
        if (buf.size() < tables_off) buf.resize(static_cast<size_t>(tables_off), 0);
        buf.insert(buf.end(), tables.begin(), tables.end());
        pos = tables_off + tables.size();
    }
    const uint64_t manifest_off = t_align64(pos);
    const std::string man = manifest_fn(offs, tables_off);
    if (buf.size() < manifest_off) buf.resize(static_cast<size_t>(manifest_off), 0);
    buf.insert(buf.end(), man.begin(), man.end());
    std::memcpy(buf.data(), kExl3CanonicalMagic, 8);
    t_put32(buf, 8, kExl3CanonicalFileVersion);
    t_put32(buf, 12, kExl3CanonicalHeaderBytes);
    t_put32(buf, 16, 0);
    t_put32(buf, 20, 0);
    t_put64(buf, 24, manifest_off);
    t_put64(buf, 32, man.size());
    t_put64(buf, 40, tables_off);
    t_put64(buf, 48, tables.size());
    t_put64(buf, 56, 128);
    t_put64(buf, 64, buf.size());
    t_put32(buf, 72, 64);
    t_put32(buf, 76, 0);
    write_bytes(path, buf.data(), buf.size());
}

fs::path find_canonical_fixture() {
    std::error_code ec;
    std::vector<fs::path> roots;
    fs::path self(__FILE__);
    if (!self.is_absolute()) self = fs::absolute(self);
    if (!ec) {
        fs::path r = fs::weakly_canonical(self, ec);
        if (!ec) roots.push_back(r.parent_path().parent_path().parent_path());
    }
    fs::path c = fs::current_path();
    for (int i = 0; i < 6; ++i) {
        roots.push_back(c);
        const fs::path parent = c.parent_path();
        if (parent == c) break;
        c = parent;
    }
    for (const auto& r : roots) {
        const fs::path p = r / "tests" / "data" / "exl3" / "synthetic.exl3pack";
        if (fs::exists(p, ec)) return p;
    }
    return {};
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
    const char* schema = pack.schema == Exl3PackSchema::CanonicalSingleFileV1 ? "canonical" : "legacy";
    std::printf("EXL3 pack OK: %s schema=%s family=%s exl3_tensors=%zu dense_tensors=%zu "
                "embeddings=%zu expert_layouts=%zu aux_files=%zu exl3_bytes=%llu dense_bytes=%llu\n",
                (pack.pack_path.empty() ? pack.root_dir : pack.pack_path).c_str(), schema,
                pack.manifest.family.c_str(), pack.exl3_tensors, pack.dense_tensors, pack.embeddings.size(),
                pack.expert_layouts.size(), pack.aux_files.size(), (unsigned long long) pack.exl3_bytes,
                (unsigned long long) pack.dense_bytes);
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
        {
            int hcb = -1, hk2 = -1;
            check(exl3_type_id(0, 3) == 0 && exl3_type_id(1, 5) == 0 && exl3_type_id(0, 7) == 0 &&
                      exl3_type_id(2, 3) == static_cast<uint16_t>(kExl3TypeBase | (2 << 5) | 3) &&
                      exl3_type_id(2, 8) == static_cast<uint16_t>(kExl3TypeBase | (2 << 5) | 8) &&
                      exl3_parse_type_id(static_cast<uint16_t>(kExl3TypeBase | 3), hcb, hk2) == false &&
                      exl3_parse_type_id(static_cast<uint16_t>(kExl3TypeBase | (1 << 5) | 5), hcb, hk2) == false &&
                      exl3_parse_type_id(static_cast<uint16_t>(kExl3TypeBase | (2 << 5) | 3), hcb, hk2) &&
                      hcb == 2 && hk2 == 3,
                  "half-step type helpers require mul1 (cb=2) and round-trip valid mul1 tags");
        }
        const Exl3FamilyHooks* lfm = exl3_family_hooks("lfm3");
        const Exl3FamilyHooks* qfn = exl3_family_hooks("qwen4exp");
        check(lfm && lfm->implemented && exl3_family_refusal("lfm3").empty(), "lfm3 family hook implemented");
        check(qfn && qfn->implemented && exl3_family_refusal("qwen4exp").empty(),
              "qwen4exp family hook implemented");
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
    negctl_load(tmp, "qfn", "qwen4exp family hook rejects LFM3 config fail-closed",
                [](const fs::path& d) { mutate_manifest(d, [](std::string s) { return replace_once(s, "\"lfm3\"", "\"qwen4exp\""); }); },
                "expected 'qwen4exp'");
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


    // ---- canonical single-file UHX3PACK v1 schema (packfmt fixture @ dd955f 7decf201a)
    {
        const fs::path fixture = find_canonical_fixture();
        check(!fixture.empty(), "canonical packfmt synthetic.exl3pack fixture located");
        if (!fixture.empty()) {
            Exl3Pack cp;
            std::string err;
            const bool ok = load_exl3_pack(fixture.string(), cp, err);
            check(ok, "canonical synthetic.exl3pack fixture loads" + (ok ? std::string() : ": " + err));
            if (ok) {
                check(cp.schema == Exl3PackSchema::CanonicalSingleFileV1 && cp.manifest.format == "uh-exl3-pack" &&
                          cp.manifest.version == 1 && cp.pack_path == fs::weakly_canonical(fixture).string(),
                      "canonical schema/header identified");
                check(cp.matrices.size() == 4 && cp.dense.size() == 1 && cp.embeddings.size() == 2 &&
                          cp.expert_layouts.size() == 1 && cp.aux_files.size() == 3,
                      "canonical descriptors: 4 matrices, 1 dense, 2 embeddings, 1 expert layout, 3 aux files");
                bool saw_q = false, saw_half = false, saw_mcg = false;
                for (const auto& m : cp.matrices) {
                    if (m.name == "model.layers.0.self_attn.q_proj") {
                        saw_q = m.k == 256 && m.n == 256 && m.k2 == 8 && m.cb == 2 &&
                                m.type_id == 58184 && m.bias_bytes == 512 && m.bias_offset != 0;
                    }
                    if (m.name == "model.layers.0.self_attn.k_proj")
                        saw_half = m.k2 == 3 && m.cb == 2 && m.type_id == 58179;
                    if (m.name == "model.layers.0.self_attn.v_proj")
                        saw_mcg = m.k2 == 6 && m.cb == 1 && m.type_id == 58150;
                }
                check(saw_q && saw_half && saw_mcg,
                      "canonical half-step k2=3, mcg, mul1 bias-bearing matrix descriptors parsed");
                check(cp.dense[0].name == "model.norm.weight" && cp.dense[0].dtype == "F16" && cp.dense[0].rows == 256 &&
                          cp.dense[0].shape.size() == 1 && cp.dense[0].shape[0] == 256,
                      "canonical dense descriptor dtype/rows/shape");
                bool tok_emb = false, ngram = false;
                for (const auto& e : cp.embeddings) {
                    if (e.kind == Exl3EmbeddingKind::TokenEmbedding) {
                        tok_emb = e.name == "model.embed_tokens" && e.rows == 8 && e.dim == 256 && e.K == 2 &&
                                  e.groups == 1 && e.row_bytes == 66 && e.signs_bytes == 512 && e.swappable;
                    }
                    if (e.kind == Exl3EmbeddingKind::NgramTable) {
                        ngram = e.rows == 16 && e.dim == 160 && e.K == 2 && e.num_heads == 4 &&
                                e.row_words == 21 && e.head_bias_bytes == 1280 &&
                                e.hash_json.find("\"codebook\":\"mul1\"") != std::string::npos;
                    }
                }
                check(tok_emb && ngram, "canonical token-embedding and ngram descriptors parsed");
                const auto& lay = cp.expert_layouts[0];
                check(lay.name == "layers.0.experts" && lay.layer == 0 && lay.n_experts == 2 && lay.n_embd == 256 &&
                          lay.n_ff == 128 && lay.roles.size() == 3 && lay.records.size() == 2 &&
                          lay.records[0].gu_type == 58182 && lay.records[0].d_type == 58180 &&
                          lay.records[1].gu_type == 58184 && lay.records[1].d_type == 58179 &&
                          lay.records[0].offset % 64 == 0 && lay.records[0].blob_bytes > 0,
                      "canonical v8 per-expert mixed-rate layout records parsed");
                check(cp.config_embedded && cp.tokenizer_embedded &&
                          cp.config_source == "manifest:model_config" &&
                          cp.tokenizer_source == "aux:tokenizer.json" && !cp.config_json.empty() &&
                          !cp.tokenizer_json.empty() && !cp.model_config_json.empty() &&
                          !cp.raw_manifest_json.empty(),
                      "canonical embedded config/tokenizer/raw manifest surface populated");
            }
            check_pack_cli(fixture.string());

            // selection auto-detects/validates the canonical single-file pack directly
            Exl3SelectRequest req;
            req.cli.model = fixture.string();
            Exl3Selection sel;
            const bool sel_ok = select_model_source(req, sel, err);
            check(sel_ok && sel.format == ModelSourceFormat::Exl3Pack &&
                      sel.pack_schema == Exl3PackSchema::CanonicalSingleFileV1 && sel.exl3_validated &&
                      sel.pack_path == fs::weakly_canonical(fixture).string() && !sel.config_json.empty() &&
                      !sel.tokenizer_json.empty(),
                  "selection auto-detects canonical single-file EXL3 pack" +
                      (sel_ok ? std::string() : ": " + err));

            // canonical family-empty override validation + single-read content propagation
            const fs::path garbage_cfg = tmp.path / "canonical-garbage-config.json";
            const fs::path garbage_tok = tmp.path / "canonical-garbage-tokenizer.json";
            write_text(garbage_cfg, "not json {{{");
            write_text(garbage_tok, "garbage tok");
            std::string gcfg, gtok, gerr;
            check(!resolve_exl3_assets(cp, garbage_cfg.string(), "", gcfg, gtok, gerr) &&
                      gerr.find("JSON byte") != std::string::npos,
                  "canonical family-empty garbage config override refused by resolve_exl3_assets");
            check(!resolve_exl3_assets(cp, "", garbage_tok.string(), gcfg, gtok, gerr) &&
                      gerr.find("JSON byte") != std::string::npos,
                  "canonical family-empty garbage tokenizer override refused by resolve_exl3_assets");
            Exl3SelectRequest greq;
            greq.cli.pack = fixture.string();
            greq.cli.config = garbage_cfg.string();
            Exl3Selection gsel;
            check(!select_model_source(greq, gsel, gerr),
                  "selection refuses canonical family-empty garbage config override");
            greq.cli.config.clear();
            greq.cli.tokenizer = garbage_tok.string();
            check(!select_model_source(greq, gsel, gerr),
                  "selection refuses canonical family-empty garbage tokenizer override");
            const fs::path good_cfg_override = tmp.path / "canonical-override-config.json";
            const fs::path good_tok_override = tmp.path / "canonical-override-tokenizer.json";
            write_text(good_cfg_override, kValidConfig);
            write_text(good_tok_override, kValidTokenizer);
            greq.cli.config = good_cfg_override.string();
            greq.cli.tokenizer = good_tok_override.string();
            Exl3Selection osel;
            const bool ov_ok = select_model_source(greq, osel, gerr);
            check(ov_ok && osel.config_path == fs::absolute(good_cfg_override).lexically_normal().string() &&
                      osel.tokenizer_path == fs::absolute(good_tok_override).lexically_normal().string() &&
                      osel.config_json == kValidConfig && osel.tokenizer_json == kValidTokenizer,
                  "canonical valid overrides propagate validated content without duplicate reread" +
                      (ov_ok ? std::string() : ": " + gerr));

            // canonical family positive: model_config model_type lfm3 + BPE tokenizer aux
            const fs::path lfm_pack = tmp.path / "canonical-lfm3.exl3pack";
            write_canonical_pack(
                lfm_pack, {{"tokenizer.json", kValidTokenizer}},
                [&](const std::map<std::string, std::pair<uint64_t, uint64_t>>& offs, uint64_t) {
                    const auto& t = offs.at("tokenizer.json");
                    return std::string(
                               R"({"format":"uh-exl3-pack","version":1,"model_config":)" + std::string(kValidConfig) +
                               R"(,"tensors":[],"files":[{"name":"tokenizer.json","blob_offset":)") +
                           std::to_string(t.first) + R"(,"blob_bytes":)" + std::to_string(t.second) + "}]}";
                });
            Exl3Pack lfm;
            check(load_exl3_pack(lfm_pack.string(), lfm, err) && lfm.manifest.family == "lfm3" &&
                      lfm.exl3_tensors == 0 && lfm.config_embedded,
                  "canonical LFM3 pack (model_config model_type + tokenizer aux) validates family hook" +
                      (err.empty() ? std::string() : ": " + err));

            // canonical family positive via aux config.json fallback
            const fs::path auxcfg_pack = tmp.path / "canonical-auxcfg.exl3pack";
            write_canonical_pack(
                auxcfg_pack, {{"config.json", kValidConfig}, {"tokenizer.json", kValidTokenizer}},
                [&](const std::map<std::string, std::pair<uint64_t, uint64_t>>& offs, uint64_t) {
                    const auto& c = offs.at("config.json");
                    const auto& t = offs.at("tokenizer.json");
                    return std::string(R"({"format":"uh-exl3-pack","version":1,"tensors":[],"files":[)") +
                           R"({"name":"config.json","blob_offset":)" + std::to_string(c.first) +
                           R"(,"blob_bytes":)" + std::to_string(c.second) + R"(},{"name":"tokenizer.json","blob_offset":)" +
                           std::to_string(t.first) + R"(,"blob_bytes":)" + std::to_string(t.second) + "}]}";
                });
            Exl3Pack auxcfg;
            check(load_exl3_pack(auxcfg_pack.string(), auxcfg, err) && auxcfg.manifest.family == "lfm3" &&
                      auxcfg.config_source == "aux:config.json",
                  "canonical pack derives family from aux config.json model_type" +
                      (err.empty() ? std::string() : ": " + err));

            // canonical qwen4exp (QFN) family positive + fail-closed config/tokenizer negctls
            auto qfn_pack_with = [&](const std::string& name, const std::string& cfg, const std::string& tok,
                                     const std::string& declared_family = "") {
                const fs::path pk = tmp.path / name;
                write_canonical_pack(
                    pk, {{"tokenizer.json", tok}},
                    [&](const std::map<std::string, std::pair<uint64_t, uint64_t>>& offs, uint64_t) {
                        const auto& t = offs.at("tokenizer.json");
                        const std::string fam =
                            declared_family.empty() ? std::string() : ("\"family\":\"" + declared_family + "\",");
                        return std::string(R"({"format":"uh-exl3-pack","version":1,)" + fam +
                                           R"("model_config":)" + cfg +
                                           R"(,"tensors":[],"files":[{"name":"tokenizer.json","blob_offset":)") +
                               std::to_string(t.first) + R"(,"blob_bytes":)" + std::to_string(t.second) + "}]}";
                    });
                return pk;
            };
            const fs::path qfn_pack = qfn_pack_with("canonical-qfn.exl3pack", kValidQwen4Config, kValidTokenizer);
            Exl3Pack qfn;
            check(load_exl3_pack(qfn_pack.string(), qfn, err) && qfn.manifest.family == "qwen4exp" &&
                      qfn.config_embedded,
                  "canonical QFN pack validates qwen4exp family hook" + (err.empty() ? std::string() : ": " + err));

            const fs::path qfn_nested_pack =
                qfn_pack_with("canonical-qfn-nested.exl3pack", kValidQwen4NestedConfig, kValidTokenizer);
            Exl3Pack qfn_nested;
            check(load_exl3_pack(qfn_nested_pack.string(), qfn_nested, err) &&
                      qfn_nested.manifest.family == "qwen4exp",
                  "canonical QFN pack validates nested text_config" +
                      (err.empty() ? std::string() : ": " + err));

            Exl3Pack badp;
            auto expect_qfn_refused = [&](const std::string& name, const std::string& cfg,
                                          const std::string& tok, const std::string& needle) {
                const fs::path pk = qfn_pack_with(name, cfg, tok);
                Exl3Pack out;
                std::string e;
                check(!load_exl3_pack(pk.string(), out, e) && e.find(needle) != std::string::npos,
                      name + " refused [" + e + "]");
            };
            expect_qfn_refused("qfn-missing-hidden",
                               replace_once(kValidQwen4Config, "\"hidden_size\": 2560,\n  ", ""),
                               kValidTokenizer, "missing required key 'hidden_size'");
            expect_qfn_refused("qfn-bad-layertype",
                               replace_once(kValidQwen4Config, "\"linear_attention\"", "\"mystery\""),
                               kValidTokenizer, "linear_attention or full_attention");
            expect_qfn_refused("qfn-bad-arch",
                               replace_once(kValidQwen4Config, "\"Qwen4ExpForCausalLM\"", "\"Qwen3ForCausalLM\""),
                               kValidTokenizer, "'architectures' must name");
            expect_qfn_refused("qfn-missing-experts",
                               replace_once(kValidQwen4Config, "  \"num_experts\": 8,\n", ""),
                               kValidTokenizer, "missing required key (one of 'num_experts'");
            expect_qfn_refused("qfn-missing-eps",
                               replace_once(kValidQwen4Config, "  \"rms_norm_eps\": 1e-06,\n", ""),
                               kValidTokenizer, "missing required key 'rms_norm_eps'");
            // derived family comes from model_type, so an unknown model_type refuses as unknown family
            expect_qfn_refused("qfn-wrong-modeltype-derived",
                               replace_once(kValidQwen4Config, "\"model_type\": \"qwen4exp\"",
                                            "\"model_type\": \"llama\""),
                               kValidTokenizer, "unsupported EXL3 model family (architecture 'llama')");
            // an explicit manifest family qwen4exp with a mismatched config model_type refuses in the family hook
            {
                const fs::path pk = qfn_pack_with(
                    "qfn-wrong-modeltype.exl3pack",
                    replace_once(kValidQwen4Config, "\"model_type\": \"qwen4exp\"", "\"model_type\": \"llama\""),
                    kValidTokenizer, "qwen4exp");
                Exl3Pack out;
                std::string e;
                check(!load_exl3_pack(pk.string(), out, e) && e.find("expected 'qwen4exp'") != std::string::npos,
                      "qfn-wrong-modeltype refused [" + e + "]");
            }
            expect_qfn_refused("qfn-non-bpe-tokenizer", kValidQwen4Config,
                               R"({"version":"1.0","model":{"type":"WordPiece"}})",
                               "QFN tokenizer model.type must be 'BPE'");

            // legacy directory pack with a valid qwen4exp family/config also loads
            {
                const Pack qp = make_valid_pack(tmp.path, "qfn-legacy");
                write_text(qp.dir / "config.json", kValidQwen4Config);
                mutate_manifest(qp.dir, [](std::string m) {
                    return replace_once(m, "\"lfm3\"", "\"qwen4exp\"");
                });
                Exl3Pack ql;
                std::string e;
                check(load_exl3_pack(qp.dir.string(), ql, e) && ql.manifest.family == "qwen4exp",
                      "legacy qwen4exp family pack validates" + (e.empty() ? std::string() : ": " + e));
            }

            const fs::path unk_fam_pack = tmp.path / "canonical-unknown-family.exl3pack";
            write_canonical_pack(
                unk_fam_pack, {{"tokenizer.json", kValidTokenizer}},
                [&](const std::map<std::string, std::pair<uint64_t, uint64_t>>& offs, uint64_t) {
                    const auto& t = offs.at("tokenizer.json");
                    return std::string(
                               R"({"format":"uh-exl3-pack","version":1,"family":"llama","model_config":)" +
                               std::string(kValidConfig) +
                               R"(,"tensors":[],"files":[{"name":"tokenizer.json","blob_offset":)") +
                           std::to_string(t.first) + R"(,"blob_bytes":)" + std::to_string(t.second) + "}]}";
                });
            check(!load_exl3_pack(unk_fam_pack.string(), badp, err) &&
                      err.find("unsupported EXL3 model family") != std::string::npos,
                  "canonical unknown declared family explicit refusal");

            const fs::path no_tok_pack = tmp.path / "canonical-no-tokenizer.exl3pack";
            write_canonical_pack(no_tok_pack, {{"config.json", kValidConfig}},
                                 [&](const std::map<std::string, std::pair<uint64_t, uint64_t>>& offs, uint64_t) {
                                     const auto& c = offs.at("config.json");
                                     return std::string(
                                                R"({"format":"uh-exl3-pack","version":1,"tensors":[],"files":[{"name":"config.json","blob_offset":)") +
                                            std::to_string(c.first) + R"(,"blob_bytes":)" + std::to_string(c.second) + "}]}";
                                 });
            check(!load_exl3_pack(no_tok_pack.string(), badp, err) && err.find("no tokenizer.json aux file") != std::string::npos,
                  "canonical pack missing tokenizer aux refused");

            const fs::path no_cfg_pack = tmp.path / "canonical-no-config.exl3pack";
            write_canonical_pack(no_cfg_pack, {{"tokenizer.json", kValidTokenizer}},
                                 [&](const std::map<std::string, std::pair<uint64_t, uint64_t>>& offs, uint64_t) {
                                     const auto& t = offs.at("tokenizer.json");
                                     return std::string(
                                                R"({"format":"uh-exl3-pack","version":1,"tensors":[],"files":[{"name":"tokenizer.json","blob_offset":)") +
                                            std::to_string(t.first) + R"(,"blob_bytes":)" + std::to_string(t.second) + "}]}";
                                 });
            check(!load_exl3_pack(no_cfg_pack.string(), badp, err) && err.find("no config") != std::string::npos,
                  "canonical pack missing config refused");

            // canonical negative controls built from the canonical fixture bytes
            const std::vector<uint8_t> good = read_bytes(fixture);
            const std::string good_manifest = canonical_manifest_of(good);
            auto neg_pack = [&](const std::string& name, const std::vector<uint8_t>& bytes,
                                const std::string& what, const std::string& needle) {
                const fs::path p = tmp.path / (name + ".exl3pack");
                write_bytes(p, bytes.data(), bytes.size());
                Exl3Pack o;
                std::string e;
                const bool ok = load_exl3_pack(p.string(), o, e);
                check(!ok && e.find(needle) != std::string::npos,
                      what + (ok ? " (accepted!)" : " [" + e + "]"));
            };
            auto mut_hdr = [&](size_t at, uint32_t v) {
                std::vector<uint8_t> b = good;
                t_put32(b, at, v);
                return b;
            };
            auto mut_hdr64 = [&](size_t at, uint64_t v) {
                std::vector<uint8_t> b = good;
                t_put64(b, at, v);
                return b;
            };
            auto mut_man = [&](const std::string& from, const std::string& to) {
                return rewrite_canonical_manifest(good, replace_once(good_manifest, from, to));
            };

            {
                std::vector<uint8_t> b = good;
                b[0] = 'X';
                neg_pack("c-bad-magic", b, "canonical bad magic refused", "bad magic");
            }
            {
                std::vector<uint8_t> b(good.begin(), good.begin() + 40);
                write_text(tmp.path / "c-short.exl3pack", std::string(reinterpret_cast<const char*>(b.data()), b.size()));
                Exl3Pack o;
                std::string e;
                check(!load_exl3_pack((tmp.path / "c-short.exl3pack").string(), o, e) &&
                          e.find("shorter than header") != std::string::npos,
                      "canonical truncated header refused");
            }
            neg_pack("c-version", mut_hdr(8, 2), "canonical version 2 refused", "unsupported format version");
            neg_pack("c-hdrbytes", mut_hdr(12, 64), "canonical header_bytes != 80 refused", "bad header_bytes");
            neg_pack("c-flags", mut_hdr(16, 1), "canonical non-zero flags refused", "unsupported header flags");
            neg_pack("c-reserved0", mut_hdr(20, 1), "canonical reserved0 non-zero refused", "reserved field is non-zero");
            neg_pack("c-reserved1", mut_hdr(76, 1), "canonical reserved1 non-zero refused", "reserved field is non-zero");
            neg_pack("c-align", mut_hdr(72, 24), "canonical non-power-of-two alignment refused", "bad alignment");
            neg_pack("c-align-small", mut_hdr(72, 8), "canonical alignment below 16 refused", "bad alignment");
            neg_pack("c-align-large", mut_hdr(72, 2u << 20), "canonical alignment above 1 MiB refused", "bad alignment");
            neg_pack("c-filesize", mut_hdr64(64, good.size() + 1), "canonical file_bytes mismatch refused",
                     "file size != header file_bytes");
            neg_pack("c-dataoffset", mut_hdr64(56, 129), "canonical unaligned data_offset refused", "bad data_offset");
            neg_pack("c-dataoffset-small", mut_hdr64(56, 64), "canonical data_offset inside header refused",
                     "bad data_offset");
            neg_pack("c-manifest-overlap", mut_hdr64(40, t_rd64(good, 24)),
                     "canonical manifest/tables overlap refused", "manifest/tables overlap");
            neg_pack("c-manifest-header", mut_hdr64(24, 32),
                     "canonical manifest_offset below header refused", "section overlaps header");
            neg_pack("c-bad-json", rewrite_canonical_manifest(good, "{\"format\":\"uh-exl3-pack\","),
                     "canonical malformed manifest JSON refused", "JSON byte");
            neg_pack("c-bad-format", mut_man("\"format\":\"uh-exl3-pack\"", "\"format\":\"exl3-pack\""),
                     "canonical wrong manifest format refused", "format/version mismatch");
            neg_pack("c-bad-version", mut_man("],\"version\":1}", "],\"version\":2}"),
                     "canonical wrong manifest version refused", "format/version mismatch");
            neg_pack("c-bad-k2", mut_man("\"k2\":8", "\"k2\":9"),
                     "canonical invalid k2=9 refused", "bad k2/cb");
            neg_pack("c-bad-typeid", mut_man("\"type_id\":58184", "\"type_id\":58185"),
                     "canonical type_id mismatch refused", "type_id does not match");
            {
                std::string m = replace_once(good_manifest, "\"cb\":2,\"k\":128,\"k2\":3",
                                             "\"cb\":1,\"k\":128,\"k2\":3");
                m = replace_once(m, "\"type_id\":58179", "\"type_id\":58147");
                neg_pack("c-halfstep-cb", rewrite_canonical_manifest(good, m),
                         "canonical half-step k2 with non-mul1 cb refused", "half-step k2 requires mul1 (cb=2)");
            }
            neg_pack("c-bad-bias", mut_man("\"bias_bytes\":512", "\"bias_bytes\":510"),
                     "canonical bias_bytes != 2*n refused", "bias_bytes != 2*n");
            neg_pack("c-ngram-dim-overflow", mut_man("\"dim\":160", "\"dim\":9223372036854775807"),
                     "canonical ngram INT64_MAX dim overflow refused", "bad ngram shape/K");
            neg_pack("c-manifest-align", mut_hdr64(24, t_rd64(good, 24) + 4),
                     "canonical manifest_offset 8-byte misalignment refused",
                     "manifest/tables offset not 8-byte aligned");
            neg_pack("c-tables-align", mut_hdr64(40, t_rd64(good, 40) + 4),
                     "canonical tables_offset 8-byte misalignment refused",
                     "manifest/tables offset not 8-byte aligned");
            neg_pack("c-bad-dense-dtype", mut_man("\"dtype\":\"F16\"", "\"dtype\":\"F32\""),
                     "canonical dense shape*dtype mismatch refused", "shape*dtype size");
            neg_pack("c-bad-ngram-codebook", mut_man("\"hash\":{\"codebook\":\"mul1\"", "\"hash\":{\"codebook\":\"mcg\""),
                     "canonical ngram non-mul1 hash codebook refused", "ngram hash codebook must be 'mul1'");
            neg_pack("c-dup-name", mut_man("\"name\":\"model.layers.0.self_attn.k_proj\"",
                                           "\"name\":\"model.layers.0.self_attn.q_proj\""),
                     "canonical duplicate tensor name refused", "duplicate tensor name");
            neg_pack("c-bad-kind", mut_man("\"kind\":\"dense\"", "\"kind\":\"fp8\""),
                     "canonical unknown tensor kind refused", "unknown tensor kind");
            neg_pack("c-unsafe-aux", mut_man("\"name\":\"config.json\"", "\"name\":\"../config.json\""),
                     "canonical unsafe aux traversal name refused", "bad/unsafe aux file entry");
            neg_pack("c-dup-aux", mut_man("\"name\":\"tokenizer.json\"", "\"name\":\"config.json\""),
                     "canonical duplicate aux file name refused", "duplicate aux file name");
            neg_pack("c-expert-table", mut_man("\"table_offset\":129816", "\"table_offset\":129000"),
                     "canonical expert table outside tables section refused", "not contained in header tables section");
            {
                std::vector<uint8_t> b = good;
                const uint64_t tables_off = t_rd64(good, 40);
                b[static_cast<size_t>(tables_off + 16)] = 0;
                b[static_cast<size_t>(tables_off + 17)] = 0;
                neg_pack("c-expert-type", b, "canonical invalid expert record type tag refused",
                         "invalid expert type tag");
            }
            {
                std::vector<uint8_t> b = good;
                const uint64_t tables_off = t_rd64(good, 40);
                b[static_cast<size_t>(tables_off + 22)] = 1;
                neg_pack("c-expert-flags", b, "canonical non-zero expert record flags refused",
                         "bad record placement/flags/reserved");
            }
            {
                std::vector<uint8_t> b = good;
                const uint64_t tables_off = t_rd64(good, 40);
                b[static_cast<size_t>(tables_off + 24)] = 1;
                neg_pack("c-expert-reserved", b, "canonical non-zero expert record reserved refused",
                         "bad record placement/flags/reserved");
            }
        }
    }

    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
