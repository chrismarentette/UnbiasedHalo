#include "gguf_vocab.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void check(bool ok, const char * msg) {
    if (!ok) {
        std::cerr << "FAIL: " << msg << '\n';
        std::exit(1);
    }
}

void write_u32(std::vector<uint8_t> & b, uint32_t v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof(v));
}

void write_i32(std::vector<uint8_t> & b, int32_t v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof(v));
}

void write_u64(std::vector<uint8_t> & b, uint64_t v) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof(v));
}

void write_str(std::vector<uint8_t> & b, const std::string & s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void write_kv_str(std::vector<uint8_t> & b, const std::string & k, const std::string & v) {
    write_str(b, k);
    write_u32(b, GGUF_TYPE_STRING);
    write_str(b, v);
}

void write_kv_u32(std::vector<uint8_t> & b, const std::string & k, uint32_t v) {
    write_str(b, k);
    write_u32(b, GGUF_TYPE_UINT32);
    write_u32(b, v);
}

void write_kv_i32(std::vector<uint8_t> & b, const std::string & k, int32_t v) {
    write_str(b, k);
    write_u32(b, GGUF_TYPE_INT32);
    write_i32(b, v);
}

void write_kv_str_arr(std::vector<uint8_t> & b, const std::string & k, const std::vector<std::string> & arr) {
    write_str(b, k);
    write_u32(b, GGUF_TYPE_ARRAY);
    write_u32(b, GGUF_TYPE_STRING);
    write_u64(b, arr.size());
    for (const auto & s : arr) {
        write_str(b, s);
    }
}

void write_kv_i32_arr(std::vector<uint8_t> & b, const std::string & k, const std::vector<int32_t> & arr) {
    write_str(b, k);
    write_u32(b, GGUF_TYPE_ARRAY);
    write_u32(b, GGUF_TYPE_INT32);
    write_u64(b, arr.size());
    for (int32_t v : arr) {
        write_i32(b, v);
    }
}

void write_tensor_info(std::vector<uint8_t> & b, const std::string & name, uint32_t ggml_type) {
    write_str(b, name);
    write_u32(b, 2);   // n_dims
    write_u64(b, 16);  // dim0
    write_u64(b, 16);  // dim1
    write_u32(b, ggml_type);
    write_u64(b, 0);   // offset
}

void write_file(const std::filesystem::path & p, const std::vector<uint8_t> & data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    check(out.good(), "open temp file for writing");
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    check(out.good(), "write temp file");
}

void expect_kv_fail(const std::filesystem::path & p, const std::vector<uint8_t> & data, const char * msg) {
    write_file(p, data);
    std::string err;
    gguf_context * gg = gguf_load_kv_only(p.string(), err);
    if (gg != nullptr) {
        gguf_free(gg);
    }
    check(gg == nullptr, msg);
    check(!err.empty(), "failure path must populate err");
}

std::vector<uint8_t> make_header(uint32_t version, uint64_t n_tensors, uint64_t n_kv) {
    std::vector<uint8_t> b;
    b.insert(b.end(), {'G', 'G', 'U', 'F'});
    write_u32(b, version);
    write_u64(b, n_tensors);
    write_u64(b, n_kv);
    return b;
}

} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("gguf_vocab_test_tmp_" + std::to_string(static_cast<long>(::getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    // 1. Positive test: valid GGUF v3 with custom ggml_type 103 & 101 and valid alignment=32.
    const auto good_path = dir / "custom_quant.gguf";
    {
        auto b = make_header(3, 2, 9);
        write_kv_u32(b, "general.alignment", 32);
        write_kv_str(b, "general.architecture", "hy_v4");
        write_kv_str(b, "tokenizer.ggml.model", "gpt2");
        write_kv_str_arr(b, "tokenizer.ggml.tokens", {"<bos>", "<eos>", "hello", "world"});
        write_kv_i32_arr(b, "tokenizer.ggml.token_type", {3, 3, 1, 1});
        write_kv_str_arr(b, "tokenizer.ggml.merges", {"h ello"});
        write_kv_u32(b, "tokenizer.ggml.bos_token_id", 0);
        write_kv_u32(b, "tokenizer.ggml.eos_token_id", 1);
        write_kv_str(b, "tokenizer.chat_template", "{{ messages[0].content }}");
        write_tensor_info(b, "output.weight", 103);
        write_tensor_info(b, "token_embd.weight", 101);
        write_file(good_path, b);
    }

    std::string err;
    gguf_context * gg = gguf_load_kv_only(good_path.string(), err);
    check(gg != nullptr, "gguf_load_kv_only should succeed on custom ggml_type 101/103");
    check(err.empty(), "err should be empty on success");
    check(gguf_get_n_tensors(gg) == 0, "gguf_load_kv_only should return 0 tensors");
    const int64_t arch_id = gguf_find_key(gg, "general.architecture");
    check(arch_id >= 0 && std::string(gguf_get_val_str(gg, arch_id)) == "hy_v4", "arch preserved");
    gguf_free(gg);

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    bool is_hy4 = false;
    llama_model * model = load_gguf_vocab_only(good_path.string(), mparams, err, &is_hy4);
    check(model != nullptr, "load_gguf_vocab_only should succeed on custom ggml_type 101/103");
    check(is_hy4, "hy_v4 should set is_hy4_out=true");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    check(vocab != nullptr, "vocab should be non-null");
    check(llama_vocab_n_tokens(vocab) == 4, "vocab size should be 4");
    llama_model_free(model);

    // 2. Positive test: real-shaped Hy4-Flash GGUF (no eot_token_id KV; hy_EOT at 120008).
    const auto hy4_path = dir / "hy4_flash_real_shape.gguf";
    {
        constexpr size_t n_toks = 120026;
        std::vector<std::string> tokens;
        tokens.reserve(n_toks);
        std::vector<int32_t> types(n_toks, 1);
        for (size_t i = 0; i < n_toks; ++i) {
            tokens.push_back("t" + std::to_string(i));
        }
        tokens[120000] = "<bos>";
        types[120000]  = 3;
        tokens[120002] = "<pad>";
        types[120002]  = 3;
        tokens[120008] = "<\xef\xbd\x9chy_EOT\xef\xbd\x9c>"; // <｜hy_EOT｜>
        types[120008]  = 3;
        tokens[120025] = "<eos>";
        types[120025]  = 3;

        auto b = make_header(3, 1, 10);
        write_kv_str(b, "general.architecture", "hy_v4_flash");
        write_kv_u32(b, "split.count", 3);
        write_kv_str(b, "tokenizer.ggml.model", "gpt2");
        write_kv_str(b, "tokenizer.ggml.pre", "hy_v4");
        write_kv_str_arr(b, "tokenizer.ggml.tokens", tokens);
        write_kv_i32_arr(b, "tokenizer.ggml.token_type", types);
        write_kv_str_arr(b, "tokenizer.ggml.merges", {"t0 t1"});
        write_kv_u32(b, "tokenizer.ggml.bos_token_id", 120000);
        write_kv_u32(b, "tokenizer.ggml.eos_token_id", 120025);
        write_kv_u32(b, "tokenizer.ggml.padding_token_id", 120002);
        write_tensor_info(b, "output.weight", 103);
        write_file(hy4_path, b);
    }
    err.clear();
    is_hy4 = false;
    model = load_gguf_vocab_only(hy4_path.string(), mparams, err, &is_hy4);
    check(model != nullptr, "load_gguf_vocab_only should succeed on hy_v4_flash shape");
    check(is_hy4, "hy_v4_flash must set is_hy4_out=true");
    vocab = llama_model_get_vocab(model);
    check(vocab != nullptr, "hy4 vocab non-null");
    check(llama_vocab_n_tokens(vocab) == 120026, "hy4 vocab size == 120026");
    check(llama_vocab_bos(vocab) == 120000, "hy4 bos == 120000");
    check(llama_vocab_eos(vocab) == 120025, "hy4 eos == 120025");
    check(llama_vocab_pad(vocab) == 120002, "hy4 pad == 120002");
    check(llama_vocab_eot(vocab) == 120008, "hy4 eot must be registered as 120008");
    check(llama_vocab_is_eog(vocab, 120008), "hy4 token 120008 must be EOG");
    check(llama_vocab_is_eog(vocab, 120025), "hy4 eos 120025 must be EOG");
    check(!llama_vocab_is_eog(vocab, 120000), "hy4 bos 120000 must not be EOG");
    llama_model_free(model);

    // 3. Negative control: invalid magic fails closed.
    expect_kv_fail(dir / "bad_magic.gguf", {'B', 'A', 'D', '!', 3, 0, 0, 0}, "invalid magic must fail closed");

    // 4. Negative control: truncated KV section fails closed.
    {
        auto b = make_header(3, 0, 2);
        write_u64(b, 20); // claims 20-byte key
        b.insert(b.end(), {'a', 'b', 'c'});
        expect_kv_fail(dir / "truncated.gguf", b, "truncated KV must fail closed");
    }

    // 5. Negative control: unsupported GGUF version fails closed.
    expect_kv_fail(dir / "bad_version.gguf", make_header(99, 0, 0), "unsupported version must fail closed");

    // 6. Negative controls: malformed general.alignment must fail closed (never SIGABRT).
    {
        auto b = make_header(3, 0, 1);
        write_kv_u32(b, "general.alignment", 0);
        expect_kv_fail(dir / "align_zero.gguf", b, "general.alignment=0 must fail closed");
    }
    {
        auto b = make_header(3, 0, 1);
        write_kv_u32(b, "general.alignment", 3);
        expect_kv_fail(dir / "align_nonpow2.gguf", b, "non-power-of-2 general.alignment must fail closed");
    }
    {
        auto b = make_header(3, 0, 1);
        write_kv_u32(b, "general.alignment", 1u << 21);
        expect_kv_fail(dir / "align_too_big.gguf", b, "general.alignment > 1<<20 must fail closed");
    }
    {
        auto b = make_header(3, 0, 1);
        write_kv_i32(b, "general.alignment", 32);
        expect_kv_fail(dir / "align_i32.gguf", b, "non-u32 (int32) general.alignment must fail closed");
    }
    {
        auto b = make_header(3, 0, 1);
        write_kv_str(b, "general.alignment", "32");
        expect_kv_fail(dir / "align_str.gguf", b, "non-u32 (string) general.alignment must fail closed");
    }

    // 7. Negative control: duplicate KV key fails closed.
    {
        auto b = make_header(3, 0, 2);
        write_kv_str(b, "general.architecture", "llama");
        write_kv_str(b, "general.architecture", "hy_v4_flash");
        expect_kv_fail(dir / "dup_key.gguf", b, "duplicate KV key must fail closed");
    }

    // 8. Negative control: embedded NUL byte in KV key fails closed.
    {
        auto b = make_header(3, 0, 1);
        write_kv_str(b, std::string("a\0b", 3), "val");
        expect_kv_fail(dir / "nul_key.gguf", b, "NUL byte in KV key must fail closed");
    }

    // 9. Negative control: oversized string array count in tiny file (DoS amplification guard).
    {
        auto b = make_header(3, 0, 1);
        write_str(b, "k");
        write_u32(b, GGUF_TYPE_ARRAY);
        write_u32(b, GGUF_TYPE_STRING);
        write_u64(b, 16ull * 1024ull * 1024ull); // 49 bytes total claiming 16M strings
        check(b.size() == 49, "DoS string-array fixture should be 49 bytes");
        expect_kv_fail(dir / "dos_str_arr.gguf", b, "oversized string array count must fail closed");
    }

    // 10. Negative control: oversized scalar array count in tiny file.
    {
        auto b = make_header(3, 0, 1);
        write_str(b, "k");
        write_u32(b, GGUF_TYPE_ARRAY);
        write_u32(b, GGUF_TYPE_INT32);
        write_u64(b, 16ull * 1024ull * 1024ull);
        expect_kv_fail(dir / "dos_scalar_arr.gguf", b, "oversized scalar array count must fail closed");
    }

    // 11. Negative control: oversized string length in tiny file.
    {
        auto b = make_header(3, 0, 1);
        write_str(b, "k");
        write_u32(b, GGUF_TYPE_STRING);
        write_u64(b, 16ull * 1024ull * 1024ull);
        expect_kv_fail(dir / "dos_str_len.gguf", b, "oversized string length must fail closed");
    }

    // 12. Negative control: oversized n_kv in tiny file.
    expect_kv_fail(dir / "dos_n_kv.gguf", make_header(3, 0, 100000), "oversized n_kv must fail closed");

    std::filesystem::remove_all(dir);
    std::cout << "gguf_vocab_test PASS\n";
    return 0;
}
