#include "gguf_vocab.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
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

} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "gguf_vocab_test_tmp";
    std::filesystem::create_directories(dir);

    // 1. Positive test: valid GGUF v3 with custom ggml_type 103 & 101 in tensor table.
    const auto good_path = dir / "custom_quant.gguf";
    {
        std::vector<uint8_t> b;
        b.insert(b.end(), {'G', 'G', 'U', 'F'});
        write_u32(b, 3);  // version
        write_u64(b, 2);  // n_tensors (custom types 103 and 101)
        write_u64(b, 8);  // n_kv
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
    llama_model * model = load_gguf_vocab_only(good_path.string(), mparams, err);
    check(model != nullptr, "load_gguf_vocab_only should succeed on custom ggml_type 101/103");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    check(vocab != nullptr, "vocab should be non-null");
    check(llama_vocab_n_tokens(vocab) == 4, "vocab size should be 4");
    llama_model_free(model);

    // 2. Negative control: invalid magic fails closed.
    const auto bad_magic_path = dir / "bad_magic.gguf";
    {
        std::vector<uint8_t> b = {'B', 'A', 'D', '!', 3, 0, 0, 0};
        write_file(bad_magic_path, b);
    }
    err.clear();
    check(gguf_load_kv_only(bad_magic_path.string(), err) == nullptr, "invalid magic must fail closed");
    check(!err.empty(), "invalid magic must populate err");

    // 3. Negative control: truncated KV section fails closed.
    const auto trunc_path = dir / "truncated.gguf";
    {
        std::vector<uint8_t> b;
        b.insert(b.end(), {'G', 'G', 'U', 'F'});
        write_u32(b, 3);  // version
        write_u64(b, 0);  // n_tensors
        write_u64(b, 2);  // n_kv = 2, but only write partial key
        write_u64(b, 20); // claims 20-byte key
        b.insert(b.end(), {'a', 'b', 'c'});
        write_file(trunc_path, b);
    }
    err.clear();
    check(gguf_load_kv_only(trunc_path.string(), err) == nullptr, "truncated KV must fail closed");
    check(!err.empty(), "truncated KV must populate err");

    // 4. Negative control: unsupported GGUF version fails closed.
    const auto bad_ver_path = dir / "bad_version.gguf";
    {
        std::vector<uint8_t> b;
        b.insert(b.end(), {'G', 'G', 'U', 'F'});
        write_u32(b, 99);
        write_u64(b, 0);
        write_u64(b, 0);
        write_file(bad_ver_path, b);
    }
    err.clear();
    check(gguf_load_kv_only(bad_ver_path.string(), err) == nullptr, "unsupported version must fail closed");
    check(!err.empty(), "unsupported version must populate err");

    std::filesystem::remove_all(dir);
    std::cout << "gguf_vocab_test PASS\n";
    return 0;
}
