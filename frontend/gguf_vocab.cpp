#include "gguf_vocab.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <unordered_set>
#include <vector>

namespace {

constexpr uint32_t GGUF_MAGIC_LE      = 0x46554747u; // "GGUF"
constexpr uint32_t GGUF_MIN_VERSION   = 2u;
constexpr uint32_t GGUF_MAX_VERSION   = 3u;
constexpr uint32_t MAX_GGUF_ALIGNMENT = 1u << 20;
constexpr uint32_t HY4_EOT_TOKEN_ID   = 120008u;
constexpr uint64_t MAX_KV_COUNT       = 1000000ull;
constexpr uint64_t MIN_KV_ENTRY_BYTES = 8ull + 1ull + 4ull; // key_len + 1-byte key + type
constexpr uint64_t MAX_KEY_LEN        = 65536ull;
constexpr uint64_t MAX_STR_LEN        = 16ull * 1024ull * 1024ull;
constexpr uint64_t MAX_ARR_COUNT      = 16ull * 1024ull * 1024ull;

struct FileDeleter {
    void operator()(FILE * f) const {
        if (f) {
            std::fclose(f);
        }
    }
};

using FilePtr = std::unique_ptr<FILE, FileDeleter>;
using GgufPtr = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

struct BoundedReader {
    FILE *   f = nullptr;
    uint64_t remaining = 0;

    void read_exact(void * dst, size_t n, const char * what) {
        if (n == 0) {
            return;
        }
        if (static_cast<uint64_t>(n) > remaining) {
            throw std::runtime_error(std::string("truncated GGUF while reading ") + what);
        }
        if (std::fread(dst, 1, n, f) != n) {
            throw std::runtime_error(std::string("truncated GGUF while reading ") + what);
        }
        remaining -= static_cast<uint64_t>(n);
    }

    template <typename T>
    T read_val(const char * what) {
        T v{};
        read_exact(&v, sizeof(T), what);
        return v;
    }

    std::string read_str(uint64_t max_len, const char * what) {
        const uint64_t len = read_val<uint64_t>(what);
        if (len > max_len) {
            throw std::runtime_error(std::string("GGUF string too long for ") + what);
        }
        if (len > remaining) {
            throw std::runtime_error(std::string("GGUF string length exceeds remaining file size for ") + what);
        }
        std::string s(static_cast<size_t>(len), '\0');
        read_exact(s.data(), static_cast<size_t>(len), what);
        return s;
    }
};

size_t scalar_elem_size(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return 8;
        default:
            return 0;
    }
}

std::string gguf_get_str_or_empty(const gguf_context * gg, const char * key) {
    const int64_t id = gguf_find_key(gg, key);
    if (id < 0 || gguf_get_kv_type(gg, id) != GGUF_TYPE_STRING) {
        return {};
    }
    return gguf_get_val_str(gg, id);
}

} // namespace

gguf_context * gguf_load_kv_only(const std::string & path, std::string & err) {
    try {
        FilePtr fp(std::fopen(path.c_str(), "rb"));
        if (!fp) {
            throw std::runtime_error("failed to open file");
        }
        FILE * f = fp.get();
        struct stat st{};
        if (::fstat(::fileno(f), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            throw std::runtime_error("GGUF path is not a readable regular file");
        }
        BoundedReader reader{f, static_cast<uint64_t>(st.st_size)};

        const uint32_t magic = reader.read_val<uint32_t>("magic");
        if (magic != GGUF_MAGIC_LE) {
            throw std::runtime_error("invalid GGUF magic");
        }
        const uint32_t version = reader.read_val<uint32_t>("version");
        if (version < GGUF_MIN_VERSION || version > GGUF_MAX_VERSION) {
            throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
        }
        (void) reader.read_val<uint64_t>("n_tensors"); // intentionally ignored (vocab-only)
        const uint64_t n_kv = reader.read_val<uint64_t>("n_kv");
        if (n_kv > MAX_KV_COUNT || n_kv > reader.remaining / MIN_KV_ENTRY_BYTES) {
            throw std::runtime_error("GGUF n_kv exceeds limit");
        }

        GgufPtr gg(gguf_init_empty(), gguf_free);
        if (!gg) {
            throw std::runtime_error("gguf_init_empty failed");
        }
        std::unordered_set<std::string> seen_keys;
        seen_keys.reserve(static_cast<size_t>(n_kv));

        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = reader.read_str(MAX_KEY_LEN, "kv key");
            if (key.empty()) {
                throw std::runtime_error("empty GGUF kv key");
            }
            if (key.find('\0') != std::string::npos) {
                throw std::runtime_error("GGUF kv key contains NUL byte");
            }
            if (!seen_keys.insert(key).second) {
                throw std::runtime_error("duplicate GGUF kv key: " + key);
            }
            const uint32_t type = reader.read_val<uint32_t>("kv type");
            if (key == "general.alignment" && type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("GGUF general.alignment must be uint32");
            }

            switch (type) {
                case GGUF_TYPE_UINT8:
                    gguf_set_val_u8(gg.get(), key.c_str(), reader.read_val<uint8_t>(key.c_str()));
                    break;
                case GGUF_TYPE_INT8:
                    gguf_set_val_i8(gg.get(), key.c_str(), reader.read_val<int8_t>(key.c_str()));
                    break;
                case GGUF_TYPE_UINT16:
                    gguf_set_val_u16(gg.get(), key.c_str(), reader.read_val<uint16_t>(key.c_str()));
                    break;
                case GGUF_TYPE_INT16:
                    gguf_set_val_i16(gg.get(), key.c_str(), reader.read_val<int16_t>(key.c_str()));
                    break;
                case GGUF_TYPE_UINT32: {
                    const uint32_t v = reader.read_val<uint32_t>(key.c_str());
                    if (key == "general.alignment" &&
                        (v == 0 || (v & (v - 1u)) != 0 || v > MAX_GGUF_ALIGNMENT)) {
                        throw std::runtime_error("invalid GGUF general.alignment: " + std::to_string(v));
                    }
                    gguf_set_val_u32(gg.get(), key.c_str(), v);
                    break;
                }
                case GGUF_TYPE_INT32:
                    gguf_set_val_i32(gg.get(), key.c_str(), reader.read_val<int32_t>(key.c_str()));
                    break;
                case GGUF_TYPE_FLOAT32:
                    gguf_set_val_f32(gg.get(), key.c_str(), reader.read_val<float>(key.c_str()));
                    break;
                case GGUF_TYPE_BOOL: {
                    const uint8_t b = reader.read_val<uint8_t>(key.c_str());
                    gguf_set_val_bool(gg.get(), key.c_str(), b != 0);
                    break;
                }
                case GGUF_TYPE_STRING: {
                    const std::string val = reader.read_str(MAX_STR_LEN, key.c_str());
                    gguf_set_val_str(gg.get(), key.c_str(), val.c_str());
                    break;
                }
                case GGUF_TYPE_UINT64:
                    gguf_set_val_u64(gg.get(), key.c_str(), reader.read_val<uint64_t>(key.c_str()));
                    break;
                case GGUF_TYPE_INT64:
                    gguf_set_val_i64(gg.get(), key.c_str(), reader.read_val<int64_t>(key.c_str()));
                    break;
                case GGUF_TYPE_FLOAT64:
                    gguf_set_val_f64(gg.get(), key.c_str(), reader.read_val<double>(key.c_str()));
                    break;
                case GGUF_TYPE_ARRAY: {
                    const uint32_t elem_type = reader.read_val<uint32_t>("array elem_type");
                    const uint64_t count     = reader.read_val<uint64_t>("array count");
                    if (count > MAX_ARR_COUNT) {
                        throw std::runtime_error("GGUF array count exceeds limit for " + key);
                    }
                    if (elem_type == GGUF_TYPE_STRING) {
                        if (count > reader.remaining / sizeof(uint64_t)) {
                            throw std::runtime_error("GGUF string array count exceeds remaining file size for " + key);
                        }
                        std::vector<std::string> strs;
                        strs.reserve(static_cast<size_t>(count));
                        std::vector<const char *> ptrs;
                        ptrs.reserve(static_cast<size_t>(count));
                        for (uint64_t j = 0; j < count; ++j) {
                            strs.push_back(reader.read_str(MAX_STR_LEN, key.c_str()));
                            ptrs.push_back(strs.back().c_str());
                        }
                        gguf_set_arr_str(gg.get(), key.c_str(), ptrs.data(), static_cast<size_t>(count));
                    } else {
                        const size_t elem_sz = scalar_elem_size(elem_type);
                        if (elem_sz == 0) {
                            throw std::runtime_error("unsupported GGUF array element type " +
                                                     std::to_string(elem_type) + " for " + key);
                        }
                        if (count > (MAX_STR_LEN * 16ull) / elem_sz) {
                            throw std::runtime_error("GGUF array byte size exceeds limit for " + key);
                        }
                        if (count > reader.remaining / elem_sz) {
                            throw std::runtime_error("GGUF array byte size exceeds remaining file size for " + key);
                        }
                        std::vector<uint8_t> buf(static_cast<size_t>(count) * elem_sz);
                        reader.read_exact(buf.data(), buf.size(), key.c_str());
                        gguf_set_arr_data(gg.get(), key.c_str(), static_cast<enum gguf_type>(elem_type),
                                          buf.data(), static_cast<size_t>(count));
                    }
                    break;
                }
                default:
                    throw std::runtime_error("unsupported GGUF kv type " + std::to_string(type) +
                                             " for " + key);
            }
        }

        return gg.release();
    } catch (const std::exception & e) {
        err = path + ": " + e.what();
        return nullptr;
    }
}

llama_model * load_gguf_vocab_only(const std::string & path, llama_model_params params, std::string & err,
                                   bool * is_hy4_out) {
    if (is_hy4_out) {
        *is_hy4_out = false;
    }
    GgufPtr gg(gguf_load_kv_only(path, err), gguf_free);
    if (!gg) {
        return nullptr;
    }
    const std::string m_arch = gguf_get_str_or_empty(gg.get(), "general.architecture");
    const std::string pre    = gguf_get_str_or_empty(gg.get(), "tokenizer.ggml.pre");
    const bool is_hy4        = (m_arch == "hy_v4_flash" || m_arch == "hy_v4");
    if (is_hy4_out) {
        *is_hy4_out = is_hy4;
    }
    if (m_arch == "inkling2" || m_arch == "inkling2_loop") {
        gguf_set_val_str(gg.get(), "general.architecture", "llama");
        if (pre == "inkling2" || pre == "inkling" || pre == "gpt-4o") {
            gguf_set_val_str(gg.get(), "tokenizer.ggml.pre", "granite-embed-multi-97m");
        }
    } else if (m_arch == "qwen4exp" && pre == "qwen4") {
        gguf_set_val_str(gg.get(), "tokenizer.ggml.pre", "qwen35");
    } else if (is_hy4) {
        // Match frontend/hy4_vocab.cpp: Hy4 GGUFs omit tokenizer.ggml.eot_token_id,
        // while <｜hy_EOT｜> (id 120008) terminates generation on the upstream runner.
        const int64_t toks_id = gguf_find_key(gg.get(), "tokenizer.ggml.tokens");
        const size_t n_toks = (toks_id >= 0 && gguf_get_kv_type(gg.get(), toks_id) == GGUF_TYPE_ARRAY &&
                               gguf_get_arr_type(gg.get(), toks_id) == GGUF_TYPE_STRING)
                                  ? gguf_get_arr_n(gg.get(), toks_id)
                                  : 0;
        if (gguf_find_key(gg.get(), "tokenizer.ggml.eot_token_id") < 0 && n_toks > HY4_EOT_TOKEN_ID) {
            gguf_set_val_u32(gg.get(), "tokenizer.ggml.eot_token_id", HY4_EOT_TOKEN_ID);
        }
        // Preserve tokenizer.ggml.pre ("hy_v4" is supported natively by pinned llama.cpp).
        gguf_set_val_str(gg.get(), "general.architecture", "llama");
    } else {
        gguf_set_val_str(gg.get(), "general.architecture", "llama");
    }
    params.vocab_only = true;
    llama_model * model = llama_model_init_from_user(gg.get(), nullptr, nullptr, params);
    if (!model && err.empty()) {
        err = "llama_model_init_from_user failed for vocab-only GGUF " + path;
    }
    return model;
}
