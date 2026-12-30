#include "gguf_vocab.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint32_t GGUF_MAGIC_LE      = 0x46554747u; // "GGUF"
constexpr uint32_t GGUF_MIN_VERSION   = 2u;
constexpr uint32_t GGUF_MAX_VERSION   = 3u;
constexpr uint64_t MAX_KV_COUNT       = 1000000ull;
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

void read_exact(FILE * f, void * dst, size_t n, const char * what) {
    if (n == 0) {
        return;
    }
    if (std::fread(dst, 1, n, f) != n) {
        throw std::runtime_error(std::string("truncated GGUF while reading ") + what);
    }
}

template <typename T>
T read_val(FILE * f, const char * what) {
    T v{};
    read_exact(f, &v, sizeof(T), what);
    return v;
}

std::string read_str(FILE * f, uint64_t max_len, const char * what) {
    const uint64_t len = read_val<uint64_t>(f, what);
    if (len > max_len) {
        throw std::runtime_error(std::string("GGUF string too long for ") + what);
    }
    std::string s(static_cast<size_t>(len), '\0');
    read_exact(f, s.data(), static_cast<size_t>(len), what);
    return s;
}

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

        const uint32_t magic = read_val<uint32_t>(f, "magic");
        if (magic != GGUF_MAGIC_LE) {
            throw std::runtime_error("invalid GGUF magic");
        }
        const uint32_t version = read_val<uint32_t>(f, "version");
        if (version < GGUF_MIN_VERSION || version > GGUF_MAX_VERSION) {
            throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
        }
        (void) read_val<uint64_t>(f, "n_tensors"); // intentionally ignored (vocab-only)
        const uint64_t n_kv = read_val<uint64_t>(f, "n_kv");
        if (n_kv > MAX_KV_COUNT) {
            throw std::runtime_error("GGUF n_kv exceeds limit");
        }

        GgufPtr gg(gguf_init_empty(), gguf_free);
        if (!gg) {
            throw std::runtime_error("gguf_init_empty failed");
        }

        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str(f, MAX_KEY_LEN, "kv key");
            if (key.empty()) {
                throw std::runtime_error("empty GGUF kv key");
            }
            const uint32_t type = read_val<uint32_t>(f, "kv type");

            switch (type) {
                case GGUF_TYPE_UINT8:
                    gguf_set_val_u8(gg.get(), key.c_str(), read_val<uint8_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_INT8:
                    gguf_set_val_i8(gg.get(), key.c_str(), read_val<int8_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_UINT16:
                    gguf_set_val_u16(gg.get(), key.c_str(), read_val<uint16_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_INT16:
                    gguf_set_val_i16(gg.get(), key.c_str(), read_val<int16_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_UINT32:
                    gguf_set_val_u32(gg.get(), key.c_str(), read_val<uint32_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_INT32:
                    gguf_set_val_i32(gg.get(), key.c_str(), read_val<int32_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_FLOAT32:
                    gguf_set_val_f32(gg.get(), key.c_str(), read_val<float>(f, key.c_str()));
                    break;
                case GGUF_TYPE_BOOL: {
                    const uint8_t b = read_val<uint8_t>(f, key.c_str());
                    gguf_set_val_bool(gg.get(), key.c_str(), b != 0);
                    break;
                }
                case GGUF_TYPE_STRING: {
                    const std::string val = read_str(f, MAX_STR_LEN, key.c_str());
                    gguf_set_val_str(gg.get(), key.c_str(), val.c_str());
                    break;
                }
                case GGUF_TYPE_UINT64:
                    gguf_set_val_u64(gg.get(), key.c_str(), read_val<uint64_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_INT64:
                    gguf_set_val_i64(gg.get(), key.c_str(), read_val<int64_t>(f, key.c_str()));
                    break;
                case GGUF_TYPE_FLOAT64:
                    gguf_set_val_f64(gg.get(), key.c_str(), read_val<double>(f, key.c_str()));
                    break;
                case GGUF_TYPE_ARRAY: {
                    const uint32_t elem_type = read_val<uint32_t>(f, "array elem_type");
                    const uint64_t count     = read_val<uint64_t>(f, "array count");
                    if (count > MAX_ARR_COUNT) {
                        throw std::runtime_error("GGUF array count exceeds limit for " + key);
                    }
                    if (elem_type == GGUF_TYPE_STRING) {
                        std::vector<std::string> strs;
                        strs.reserve(static_cast<size_t>(count));
                        std::vector<const char *> ptrs;
                        ptrs.reserve(static_cast<size_t>(count));
                        for (uint64_t j = 0; j < count; ++j) {
                            strs.push_back(read_str(f, MAX_STR_LEN, key.c_str()));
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
                        std::vector<uint8_t> buf(static_cast<size_t>(count) * elem_sz);
                        read_exact(f, buf.data(), buf.size(), key.c_str());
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

llama_model * load_gguf_vocab_only(const std::string & path, llama_model_params params, std::string & err) {
    GgufPtr gg(gguf_load_kv_only(path, err), gguf_free);
    if (!gg) {
        return nullptr;
    }
    const std::string m_arch = gguf_get_str_or_empty(gg.get(), "general.architecture");
    const std::string pre    = gguf_get_str_or_empty(gg.get(), "tokenizer.ggml.pre");
    if (m_arch == "inkling2" || m_arch == "inkling2_loop") {
        gguf_set_val_str(gg.get(), "general.architecture", "llama");
        if (pre == "inkling2" || pre == "inkling" || pre == "gpt-4o") {
            gguf_set_val_str(gg.get(), "tokenizer.ggml.pre", "granite-embed-multi-97m");
        }
    } else if (m_arch == "qwen4exp" && pre == "qwen4") {
        gguf_set_val_str(gg.get(), "tokenizer.ggml.pre", "qwen35");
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
