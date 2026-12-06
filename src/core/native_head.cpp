#include "strata/core/native_head.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/head_subset.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

namespace strata::core {

namespace {
// The head's slice of the packed-Q8 planar mode: STRATA_Q8_PACKED=1 (the kernel-level gate, set by
// arch_defaults where it was measured) AND STRATA_HEAD_Q8_PACKED=1 — the head is the one matrix
// whose packed copy doubles its residency while it lives, so it stays an explicit opt-in per the
// plan's risk table ("enable only where it beats native_mmvq_il" — which for Q8_0 heads means
// anywhere: `native_mmvq_il_supported` excludes Q8_0, so the il path never competes for them).
bool head_q8_packed_wanted() {
    static const bool want = [] {
        const char* v = std::getenv("STRATA_HEAD_Q8_PACKED");
        return strata::kernels::native_q8_0_packed_enabled() && v && v[0] == '1' && v[1] == '\0';
    }();
    return want;
}

// One packed planar Q8_0 copy of a resident GGUF-layout matrix, registered under its pointer (the
// registry dispatch inside `native_mmvq` then answers every GEMV on it — bit-for-bit the exact path
// it was answering before).  Returns the buffer (caller frees), or null when nothing could be had;
// a failed pack leaves the matrix on the generic exact Q8_0 GEMV, which is why this may fail soft.
void* q8_packed_build(const void* matrix, int n_in, int n_out) {
    if (!strata::kernels::native_q8_0_packed_eligible(n_in, n_out)) return nullptr;
    void* packed = nullptr;
    const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes(8, n_in, n_out);
    if (cudaMalloc(&packed, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    try {
        strata::kernels::native_q8_0_pack_device(matrix, packed, n_in, n_out, nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata: native head Q8 pack: %s\n", e.what());
        cudaFree(packed);
        return nullptr;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        cudaFree(packed);
        return nullptr;
    }
    strata::kernels::native_q8_0_packed_register(matrix, packed, n_in, n_out);
    return packed;
}
}  // namespace

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::release_full() {
    if (weights_ == nullptr) return;
    strata::kernels::native_q6_k_unpack(weights_);                     // no-op unless this matrix was packed
    strata::kernels::native_q8_0_packed_unregister(weights_);
    if (q8_packed_ != nullptr) cudaFree(q8_packed_);
    q8_packed_ = nullptr;
    cudaFree(weights_);
    weights_ = nullptr;
}

void NativeHead::release_subset() {
    if (sub_weights_ != nullptr) {
        strata::kernels::native_q6_k_unpack(sub_weights_);
        strata::kernels::native_q8_0_packed_unregister(sub_weights_);
    }
    if (sub_q8_packed_ != nullptr) cudaFree(sub_q8_packed_);
    if (sub_weights_ != nullptr) cudaFree(sub_weights_);
    sub_q8_packed_ = nullptr;
    sub_weights_ = nullptr;
    sub_bytes_ = 0;
    sub_n_out_ = 0;
    sub_set_ = nullptr;
}

void NativeHead::unload() {
    release_full();
    release_subset();
    if (scratch_) cudaFree(scratch_);
    if (qcnt_) cudaFree(qcnt_);
    scratch_ = nullptr;
    qcnt_ = nullptr;
    bytes_ = 0;
    n_in_ = n_out_ = 0;
    type_ = -1;
    device_ = -1;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        strata::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
        if (status == cudaSuccess)
            status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        gguf.mark_uploaded(*tensor, bytes);
        gguf.release_uploaded_pages();
        weights_ = weights;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!weights_ || !mixed || !logits || !stream) {
        err = loaded() ? "native head: the full rows were released for the subset — use run_subset"
                       : "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ---- THE COMPACT-VOCAB HEAD (the head-vocab plan, S27) --------------------------------------------
//
// The mechanism is the MTP draft head's, lifted to the output head: one `gather_rows` of the
// subset's rows out of the resident matrix (device ids -> contiguous rows; the generic row_bytes
// dispatch covers Q8_0's 34-byte-block rows and Q6_K's 2100-byte ones alike), then whatever
// repacks the resident type wants.  Everything downstream — `run_subset`, the verify window's
// multi-column GEMV, the sampler's mapping — reads the compact matrix through the SAME pointers it
// read the full one, because the packed-Q8 registry and the Q6 pack both key on the matrix pointer.
bool NativeHead::apply_subset(const HeadSubset& subset, bool keep_full, std::string& err) {
    if (!weights_) {
        err = loaded() ? "native head: a subset is already applied and the full rows are gone — reload to change it"
                       : "native head: apply_subset needs the full head resident (load it first)";
        return false;
    }
    if (!subset.loaded()) { err = "native head: the subset is empty"; return false; }
    if (subset.n_vocab() != n_out_) {
        err = "native head: the subset spans a vocab of " + std::to_string(subset.n_vocab()) +
              ", the head has " + std::to_string(n_out_);
        return false;
    }
    release_subset();    // re-applying replaces the previous compact matrix outright
    if (!subset.upload(err)) return false;    // the device tables: this gather and later every sampler map
    const size_t rb = row_bytes();
    const int rows = subset.size();
    void* sub = nullptr;
    cudaError_t status = cudaMalloc(&sub, rb * (size_t) rows);
    if (status == cudaSuccess) {
        strata::kernels::gather_rows((const uint8_t*) weights_, rb, subset.dev_sub_to_id(), rows,
                                     (uint8_t*) sub, nullptr);
        status = cudaDeviceSynchronize();
    }
    if (status != cudaSuccess) {
        if (sub) cudaFree(sub);
        cudaGetLastError();
        err = std::string("native head: the subset row gather failed: ") + cudaGetErrorString(status);
        return false;
    }
    sub_weights_ = sub;
    sub_bytes_ = rb * (uint64_t) rows;
    sub_n_out_ = rows;
    sub_set_ = &subset;
    if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
        strata::kernels::native_q6_k_pack(sub_weights_, n_in_, sub_n_out_, "output head subset");
    const bool want_q8 = type_ == 8 && head_q8_packed_wanted();
    if (want_q8) sub_q8_packed_ = q8_packed_build(sub_weights_, n_in_, sub_n_out_);
    if (want_q8 && keep_full) q8_packed_ = q8_packed_build(weights_, n_in_, n_out_);
    if (!keep_full) release_full();    // the VRAM win: the full rows go, the compact head stays
    std::fprintf(stderr,
                 "strata: head subset: %d of %d rows (%.1f MiB resident of %.1f, %s), Q8 packed: %s\n", rows, n_out_,
                 (double) weight_bytes() / (1024.0 * 1024.0), (double) bytes_ / (1024.0 * 1024.0),
                 weights_ ? "full head kept for fallback" : "full head released",
                 sub_q8_packed_ ? "on" : want_q8 ? "off (ineligible shape or no room)" : "off");
    return true;
}

bool NativeHead::run_subset(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!sub_weights_ || !mixed || !logits || !stream) {
        err = "native head subset requires an applied subset, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(sub_weights_, mixed, scratch_, logits, n_in_, sub_n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, sub_weights_, scratch_, logits, n_in_, sub_n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head subset launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head subset launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::run_prequant(const void* xq, float* logits, void* stream, std::string& err) const {
    if (!weights_ || !xq || !logits || !stream) {
        err = "native head pre-quantized run requires the full rows, a q8_1 image, device buffers and a stream";
        return false;
    }
    if (type_ == 13) { err = "native head: Q5_K's GEMV consumes f32, there is no q8_1 image of it"; return false; }
    try {
        strata::kernels::native_mmvq(type_, weights_, xq, logits, n_in_, n_out_, 1, stream);
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::run_subset_prequant(const void* xq, float* logits, void* stream, std::string& err) const {
    if (!sub_weights_ || !xq || !logits || !stream) {
        err = "native head subset pre-quantized run requires an applied subset, a q8_1 image, device buffers and a stream";
        return false;
    }
    if (type_ == 13) { err = "native head: Q5_K's GEMV consumes f32, there is no q8_1 image of it"; return false; }
    try {
        strata::kernels::native_mmvq(type_, sub_weights_, xq, logits, n_in_, sub_n_out_, 1, stream);
    } catch (const std::exception& error) {
        err = std::string("native head subset launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head subset launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::ensure_q8_counter(std::string& err) {
    if (qcnt_ != nullptr) return true;
    if (!loaded() || n_in_ <= 0) { err = "native head: ensure_q8_counter needs a loaded head"; return false; }
    const size_t words = (size_t) (n_in_ / 32);    // `load` requires n_in % 256, so this is never empty
    if (cudaMalloc((void**) &qcnt_, words * sizeof(unsigned)) != cudaSuccess ||
        cudaMemset(qcnt_, 0, words * sizeof(unsigned)) != cudaSuccess) {
        if (qcnt_) cudaFree(qcnt_);
        qcnt_ = nullptr;
        cudaGetLastError();
        err = "native head: the fused head mix's q8_1 group counters";
        return false;
    }
    return true;
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        gguf.mark_uploaded(*t, bytes_);
        gguf.release_uploaded_pages();
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace strata::core
