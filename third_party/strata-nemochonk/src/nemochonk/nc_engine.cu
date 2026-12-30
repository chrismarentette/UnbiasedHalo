// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}

// MXFP4 grouped WMMA prefill is available on NVIDIA sm_80+ AND AMD RDNA3/3.5/4 (gfx11xx/gfx12xx -> sm >= 110).
static inline bool nc_mxfp4_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    return sm >= 110;
#else
    return sm >= 80;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    bool is_planar_mxfp4 = false;
    bool w1_q6k_packed = false;
    bool w2_q6k_packed = false;
    bool peer_w1_q6k_packed = false;
    bool peer_w2_q6k_packed = false;
    std::unique_ptr<std::atomic<bool>> has_planar_esc = std::make_unique<std::atomic<bool>>(false);
    uint64_t planar_w1_esc_total = 0;
    uint64_t planar_w2_esc_total = 0;
    std::vector<uint8_t*> d_w1_esc_slots;
    std::vector<uint8_t*> d_w2_esc_slots;
    std::vector<uint8_t*> d_peer_w1_esc_slots;
    std::vector<uint8_t*> d_peer_w2_esc_slots;
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    std::unique_ptr<std::atomic<uint64_t>> lru_clock = std::make_unique<std::atomic<uint64_t>>(0);
    // Count of threads that captured expert_to_slot / d_w*_esc_slots under lru_mu and have not yet
    // enqueued their MoE kernel on their GPU stream. Prevents eviction/defer_dev_free races on preemption.
    std::unique_ptr<std::atomic<uint32_t>> enqueue_in_flight = std::make_unique<std::atomic<uint32_t>>(0);
    uint64_t heat_rows = 0;
    mutable std::unique_ptr<std::mutex> lru_mu = std::make_unique<std::mutex>();

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    bool promo_is_planar = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    uint32_t promo_max_esc = 0;
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpSeqState {
    DsaCache cache;
    int pos = 0;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    bool is_decode_ctx = false;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;
    mutable std::unique_ptr<std::mutex> promo_mu = std::make_unique<std::mutex>();
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
    static constexpr int COLD_STAGE_BUFS = 2;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuExpertEsc*   d_group_esc = nullptr;
    GpuExpertEsc*   h_group_esc = nullptr;
    size_t          group_esc_cap = 0;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (slot, block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    cudaEvent_t     ev_h2d_esc = nullptr;
    bool            h2d_esc_pending = false;

    // Reusable staging for non-blocking planar MXFP4 LRU promotion (no per-promotion malloc/sync/free)
    uint8_t*    d_promo_ocp = nullptr;
    size_t      promo_ocp_cap = 0;
    uint8_t*    d_promo_e1 = nullptr;
    uint8_t*    d_promo_e2 = nullptr;
    uint32_t    promo_max_esc_cap = 0;
    uint32_t*   d_promo_ecnt = nullptr;
    uint32_t*   h_promo_ecnt = nullptr;
    bool        planar_promo_active = false;

    struct DeferredDevFree {
        void* ptr = nullptr;
        std::vector<cudaEvent_t> evs;
        std::vector<cudaStream_t> pending_streams;
    };
    std::vector<DeferredDevFree> deferred_frees;
    // Registered per-slot decode streams sharing this GPU's MoE expert pool & escape buffers.
    // Populated during load() before concurrent dispatch and cleared in unload() before slots.clear().
    std::vector<cudaStream_t> active_dec_streams;
    std::vector<cudaEvent_t> promo_fence_evs;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    NcLinearWeight output_w_tail;
    int output_w_head_n = 0;
    NcShortlistHead head_short;
    NcShortlistHead draft_short;
    bool head_vocab_active = false;
    bool head_vocab_fallback = false;
    bool head_vocab_exact = true;
    float head_vocab_margin = 0.0f;
    float*         d_short_logits = nullptr;
    float*         d_head_h_norm = nullptr;
    int32_t*       d_head_fb_flag = nullptr;
    float*         d_head_trig_val = nullptr;
    int32_t*       d_head_trig_id = nullptr;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }
    void dev_free(void* p) {
        if (!p) return;
        for (size_t i = 0; i < allocs.size(); ++i) {
            if (allocs[i] == p) {
                allocs[i] = allocs.back();
                allocs.pop_back();
                break;
            }
        }
        cudaFree(p);
    }
    static bool stream_is_capturing(cudaStream_t s) {
        if (!s) return false;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        return (cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
    }
    bool any_active_stream_capturing() const {
        if (stream_is_capturing(stream)) return true;
        for (cudaStream_t s : active_dec_streams) {
            if (stream_is_capturing(s)) return true;
        }
        return false;
    }
    // Fence copy_stream against ALL active compute streams (primary g.stream + every registered
    // per-slot dec_ctxs stream) via GPU event wait so copy_stream never overwrites a victim MoE
    // slot while any slot's kernel is still reading it (P0-1).
    bool fence_copy_stream_against_active() {
        if (!copy_stream) return false;
        const auto targets = nc_collect_fence_streams(stream, active_dec_streams, false, copy_stream, true);
        for (cudaStream_t s : targets) {
            if (stream_is_capturing(s)) return false;
        }
        while (promo_fence_evs.size() < targets.size()) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return false;
            promo_fence_evs.push_back(ev);
        }
        for (size_t i = 0; i < targets.size(); ++i) {
            if (cudaEventRecord(promo_fence_evs[i], targets[i]) != cudaSuccess) return false;
            if (cudaStreamWaitEvent(copy_stream, promo_fence_evs[i], 0) != cudaSuccess) return false;
        }
        return true;
    }
    void defer_dev_free(void* p, bool include_copy_stream = false, bool fence_compute_streams = true) {
        if (!p) return;
        const auto targets = nc_collect_fence_streams(stream, active_dec_streams,
                                                      include_copy_stream, copy_stream,
                                                      fence_compute_streams);
        std::vector<cudaEvent_t> evs;
        std::vector<cudaStream_t> pending;
        evs.reserve(targets.size());
        for (cudaStream_t s : targets) {
            if (stream_is_capturing(s)) {
                pending.push_back(s);
                continue;
            }
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventRecord(ev, s) == cudaSuccess) {
                evs.push_back(ev);
            } else {
                if (ev) cudaEventDestroy(ev);
                cudaStreamSynchronize(s);
            }
        }
        if (evs.empty() && pending.empty()) {
            dev_free(p);
        } else {
            deferred_frees.push_back({p, std::move(evs), std::move(pending)});
        }
    }
    void reap_deferred_frees() {
        size_t w = 0;
        for (size_t i = 0; i < deferred_frees.size(); ++i) {
            auto& df = deferred_frees[i];
            if (!df.pending_streams.empty()) {
                size_t pw = 0;
                for (cudaStream_t s : df.pending_streams) {
                    if (stream_is_capturing(s)) {
                        df.pending_streams[pw++] = s;
                        continue;
                    }
                    cudaEvent_t ev = nullptr;
                    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventRecord(ev, s) == cudaSuccess) {
                        df.evs.push_back(ev);
                    } else {
                        if (ev) cudaEventDestroy(ev);
                        cudaStreamSynchronize(s);
                    }
                }
                df.pending_streams.resize(pw);
            }
            bool all_done = df.pending_streams.empty();
            if (all_done) {
                size_t ew = 0;
                for (cudaEvent_t ev : df.evs) {
                    if (!ev) continue;
                    if (cudaEventQuery(ev) == cudaSuccess) {
                        cudaEventDestroy(ev);
                    } else {
                        df.evs[ew++] = ev;
                        all_done = false;
                    }
                }
                df.evs.resize(ew);
            }
            if (all_done) {
                dev_free(df.ptr);
            } else {
                deferred_frees[w++] = std::move(df);
            }
        }
        deferred_frees.resize(w);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        head_short.free_all();
        draft_short.free_all();
        head_vocab_active = false;
        head_vocab_fallback = false;
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        for (auto& df : deferred_frees) {
            for (cudaEvent_t ev : df.evs) {
                if (ev) cudaEventDestroy(ev);
            }
        }
        deferred_frees.clear();
        for (cudaEvent_t ev : promo_fence_evs) {
            if (ev) cudaEventDestroy(ev);
        }
        promo_fence_evs.clear();
        active_dec_streams.clear();
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        d_group_esc = nullptr;
        d_promo_ocp = nullptr; promo_ocp_cap = 0;
        d_promo_e1 = nullptr; d_promo_e2 = nullptr; promo_max_esc_cap = 0;
        d_promo_ecnt = nullptr; planar_promo_active = false;
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_group_esc);
        group_esc_cap = 0;
        free_host(h_promo_ecnt);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
        if (ev_h2d_esc) { cudaEventDestroy(ev_h2d_esc); ev_h2d_esc = nullptr; }
        h2d_esc_pending = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (d_cublas_ws) { cudaFree(d_cublas_ws); d_cublas_ws = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    cudaEvent_t ev_h2d_esc = nullptr;
    bool h2d_esc_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuExpertEsc*   d_group_esc = nullptr;
    GpuExpertEsc*   h_group_esc = nullptr;
    size_t          group_esc_cap = 0;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }
    void dev_free(void* p) {
        if (!p) return;
        for (size_t i = 0; i < allocs.size(); ++i) {
            if (allocs[i] == p) {
                allocs[i] = allocs.back();
                allocs.pop_back();
                break;
            }
        }
        cudaFree(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            if (ev_h2d_esc) { cudaEventDestroy(ev_h2d_esc); ev_h2d_esc = nullptr; }
            h2d_esc_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            d_group_esc = nullptr;
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_group_esc); group_esc_cap = 0; free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<NcImageKey> images;
        bool has_images = false;
        bool pinned = false;
        bool cache_pinned = false;
        uint64_t used = 0;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
    };
    struct NcSlotState {
        int slot_id = 0;
        std::vector<GdpState> gdp_states;
        std::vector<DsaCache> dsa_caches;
        MtpSeqState mtp_seq;
        int& mtp_pos = mtp_seq.pos; // alias target for nc_slot_mtp_pos_ref/get
        std::vector<PrefixCheckpoint> checkpoints;
        uint64_t ckpt_clock = 1;
        NcPrefixKvTracker prefix_kv;
        std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
        size_t suffix_synced_len = 0;
        double mtp_accept_ema = 0.70;
        int mtp_eff_depth = 3;
        int mtp_cooldown = 0;
        std::vector<float> h_spec_logits;
        bool record_gdp_hist = false;
        bool defer_final_sync = false;
        bool skip_mtp_update = false; // per-slot MTP suppress during verify (never mutate impl_->mtp.loaded!)
        bool capturing = false; // per-slot CUDA/HIP graph capture flag (never shared across slots)
        __nv_bfloat16* d_saved_last_h = nullptr;
        std::vector<NcRollbackDesc*> d_rb_desc;
        std::vector<int> n_rb_desc;
        std::vector<size_t> rb_max_bytes;
        // Phase 2 per-slot decode-sized execution contexts (allocated only when num_slots_ > 1).
        std::vector<std::unique_ptr<GpuCtx>> dec_ctxs;
        uint16_t* h_emb_stage = nullptr;
        float*    h_streams_bridge = nullptr;
        std::vector<float> tok_emb_f32_tmp;
        std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
        std::vector<std::vector<std::pair<int, float>>> peer_buckets;
        std::vector<std::vector<std::pair<int, float>>> cpu_buckets;
        NcEngine::PrefillProgressFn prefill_cb = nullptr;
        void* prefill_cb_user = nullptr;
        int cur_pos = 0;
        std::vector<int> active_tokens;
        std::vector<NcImageKey> active_images;
        bool active_has_images = false;
        NcStats stats;

        NcSlotState() = default;
        NcSlotState(const NcSlotState&) = delete;
        NcSlotState& operator=(const NcSlotState&) = delete;
        NcSlotState(NcSlotState&&) = delete;
        NcSlotState& operator=(NcSlotState&&) = delete;
    };
    static constexpr int kDecodeArenaMaxT = 6;
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<std::unique_ptr<NcSlotState>> slots;
    MtpWeights mtp;
    int negctl_global_mtp_pos = 0; // ONLY touched under -DSTRATA_NEGCTL_NC_GLOBAL_MTP_POS

    NcSlotState& slot_ref(int slot_id) { return *slots[(size_t)slot_id]; }
    const NcSlotState& slot_cref(int slot_id) const { return *slots[(size_t)slot_id]; }
    int& slot_mtp_pos_ref(NcSlotState& sl) { return nc_slot_mtp_pos_ref(sl, negctl_global_mtp_pos); }
    int slot_mtp_pos_get(const NcSlotState& sl) const { return nc_slot_mtp_pos_get(sl, negctl_global_mtp_pos); }

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    std::atomic<bool> deterministic_moe{false}; // --check-batch sequential per-task/group MoE combine (d0a57c)
    // Phase 2 concurrency locks (strict ordering:
    //   prefill_mu -> elastic_mu -> g.promo_mu -> *m.lru_mu
    //   conv_mu    -> elastic_mu -> g.promo_mu -> *m.lru_mu
    //   graph_rw_mu (may wrap peer_mu/cpu_pool_mu? No — held only around GDP segment replay/capture)
    //   cpu_pool_mu, peer_mu, public_sync_mu (independent leaves; never acquire outer locks)).
    std::mutex prefill_mu;
    std::shared_mutex graph_rw_mu;  // shared on concurrent graph replay; exclusive on capture miss
    std::mutex conv_mu;
    std::mutex cpu_pool_mu;
    std::mutex peer_mu;
    std::mutex elastic_mu;
    mutable std::mutex public_sync_mu;
    mutable std::mutex cb_mu;

    // Select execution context (stream, cublas, scratch, packet rings, seg_graphs) for a slot/GPU.
    // Solo (--batch 1) or prefill (T > kDecodeArenaMaxT) uses shared gpus[gi]; multi-slot decode uses dec_ctxs[gi].
    GpuCtx& exec_ctx(int gi, NcSlotState& sl, bool is_prefill) {
        if (!is_prefill && (size_t)gi < sl.dec_ctxs.size() && sl.dec_ctxs[(size_t)gi]) {
            return *sl.dec_ctxs[(size_t)gi];
        }
        return gpus[(size_t)gi];
    }
    const GpuCtx& exec_ctx_const(int gi, const NcSlotState& sl) const {
        if ((size_t)gi < sl.dec_ctxs.size() && sl.dec_ctxs[(size_t)gi]) {
            return *sl.dec_ctxs[(size_t)gi];
        }
        return gpus[(size_t)gi];
    }
    cudaStream_t exec_stream(int gi, const NcSlotState& sl) const {
        if ((size_t)gi < sl.dec_ctxs.size() && sl.dec_ctxs[(size_t)gi] && sl.dec_ctxs[(size_t)gi]->stream) {
            return sl.dec_ctxs[(size_t)gi]->stream;
        }
        return gpus[(size_t)gi].stream;
    }

    // Run `body` (work enqueued on sc.stream only, no host waits) as a CUDA/HIP graph keyed by `key`
    // (encoding slot_id via nc_make_segment_graph_key). Steady-state replay takes a shared lock so all
    // slots replay concurrently; first-time capture takes an exclusive lock so peer streams never launch
    // during capture and each slot tracks its own `sl.capturing` flag.
    template <class F>
    bool run_segment(GpuCtx& sc, NcSlotState& sl, uint64_t key, F&& body, std::string& err) {
        {
            std::shared_lock<std::shared_mutex> rlk(graph_rw_mu);
            auto it = sc.seg_graphs.find(key);
            if (it != sc.seg_graphs.end()) {
                const cudaError_t le = cudaGraphLaunch(it->second, sc.stream);
                if (le != cudaSuccess) {
                    err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
                    return false;
                }
                return true;
            }
            if (sc.seg_graph_bad.count(key)) {
                body();
                return true;
            }
        }
        std::unique_lock<std::shared_mutex> wlk(graph_rw_mu);
        auto it = sc.seg_graphs.find(key);
        if (it == sc.seg_graphs.end()) {
            if (sc.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(sc.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                sl.capturing = true;
                body();
                sl.capturing = false;
                e = cudaStreamEndCapture(sc.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                sc.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx (slot=%d) not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, sl.slot_id, cudaGetErrorString(e));
                body();
                return true;
            }
            it = sc.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, sc.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    bool planar_mxfp4_enabled = false;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            std::lock_guard<std::mutex> lru_lk(*mp->lru_mu);
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, size_t reserve_bytes, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            // During runtime elastic KV growth (stats != nullptr), preserve --vram-reserve-gb headroom
            // for cuBLAS / CUDA runtime by borrowing from elastic_exp_vmm BEFORE draining free VRAM to zero (#10711).
            if (stats != nullptr && reserve_bytes > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < reserve_bytes + (size_t)gran) {
                    uint64_t bh = borrow_expert_chunk(g, *stats);
                    if (bh != 0) return bh;
                }
            }
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, 0, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    void drain_elastic_gpu(int gi, GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        for (auto& sp : slots) {
            if (sp && (size_t)gi < sp->dec_ctxs.size() && sp->dec_ctxs[(size_t)gi] && sp->dec_ctxs[(size_t)gi]->stream) {
                cudaStreamSynchronize(sp->dec_ctxs[(size_t)gi]->stream);
            }
        }
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            commit_moe_promotions(g, *mp);
        }
        std::lock_guard<std::mutex> p_lk(*g.promo_mu);
        g.reap_deferred_frees();
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic || slots.size() > 1) return true;
        std::lock_guard<std::mutex> el_lk(elastic_mu);
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        const size_t reserve_bytes = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        for (int gi = 0; gi < (int)gpus.size(); ++gi) {
            auto& g = gpus[(size_t)gi];
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(gi, g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, reserve_bytes, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic || slots.size() > 1) return;
        std::lock_guard<std::mutex> el_lk(elastic_mu);
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        // Only shrink mapped VMM KV when every live slot fits inside init_tok so resetting one slot
        // never unmaps pages owned by another active conversation slot.
        for (const auto& sp : slots) {
            if (sp && (sp->cur_pos > init_tok || slot_mtp_pos_get(*sp) > init_tok)) return;
        }
        bool any_shrunk = false;
        for (int gi = 0; gi < (int)gpus.size(); ++gi) {
            auto& g = gpus[(size_t)gi];
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(gi, g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            for (auto& sp : slots) {
                if (!sp) continue;
                if ((int)sp->prefix_kv.kv_tokens.size() > init_tok) sp->prefix_kv.kv_tokens.resize((size_t)init_tok);
                if ((int)sp->prefix_kv.mtp_kv_tokens.size() > init_tok) sp->prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
                sp->checkpoints.erase(
                    std::remove_if(sp->checkpoints.begin(), sp->checkpoints.end(), [&](const PrefixCheckpoint& c) {
                        return c.pos > init_tok || c.mtp_pos > init_tok;
                    }),
                    sp->checkpoints.end());
            }
        }
    }

    static constexpr size_t kMaxCheckpoints = 8;
    NcConversationCache conv_cache;
    std::unique_ptr<NcConversationSpillStore> conv_spill;
    NcSessionIdentity conv_identity{};
    std::array<int64_t, 16> conv_geometry{};
    uint64_t conv_ram_hits = 0;
    uint64_t conv_ram_misses = 0;
    uint64_t conv_ram_parks = 0;
    uint64_t conv_ram_skipped_min_tokens = 0;
    uint64_t conv_ram_skipped_min_free = 0;
    uint64_t conv_spill_hits = 0;
    uint64_t conv_spill_corrupt_drops = 0;
    mutable std::mutex conv_telem_mu;
    NcConversationCacheTelemetry conv_telem_snapshot{};

    void refresh_conv_telemetry() {
        NcConversationCacheTelemetry t;
        t.enabled = conv_cache.enabled();
        t.slots_used = conv_cache.size();
        t.slots_max = conv_cache.slots();
        t.ram_bytes = (uint64_t)conv_cache.bytes();
        t.ram_budget_bytes = (uint64_t)conv_cache.budget();
        t.ram_hits = conv_ram_hits;
        t.ram_misses = conv_ram_misses;
        t.ram_parks = conv_ram_parks;
        t.ram_evictions = (uint64_t)conv_cache.evictions();
        t.ram_borrows = (uint64_t)conv_cache.borrowed();
        t.ram_superseded = (uint64_t)conv_cache.superseded();
        t.ram_skipped_min_tokens = conv_ram_skipped_min_tokens;
        t.ram_skipped_min_free = conv_ram_skipped_min_free;
        if (conv_spill && conv_spill->enabled()) {
            t.spill_enabled = true;
            t.spill_slots_used = conv_spill->size();
            t.spill_slots_max = conv_spill->slots();
            t.spill_bytes = conv_spill->bytes();
            t.spill_budget_bytes = conv_spill->budget();
            t.spill_hits = conv_spill_hits;
            t.spill_writes = conv_spill->writes();
            t.spill_write_failures = conv_spill->failed();
            t.spill_corrupt_drops = conv_spill_corrupt_drops;
            t.spill_evictions = conv_spill->evictions();
        }
        std::lock_guard<std::mutex> lk(conv_telem_mu);
        conv_telem_snapshot = t;
    }

    static NcSessionIdentity compute_conv_identity(const NcConfig& cfg, const NcEngineOpts& opts) {
        NcSessionHasher mh(0x123456789ABCDEF0ull);
        mh.update(opts.model_dir.data(), opts.model_dir.size());
        std::error_code ec;
        if (std::filesystem::is_regular_file(opts.model_dir, ec)) {
            const uint64_t fsz = (uint64_t)std::filesystem::file_size(opts.model_dir, ec);
            mh.update(&fsz, sizeof(fsz));
            std::ifstream f(opts.model_dir, std::ios::binary);
            if (f) {
                std::vector<char> buf(65536);
                f.read(buf.data(), (std::streamsize)buf.size());
                mh.update(buf.data(), (size_t)f.gcount());
            }
        } else if (std::filesystem::is_directory(opts.model_dir, ec)) {
            std::vector<std::string> names;
            for (const auto& de : std::filesystem::directory_iterator(opts.model_dir, ec)) {
                if (de.is_regular_file(ec)) names.push_back(de.path().filename().string());
            }
            std::sort(names.begin(), names.end());
            for (const auto& nm : names) {
                mh.update(nm.data(), nm.size());
                const uint64_t fsz = (uint64_t)std::filesystem::file_size(opts.model_dir + "/" + nm, ec);
                mh.update(&fsz, sizeof(fsz));
            }
        }
        NcSessionHasher ch(0xFEDCBA9876543210ull);
#if defined(STRATA_USE_HIP)
        const char* be = "hip";
#else
        const char* be = "cuda";
#endif
        ch.update(be, std::strlen(be));
        const int64_t cfg_vals[] = {
            cfg.dim, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
            cfg.head_dim, cfg.dsa_head_dim, (int64_t)opts.kv_type,
            cfg.gdp_q_dim(), cfg.gdp_k_dim(), cfg.gdp_v_dim(),
            cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.gdp_qk_head_dim,
            (int64_t)(opts.load_mtp ? 1 : 0), opts.max_ctx, cfg.vocab_size
        };
        ch.update(cfg_vals, sizeof(cfg_vals));
        ch.update(opts.dense_repack.data(), opts.dense_repack.size());
        return {mh.digest(), ch.digest()};
    }

    static std::array<int64_t, 16> compute_conv_geometry(const NcConfig& cfg, const NcEngineOpts& opts, bool mtp_loaded) {
        return {
            cfg.dim, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
            cfg.head_dim, cfg.dsa_head_dim, (int64_t)opts.kv_type,
            cfg.gdp_q_dim(), cfg.gdp_k_dim(), cfg.gdp_v_dim(),
            cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.gdp_qk_head_dim,
            (int64_t)(mtp_loaded ? 1 : 0), opts.max_ctx, cfg.vocab_size
        };
    }

    NcSpillReadLimits build_spill_read_limits(const NcConfig& cfg, const NcEngineOpts& opts) const {
        NcSpillReadLimits lim;
        lim.geometry = conv_geometry;
        lim.max_tokens = (uint64_t)std::max(1, opts.max_ctx) + 64u;
        lim.max_checkpoints = kMaxCheckpoints + 4u;
        lim.max_dsa_layers = (uint64_t)std::max(1, cfg.num_dsa_layers);
        lim.max_gdp_layers = (uint64_t)std::max(1, cfg.num_gdp_layers);
        const uint64_t kv_row_b = (uint64_t)nc_kv_row_bytes(cfg.head_dim, opts.kv_type);
        const uint64_t idx_row_b = (uint64_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
        lim.max_kv_vec_bytes = (uint64_t)std::max(1, opts.max_ctx) * std::max(kv_row_b, idx_row_b) + 4096u;
        const uint64_t max_ssm = (uint64_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float);
        lim.max_state_vec_bytes = std::max<uint64_t>(max_ssm, (uint64_t)cfg.gdp_k_dim() * 3u * 2u) + 4096u;
        return lim;
    }

    void sync_suffix_and_append(NcSlotState& sl, const std::vector<int>& committed, int pending_token) {
        if (!sl.suffix_drafter) return;
        if (committed.size() < sl.suffix_synced_len) {
            sl.suffix_drafter->reset();
            sl.suffix_synced_len = 0;
        }
        for (size_t i = sl.suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) sl.suffix_drafter->append((int32_t)committed[i]);
        }
        sl.suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            sl.suffix_drafter->append((int32_t)pending_token);
            sl.suffix_synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16, std::vector<float>& f32_tmp) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            if ((int)f32_tmp.size() < H) f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(f32_tmp[(size_t)i]);
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        *m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    // Load-time Q6_K plane repack (Card C1): 210 B/sb -> planar [P1 | P2 | P3] (0 extra bytes).
    // On allocation/sync failure or K % 256 != 0, leaves `buf` untouched in legacy Q6_K format.
    bool try_repack_q6k_gpu(GpuCtx& g, uint8_t*& buf, int N, int K) {
        if (!buf || N <= 0 || K <= 0 || (K & 255) != 0) return false;
        const int64_t total_elems = (int64_t)N * (int64_t)K;
        const size_t nbytes = (size_t)(total_elems >> 8) * NC_Q6K_SB_BYTES;
        std::string rerr;
        uint8_t* dst = g.dev_alloc<uint8_t>(nbytes, rerr);
        if (!dst) {
            (void)cudaGetLastError();  // clear sticky OOM error on graceful fallback
            return false;
        }
        nc_repack_q6k_to_planes(buf, dst, total_elems, g.stream);
        if (cudaStreamSynchronize(g.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            g.dev_free(dst);
            return false;
        }
        g.dev_free(buf);
        buf = dst;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (qt == NcQuantType::Q6_K) {
            out.q6k_packed = try_repack_q6k_gpu(g, out.raw, N, K);
            out.q6k_plane_rows = out.q6k_packed ? N : 0;
        }
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (qt == NcQuantType::Q6_K) {
                out.q6k_packed = try_repack_q6k_gpu(g, out.raw, total_N, K);
                out.q6k_plane_rows = out.q6k_packed ? total_N : 0;
            }
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            if (planar_mxfp4_enabled && (L & 31) == 0 && (I & 31) == 0) {
                const NcPlanarMxfp4Layout pl = nc_planar_mxfp4_layout(L, I);
                m.is_planar_mxfp4 = true;
                m.eb.w1_packed = pl.w1_packed_bytes;
                m.eb.w1_scale  = pl.w1_scale_bytes;
                m.eb.w2_packed = pl.w2_packed_bytes;
                m.eb.w2_scale  = pl.w2_scale_bytes;
            } else {
                m.eb = eb;
            }
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        *m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        const bool is_pl = m.is_planar_mxfp4;
        const ExpertBytes& host_eb = is_pl ? eb : m.eb;
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + host_eb.w1_packed;
            sl.w2_off = cur_off + host_eb.w1_packed + host_eb.w1_scale;
            sl.s2_off = cur_off + host_eb.w1_packed + host_eb.w1_scale + host_eb.w2_packed;
            sl.nbytes = host_eb.total();
            cur_off = (cur_off + host_eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (is_pl) {
                            // Keep host_arena in standard OCP MXFP4 for CPU fallback / dynamic LRU promotion.
                            const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
                            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
                            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, lerr) ||
                                !src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, lerr)) {
                                terrs[(size_t)t] = lerr; return;
                            }
                            uint8_t* dst = m.host_arena.get() + m.slices[(size_t)e].w1_off;
                            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + host_eb.w1_packed,
                                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
                            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                                            dst + host_eb.w1_packed + host_eb.w1_scale,
                                                            dst + host_eb.w1_packed + host_eb.w1_scale + host_eb.w2_packed,
                                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
                        } else if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        // Helper: load-time GPU repack of raw 17B MXFP4_BLK experts into planar + UE8M0 delta-packed VRAM slots.
        auto load_planar_slots = [&](auto& ctx, uint8_t* pool_base, int n_slots,
                                     const std::vector<int>& slot_to_exp,
                                     std::vector<uint8_t*>& esc_w1_vec,
                                     std::vector<uint8_t*>& esc_w2_vec) -> bool {
            if (n_slots <= 0) return true;
            cudaSetDevice(ctx.dev_id);
            const int L = cfg.expert_latent_dim;
            const int I = cfg.expert_hidden_dim;
            const NcPlanarMxfp4Layout pl = nc_planar_mxfp4_layout(L, I);
            const uint32_t max_w1_esc = std::min<uint32_t>(65535u, (uint32_t)I * (uint32_t)pl.g1_row);
            const uint32_t max_w2_esc = std::min<uint32_t>(65535u, (uint32_t)pl.nb2 * (uint32_t)pl.g2_col);
            const uint32_t max_esc    = std::max(max_w1_esc, max_w2_esc);
            esc_w1_vec.assign((size_t)n_slots, nullptr);
            esc_w2_vec.assign((size_t)n_slots, nullptr);

            uint8_t *d_r1 = nullptr, *d_r2 = nullptr, *d_e1 = nullptr, *d_e2 = nullptr;
            uint32_t* d_ecnt = nullptr;
            auto cleanup = [&]() {
                if (d_r1) cudaFree(d_r1);
                if (d_r2) cudaFree(d_r2);
                if (d_e1) cudaFree(d_e1);
                if (d_e2) cudaFree(d_e2);
                if (d_ecnt) cudaFree(d_ecnt);
            };
            if (cudaMalloc(&d_r1, m.eb.raw_w1) != cudaSuccess ||
                cudaMalloc(&d_r2, m.eb.raw_w2) != cudaSuccess ||
                cudaMalloc(&d_e1, std::max<size_t>(16u, (size_t)max_esc * NC_W1_SCALE_GRP)) != cudaSuccess ||
                cudaMalloc(&d_e2, std::max<size_t>(16u, (size_t)max_esc * NC_W2_SCALE_GRP)) != cudaSuccess ||
                cudaMalloc(&d_ecnt, 2u * sizeof(uint32_t)) != cudaSuccess) {
                cleanup();
                err = "planar MXFP4 staging cudaMalloc failed";
                return false;
            }
            const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
            constexpr int BATCH = 8;
            std::vector<std::vector<uint8_t>> r1_buf(BATCH), r2_buf(BATCH);
            for (int j = 0; j < BATCH; ++j) {
                r1_buf[(size_t)j].resize(m.eb.raw_w1);
                r2_buf[(size_t)j].resize(m.eb.raw_w2);
            }
            for (int s0 = 0; s0 < n_slots; s0 += BATCH) {
                const int cnt = std::min(BATCH, n_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        const int e = slot_to_exp[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1_buf[(size_t)j].data(), m.eb.raw_w1, lerr) ||
                            !src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2_buf[(size_t)j].data(), m.eb.raw_w2, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { cleanup(); err = be; return false; }

                for (int j = 0; j < cnt; ++j) {
                    const int slot = s0 + j;
                    if (cudaMemcpyAsync(d_r1, r1_buf[(size_t)j].data(), m.eb.raw_w1, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
                        cudaMemcpyAsync(d_r2, r2_buf[(size_t)j].data(), m.eb.raw_w2, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
                        cudaMemsetAsync(d_ecnt, 0, 2u * sizeof(uint32_t), ctx.stream) != cudaSuccess) {
                        cleanup();
                        err = "planar MXFP4 staging H2D failed";
                        return false;
                    }
                    uint8_t* dst_slot = pool_base + (size_t)slot * m.eb.total();
                    nc_repack_mxfp4_blk_to_planar_gpu(
                        d_r1, d_r2, dst_slot, L, I,
                        d_e1, d_ecnt + 0, d_e2, d_ecnt + 1, max_esc, ctx.stream);
                    uint32_t h_ecnt[2] = {0u, 0u};
                    if (cudaMemcpyAsync(h_ecnt, d_ecnt, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess ||
                        cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
                        cleanup();
                        err = "planar MXFP4 repack sync failed";
                        return false;
                    }
                    if (h_ecnt[0] > max_esc || h_ecnt[1] > max_esc ||
                        h_ecnt[0] >= NC_UE8M0_MAX_ESC || h_ecnt[1] >= NC_UE8M0_MAX_ESC) {
                        cleanup();
                        err = "planar MXFP4 UE8M0 escape table overflow";
                        return false;
                    }
                    if (h_ecnt[0] > 0u) {
                        const size_t eb1 = (size_t)h_ecnt[0] * NC_W1_SCALE_GRP;
                        uint8_t* p1 = ctx.template dev_alloc<uint8_t>(eb1, err);
                        if (!p1) { cleanup(); return false; }
                        if (cudaMemcpyAsync(p1, d_e1, eb1, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess ||
                            cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
                            cleanup(); err = "planar MXFP4 W1 escape copy failed"; return false;
                        }
                        esc_w1_vec[(size_t)slot] = p1;
                        m.planar_w1_esc_total += h_ecnt[0];
                        m.has_planar_esc->store(true, std::memory_order_release);
                    }
                    if (h_ecnt[1] > 0u) {
                        const size_t eb2 = (size_t)h_ecnt[1] * NC_W2_SCALE_GRP;
                        uint8_t* p2 = ctx.template dev_alloc<uint8_t>(eb2, err);
                        if (!p2) { cleanup(); return false; }
                        if (cudaMemcpyAsync(p2, d_e2, eb2, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess ||
                            cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
                            cleanup(); err = "planar MXFP4 W2 escape copy failed"; return false;
                        }
                        esc_w2_vec[(size_t)slot] = p2;
                        m.planar_w2_esc_total += h_ecnt[1];
                        m.has_planar_esc->store(true, std::memory_order_release);
                    }
                }
            }
            cleanup();
            return true;
        };

        auto repack_kquant_q6k_slots = [&](auto& ctx, uint8_t* pool_base, int n_slots,
                                           bool& out_w1_packed, bool& out_w2_packed) -> bool {
            out_w1_packed = false;
            out_w2_packed = false;
            if (!m.is_kquant || n_slots <= 0) return true;
            const int L = cfg.expert_latent_dim;
            const int I = cfg.expert_hidden_dim;
            const bool want_w1 = (m.w1_qtype == NcQuantType::Q6_K) && ((L & 255) == 0) && I > 0 && L > 0;
            const bool want_w2 = (m.w2_qtype == NcQuantType::Q6_K) && ((I & 255) == 0) && I > 0 && L > 0;
            if (!want_w1 && !want_w2) return true;
            cudaSetDevice(ctx.dev_id);
            const size_t tmp_bytes = std::max(want_w1 ? m.eb.raw_w1 : 0u, want_w2 ? m.eb.raw_w2 : 0u);
            uint8_t* d_tmp = nullptr;
            if (cudaMalloc(&d_tmp, tmp_bytes) != cudaSuccess) {
                (void)cudaGetLastError();  // clear sticky OOM error on graceful fallback
                // Clean fallback: leave VRAM slots in legacy Q6_K format.
                return true;
            }
            for (int s = 0; s < n_slots; ++s) {
                uint8_t* slot_base = pool_base + (size_t)s * m.eb.total();
                if (want_w1) {
                    uint8_t* w1_dst = slot_base;
                    if (cudaMemcpyAsync(d_tmp, w1_dst, m.eb.raw_w1, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                        cudaFree(d_tmp);
                        err = "Q6_K MoE W1 repack D2D staging failed";
                        return false;
                    }
                    nc_repack_q6k_to_planes(d_tmp, w1_dst, (int64_t)I * (int64_t)L, ctx.stream);
                }
                if (want_w2) {
                    uint8_t* w2_dst = slot_base + m.eb.w1_packed;
                    if (cudaMemcpyAsync(d_tmp, w2_dst, m.eb.raw_w2, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                        cudaFree(d_tmp);
                        err = "Q6_K MoE W2 repack D2D staging failed";
                        return false;
                    }
                    nc_repack_q6k_to_planes(d_tmp, w2_dst, (int64_t)L * (int64_t)I, ctx.stream);
                }
            }
            const cudaError_t se = cudaStreamSynchronize(ctx.stream);
            cudaFree(d_tmp);
            if (se != cudaSuccess) {
                err = std::string("Q6_K MoE repack sync failed: ") + cudaGetErrorString(se);
                return false;
            }
            out_w1_packed = want_w1;
            out_w2_packed = want_w2;
            return true;
        };

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (is_pl) {
                if (!load_planar_slots(g, m.d_expert_pool, m.vram_slots, m.slot_to_expert,
                                       m.d_w1_esc_slots, m.d_w2_esc_slots)) return false;
            } else if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
            if (!is_pl && m.is_kquant) {
                if (!repack_kquant_q6k_slots(g, m.d_expert_pool, m.vram_slots,
                                             m.w1_q6k_packed, m.w2_q6k_packed)) return false;
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            if (is_pl) {
                if (!load_planar_slots(*peer_p, m.d_peer_expert_pool, m.peer_vram_slots, m.peer_slot_to_expert,
                                       m.d_peer_w1_esc_slots, m.d_peer_w2_esc_slots)) return false;
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
            if (!is_pl && m.is_kquant) {
                if (!repack_kquant_q6k_slots(*peer_p, m.d_peer_expert_pool, m.peer_vram_slots,
                                             m.peer_w1_q6k_packed, m.peer_w2_q6k_packed)) return false;
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_mxfp4_tc_ok(g.sm_version));
            }
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_mxfp4_tc_ok(g.sm_version));
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       bool record_hist,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const bool rec = record_hist && (T <= 6) && (st.ssm_hist != nullptr);
        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
#if defined(STRATA_USE_HIP)
        // gfx11/gfx1151 Wave32 WMMA fused strided GDP prefill: eliminates nc_split_6_bf16,
        // hipBLAS SGEMM fallback, and separate conv1d/onorm launches.
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 32;
        if (w.fused_in_mode == 6 && T >= wy_min_t && !rec && onorm_q8 == nullptr &&
            g.d_gdp_wy != nullptr &&
            cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
            cfg.gdp_num_householder == 3) {
            if (nc_gdp_prefill_fused_strided_hip(
                    g.d_gdp_wy, g.gdp_wy_bytes,
                    g.d_gdp_fused,
                    st.q_conv, st.k_conv, st.v_conv,
                    w.q_conv1d, w.k_conv1d, w.v_conv1d,
                    w.A_log, w.dt_bias, st.ssm, w.o_norm,
                    g.d_gdp_o, g.d_gdp_onorm,
                    g.d_gdp_q_c, (size_t)T * (size_t)cfg.gdp_q_dim(),
                    T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, cfg.norm_eps, g.stream,
                    cfg.is_gguf, cfg.gdp_hh_outer)) {
                nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                return;
            }
        }
#endif
        if (w.fused_in_mode == 6) {
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        }
        if (T == 1 && !rec && onorm_q8 == nullptr &&
            cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
            cfg.gdp_num_householder == 3 && !cfg.gdp_hh_outer) {
            nc_gdp_t1_fused(p_q, st.q_conv, w.q_conv1d,
                            p_k, st.k_conv, w.k_conv1d,
                            p_v, st.v_conv, w.v_conv1d,
                            p_d, p_b, w.A_log, w.dt_bias,
                            st.ssm, p_g, w.o_norm, g.d_gdp_onorm,
                            cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, cfg.norm_eps, g.stream);
            nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            return;
        }
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
#if !defined(STRATA_USE_HIP)
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
#endif
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  max_gpu_group_count = 0;
        int  max_peer_group_count = 0;
        bool g_esc_ok = true;
        bool p_esc_ok = true;
        bool has_planar_esc = false;
        std::atomic<uint32_t>* reader_ctr = nullptr;
        void release_reader() {
            if (reader_ctr) {
                reader_ctr->fetch_sub(1, std::memory_order_acq_rel);
                reader_ctr = nullptr;
            }
        }
        MoeDispatchPlan() = default;
        MoeDispatchPlan(const MoeDispatchPlan&) = delete;
        MoeDispatchPlan& operator=(const MoeDispatchPlan&) = delete;
        ~MoeDispatchPlan() { release_reader(); }
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
        std::unique_lock<std::mutex> peer_lk;     // held across peer async launch -> join when peer.active()
        std::unique_lock<std::mutex> cpu_pool_lk; // held across async CPU pool launch -> wait
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    static void commit_moe_promotions(GpuCtx& g, MoeLayerWeights& m) {
        std::lock_guard<std::mutex> p_lk(*g.promo_mu);
        std::lock_guard<std::mutex> lru_lk(*m.lru_mu);
        if (!m.promo_in_flight || m.promo_ev == nullptr || cudaEventQuery(m.promo_ev) != cudaSuccess) return;
        if (!nc_can_start_moe_promo(m.enqueue_in_flight->load(std::memory_order_acquire),
                                    g.any_active_stream_capturing())) return;
        if (m.promo_is_planar) {
            const int c = m.promo_cands[0];
            const int sl = m.promo_slots[0];
            const uint32_t ec0 = g.h_promo_ecnt ? g.h_promo_ecnt[0] : UINT32_MAX;
            const uint32_t ec1 = g.h_promo_ecnt ? g.h_promo_ecnt[1] : UINT32_MAX;
            const uint32_t max_esc = m.promo_max_esc;
            // Defer-free old escape buffers only after g.stream passes all work queued before commit.
            if (sl >= 0 && (size_t)sl < m.d_w1_esc_slots.size() && m.d_w1_esc_slots[(size_t)sl]) {
                g.defer_dev_free(m.d_w1_esc_slots[(size_t)sl]);
                m.d_w1_esc_slots[(size_t)sl] = nullptr;
            }
            if (sl >= 0 && (size_t)sl < m.d_w2_esc_slots.size() && m.d_w2_esc_slots[(size_t)sl]) {
                g.defer_dev_free(m.d_w2_esc_slots[(size_t)sl]);
                m.d_w2_esc_slots[(size_t)sl] = nullptr;
            }
            bool ok = (sl >= 0 && sl < m.vram_slots && c >= 0 && c < (int)m.expert_to_slot.size()) &&
                      (ec0 <= max_esc && ec1 <= max_esc && ec0 < NC_UE8M0_MAX_ESC && ec1 < NC_UE8M0_MAX_ESC);
            uint8_t* p1 = nullptr;
            uint8_t* p2 = nullptr;
            if (ok && (ec0 > 0u || ec1 > 0u)) {
                std::string aerr;
                if (ec0 > 0u) {
                    const size_t eb1 = (size_t)ec0 * NC_W1_SCALE_GRP;
                    p1 = g.dev_alloc<uint8_t>(eb1, aerr);
                    if (!p1 || cudaMemcpyAsync(p1, g.d_promo_e1, eb1, cudaMemcpyDeviceToDevice, g.copy_stream) != cudaSuccess) {
                        ok = false;
                    }
                }
                if (ok && ec1 > 0u) {
                    const size_t eb2 = (size_t)ec1 * NC_W2_SCALE_GRP;
                    p2 = g.dev_alloc<uint8_t>(eb2, aerr);
                    if (!p2 || cudaMemcpyAsync(p2, g.d_promo_e2, eb2, cudaMemcpyDeviceToDevice, g.copy_stream) != cudaSuccess) {
                        ok = false;
                    }
                }
                if (ok && cudaStreamSynchronize(g.copy_stream) != cudaSuccess) ok = false;
                if (!ok) {
                    g.dev_free(p1); p1 = nullptr;
                    g.dev_free(p2); p2 = nullptr;
                }
            }
            if (ok) {
                if (p1 && (size_t)sl < m.d_w1_esc_slots.size()) {
                    m.d_w1_esc_slots[(size_t)sl] = p1;
                    m.has_planar_esc->store(true, std::memory_order_release);
                }
                if (p2 && (size_t)sl < m.d_w2_esc_slots.size()) {
                    m.d_w2_esc_slots[(size_t)sl] = p2;
                    m.has_planar_esc->store(true, std::memory_order_release);
                }
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = m.lru_clock->fetch_add(1, std::memory_order_relaxed) + 1;
            } else {
                std::fprintf(stderr,
                             "[nc] WARN: planar LRU promotion failed for expert=%d slot=%d (esc=%u,%u max=%u); slot left empty\n",
                             c, sl, ec0, ec1, max_esc);
            }
            g.planar_promo_active = false;
            m.promo_is_planar = false;
            m.promo_max_esc = 0;
            m.promo_in_flight = false;
            m.promo_count = 0;
            return;
        }
        for (int pi = 0; pi < m.promo_count; ++pi) {
            int c = m.promo_cands[pi];
            int sl = m.promo_slots[pi];
            m.expert_to_slot[(size_t)c] = sl;
            m.slot_to_expert[(size_t)sl] = c;
            m.slot_last_use[(size_t)sl]  = m.lru_clock->fetch_add(1, std::memory_order_relaxed) + 1;
        }
        m.promo_in_flight = false;
        m.promo_count = 0;
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g_shared, GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T, bool is_capturing,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!is_capturing) commit_moe_promotions(g_shared, m);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, is_capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan,
                               bool is_capturing,
                               std::vector<std::vector<std::pair<int, float>>>& g_buckets,
                               std::vector<std::vector<std::pair<int, float>>>& p_buckets,
                               std::vector<std::vector<std::pair<int, float>>>& c_buckets) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;
        const bool det_moe = deterministic_moe.load(std::memory_order_relaxed);
        const int eff_promote = nc_effective_promote_thresh(promote_thresh, det_moe);

        cudaEventSynchronize(g.ev_router);

        plan.release_reader();
        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock->load(std::memory_order_relaxed);
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.max_gpu_group_count = 0;
        plan.max_peer_group_count = 0;
        plan.g_esc_ok = true;
        plan.p_esc_ok = true;
        plan.has_planar_esc = false;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1 || m.is_planar_mxfp4);
        nc_mxfp4_set_forward_tokens(T);  // id:8075d1 hybrid grouped dispatch (thread_local)
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;
        if (peer.active()) {
            plan.peer_lk = std::unique_lock<std::mutex>(peer_mu);
        }

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        std::unique_lock<std::mutex> lru_lk(*m.lru_mu);
        if (T <= GpuCtx::SINGLE_D2H_MAX_T && eff_promote > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = m.lru_clock->fetch_add(1, std::memory_order_relaxed) + 1;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (eff_promote > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= eff_promote) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                g_buckets[(size_t)e].clear();
                if (peer.active()) p_buckets[(size_t)e].clear();
                c_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = m.lru_clock->fetch_add(1, std::memory_order_relaxed) + 1;
                        g_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        p_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        c_buckets[(size_t)e].push_back({t, wt});
                        if (eff_promote > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (eff_promote > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)eff_promote;
                for (int e = 0; e < E; ++e) {
                    if (!c_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            const size_t max_gpu_g  = m.is_planar_mxfp4 ? 4u : ((T >= 16 && nc_mxfp4_tc_ok(g.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g);
            const size_t max_peer_g = m.is_planar_mxfp4 ? 4u : ((T >= 16 && peer.active() && nc_mxfp4_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g);

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
                !m.pinned_mxfp4_no_host && !m.is_planar_mxfp4 && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
            auto ensure_esc_buf = [](auto& ctx, size_t need) -> bool {
                if (need <= ctx.group_esc_cap && ctx.h_group_esc && ctx.d_group_esc) return true;
                if (ctx.stream) cudaStreamSynchronize(ctx.stream);
                const size_t cap = std::max<size_t>(64u, need);
                GpuExpertEsc* new_h = nullptr;
                if (cudaMallocHost(&new_h, cap * sizeof(GpuExpertEsc)) != cudaSuccess) return false;
                std::string aerr;
                GpuExpertEsc* new_d = ctx.template dev_alloc<GpuExpertEsc>(cap, aerr);
                if (!new_d) {
                    cudaFreeHost(new_h);
                    return false;
                }
                if (ctx.h_group_esc) cudaFreeHost(ctx.h_group_esc);
                if (ctx.d_group_esc) ctx.dev_free(ctx.d_group_esc);
                ctx.h_group_esc = new_h;
                ctx.d_group_esc = new_d;
                ctx.group_esc_cap = cap;
                return true;
            };
            plan.has_planar_esc = m.has_planar_esc->load(std::memory_order_acquire);
            const bool need_g_esc = (m.is_planar_mxfp4 && plan.has_planar_esc);
            const bool need_p_esc = (m.is_planar_mxfp4 && plan.has_planar_esc && peer.active());
            if (need_g_esc) {
                if (g.h2d_esc_pending && !is_capturing && g.ev_h2d_esc) {
                    cudaEventSynchronize(g.ev_h2d_esc);
                    g.h2d_esc_pending = false;
                }
                plan.g_esc_ok = ensure_esc_buf(g, (size_t)T * (size_t)K + 16u);
                if (!plan.g_esc_ok) {
                    std::fprintf(stderr, "[nc] ERROR: planar MXFP4 escape buffer alloc failed on GPU %d (need=%zu)\n",
                                 g.dev_id, (size_t)T * (size_t)K + 16u);
                }
            }
            if (need_p_esc) {
                cudaSetDevice(peer.dev_id);
                if (peer.h2d_esc_pending && !is_capturing && peer.ev_h2d_esc) {
                    cudaEventSynchronize(peer.ev_h2d_esc);
                    peer.h2d_esc_pending = false;
                }
                plan.p_esc_ok = ensure_esc_buf(peer, (size_t)T * (size_t)K + 16u);
                if (!plan.p_esc_ok) {
                    std::fprintf(stderr, "[nc] ERROR: planar MXFP4 escape buffer alloc failed on peer GPU %d (need=%zu)\n",
                                 peer.dev_id, (size_t)T * (size_t)K + 16u);
                }
                cudaSetDevice(g.dev_id);
            }
            for (int e = 0; e < E; ++e) {
                const auto& gb = g_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        if (c > plan.max_gpu_group_count) plan.max_gpu_group_count = c;
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        if (need_g_esc && g.h_group_esc && (size_t)grp_cnt < g.group_esc_cap) {
                            g.h_group_esc[grp_cnt].w1_esc = ((size_t)slot < m.d_w1_esc_slots.size()) ? m.d_w1_esc_slots[(size_t)slot] : nullptr;
                            g.h_group_esc[grp_cnt].w2_esc = ((size_t)slot < m.d_w2_esc_slots.size()) ? m.d_w2_esc_slots[(size_t)slot] : nullptr;
                        }
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = p_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            if (c > plan.max_peer_group_count) plan.max_peer_group_count = c;
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            if (need_p_esc && peer.h_group_esc && (size_t)p_grp_cnt < peer.group_esc_cap) {
                                peer.h_group_esc[p_grp_cnt].w1_esc = ((size_t)pslot < m.d_peer_w1_esc_slots.size()) ? m.d_peer_w1_esc_slots[(size_t)pslot] : nullptr;
                                peer.h_group_esc[p_grp_cnt].w2_esc = ((size_t)pslot < m.d_peer_w2_esc_slots.size()) ? m.d_peer_w2_esc_slots[(size_t)pslot] : nullptr;
                            }
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = c_buckets[(size_t)e];
                if (!cb.empty()) {
                    if (use_pcie_cold && (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else {
                        for (size_t i = 0; i < cb.size(); i += 8) {
                            int c = (int)std::min<size_t>(8, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (need_g_esc && plan.g_esc_ok && g.d_group_esc && g.h_group_esc) {
                    cudaMemcpyAsync(g.d_group_esc, g.h_group_esc, (size_t)grp_cnt * sizeof(GpuExpertEsc),
                                    cudaMemcpyHostToDevice, g.stream);
                    if (g.ev_h2d_esc) {
                        cudaEventRecord(g.ev_h2d_esc, g.stream);
                        g.h2d_esc_pending = true;
                    }
                }
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Hold a reader token from before releasing lru_mu until finish_moe_routed() enqueues the GPU
        // MoE kernel on g.stream so concurrent promotion/defer_dev_free cannot evict/free before launch.
        if (plan.n_gpu_tasks > 0) {
            m.enqueue_in_flight->fetch_add(1, std::memory_order_acq_rel);
            plan.reader_ctr = m.enqueue_in_flight.get();
        }
        lru_lk.unlock();

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_dispatch_moe_ordered(plan.n_peer_tasks, det_moe,
                        [&](int i) {
                            nc_kquant_experts_gpu_batched(
                                m.w1_qtype, m.w2_qtype, (i == 0) ? peer.d_latent_in : nullptr, T,
                                pp_w1 + i, pp_w2 + i, pp_tk + i, pp_wt + i,
                                peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                                1, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                                nullptr, m.peer_w1_q6k_packed, m.peer_w2_q6k_packed);
                        },
                        [&](int n) {
                            nc_kquant_experts_gpu_batched(
                                m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                                pp_w1, pp_w2, pp_tk, pp_wt,
                                peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                                n, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                                nullptr, m.peer_w1_q6k_packed, m.peer_w2_q6k_packed);
                        });
                } else {
                    nc_dispatch_moe_ordered(plan.n_peer_tasks, det_moe,
                        [&](int i) {
                            nc_mxfp4_experts_gpu_batched(
                                peer.d_latent_in, pp_w1 + i, pp_s1 + i, pp_w2 + i, pp_s2 + i, pp_tk + i, pp_wt + i,
                                peer.d_moe_inter, peer.d_latent_accum,
                                1, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                        },
                        [&](int n) {
                            nc_mxfp4_experts_gpu_batched(
                                peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                                peer.d_moe_inter, peer.d_latent_accum,
                                n, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                        });
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_kquant) {
                    nc_dispatch_moe_ordered(plan.n_peer_groups, det_moe,
                        [&](int i) {
                            nc_kquant_experts_gpu_grouped(
                                m.w1_qtype, m.w2_qtype, (i == 0) ? peer.d_latent_in : nullptr, T,
                                p_grps + i, 1, plan.n_peer_tasks,
                                p_toks, p_wts, peer.d_moe_inter,
                                peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                                L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                                m.peer_w1_q6k_packed, m.peer_w2_q6k_packed);
                        },
                        [&](int n) {
                            nc_kquant_experts_gpu_grouped(
                                m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                                p_grps, n, plan.n_peer_tasks,
                                p_toks, p_wts, peer.d_moe_inter,
                                peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                                L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                                m.peer_w1_q6k_packed, m.peer_w2_q6k_packed);
                        });
                } else if (m.is_planar_mxfp4) {
                    if (plan.has_planar_esc && !plan.p_esc_ok) {
                        std::fprintf(stderr, "[nc] ERROR: skipping peer planar MoE launch due to escape buffer OOM\n");
                    } else {
                        if (plan.has_planar_esc && peer.d_group_esc && peer.h_group_esc) {
                            cudaMemcpyAsync(peer.d_group_esc, peer.h_group_esc,
                                            (size_t)plan.n_peer_groups * sizeof(GpuExpertEsc),
                                            cudaMemcpyHostToDevice, peer.stream);
                            if (peer.ev_h2d_esc) {
                                cudaEventRecord(peer.ev_h2d_esc, peer.stream);
                                peer.h2d_esc_pending = true;
                            }
                        }
                        const GpuExpertEsc* p_esc = plan.has_planar_esc ? peer.d_group_esc : nullptr;
                        nc_dispatch_moe_ordered(plan.n_peer_groups, det_moe,
                            [&](int i) {
                                nc_mxfp4_experts_planar_grouped(
                                    peer.d_latent_in, p_grps + i, p_esc ? (p_esc + i) : nullptr,
                                    1, plan.max_peer_group_count,
                                    p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                                    L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                                    det_moe);
                            },
                            [&](int n) {
                                nc_mxfp4_experts_planar_grouped(
                                    peer.d_latent_in, p_grps, p_esc,
                                    n, plan.max_peer_group_count,
                                    p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                                    L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                                    det_moe);
                            });
                    }
                } else {
                    const bool peer_tc = (T >= 16 && nc_mxfp4_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4);
                    nc_dispatch_moe_ordered(plan.n_peer_groups, det_moe,
                        [&](int i) {
                            nc_mxfp4_experts_gpu_grouped(
                                peer.d_latent_in, p_grps + i, 1,
                                p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                                L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream, peer_tc);
                        },
                        [&](int n) {
                            nc_mxfp4_experts_gpu_grouped(
                                peer.d_latent_in, p_grps, n,
                                p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                                L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream, peer_tc);
                        });
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                plan.cpu_pool_lk = std::unique_lock<std::mutex>(cpu_pool_mu);
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale, det_moe);
                plan.cpu_async_started = true;
            }
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g_shared, GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const bool det_moe = deterministic_moe.load(std::memory_order_relaxed);

        if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    const uint8_t* lat_pre = (T == 1) ? g.d_moe_lat_q8 : nullptr;
                    nc_dispatch_moe_ordered(plan.n_gpu_tasks, det_moe,
                        [&](int i) {
                            nc_kquant_experts_gpu_batched(
                                m.w1_qtype, m.w2_qtype, (i == 0) ? g.d_latent_in : nullptr, T,
                                dp_w1 + i, dp_w2 + i, dp_tk + i, dp_wt + i,
                                g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                                1, L, I, cfg.clamp_scale, g.stream, lat_pre,
                                m.w1_q6k_packed, m.w2_q6k_packed);
                        },
                        [&](int n) {
                            nc_kquant_experts_gpu_batched(
                                m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                                dp_w1, dp_w2, dp_tk, dp_wt,
                                g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                                n, L, I, cfg.clamp_scale, g.stream, lat_pre,
                                m.w1_q6k_packed, m.w2_q6k_packed);
                        });
                } else {
                    const __nv_bfloat16* g_lat = (T <= 6) ? nullptr : g.d_latent_in;
                    nc_dispatch_moe_ordered(plan.n_gpu_groups, det_moe,
                        [&](int i) {
                            nc_kquant_experts_gpu_grouped(
                                m.w1_qtype, m.w2_qtype, (i == 0) ? g_lat : nullptr, T,
                                dg_grps + i, 1, plan.n_gpu_tasks,
                                dg_toks, dg_wts, g.d_moe_inter,
                                g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream,
                                m.w1_q6k_packed, m.w2_q6k_packed);
                        },
                        [&](int n) {
                            nc_kquant_experts_gpu_grouped(
                                m.w1_qtype, m.w2_qtype, g_lat, T,
                                dg_grps, n, plan.n_gpu_tasks,
                                dg_toks, dg_wts, g.d_moe_inter,
                                g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream,
                                m.w1_q6k_packed, m.w2_q6k_packed);
                        });
                }
            } else if (!plan.use_grouped_gpu) {
                nc_dispatch_moe_ordered(plan.n_gpu_tasks, det_moe,
                    [&](int i) {
                        nc_mxfp4_experts_gpu_batched(
                            g.d_latent_in, dp_w1 + i, dp_s1 + i, dp_w2 + i, dp_s2 + i,
                            dp_tk + i, dp_wt + i, g.d_moe_inter, g.d_latent_accum,
                            1, L, I, cfg.clamp_scale, g.stream);
                    },
                    [&](int n) {
                        nc_mxfp4_experts_gpu_batched(
                            g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                            dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                            n, L, I, cfg.clamp_scale, g.stream);
                    });
            } else if (m.is_planar_mxfp4) {
                if (plan.has_planar_esc && !plan.g_esc_ok) {
                    std::fprintf(stderr, "[nc] ERROR: skipping planar MoE launch due to escape buffer OOM\n");
                } else {
                    const GpuExpertEsc* g_esc = plan.has_planar_esc ? g.d_group_esc : nullptr;
                    nc_dispatch_moe_ordered(plan.n_gpu_groups, det_moe,
                        [&](int i) {
                            nc_mxfp4_experts_planar_grouped(
                                g.d_latent_in, dg_grps + i, g_esc ? (g_esc + i) : nullptr,
                                1, plan.max_gpu_group_count,
                                dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream,
                                det_moe);
                        },
                        [&](int n) {
                            nc_mxfp4_experts_planar_grouped(
                                g.d_latent_in, dg_grps, g_esc,
                                n, plan.max_gpu_group_count,
                                dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream,
                                det_moe);
                        });
                }
            } else {
                const bool use_tc = (T >= 16 && nc_mxfp4_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4);
                nc_dispatch_moe_ordered(plan.n_gpu_groups, det_moe,
                    [&](int i) {
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, dg_grps + i, 1,
                            dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream, use_tc);
                    },
                    [&](int n) {
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, dg_grps, n,
                            dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                            L, I, cfg.clamp_scale, g.stream, use_tc);
                    });
            }
        }
        // All GPU kernels referencing expert_to_slot / d_w*_esc_slots are now queued on g.stream.
        plan.release_reader();

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const size_t max_cg = m.is_kquant ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_dispatch_moe_ordered(c_grps, det_moe,
                        [&](int i) {
                            nc_kquant_experts_gpu_grouped(
                                m.w1_qtype, m.w2_qtype, (i == 0) ? kq_lat_in : nullptr, T,
                                g.d_cold_groups[buf] + i, 1, c_toks,
                                g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                                g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream);
                        },
                        [&](int n) {
                            nc_kquant_experts_gpu_grouped(
                                m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                                g.d_cold_groups[buf], n, c_toks,
                                g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                                g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream);
                        });
                } else {
                    nc_dispatch_moe_ordered(c_grps, det_moe,
                        [&](int i) {
                            nc_mxfp4_experts_gpu_grouped(
                                g.d_latent_in, g.d_cold_groups[buf] + i, 1,
                                g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                        },
                        [&](int n) {
                            nc_mxfp4_experts_gpu_grouped(
                                g.d_latent_in, g.d_cold_groups[buf], n,
                                g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                                L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                        });
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
                if (plan.cpu_pool_lk.owns_lock()) plan.cpu_pool_lk.unlock();
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                std::lock_guard<std::mutex> cpu_lk(cpu_pool_mu);
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale, det_moe);
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);

        // Async non-blocking LRU promotion batch over pinned ring + g_shared.copy_stream (zero g.stream compute stall!)
        {
            std::lock_guard<std::mutex> p_lk(*g_shared.promo_mu);
            std::lock_guard<std::mutex> lru_lk(*m.lru_mu);
            g_shared.reap_deferred_frees();
            if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr &&
                nc_can_start_moe_promo(m.enqueue_in_flight->load(std::memory_order_acquire),
                                       g_shared.any_active_stream_capturing())) {
                const int max_b = m.is_planar_mxfp4
                    ? 1
                    : ((T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1);
                const uint64_t cur_clk = m.lru_clock->load(std::memory_order_relaxed);
                const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                       : std::min(plan.pre_chunk_lru, cur_clk > 40 ? (cur_clk - 40) : 0);
                int launched = 0;
                bool fenced_active_streams = false;
                for (int ci = 0; ci < max_b; ++ci) {
                    int cand = plan.promote_candidates[(size_t)ci];
                    if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                    int ri = g_shared.promo_ring_cur;
                    if (g_shared.h_promo_ring[ri] == nullptr || cudaEventQuery(g_shared.promo_ring_ev[ri]) != cudaSuccess) break;
                    if (m.is_planar_mxfp4 && g_shared.planar_promo_active) break;
                    int victim_slot = -1;
                    uint64_t best_ts = UINT64_MAX;
                    for (int sl = 0; sl < m.vram_slots; ++sl) {
                        if (m.slot_to_expert[(size_t)sl] < 0) {
                            bool already_claimed = false;
                            for (int pi = 0; pi < launched; ++pi) {
                                if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                            }
                            if (!already_claimed) { victim_slot = sl; break; }
                        }
                        if (m.slot_to_expert[(size_t)sl] >= 0 &&
                            m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                            m.slot_last_use[(size_t)sl] < best_ts) {
                            best_ts = m.slot_last_use[(size_t)sl];
                            victim_slot = sl;
                        }
                    }
                    if (victim_slot < 0) break;
                    if (m.is_planar_mxfp4) {
                        const size_t ocp_bytes = eb.total();
                        const NcPlanarMxfp4Layout pl = nc_planar_mxfp4_layout(L, I);
                        const uint32_t max_esc = std::min<uint32_t>(
                            65535u, std::max<uint32_t>((uint32_t)I * (uint32_t)pl.g1_row,
                                                       (uint32_t)pl.nb2 * (uint32_t)pl.g2_col));
                        // Lazily allocate reusable per-GPU planar promotion staging (no per-promotion malloc/free/sync).
                        bool stage_ok = (g_shared.d_promo_ocp != nullptr && ocp_bytes <= g_shared.promo_ocp_cap &&
                                         g_shared.d_promo_e1 != nullptr && g_shared.d_promo_e2 != nullptr &&
                                         max_esc <= g_shared.promo_max_esc_cap &&
                                         g_shared.d_promo_ecnt != nullptr && g_shared.h_promo_ecnt != nullptr);
                        if (!stage_ok) {
                            std::string aerr;
                            const size_t new_ocp_cap = std::max(ocp_bytes, g_shared.promo_ocp_cap);
                            const uint32_t new_esc_cap = std::max(max_esc, g_shared.promo_max_esc_cap);
                            uint8_t* n_ocp = g_shared.d_promo_ocp;
                            if (!n_ocp || new_ocp_cap > g_shared.promo_ocp_cap) {
                                n_ocp = g_shared.dev_alloc<uint8_t>(new_ocp_cap, aerr);
                            }
                            uint8_t* n_e1 = g_shared.d_promo_e1;
                            uint8_t* n_e2 = g_shared.d_promo_e2;
                            if (n_ocp && (!n_e1 || !n_e2 || new_esc_cap > g_shared.promo_max_esc_cap)) {
                                n_e1 = g_shared.dev_alloc<uint8_t>(std::max<size_t>(16u, (size_t)new_esc_cap * NC_W1_SCALE_GRP), aerr);
                                n_e2 = g_shared.dev_alloc<uint8_t>(std::max<size_t>(16u, (size_t)new_esc_cap * NC_W2_SCALE_GRP), aerr);
                            }
                            uint32_t* n_dc = g_shared.d_promo_ecnt;
                            if (n_ocp && n_e1 && n_e2 && !n_dc) n_dc = g_shared.dev_alloc<uint32_t>(2u, aerr);
                            uint32_t* n_hc = g_shared.h_promo_ecnt;
                            if (n_ocp && n_e1 && n_e2 && n_dc && !n_hc) {
                                if (cudaMallocHost(&n_hc, 2u * sizeof(uint32_t)) != cudaSuccess) n_hc = nullptr;
                            }
                            if (n_ocp && n_e1 && n_e2 && n_dc && n_hc) {
                                if (n_ocp != g_shared.d_promo_ocp) { g_shared.defer_dev_free(g_shared.d_promo_ocp, true, false); g_shared.d_promo_ocp = n_ocp; g_shared.promo_ocp_cap = new_ocp_cap; }
                                if (n_e1 != g_shared.d_promo_e1)   { g_shared.defer_dev_free(g_shared.d_promo_e1, true, false);  g_shared.d_promo_e1  = n_e1; }
                                if (n_e2 != g_shared.d_promo_e2)   { g_shared.defer_dev_free(g_shared.d_promo_e2, true, false);  g_shared.d_promo_e2  = n_e2; }
                                g_shared.promo_max_esc_cap = new_esc_cap;
                                g_shared.d_promo_ecnt = n_dc;
                                g_shared.h_promo_ecnt = n_hc;
                                stage_ok = true;
                            } else {
                                if (n_ocp && n_ocp != g_shared.d_promo_ocp) g_shared.dev_free(n_ocp);
                                if (n_e1 && n_e1 != g_shared.d_promo_e1)    g_shared.dev_free(n_e1);
                                if (n_e2 && n_e2 != g_shared.d_promo_e2)    g_shared.dev_free(n_e2);
                                if (n_dc && n_dc != g_shared.d_promo_ecnt)  g_shared.dev_free(n_dc);
                                if (n_hc && n_hc != g_shared.h_promo_ecnt)  cudaFreeHost(n_hc);
                            }
                        }
                        if (!stage_ok) break; // Leave old_e and victim_slot untouched!
                        if (!fenced_active_streams) {
                            if (!g_shared.fence_copy_stream_against_active()) break;
                            fenced_active_streams = true;
                        }
                        std::memcpy(g_shared.h_promo_ring[ri], m.host_w1_p(cand), ocp_bytes);
                        if (cudaMemcpyAsync(g_shared.d_promo_ocp, g_shared.h_promo_ring[ri], ocp_bytes, cudaMemcpyHostToDevice, g_shared.copy_stream) != cudaSuccess ||
                            cudaMemsetAsync(g_shared.d_promo_ecnt, 0, 2u * sizeof(uint32_t), g_shared.copy_stream) != cudaSuccess) {
                            break; // Leave old_e and victim_slot untouched!
                        }
                        int old_e = m.slot_to_expert[(size_t)victim_slot];
                        if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                        m.slot_to_expert[(size_t)victim_slot] = -1;
                        nc_repack_mxfp4_ocp_to_planar_gpu(
                            g_shared.d_promo_ocp, 0, eb.w1_packed, eb.w1_packed + eb.w1_scale, eb.w1_packed + eb.w1_scale + eb.w2_packed,
                            m.gpu_slot_base(victim_slot, m.eb), L, I,
                            g_shared.d_promo_e1, g_shared.d_promo_ecnt + 0, g_shared.d_promo_e2, g_shared.d_promo_ecnt + 1, max_esc, g_shared.copy_stream);
                        cudaMemcpyAsync(g_shared.h_promo_ecnt, g_shared.d_promo_ecnt, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_shared.copy_stream);
                        m.promo_is_planar = true;
                        m.promo_max_esc = max_esc;
                        g_shared.planar_promo_active = true;
                    } else if (m.is_kquant && (m.w1_q6k_packed || m.w2_q6k_packed)) {
                        const size_t kq_bytes = m.eb.total();
                        if (!g_shared.d_promo_ocp || kq_bytes > g_shared.promo_ocp_cap) {
                            std::string aerr;
                            const size_t new_cap = std::max(kq_bytes, g_shared.promo_ocp_cap);
                            uint8_t* n_ocp = g_shared.dev_alloc<uint8_t>(new_cap, aerr);
                            if (!n_ocp) break;
                            g_shared.defer_dev_free(g_shared.d_promo_ocp, true, false);
                            g_shared.d_promo_ocp = n_ocp;
                            g_shared.promo_ocp_cap = new_cap;
                        }
                        if (!fenced_active_streams) {
                            if (!g_shared.fence_copy_stream_against_active()) break;
                            fenced_active_streams = true;
                        }
                        std::memcpy(g_shared.h_promo_ring[ri], m.host_w1_p(cand), kq_bytes);
                        if (cudaMemcpyAsync(g_shared.d_promo_ocp, g_shared.h_promo_ring[ri], kq_bytes,
                                            cudaMemcpyHostToDevice, g_shared.copy_stream) != cudaSuccess) {
                            break;
                        }
                        int old_e = m.slot_to_expert[(size_t)victim_slot];
                        if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                        m.slot_to_expert[(size_t)victim_slot] = -1;
                        uint8_t* dst_slot = m.gpu_slot_base(victim_slot, m.eb);
                        if (m.w1_q6k_packed) {
                            nc_repack_q6k_to_planes(g_shared.d_promo_ocp, dst_slot, (int64_t)I * (int64_t)L, g_shared.copy_stream);
                        } else {
                            cudaMemcpyAsync(dst_slot, g_shared.d_promo_ocp, m.eb.raw_w1,
                                            cudaMemcpyDeviceToDevice, g_shared.copy_stream);
                        }
                        if (m.w2_q6k_packed) {
                            nc_repack_q6k_to_planes(g_shared.d_promo_ocp + m.eb.w1_packed, dst_slot + m.eb.w1_packed,
                                                    (int64_t)L * (int64_t)I, g_shared.copy_stream);
                        } else {
                            cudaMemcpyAsync(dst_slot + m.eb.w1_packed, g_shared.d_promo_ocp + m.eb.w1_packed,
                                            m.eb.raw_w2, cudaMemcpyDeviceToDevice, g_shared.copy_stream);
                        }
                    } else {
                        if (!fenced_active_streams) {
                            if (!g_shared.fence_copy_stream_against_active()) break;
                            fenced_active_streams = true;
                        }
                        int old_e = m.slot_to_expert[(size_t)victim_slot];
                        if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                        m.slot_to_expert[(size_t)victim_slot] = -1;
                        std::memcpy(g_shared.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                        cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                        g_shared.h_promo_ring[ri], m.eb.total(),
                                        cudaMemcpyHostToDevice, g_shared.copy_stream);
                    }
                    cudaEventRecord(g_shared.promo_ring_ev[ri], g_shared.copy_stream);
                    g_shared.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                    m.promo_cands[launched] = cand;
                    m.promo_slots[launched] = victim_slot;
                    m.expert_hits[(size_t)cand] = 0;
                    ++launched;
                    stats.lru_promotions++;
                }
                if (launched > 0) {
                    cudaEventRecord(m.promo_ev, g_shared.copy_stream);
                    m.promo_count = launched;
                    m.promo_in_flight = true;
                }
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(NcSlotState& sl, GpuCtx& g_shared, GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        int& mtp_pos = slot_mtp_pos_ref(sl);
        const bool use_sl_bkt = (!sl.gpu_buckets.empty());
        uint16_t* emb_stage = (T <= kDecodeArenaMaxT && sl.h_emb_stage) ? sl.h_emb_stage : h_emb_stage;
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, emb_stage,
                               use_sl_bkt ? sl.tok_emb_f32_tmp : tok_emb_f32_tmp);
        cudaMemcpyAsync(gl.d_emb_in, emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(g_shared, gl, m.moe, cfg, gl.d_shortcut, T, sl.capturing);
        }

        sl.prefix_kv.on_mtp_write(mtp_pos, tok_ids, T, is_speculative_draft, sl.checkpoints);
        run_dsa_mixer(gl, m.dsa, sl.mtp_seq.cache, cfg, gl.d_normed, gl.d_mixer_out, mtp_pos, T);
        mtp_pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(g_shared, gl, m.moe, cfg, gl.d_ffn_in, T, sl.capturing);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan, sl.capturing,
                              use_sl_bkt ? sl.gpu_buckets : gpu_buckets,
                              use_sl_bkt ? sl.peer_buckets : peer_buckets,
                              use_sl_bkt ? sl.cpu_buckets : cpu_buckets);
        finish_moe_routed(g_shared, gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(NcSlotState& sl, GpuCtx& g_shared, GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(sl, g_shared, gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        if (g.stream) cudaStreamSynchronize(g.stream);
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    for (auto& g : impl_->gpus) g.active_dec_streams.clear();
    for (auto& sp : impl_->slots) {
        if (!sp) continue;
        for (size_t gi = 0; gi < sp->dec_ctxs.size() && gi < impl_->gpus.size(); ++gi) {
            if (sp->dec_ctxs[gi] && sp->dec_ctxs[gi]->stream) {
                cudaSetDevice(impl_->gpus[gi].dev_id);
                cudaStreamSynchronize(sp->dec_ctxs[gi]->stream);
            }
        }
        for (size_t gi = 0; gi < sp->d_rb_desc.size() && gi < impl_->gpus.size(); ++gi) {
            if (sp->d_rb_desc[gi]) {
                cudaSetDevice(impl_->gpus[gi].dev_id);
                cudaFree(sp->d_rb_desc[gi]);
                sp->d_rb_desc[gi] = nullptr;
            }
        }
        for (auto& dctx : sp->dec_ctxs) {
            if (dctx) dctx->free_all();
        }
        sp->dec_ctxs.clear();
        if (sp->h_emb_stage) { cudaFreeHost(sp->h_emb_stage); sp->h_emb_stage = nullptr; }
        if (sp->h_streams_bridge) { cudaFreeHost(sp->h_streams_bridge); sp->h_streams_bridge = nullptr; }
    }
    impl_->slots.clear();
    impl_->negctl_global_mtp_pos = 0;
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->conv_cache.clear();
    impl_->conv_spill.reset();
    impl_->conv_ram_hits = impl_->conv_ram_misses = impl_->conv_ram_parks = 0;
    impl_->conv_ram_skipped_min_tokens = impl_->conv_ram_skipped_min_free = 0;
    impl_->conv_spill_hits = impl_->conv_spill_corrupt_drops = 0;
    impl_->refresh_conv_telemetry();
    num_slots_ = 1;
    active_slot_ = 0;
    stats_.reset();
    cur_pos_ = 0;
    active_tokens_.clear();
    active_images_.clear();
    active_has_images_ = false;
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcVocabSubset::load_ids(std::vector<int32_t> in_ids, int32_t vocab, bool require_sorted, std::string& err) {
    if (vocab <= 0) {
        err = "vocab subset: n_vocab must be positive";
        return false;
    }
    if (in_ids.empty()) {
        err = "vocab subset: subset is empty";
        return false;
    }
    for (size_t i = 0; i < in_ids.size(); ++i) {
        if (in_ids[i] < 0 || in_ids[i] >= vocab) {
            err = "vocab subset: id " + std::to_string(in_ids[i]) + " at index " + std::to_string(i) +
                  " out of range [0, " + std::to_string(vocab) + ")";
            return false;
        }
    }
    if (require_sorted) {
        for (size_t i = 1; i < in_ids.size(); ++i) {
            if (in_ids[i] == in_ids[i - 1]) {
                err = "vocab subset: duplicate id " + std::to_string(in_ids[i]) + " at index " + std::to_string(i);
                return false;
            }
            if (in_ids[i] < in_ids[i - 1]) {
                err = "vocab subset: ids are not strictly ascending at index " + std::to_string(i) +
                      " (" + std::to_string(in_ids[i - 1]) + " > " + std::to_string(in_ids[i]) + ")";
                return false;
            }
        }
    } else {
        std::sort(in_ids.begin(), in_ids.end());
        auto it = std::unique(in_ids.begin(), in_ids.end());
        if (it != in_ids.end()) {
            in_ids.erase(it, in_ids.end());
        }
    }
    ids = std::move(in_ids);
    n_vocab = vocab;
    return true;
}

bool NcVocabSubset::load_file(const char* path, int32_t vocab, bool require_sorted, std::string& err) {
    if (!path || !*path) {
        err = "vocab subset: empty path";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = std::string("vocab subset: cannot open ") + path;
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        err = std::string("vocab subset: ") + path + ": invalid byte size " + std::to_string((long long)sz) +
              " (expected positive multiple of 4)";
        return false;
    }
    const size_t n = (size_t)(sz / 4);
    std::vector<uint8_t> raw((size_t)sz);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        err = std::string("vocab subset: ") + path + ": short read";
        return false;
    }
    std::vector<int32_t> parsed(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t)raw[i * 4 + 0]
                         | ((uint32_t)raw[i * 4 + 1] << 8)
                         | ((uint32_t)raw[i * 4 + 2] << 16)
                         | ((uint32_t)raw[i * 4 + 3] << 24);
        int32_t v = 0;
        std::memcpy(&v, &u, sizeof(v));
        parsed[i] = v;
    }
    return load_ids(std::move(parsed), vocab, require_sorted, err);
}

bool NcVocabSubset::intersect(const NcVocabSubset& other, NcVocabSubset& out, std::string& err) const {
    if (!loaded() || !other.loaded()) {
        err = "vocab subset: cannot intersect unloaded subset";
        return false;
    }
    if (n_vocab != other.n_vocab) {
        err = "vocab subset: vocab size mismatch during intersection";
        return false;
    }
    std::vector<int32_t> res;
    res.reserve(std::min(ids.size(), other.ids.size()));
    std::set_intersection(ids.begin(), ids.end(), other.ids.begin(), other.ids.end(), std::back_inserter(res));
    if (res.empty()) {
        err = "vocab subset: intersection with head_vocab is empty";
        return false;
    }
    out.ids = std::move(res);
    out.n_vocab = n_vocab;
    return true;
}

void NcShortlistHead::free_all() {
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    w_lo = NcLinearWeight{};
    w_hi = NcLinearWeight{};
    d_sub_to_id = nullptr;
    lo_n = 0;
    hi_n = 0;
    total_n = 0;
    full_vocab = 0;
    tail_max_norm = 0.0f;
    h_sub_to_id.clear();
}

static bool gather_linear_tier(const NcLinearWeight& src, const int32_t* d_ids, int n_rows, int row_offset,
                               NcLinearWeight& dst, std::vector<void*>& owned_allocs,
                               cudaStream_t stream, std::string& err) {
    dst = NcLinearWeight{};
    if (n_rows <= 0) return true;
    const int K = src.K;
    dst.qtype = src.qtype;
    dst.N = n_rows;
    dst.K = K;
    dst.is_fp8 = src.is_fp8;

    auto alloc_owned = [&](size_t bytes, const char* what) -> void* {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("shortlist cudaMalloc(") + what + ", " +
                  std::to_string(bytes / (1024 * 1024)) + " MiB) failed: " + cudaGetErrorString(e);
            return nullptr;
        }
        owned_allocs.push_back(p);
        return p;
    };

    if (src.qtype == NcQuantType::BF16 && !src.is_fp8) {
        if (!src.bf16) { err = "shortlist: BF16 source weight is null"; return false; }
        const size_t rb = (size_t)K * sizeof(__nv_bfloat16);
        dst.bf16 = static_cast<__nv_bfloat16*>(alloc_owned((size_t)n_rows * rb, "bf16"));
        if (!dst.bf16) return false;
        nc_gather_rows_bytes(reinterpret_cast<const uint8_t*>(src.bf16), d_ids, row_offset,
                             reinterpret_cast<uint8_t*>(dst.bf16), n_rows, rb, stream);
        return true;
    }
    if (src.qtype == NcQuantType::FP8_B32 || src.is_fp8) {
        if (!src.fp8 || !src.e8m0) { err = "shortlist: FP8_B32 source weight is null"; return false; }
        const size_t wb = (size_t)K;
        const size_t sb = (size_t)(K >> 5);
        dst.fp8 = static_cast<uint8_t*>(alloc_owned((size_t)n_rows * wb, "fp8"));
        if (!dst.fp8) return false;
        dst.e8m0 = static_cast<uint8_t*>(alloc_owned((size_t)n_rows * sb, "fp8_e8m0"));
        if (!dst.e8m0) return false;
        nc_gather_rows_bytes(src.fp8, d_ids, row_offset, dst.fp8, n_rows, wb, stream);
        nc_gather_rows_bytes(src.e8m0, d_ids, row_offset, dst.e8m0, n_rows, sb, stream);
        return true;
    }
    if (!src.raw) { err = "shortlist: quantized source weight is null"; return false; }
    const size_t rb = nc_qtype_row_bytes(src.qtype, K);
    if (rb == 0) { err = "shortlist: unsupported source quant row_bytes=0"; return false; }
    dst.raw = static_cast<uint8_t*>(alloc_owned((size_t)n_rows * rb, "raw"));
    if (!dst.raw) return false;
    if (src.qtype == NcQuantType::Q6_K && src.q6k_packed && (K & 255) == 0) {
        const int nsb_row = K >> 8;
        const NcQ6kPlaneLayout src_lay = nc_q6k_plane_layout((int64_t)src.N * (int64_t)nsb_row);
        const NcQ6kPlaneLayout dst_lay = nc_q6k_plane_layout((int64_t)n_rows * (int64_t)nsb_row);
        nc_gather_rows_bytes(src.raw + src_lay.p1_off, d_ids, row_offset,
                             dst.raw + dst_lay.p1_off, n_rows, (size_t)nsb_row * NC_Q6K_P1_BYTES, stream);
        nc_gather_rows_bytes(src.raw + src_lay.p2_off, d_ids, row_offset,
                             dst.raw + dst_lay.p2_off, n_rows, (size_t)nsb_row * NC_Q6K_P2_BYTES, stream);
        nc_gather_rows_bytes(src.raw + src_lay.p3_off, d_ids, row_offset,
                             dst.raw + dst_lay.p3_off, n_rows, (size_t)nsb_row * NC_Q6K_P3_BYTES, stream);
        dst.q6k_packed = true;
        dst.q6k_plane_rows = n_rows;
    } else {
        nc_gather_rows_bytes(src.raw, d_ids, row_offset, dst.raw, n_rows, rb, stream);
        dst.q6k_packed = false;
        dst.q6k_plane_rows = 0;
    }
    return true;
}

bool nc_build_shortlist_head(const NcLinearWeight& full_w,
                             const NcLinearWeight& full_tail_w,
                             int split_n,
                             int full_vocab,
                             const NcVocabSubset& subset,
                             bool compute_tail_norm,
                             NcShortlistHead& out,
                             cudaStream_t stream,
                             std::string& err) {
    out.free_all();
    if (!subset.loaded()) {
        err = "shortlist: subset is empty";
        return false;
    }
    const bool has_tail = (full_tail_w.raw != nullptr && full_tail_w.N > 0 && split_n > 0);
    const int eff_split = has_tail ? split_n : full_vocab;

    std::vector<int32_t> lo_ids, hi_ids;
    lo_ids.reserve(subset.ids.size());
    for (int32_t id : subset.ids) {
        if (id < 0 || id >= full_vocab) {
            err = "shortlist: id out of range [0, " + std::to_string(full_vocab) + ")";
            return false;
        }
        if (id < eff_split) lo_ids.push_back(id);
        else hi_ids.push_back(id);
    }

    out.h_sub_to_id.reserve(lo_ids.size() + hi_ids.size());
    out.h_sub_to_id.insert(out.h_sub_to_id.end(), lo_ids.begin(), lo_ids.end());
    out.h_sub_to_id.insert(out.h_sub_to_id.end(), hi_ids.begin(), hi_ids.end());
    out.lo_n = (int)lo_ids.size();
    out.hi_n = (int)hi_ids.size();
    out.total_n = out.lo_n + out.hi_n;
    out.full_vocab = full_vocab;

    void* p_ids = nullptr;
    cudaError_t ce = cudaMalloc(&p_ids, (size_t)out.total_n * sizeof(int32_t));
    if (ce != cudaSuccess) {
        err = std::string("shortlist cudaMalloc(ids) failed: ") + cudaGetErrorString(ce);
        out.free_all();
        return false;
    }
    out.owned_allocs.push_back(p_ids);
    out.d_sub_to_id = static_cast<int32_t*>(p_ids);
    ce = cudaMemcpyAsync(out.d_sub_to_id, out.h_sub_to_id.data(),
                         (size_t)out.total_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
        err = std::string("shortlist cudaMemcpy(ids) failed: ") + cudaGetErrorString(ce);
        out.free_all();
        return false;
    }

    if (out.lo_n > 0) {
        if (!gather_linear_tier(full_w, out.d_sub_to_id, out.lo_n, 0, out.w_lo, out.owned_allocs, stream, err)) {
            out.free_all();
            return false;
        }
    }
    if (out.hi_n > 0) {
        if (!gather_linear_tier(full_tail_w, out.d_sub_to_id + out.lo_n, out.hi_n, eff_split, out.w_hi, out.owned_allocs, stream, err)) {
            out.free_all();
            return false;
        }
    }

    if (compute_tail_norm && out.total_n < full_vocab) {
        std::vector<uint8_t> h_mask((size_t)full_vocab, 0);
        for (int32_t id : out.h_sub_to_id) h_mask[(size_t)id] = 1;
        uint8_t* d_mask = nullptr;
        uint32_t* d_bits = nullptr;
        ce = cudaMalloc(&d_mask, (size_t)full_vocab);
        if (ce == cudaSuccess) ce = cudaMalloc(&d_bits, sizeof(uint32_t));
        if (ce != cudaSuccess) {
            if (d_mask) cudaFree(d_mask);
            if (d_bits) cudaFree(d_bits);
            err = std::string("shortlist tail_norm cudaMalloc failed: ") + cudaGetErrorString(ce);
            out.free_all();
            return false;
        }
        cudaMemcpyAsync(d_mask, h_mask.data(), (size_t)full_vocab, cudaMemcpyHostToDevice, stream);
        cudaMemsetAsync(d_bits, 0, sizeof(uint32_t), stream);
        nc_weight_tail_max_l2_norm(full_w, 0, d_mask, full_vocab, d_bits, stream);
        if (has_tail) {
            nc_weight_tail_max_l2_norm(full_tail_w, eff_split, d_mask, full_vocab, d_bits, stream);
        }
        uint32_t bits = 0;
        ce = cudaMemcpyAsync(&bits, d_bits, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        cudaFree(d_mask);
        cudaFree(d_bits);
        if (ce != cudaSuccess) {
            err = std::string("shortlist tail_norm failed: ") + cudaGetErrorString(ce);
            out.free_all();
            return false;
        }
        float max_norm = 0.0f;
        std::memcpy(&max_norm, &bits, sizeof(max_norm));
        // Add slack for float rounding / Q8_1 activation quantization so exact bound stays lossless.
        const bool is_float_w =
            (full_w.qtype == NcQuantType::BF16 || full_w.qtype == NcQuantType::F16 || full_w.qtype == NcQuantType::F32) &&
            (!has_tail || full_tail_w.qtype == NcQuantType::BF16 || full_tail_w.qtype == NcQuantType::F16 || full_tail_w.qtype == NcQuantType::F32);
        const float slack = is_float_w ? 1.001f : 1.02f;
        out.tail_max_norm = std::isfinite(max_norm) ? (max_norm * slack + 1e-5f) : INFINITY;
    } else {
        cudaStreamSynchronize(stream);
        out.tail_max_norm = 0.0f;
    }
    return true;
}

void nc_project_shortlist_head_f32(cublasHandle_t handle,
                                   const __nv_bfloat16* A,
                                   const NcShortlistHead& sh,
                                   float* dst_logits,
                                   int M,
                                   __nv_bfloat16* scratch,
                                   cudaStream_t stream,
                                   const uint8_t* A_act_img,
                                   uint8_t* act_scratch,
                                   size_t scratch_elems,
                                   int out_stride) {
    if (!sh.valid() || M <= 0) return;
    const int ld = (out_stride > 0) ? out_stride : sh.total_n;
    const uint8_t* img = A_act_img;
    if (sh.lo_n > 0 && sh.hi_n > 0 && img == nullptr &&
        nc_qtype_is_kquant(sh.w_lo.qtype) && nc_qtype_is_kquant(sh.w_hi.qtype) && act_scratch != nullptr) {
        nc_quant_bf16_to_act_img(A, act_scratch, M, sh.w_lo.K, stream);
        img = act_scratch;
    }
    if (sh.lo_n > 0) {
        nc_linear_f32(handle, A, sh.w_lo, dst_logits, M, scratch, stream, img, act_scratch, scratch_elems, ld);
    }
    if (sh.hi_n > 0) {
        nc_linear_f32(handle, A, sh.w_hi, dst_logits + sh.lo_n, M, scratch, stream, img, act_scratch, scratch_elems, ld);
    }
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    if (opts.batch_slots < 1) {
        err = "batch_slots (--batch) must be >= 1";
        return false;
    }
    if (!nc_validate_elastic_batch_combo(opts.elastic, opts.batch_slots, err)) {
        return false;
    }
    opts_ = opts;
    num_slots_ = opts.batch_slots;
    active_slot_ = 0;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;
    impl_->planar_mxfp4_enabled = opts.planar_mxfp4;
    if (const char* env_pm = std::getenv("STRATA_NC_PLANAR_MXFP4")) {
        if (*env_pm) impl_->planar_mxfp4_enabled = (std::atoi(env_pm) != 0);
    }

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
#if !defined(STRATA_USE_HIP)
        // Reserve a fixed 32 MiB cuBLAS workspace up front so runtime elastic KV growth never causes
        // on-demand cuBLAS workspace cudaMalloc failures for new prefill shapes (#10711).
        if (cudaMalloc(&g.d_cublas_ws, 32u << 20) == cudaSuccess) {
            cublasSetWorkspace(g.cublas, g.d_cublas_ws, 32u << 20);
        } else {
            cudaGetLastError();
            g.d_cublas_ws = nullptr;
        }
#endif
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t kv_est = (size_t)opts.max_ctx * (size_t)cfg_.num_dsa_layers *
                              (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        const size_t need_b = model_bytes + kv_est;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
    }
    opts_.max_chunk = Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_esc, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->slots.resize((size_t)num_slots_);
    for (int s = 0; s < num_slots_; ++s) {
        auto sl = std::make_unique<Impl::NcSlotState>();
        sl->slot_id = s;
        sl->gdp_states.resize((size_t)cfg_.num_gdp_layers);
        sl->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
        sl->d_rb_desc.assign((size_t)n_gpus, nullptr);
        sl->n_rb_desc.assign((size_t)n_gpus, 0);
        sl->rb_max_bytes.assign((size_t)n_gpus, 0);
        sl->mtp_eff_depth = opts.mtp_depth;
        impl_->slots[(size_t)s] = std::move(sl);
    }
    auto& slot0 = impl_->slot_ref(0);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = slot0.gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = slot0.dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = slot0.gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = slot0.dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(slot0.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, slot0.mtp_seq.cache, cfg_, opts, err)) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate isolated per-slot KV, GDP, MTP KV, and d_saved_last_h for extra slots (1..num_slots_-1)
    // BEFORE cudaMemGetInfo sizes the auto-fill VRAM expert pool so extra slots never starve experts.
    for (int s = 1; s < num_slots_; ++s) {
        auto& sl = impl_->slot_ref(s);
        const bool want_hist = ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0);
        for (int b = 0; b < n_blocks; ++b) {
            const auto& spec = cfg_.blocks[(size_t)b];
            auto& g = impl_->gpus[(size_t)gpu_of_block(b)];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t sfb0 = 0, stb = 0;
            cudaMemGetInfo(&sfb0, &stb);
            if (spec.mixer == MixerKind::GDP) {
                auto& gs = sl.gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
#ifdef STRATA_NEGCTL_NC_ALIAS_SLOT1_SSM
                if (s == 1) {
                    gs.ssm = slot0.gdp_states[(size_t)spec.gdp_idx].ssm;
                } else {
                    if (!(gs.ssm = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
#else
                if (!(gs.ssm = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
#endif
                if (want_hist) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                auto& dc = sl.dsa_caches[(size_t)spec.dsa_idx];
#ifdef STRATA_NEGCTL_NC_ALIAS_DSA_KCACHE
                if (s == 1) {
                    dc.kv_type = opts.kv_type;
                    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, dc.kv_type);
                    dc.k_cache = slot0.dsa_caches[(size_t)spec.dsa_idx].k_cache;
                    if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
                    if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg_.dsa_head_dim, err))) return false;
                } else {
                    if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
                }
#else
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
#endif
            }
            size_t sfb1 = 0;
            cudaMemGetInfo(&sfb1, &stb);
            if (sfb0 > sfb1) placement_.kv_state_gib[(size_t)gpu_of_block(b)] += (double)(sfb0 - sfb1) / (1024.0 * 1024.0 * 1024.0);
        }
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t sfb0 = 0, stb = 0;
        cudaMemGetInfo(&sfb0, &stb);
        if (!(sl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (impl_->mtp.loaded) {
            if (!impl_->alloc_dsa_cache(gl, sl.mtp_seq.cache, cfg_, opts, err)) return false;
        }
        size_t sfb1 = 0;
        cudaMemGetInfo(&sfb1, &stb);
        if (sfb0 > sfb1) placement_.kv_state_gib[(size_t)(n_gpus - 1)] += (double)(sfb0 - sfb1) / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, f32_io_need);
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
#if !defined(STRATA_USE_HIP)
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
#endif
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && nc_tc_ok(g.sm_version) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe: PCIe Gen4/5 x16 (>=22 GB/s) beats CPU AVX2;
                // PCIe Gen3 / x8 (<22 GB/s) or Peer multi-GPU stays on 3-way CPU AVX2 with 0 MiB staging VRAM.
                constexpr size_t PROBE_B = 16ULL << 20;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe0, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe1, g.copy_stream);
                    cudaEventSynchronize(pe1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pe0, pe1);
#if defined(STRATA_USE_HIP)
                    {
                        // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
                        // (warm copy first, then three timed 16 MiB copies, all synchronized).
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
                    }
#endif
                    const double gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            }
        }
    }

    // Phase 2: allocate per-slot stream + cublas handle + decode-sized scratch arena (T_dec <= 6)
    // ONLY when num_slots_ > 1 so solo (--batch 1) stays 100% untouched. Allocated BEFORE VRAM expert
    // auto-fill so the expert LRU budget accounts for every slot's decode arena.
    if (num_slots_ > 1) {
        constexpr int Tdec = Impl::kDecodeArenaMaxT;
        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        for (int s = 0; s < num_slots_; ++s) {
            auto& sl = impl_->slot_ref(s);
            sl.dec_ctxs.resize((size_t)n_gpus);
            sl.gpu_buckets.resize((size_t)cfg_.num_experts);
            sl.peer_buckets.resize((size_t)cfg_.num_experts);
            sl.cpu_buckets.resize((size_t)cfg_.num_experts);
            NC_CUDA_CHECK(cudaMallocHost(&sl.h_emb_stage, (size_t)Tdec * H * sizeof(uint16_t)));
            NC_CUDA_CHECK(cudaMallocHost(&sl.h_streams_bridge, (size_t)Tdec * R * H * sizeof(float)));
            for (int gi = 0; gi < n_gpus; ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t sfb0 = 0, stb = 0;
                cudaMemGetInfo(&sfb0, &stb);
                auto sc_ptr = std::make_unique<GpuCtx>();
                auto& sc = *sc_ptr;
                sc.dev_id = g.dev_id;
                sc.sm_version = g.sm_version;
                sc.has_bf16_tc = g.has_bf16_tc;
                sc.is_decode_ctx = true;
                sc.dev_name = g.dev_name;
                NC_CUDA_CHECK(cudaStreamCreateWithFlags(&sc.stream, cudaStreamNonBlocking));
                if (cublasCreate(&sc.cublas) != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasCreate failed for slot " + std::to_string(s) + " GPU " + std::to_string(g.dev_id);
                    return false;
                }
                cublasSetMathMode(sc.cublas, CUBLAS_DEFAULT_MATH);
                cublasSetStream(sc.cublas, sc.stream);
#if !defined(STRATA_USE_HIP)
                if (cudaMalloc(&sc.d_cublas_ws, 4u << 20) == cudaSuccess) {
                    cublasSetWorkspace(sc.cublas, sc.d_cublas_ws, 4u << 20);
                } else {
                    cudaGetLastError();
                    sc.d_cublas_ws = nullptr;
                }
#endif
                if (!(sc.d_streams       = sc.dev_alloc<float>((size_t)Tdec * R * H, err))) return false;
                if (!(sc.d_emb_in        = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_normed        = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_shortcut      = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_mixer_out     = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_ffn_in        = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_ffn_out       = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_shared_out    = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_routed_out    = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;

                if (!(sc.d_gdp_fused     = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * gdp_fused_dim, err))) return false;
                if (!(sc.d_dsa_fused     = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * dsa_fused_dim, err))) return false;
                if (!(sc.d_gdp_q         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_q_dim(), err))) return false;
                if (!(sc.d_gdp_k         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_k_dim(), err))) return false;
                if (!(sc.d_gdp_v         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_v_dim(), err))) return false;
                if (!(sc.d_gdp_q_c       = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_q_dim(), err))) return false;
                if (!(sc.d_gdp_k_c       = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_k_dim(), err))) return false;
                if (!(sc.d_gdp_v_c       = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_v_dim(), err))) return false;
                if (!(sc.d_gdp_gate      = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_o_dim(), err))) return false;
                if (!(sc.d_gdp_decay     = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_n_v_heads, err))) return false;
                if (!(sc.d_gdp_beta      = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
                if (!(sc.d_gdp_o         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_o_dim(), err))) return false;
                if (!(sc.d_gdp_onorm     = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.gdp_o_dim(), err))) return false;

                if (!(sc.d_dsa_q         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.n_heads * cfg_.head_dim, err))) return false;
                if (!(sc.d_dsa_k         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.head_dim, err))) return false;
                if (!(sc.d_dsa_v         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.head_dim, err))) return false;
                if (!(sc.d_dsa_o         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.n_heads * cfg_.head_dim, err))) return false;
                if (!(sc.d_idx_qin       = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                if (!(sc.d_idx_q         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
                if (!(sc.d_idx_k         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.dsa_head_dim, err))) return false;
                if (!(sc.d_idx_kn        = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.dsa_head_dim, err))) return false;
                if (!(sc.d_idx_w         = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.dsa_n_heads, err))) return false;
                if (!(sc.d_idx_scores       = sc.dev_alloc<float>((size_t)Tdec * (size_t)opts.max_ctx, err))) return false;
                if (!(sc.d_idx_topk_scratch = sc.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
                if (!(sc.d_idx_topk         = sc.dev_alloc<int32_t>((size_t)Tdec * cfg_.dsa_topk, err))) return false;
                const size_t max_split_slots = 256u;
                if (!(sc.d_attn_split_o  = sc.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
                if (!(sc.d_attn_split_ml = sc.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

                if (!(sc.d_dense_inter   = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * cfg_.hidden_dim, err))) return false;
                if (!(sc.d_shared_inter  = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * I, err))) return false;
                if (!(sc.d_router_logits = sc.dev_alloc<float>((size_t)Tdec * cfg_.num_experts, err))) return false;
                if (!(sc.d_topk_ids      = sc.dev_alloc<int32_t>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_topk_wts      = sc.dev_alloc<float>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_latent_in     = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * L, err))) return false;
                if (!(sc.d_latent_in_f32 = sc.dev_alloc<float>((size_t)Tdec * L, err))) return false;
                if (!(sc.d_latent_accum  = sc.dev_alloc<float>((size_t)Tdec * L, err))) return false;
                if (!(sc.d_latent_cpu_in = sc.dev_alloc<float>((size_t)Tdec * L, err))) return false;
                if (!(sc.d_latent_normed = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * L, err))) return false;
                if (!(sc.d_moe_inter     = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * K * I, err))) return false;

                if (!(sc.d_w1_ptrs  = sc.dev_alloc<const uint8_t*>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_s1_ptrs  = sc.dev_alloc<const uint8_t*>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_w2_ptrs  = sc.dev_alloc<const uint8_t*>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_s2_ptrs  = sc.dev_alloc<const uint8_t*>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_task_tok = sc.dev_alloc<int32_t>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_task_wt  = sc.dev_alloc<float>((size_t)Tdec * K, err))) return false;
                if (!(sc.d_groups   = sc.dev_alloc<GpuExpertGroup>((size_t)Tdec * K, err))) return false;
                if (impl_->is_gguf) {
                    const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
                    if (!(sc.d_act_q8       = sc.dev_alloc<uint8_t>((size_t)Tdec * nc_act_img_col_bytes(max_act_k), err))) return false;
                    if (!(sc.d_moe_lat_q8   = sc.dev_alloc<uint8_t>((size_t)Tdec * nc_act_img_col_bytes(L), err))) return false;
                    if (!(sc.d_moe_glat_q8  = sc.dev_alloc<uint8_t>((size_t)Tdec * K * nc_act_img_col_bytes(L), err))) return false;
                    if (!(sc.d_moe_inter_q8 = sc.dev_alloc<uint8_t>((size_t)Tdec * K * nc_act_img_col_bytes(I), err))) return false;
                }
                const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
                const size_t dec_f32_io = (size_t)2 * (size_t)Tdec * g.max_linear_io;
                size_t dec_deq = 0;
                if (nc_use_fp32_prefill(g.dev_id)) {
                    dec_deq = (std::max(g.max_linear_elems, max_q) + (size_t)Tdec * g.max_linear_io) * 2u;
                } else if (!g.has_bf16_tc) {
                    dec_deq = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tdec * g.max_linear_io, dec_f32_io);
                } else if (max_q > 0) {
                    dec_deq = std::max(max_q, dec_f32_io);
                }
                if (dec_deq > 0) {
                    if (!(sc.d_fp8_deq = sc.dev_alloc<__nv_bfloat16>(dec_deq, err))) return false;
                    sc.fp8_deq_elems = dec_deq;
                }

                NC_CUDA_CHECK(cudaMallocHost(&sc.h_topk_ids, (size_t)Tdec * K * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_topk_wts, (size_t)Tdec * K * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_latent_in, (size_t)Tdec * L * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_latent_cpu, (size_t)Tdec * L * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_w1_ptrs, (size_t)Tdec * K * sizeof(void*)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_s1_ptrs, (size_t)Tdec * K * sizeof(void*)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_w2_ptrs, (size_t)Tdec * K * sizeof(void*)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_s2_ptrs, (size_t)Tdec * K * sizeof(void*)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_task_tok, (size_t)Tdec * K * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_task_wt, (size_t)Tdec * K * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_groups, (size_t)Tdec * K * sizeof(GpuExpertGroup)));
                const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                                      + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                                      + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
                if (!(sc.d_router_d2h = sc.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_router_d2h, sd2h_cap));
                if (!(sc.d_task_pkt = sc.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
                if (!(sc.d_group_pkt = sc.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
                NC_CUDA_CHECK(cudaMallocHost(&sc.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&sc.ev_router, cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&sc.ev_h2d_groups, cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&sc.ev_h2d_esc, cudaEventDisableTiming));
                for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
                    NC_CUDA_CHECK(cudaMallocHost(&sc.h_latent_cpu_ring[ri], (size_t)Tdec * L * sizeof(float)));
                    NC_CUDA_CHECK(cudaEventCreateWithFlags(&sc.cpu_ring_ev[ri], cudaEventDisableTiming));
                    sc.cpu_ring_busy[ri] = false;
                }
                if (gi == n_gpus - 1) {
                    if (!(sc.d_final_h    = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                    if (!(sc.d_logits     = sc.dev_alloc<float>((size_t)Tdec * cfg_.vocab_size, err))) return false;
                    if (!(sc.d_argmax_id  = sc.dev_alloc<int32_t>(64, err))) return false;
                    if (!(sc.d_argmax_val = sc.dev_alloc<float>(64, err))) return false;
                    if (!(sc.d_cand_cnt   = sc.dev_alloc<int32_t>(1, err))) return false;
                    if (!(sc.d_cand_val   = sc.dev_alloc<float>(1024, err))) return false;
                    if (!(sc.d_cand_id    = sc.dev_alloc<int32_t>(1024 + 64, err))) return false;
                    if (impl_->mtp.loaded) {
                        if (!(sc.d_mtp_concat = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * 2 * H, err))) return false;
                        if (!(sc.d_mtp_x      = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                        if (!(sc.d_mtp_res    = sc.dev_alloc<__nv_bfloat16>((size_t)Tdec * H, err))) return false;
                    }
                }
                size_t sfb1 = 0;
                cudaMemGetInfo(&sfb1, &stb);
                if (sfb0 > sfb1) placement_.kv_state_gib[(size_t)gi] += (double)(sfb0 - sfb1) / (1024.0 * 1024.0 * 1024.0);
                if (sc_ptr->stream) impl_->gpus[(size_t)gi].active_dec_streams.push_back(sc_ptr->stream);
                sl.dec_ctxs[(size_t)gi] = std::move(sc_ptr);
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_esc, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);
    if (impl_->planar_mxfp4_enabled) {
        int pl_layers = 0;
        size_t old_b = 0, new_b = 0;
        uint64_t esc_w1 = 0, esc_w2 = 0;
        bool any_esc = false;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE || !bw.moe.is_planar_mxfp4) continue;
            pl_layers++;
            const size_t nslot = (size_t)bw.moe.vram_slots + (size_t)bw.moe.peer_vram_slots;
            old_b += nslot * impl_->eb.total();
            new_b += nslot * bw.moe.eb.total();
            esc_w1 += bw.moe.planar_w1_esc_total;
            esc_w2 += bw.moe.planar_w2_esc_total;
            if (bw.moe.has_planar_esc->load(std::memory_order_acquire)) any_esc = true;
        }
        if (impl_->mtp.loaded && impl_->mtp.moe.is_planar_mxfp4 && impl_->mtp.moe.has_planar_esc->load(std::memory_order_acquire)) any_esc = true;
        if (any_esc) {
            const size_t esc_cap = std::max<size_t>(64u, (size_t)Tmax * (size_t)K + 16u);
            for (auto& g : impl_->gpus) {
                cudaSetDevice(g.dev_id);
                if (!g.h_group_esc) NC_CUDA_CHECK(cudaMallocHost(&g.h_group_esc, esc_cap * sizeof(GpuExpertEsc)));
                if (!g.d_group_esc && !(g.d_group_esc = g.dev_alloc<GpuExpertEsc>(esc_cap, err))) return false;
                g.group_esc_cap = esc_cap;
            }
            if (impl_->peer.active()) {
                auto& p = impl_->peer;
                cudaSetDevice(p.dev_id);
                if (!p.h_group_esc) NC_CUDA_CHECK(cudaMallocHost(&p.h_group_esc, esc_cap * sizeof(GpuExpertEsc)));
                if (!p.d_group_esc && !(p.d_group_esc = p.dev_alloc<GpuExpertEsc>(esc_cap, err))) return false;
                p.group_esc_cap = esc_cap;
            }
            if (!impl_->gpus.empty()) cudaSetDevice(impl_->gpus[0].dev_id);
        }
        if (!opts.quiet && pl_layers > 0 && old_b > 0) {
            const double og = (double)old_b / (1024.0 * 1024.0 * 1024.0);
            const double ng = (double)new_b / (1024.0 * 1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[nc]   planar MXFP4 + UE8M0 delta-pack: %d MoE layers (%.2f -> %.2f GiB, saved %.2f GiB / -%.2f%%, esc W1=%llu W2=%llu)\n",
                         pl_layers, og, ng, og - ng,
                         100.0 * (double)(old_b - new_b) / (double)old_b,
                         (unsigned long long)esc_w1, (unsigned long long)esc_w2);
        }
    }

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    // ---- Load-time selective GPU dense repacking (id:785076: Q8_0 -> Q4_K/Q5_K/Q6_K + 2-tier output.weight) ----
    // Runs AFTER dense BF16 prefill cache so prefill (M > 6) stays 100% lossless original Q8_0 while
    // decode (M <= 6) cuts UMA dense weight traffic by ~33-41% (~15-30 ms GPU repack at load time).
    {
        std::string rmode = opts.dense_repack;
        if (const char* env_rm = std::getenv("STRATA_NC_DENSE_REPACK")) {
            if (*env_rm) rmode = env_rm;
        }
        const bool do_balanced = (rmode == "balanced" || rmode == "q5k" || rmode == "1");
        const bool do_fast     = (rmode == "fast" || rmode == "q4k" || rmode == "crucible");
        if ((do_balanced || do_fast) && impl_->is_gguf) {
            const NcQuantType qt_gdp_in  = NcQuantType::Q4_K;
            const NcQuantType qt_ffn     = do_fast ? NcQuantType::Q4_K : NcQuantType::Q5_K;
            const NcQuantType qt_attn_hi = do_fast ? NcQuantType::Q5_K : NcQuantType::Q6_K;
            const NcQuantType qt_lm_tail = do_fast ? NcQuantType::Q4_K : NcQuantType::Q6_K;

            for (int gi = 0; gi < n_gpus; ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                cudaSetDevice(g.dev_id);
                int rep_cnt = 0;
                size_t b_before = 0, b_after = 0;

                auto try_repack = [&](NcLinearWeight& w, NcQuantType tgt) {
                    if (w.qtype != NcQuantType::Q8_0 || w.raw == nullptr) return;
                    if (w.N <= 0 || w.K <= 0 || (w.K & 255) != 0) return;
                    if (tgt == NcQuantType::Q8_0) return;
                    const size_t old_b = (size_t)w.N * nc_qtype_row_bytes(NcQuantType::Q8_0, w.K);
                    const size_t new_b = (size_t)w.N * nc_qtype_row_bytes(tgt, w.K);
                    std::string rerr;
                    uint8_t* dst = g.dev_alloc<uint8_t>(new_b, rerr);
                    if (!dst) return;
                    nc_repack_q8_0_to_kquant(w.raw, dst, (int64_t)w.N * (int64_t)w.K, tgt, g.stream);
                    if (cudaStreamSynchronize(g.stream) != cudaSuccess) { g.dev_free(dst); return; }
                    g.dev_free(w.raw);
                    w.raw = dst;
                    w.qtype = tgt;
                    w.q6k_packed = (tgt == NcQuantType::Q6_K) ? impl_->try_repack_q6k_gpu(g, w.raw, w.N, w.K) : false;
                    w.q6k_plane_rows = w.q6k_packed ? w.N : 0;
                    b_before += old_b;
                    b_after  += new_b;
                    rep_cnt++;
                };

                for (auto& bw : impl_->blocks) {
                    if (bw.gpu_slot != gi) continue;
                    if (bw.spec.mixer == MixerKind::GDP) {
                        try_repack(bw.gdp.w_fused_in, qt_gdp_in);
                        try_repack(bw.gdp.wq, qt_gdp_in);
                        try_repack(bw.gdp.wk, qt_gdp_in);
                        try_repack(bw.gdp.wv, qt_gdp_in);
                        try_repack(bw.gdp.wo_gate, qt_gdp_in);
                        try_repack(bw.gdp.wo, qt_attn_hi);
                    } else {
                        // Keep DSA wk/wv & indexer projections lossless Q8_0; repack wq & wo only.
                        try_repack(bw.dsa.wq, qt_attn_hi);
                        try_repack(bw.dsa.wo, qt_attn_hi);
                    }
                    if (bw.spec.ffn == FfnKind::DENSE) {
                        try_repack(bw.dense.w1, qt_ffn);
                        try_repack(bw.dense.w2, qt_ffn);
                    } else {
                        // Repack F32 MoE router -> Q8_0 (3.76x smaller, cos > 0.99997; Crucible Q8_G64 rule).
                        if (bw.moe.gate.qtype == NcQuantType::F32 && bw.moe.gate.raw != nullptr && (bw.moe.gate.K & 31) == 0) {
                            const size_t old_b = (size_t)bw.moe.gate.N * (size_t)bw.moe.gate.K * sizeof(float);
                            const size_t new_b = (size_t)bw.moe.gate.N * nc_qtype_row_bytes(NcQuantType::Q8_0, bw.moe.gate.K);
                            std::string rerr;
                            uint8_t* dst = g.dev_alloc<uint8_t>(new_b, rerr);
                            if (dst) {
                                nc_repack_f32_to_q8_0(reinterpret_cast<const float*>(bw.moe.gate.raw), dst,
                                                      (int64_t)bw.moe.gate.N * (int64_t)bw.moe.gate.K, g.stream);
                                if (cudaStreamSynchronize(g.stream) == cudaSuccess) {
                                    g.dev_free(bw.moe.gate.raw);
                                    bw.moe.gate.raw   = dst;
                                    bw.moe.gate.qtype = NcQuantType::Q8_0;
                                    b_before += old_b; b_after += new_b; rep_cnt++;
                                } else { g.dev_free(dst); }
                            }
                        }
                        // Keep MoE latent down/up (Q8_0) lossless; repack shared FFN.
                        try_repack(bw.moe.shared_w1, qt_ffn);
                        try_repack(bw.moe.shared_w2, qt_ffn);
                    }
                }

                // MTP layer 40 dense weights (run 3-5x per verify step!)
                if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) {
                    try_repack(impl_->mtp.linear, qt_ffn);
                    try_repack(impl_->mtp.dsa.wq, qt_attn_hi);
                    try_repack(impl_->mtp.dsa.wo, qt_attn_hi);
                    try_repack(impl_->mtp.moe.shared_w1, qt_ffn);
                    try_repack(impl_->mtp.moe.shared_w2, qt_ffn);
                    if (impl_->mtp.moe.gate.qtype == NcQuantType::F32 && impl_->mtp.moe.gate.raw != nullptr && (impl_->mtp.moe.gate.K & 31) == 0) {
                        const size_t old_b = (size_t)impl_->mtp.moe.gate.N * (size_t)impl_->mtp.moe.gate.K * sizeof(float);
                        const size_t new_b = (size_t)impl_->mtp.moe.gate.N * nc_qtype_row_bytes(NcQuantType::Q8_0, impl_->mtp.moe.gate.K);
                        std::string rerr;
                        uint8_t* dst = g.dev_alloc<uint8_t>(new_b, rerr);
                        if (dst) {
                            nc_repack_f32_to_q8_0(reinterpret_cast<const float*>(impl_->mtp.moe.gate.raw), dst,
                                                  (int64_t)impl_->mtp.moe.gate.N * (int64_t)impl_->mtp.moe.gate.K, g.stream);
                            if (cudaStreamSynchronize(g.stream) == cudaSuccess) {
                                g.dev_free(impl_->mtp.moe.gate.raw);
                                impl_->mtp.moe.gate.raw   = dst;
                                impl_->mtp.moe.gate.qtype = NcQuantType::Q8_0;
                                b_before += old_b; b_after += new_b; rep_cnt++;
                            } else { g.dev_free(dst); }
                        }
                    }
                }

                // 2-tier output.weight split: top 65,536 Tekken rows stay lossless Q8_0; tail 196,608 rows -> Q6_K/Q4_K
                if (gi == n_gpus - 1 && g.output_w.qtype == NcQuantType::Q8_0 && g.output_w.raw != nullptr &&
                    g.output_w.N > 65536 && (g.output_w.K & 255) == 0) {
                    const int head_n = 65536;
                    const int tail_n = g.output_w.N - head_n;
                    const int K = g.output_w.K;
                    const size_t q8_rb  = nc_qtype_row_bytes(NcQuantType::Q8_0, K);
                    const size_t old_b  = (size_t)g.output_w.N * q8_rb;
                    const size_t head_b = (size_t)head_n * q8_rb;
                    const size_t tail_b = (size_t)tail_n * nc_qtype_row_bytes(qt_lm_tail, K);
                    std::string rerr;
                    uint8_t* d_head = g.dev_alloc<uint8_t>(head_b, rerr);
                    uint8_t* d_tail = d_head ? g.dev_alloc<uint8_t>(tail_b, rerr) : nullptr;
                    if (d_head && d_tail) {
                        NC_CUDA_CHECK(cudaMemcpyAsync(d_head, g.output_w.raw, head_b, cudaMemcpyDeviceToDevice, g.stream));
                        nc_repack_q8_0_to_kquant(g.output_w.raw + head_b, d_tail, (int64_t)tail_n * (int64_t)K, qt_lm_tail, g.stream);
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                        g.dev_free(g.output_w.raw);
                        g.output_w.raw   = d_head;
                        g.output_w.N     = head_n;
                        g.output_w.qtype = NcQuantType::Q8_0;
                        g.output_w_tail       = NcLinearWeight{};
                        g.output_w_tail.raw   = d_tail;
                        g.output_w_tail.N     = tail_n;
                        g.output_w_tail.K     = K;
                        g.output_w_tail.qtype = qt_lm_tail;
                        g.output_w_tail.q6k_packed = (qt_lm_tail == NcQuantType::Q6_K)
                            ? impl_->try_repack_q6k_gpu(g, g.output_w_tail.raw, tail_n, K) : false;
                        g.output_w_tail.q6k_plane_rows = g.output_w_tail.q6k_packed ? tail_n : 0;
                        g.output_w_head_n     = head_n;
                        b_before += old_b;
                        b_after  += head_b + tail_b;
                        rep_cnt++;
                    } else {
                        if (d_head) g.dev_free(d_head);
                        if (d_tail) g.dev_free(d_tail);
                    }
                }

                if (rep_cnt > 0) {
                    const double saved_gib = (double)(b_before - b_after) / (1024.0 * 1024.0 * 1024.0);
                    placement_.dense_gib[(size_t)gi] = std::max(0.0, placement_.dense_gib[(size_t)gi] - saved_gib);
                    if (!opts.quiet) {
                        std::fprintf(stderr, "[nc]   GPU %d: dense repack (%s) = %d weights (%.2f -> %.2f GiB, -%.1f%% decode BW)\n",
                                     g.dev_id, rmode.c_str(), rep_cnt,
                                     (double)b_before / (1024.0 * 1024.0 * 1024.0),
                                     (double)b_after / (1024.0 * 1024.0 * 1024.0),
                                     100.0 * (double)(b_before - b_after) / (double)b_before);
                    }
                }
            }
        }
    }

    // ---- Runtime vocab shortlist (--head-vocab, --head-vocab-fallback, --mtp-draft-vocab) ----
    // Built AFTER dense repacking so shortlist tiers inherit the exact 2-tier Q8_0 / Q6_K / Q4_K layout.
    if (opts.head_vocab_fallback && opts.head_vocab_path.empty()) {
        err = "--head-vocab-fallback requires --head-vocab PATH";
        return false;
    }
    if (!opts.head_vocab_path.empty() || !opts.mtp_draft_vocab_path.empty()) {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const int full_v = cfg_.vocab_size;
        const bool has_tier2 = (gl.output_w_tail.raw != nullptr && gl.output_w_tail.N > 0);
        const int split_n = has_tier2 ? gl.output_w_head_n : full_v;

        NcVocabSubset head_sub;
        if (!opts.head_vocab_path.empty()) {
            if (!head_sub.load_file(opts.head_vocab_path.c_str(), full_v, true, err)) {
                err = "--head-vocab: " + err;
                return false;
            }
            const char* env_exact = std::getenv("STRATA_NC_HEAD_VOCAB_EXACT");
            const char* env_margin = std::getenv("STRATA_NC_HEAD_VOCAB_MARGIN");
            float eff_margin = opts.head_vocab_margin;
            if (eff_margin <= 0.0f && env_margin && *env_margin) {
                eff_margin = std::strtof(env_margin, nullptr);
            }
            const bool eff_exact = (opts.head_vocab_exact >= 0)
                ? (opts.head_vocab_exact != 0)
                : (env_exact && *env_exact ? std::atoi(env_exact) != 0 : (eff_margin <= 0.0f));

            const bool need_tail_norm = opts.head_vocab_fallback && eff_exact;
            if (!nc_build_shortlist_head(gl.output_w, gl.output_w_tail, split_n, full_v,
                                         head_sub, need_tail_norm, gl.head_short, gl.stream, err)) {
                err = "--head-vocab: " + err;
                return false;
            }
            gl.head_vocab_active = true;
            gl.head_vocab_fallback = opts.head_vocab_fallback;
            gl.head_vocab_exact = eff_exact;
            gl.head_vocab_margin = eff_margin;
            placement_.head_vocab_tokens = gl.head_short.total_n;
            placement_.head_vocab_fallback = opts.head_vocab_fallback;
            if (!opts.quiet) {
                std::fprintf(stderr,
                             "[nc] --head-vocab %s: %d/%d rows (lo=%d hi=%d), fallback=%d exact=%d margin=%.3f tail_norm=%.4f\n",
                             opts.head_vocab_path.c_str(), gl.head_short.total_n, full_v,
                             gl.head_short.lo_n, gl.head_short.hi_n,
                             opts.head_vocab_fallback ? 1 : 0, eff_exact ? 1 : 0,
                             eff_margin, gl.head_short.tail_max_norm);
            }
        }

        if (!opts.mtp_draft_vocab_path.empty()) {
            NcVocabSubset draft_sub;
            if (!draft_sub.load_file(opts.mtp_draft_vocab_path.c_str(), full_v, false, err)) {
                err = "--mtp-draft-vocab: " + err;
                return false;
            }
            if (gl.head_vocab_active && !gl.head_vocab_fallback) {
                NcVocabSubset intersected;
                const int orig_n = draft_sub.size();
                if (!head_sub.intersect(draft_sub, intersected, err)) {
                    err = "--mtp-draft-vocab: " + err;
                    return false;
                }
                if (!opts.quiet && intersected.size() != orig_n) {
                    std::fprintf(stderr, "[nc] --mtp-draft-vocab: intersected %d -> %d rows with compact --head-vocab\n",
                                 orig_n, intersected.size());
                }
                draft_sub = std::move(intersected);
            }
            if (!nc_build_shortlist_head(gl.output_w, gl.output_w_tail, split_n, full_v,
                                         draft_sub, false, gl.draft_short, gl.stream, err)) {
                err = "--mtp-draft-vocab: " + err;
                return false;
            }
            placement_.mtp_draft_vocab_tokens = gl.draft_short.total_n;
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc] --mtp-draft-vocab %s: %d/%d rows (lo=%d hi=%d)\n",
                             opts.mtp_draft_vocab_path.c_str(), gl.draft_short.total_n, full_v,
                             gl.draft_short.lo_n, gl.draft_short.hi_n);
            }
        }

        const int max_short = std::max(gl.head_short.total_n, gl.draft_short.total_n);
        if (max_short > 0) {
            if (!(gl.d_short_logits  = gl.dev_alloc<float>((size_t)6 * max_short, err))) return false;
            if (!(gl.d_head_h_norm   = gl.dev_alloc<float>(6, err))) return false;
            if (!(gl.d_head_fb_flag  = gl.dev_alloc<int32_t>(6, err))) return false;
            if (!(gl.d_head_trig_val = gl.dev_alloc<float>(64, err))) return false;
            if (!(gl.d_head_trig_id  = gl.dev_alloc<int32_t>(32, err))) return false;
            if (num_slots_ > 1) {
                for (int s = 0; s < num_slots_; ++s) {
                    auto& sl = impl_->slot_ref(s);
                    if ((size_t)(n_gpus - 1) < sl.dec_ctxs.size() && sl.dec_ctxs[(size_t)(n_gpus - 1)]) {
                        auto& sc = *sl.dec_ctxs[(size_t)(n_gpus - 1)];
                        if (!(sc.d_short_logits  = sc.dev_alloc<float>((size_t)6 * max_short, err))) return false;
                        if (!(sc.d_head_h_norm   = sc.dev_alloc<float>(6, err))) return false;
                        if (!(sc.d_head_fb_flag  = sc.dev_alloc<int32_t>(6, err))) return false;
                        if (!(sc.d_head_trig_val = sc.dev_alloc<float>(64, err))) return false;
                        if (!(sc.d_head_trig_id  = sc.dev_alloc<int32_t>(32, err))) return false;
                    }
                }
            }
        }

        // Compact-only mode (no fallback): release full output.weight rows after both shortlist heads are built.
        if (gl.head_vocab_active && !gl.head_vocab_fallback) {
            if (gl.output_w.qtype == NcQuantType::BF16 && !gl.output_w.is_fp8) {
                gl.dev_free(gl.output_w.bf16);
            } else {
                gl.dev_free(gl.output_w.raw);
                if (gl.output_w.e8m0) gl.dev_free(gl.output_w.e8m0);
            }
            gl.output_w = NcLinearWeight{};
            if (gl.output_w_tail.raw) {
                gl.dev_free(gl.output_w_tail.raw);
                if (gl.output_w_tail.e8m0) gl.dev_free(gl.output_w_tail.e8m0);
                gl.output_w_tail = NcLinearWeight{};
            }
            gl.output_w_head_n = 0;
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        for (int s = 0; s < num_slots_; ++s) {
            auto& sl = impl_->slot_ref(s);
            sl.suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
                min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
            sl.suffix_drafter->configure_from_env();
            sl.suffix_synced_len = 0;
        }
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }

    // Initialize QFN-ported non-destructive RAM conversation cache & NVMe spill tier
    impl_->conv_identity = Impl::compute_conv_identity(cfg_, opts_);
    impl_->conv_geometry = Impl::compute_conv_geometry(cfg_, opts_, impl_->mtp.loaded);
    {
        const size_t ram_budget = (opts_.conversation_cache_mib > 0)
            ? ((size_t)opts_.conversation_cache_mib << 20) : 0u;
        const size_t ram_slots = (opts_.conversation_cache_slots > 0)
            ? (size_t)opts_.conversation_cache_slots : 0u;
        const uint64_t min_free = (opts_.conversation_cache_min_free_mib > 0)
            ? ((uint64_t)opts_.conversation_cache_min_free_mib << 20) : 0ull;
        impl_->conv_cache = NcConversationCache(
            ram_budget, ram_slots, opts_.conversation_cache_min_tokens, min_free);
        impl_->conv_ram_hits = impl_->conv_ram_misses = impl_->conv_ram_parks = 0;
        impl_->conv_ram_skipped_min_tokens = impl_->conv_ram_skipped_min_free = 0;
        impl_->conv_spill_hits = impl_->conv_spill_corrupt_drops = 0;

        if (!opts_.conversation_spill_dir.empty() &&
            opts_.conversation_spill_mib > 0 &&
            opts_.conversation_spill_slots > 0) {
            NcSpillOptions sopt;
            sopt.dir = opts_.conversation_spill_dir;
            sopt.budget_bytes = (uint64_t)opts_.conversation_spill_mib << 20;
            sopt.slots = (size_t)opts_.conversation_spill_slots;
            sopt.min_free_bytes = (opts_.conversation_spill_min_free_mib > 0)
                ? ((uint64_t)opts_.conversation_spill_min_free_mib << 20) : 0ull;
            sopt.durable = opts_.conversation_spill_durable;
            impl_->conv_spill = std::make_unique<NcConversationSpillStore>(std::move(sopt));
            if (!impl_->conv_spill->enabled()) {
                std::fprintf(stderr, "[nc] WARNING: --conversation-spill-dir '%s' could not be initialized; spill disabled\n",
                             opts_.conversation_spill_dir.c_str());
                impl_->conv_spill.reset();
            }
        }
        impl_->refresh_conv_telemetry();
    }
    for (int s = 0; s < num_slots_; ++s) {
        std::string rerr;
        if (!reset_slot_state(s, rerr)) { err = rerr; return false; }
    }
    active_slot_ = 0;
    sync_public_from_slot(0);

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

bool NcEngine::validate_slot_id(int slot_id, std::string& err) const {
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) {
        err = "invalid slot_id " + std::to_string(slot_id) + " (batch_slots=" + std::to_string(num_slots_) + ")";
        return false;
    }
    return true;
}

void NcEngine::sync_public_from_slot(int slot_id) {
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) return;
    std::lock_guard<std::mutex> pub_lk(impl_->public_sync_mu);
    if (slot_id != active_slot_) return;
    const auto& sl = impl_->slot_cref(slot_id);
    cur_pos_ = sl.cur_pos;
    active_tokens_ = sl.active_tokens;
    active_images_ = sl.active_images;
    active_has_images_ = sl.active_has_images;
    stats_ = sl.stats;
}

void NcEngine::set_prefill_progress_cb_slot(int slot_id, PrefillProgressFn cb, void* user) {
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) return;
    std::lock_guard<std::mutex> lk(impl_->cb_mu);
    auto& sl = impl_->slot_ref(slot_id);
    sl.prefill_cb = cb;
    sl.prefill_cb_user = user;
}

bool NcEngine::select_slot(int slot_id, std::string& err) {
    if (!validate_slot_id(slot_id, err)) return false;
    {
        std::lock_guard<std::mutex> pub_lk(impl_->public_sync_mu);
        active_slot_ = slot_id;
    }
    sync_public_from_slot(slot_id);
    return true;
}

const NcStats& NcEngine::slot_stats(int slot_id) const {
    static const NcStats kEmpty{};
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) return kEmpty;
    return impl_->slot_cref(slot_id).stats;
}

void NcEngine::reset_slot_stats(int slot_id) {
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) return;
    impl_->slot_ref(slot_id).stats.reset();
    std::lock_guard<std::mutex> pub_lk(impl_->public_sync_mu);
    if (slot_id == active_slot_) stats_.reset();
}

void NcEngine::reset_stats() {
    reset_slot_stats(active_slot_);
}

int NcEngine::slot_cur_pos(int slot_id) const {
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) return 0;
    return impl_->slot_cref(slot_id).cur_pos;
}

int NcEngine::slot_mtp_pos(int slot_id) const {
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) return 0;
    return impl_->slot_mtp_pos_get(impl_->slot_cref(slot_id));
}

const std::vector<int>& NcEngine::slot_active_tokens(int slot_id) const {
    static const std::vector<int> kEmpty{};
    if (!impl_ || slot_id < 0 || slot_id >= (int)impl_->slots.size() || !impl_->slots[(size_t)slot_id]) return kEmpty;
    return impl_->slot_cref(slot_id).active_tokens;
}

void NcEngine::set_deterministic_moe(bool on) {
    if (impl_) impl_->deterministic_moe.store(on, std::memory_order_relaxed);
}

bool NcEngine::deterministic_moe() const {
    return impl_ && impl_->deterministic_moe.load(std::memory_order_relaxed);
}

bool NcEngine::verify_slot_isolation(std::string& err) const {
    if (!impl_ || impl_->slots.empty()) {
        err = "engine not loaded";
        return false;
    }
    std::vector<NcSlotPtrSet> ptrs;
    ptrs.reserve(impl_->slots.size());
    for (const auto& sp : impl_->slots) {
        if (!sp) continue;
        NcSlotPtrSet ps;
        ps.slot_id = sp->slot_id;
        for (const auto& gs : sp->gdp_states) {
            ps.gdp_q_conv.push_back(gs.q_conv);
            ps.gdp_k_conv.push_back(gs.k_conv);
            ps.gdp_v_conv.push_back(gs.v_conv);
            ps.gdp_ssm.push_back(gs.ssm);
            ps.gdp_q_conv_hist.push_back(gs.q_conv_hist);
            ps.gdp_k_conv_hist.push_back(gs.k_conv_hist);
            ps.gdp_v_conv_hist.push_back(gs.v_conv_hist);
            ps.gdp_ssm_hist.push_back(gs.ssm_hist);
        }
        for (const auto& dc : sp->dsa_caches) {
            ps.dsa_k_cache.push_back(dc.k_cache);
            ps.dsa_v_cache.push_back(dc.v_cache);
            ps.dsa_idx_k_cache.push_back(dc.idx_k_cache);
        }
        ps.mtp_k_cache = sp->mtp_seq.cache.k_cache;
        ps.mtp_v_cache = sp->mtp_seq.cache.v_cache;
        ps.mtp_idx_k_cache = sp->mtp_seq.cache.idx_k_cache;
        ps.saved_last_h = sp->d_saved_last_h;
        ptrs.push_back(std::move(ps));
    }
    if (!nc_check_slot_isolation_ptrs(ptrs, err)) return false;
#ifdef STRATA_NEGCTL_NC_GLOBAL_MTP_POS
    if (impl_->slots.size() >= 2) {
        err = "slot mtp.pos is globally aliased across slots (STRATA_NEGCTL_NC_GLOBAL_MTP_POS)";
        return false;
    }
#endif
    return true;
}

bool NcEngine::capture_slot_state_snapshot(int slot_id, NcSlotStateSnapshot& out, std::string& err) const {
    if (!validate_slot_id(slot_id, err)) return false;
    const auto& sl = impl_->slot_cref(slot_id);
    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = (size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16);
    const size_t dsa_k_bytes = (size_t)std::max(0, sl.cur_pos) * kv_row_b;
    const size_t dsa_idx_bytes = (size_t)std::max(0, sl.cur_pos) * idx_row_b;
    const NcStateBufFormat kv_fmt =
        (opts_.kv_type == NcKvType::BF16) ? NcStateBufFormat::BF16 : NcStateBufFormat::BYTES;

    out = NcSlotStateSnapshot{};
    out.cur_pos = sl.cur_pos;
    out.mtp_loaded = impl_->mtp.loaded;
    const int mtp_pos = impl_->mtp.loaded ? impl_->slot_mtp_pos_get(sl) : 0;
    out.mtp_pos = mtp_pos;
    out.dsa.resize((size_t)cfg_.num_dsa_layers);
    for (auto& d : out.dsa) {
        d.kv_row_bytes = kv_row_b;
        d.idx_row_bytes = idx_row_b;
        d.kv_fmt = kv_fmt;
    }
    out.gdp.resize((size_t)cfg_.num_gdp_layers);
    out.has_mtp_kv = impl_->mtp.loaded;
    if (out.has_mtp_kv) {
        out.mtp_kv.kv_row_bytes = kv_row_b;
        out.mtp_kv.idx_row_bytes = idx_row_b;
        out.mtp_kv.kv_fmt = kv_fmt;
    }

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (bw.spec.mixer == MixerKind::GDP) {
            const auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            auto& hd = out.gdp[(size_t)bw.spec.gdp_idx];
            hd.q_conv.resize(q_bytes); hd.k_conv.resize(k_bytes);
            hd.v_conv.resize(v_bytes); hd.ssm.resize(s_bytes);
            NC_CUDA_CHECK(cudaMemcpyAsync(hd.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, strm));
            NC_CUDA_CHECK(cudaMemcpyAsync(hd.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, strm));
            NC_CUDA_CHECK(cudaMemcpyAsync(hd.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, strm));
            NC_CUDA_CHECK(cudaMemcpyAsync(hd.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, strm));
        } else if (dsa_k_bytes > 0) {
            const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
            auto& hd = out.dsa[(size_t)bw.spec.dsa_idx];
            hd.k.resize(dsa_k_bytes); hd.v.resize(dsa_k_bytes); hd.idx_k.resize(dsa_idx_bytes);
            NC_CUDA_CHECK(cudaMemcpyAsync(hd.k.data(),     dc.k_cache,     dsa_k_bytes,   cudaMemcpyDeviceToHost, strm));
            NC_CUDA_CHECK(cudaMemcpyAsync(hd.v.data(),     dc.v_cache,     dsa_k_bytes,   cudaMemcpyDeviceToHost, strm));
            NC_CUDA_CHECK(cudaMemcpyAsync(hd.idx_k.data(), dc.idx_k_cache, dsa_idx_bytes, cudaMemcpyDeviceToHost, strm));
        }
    }
    if (impl_->mtp.loaded && mtp_pos > 0) {
        auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        cudaStream_t mstrm = impl_->exec_stream(impl_->mtp.gpu_slot, sl);
        NC_CUDA_CHECK(cudaSetDevice(gm.dev_id));
        const size_t mk_bytes = (size_t)mtp_pos * kv_row_b;
        const size_t mi_bytes = (size_t)mtp_pos * idx_row_b;
        out.mtp_kv.k.resize(mk_bytes); out.mtp_kv.v.resize(mk_bytes); out.mtp_kv.idx_k.resize(mi_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(out.mtp_kv.k.data(),     sl.mtp_seq.cache.k_cache,     mk_bytes, cudaMemcpyDeviceToHost, mstrm));
        NC_CUDA_CHECK(cudaMemcpyAsync(out.mtp_kv.v.data(),     sl.mtp_seq.cache.v_cache,     mk_bytes, cudaMemcpyDeviceToHost, mstrm));
        NC_CUDA_CHECK(cudaMemcpyAsync(out.mtp_kv.idx_k.data(), sl.mtp_seq.cache.idx_k_cache, mi_bytes, cudaMemcpyDeviceToHost, mstrm));
    }
    for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)gi].dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(impl_->exec_stream(gi, sl)));
    }

    out.checkpoints.reserve(sl.checkpoints.size());
    for (const auto& cp : sl.checkpoints) {
        NcSlotCheckpointData cpd;
        cpd.pos = cp.pos;
        cpd.mtp_pos = cp.mtp_pos;
        cpd.tokens = cp.tokens;
        out.checkpoints.push_back(std::move(cpd));
    }
    return true;
}

bool NcEngine::compute_slot_state_sha256(int slot_id, std::string& out_hex, std::string& err) const {
    NcSlotStateSnapshot snap;
    if (!capture_slot_state_snapshot(slot_id, snap, err)) return false;

    std::vector<NcSlotDsaBytes> dsa_views;
    dsa_views.reserve(snap.dsa.size());
    for (const auto& hd : snap.dsa) {
        dsa_views.push_back({hd.k.data(), hd.k.size(), hd.v.data(), hd.v.size(), hd.idx_k.data(), hd.idx_k.size()});
    }
    std::vector<NcSlotGdpBytes> gdp_views;
    gdp_views.reserve(snap.gdp.size());
    for (const auto& hg : snap.gdp) {
        gdp_views.push_back({hg.q_conv.data(), hg.q_conv.size(), hg.k_conv.data(), hg.k_conv.size(),
                             hg.v_conv.data(), hg.v_conv.size(), hg.ssm.data(), hg.ssm.size()});
    }
    NcSlotDsaBytes mtp_view{snap.mtp_kv.k.data(), snap.mtp_kv.k.size(), snap.mtp_kv.v.data(), snap.mtp_kv.v.size(),
                            snap.mtp_kv.idx_k.data(), snap.mtp_kv.idx_k.size()};
    std::vector<NcSlotCheckpointTag> cp_tags;
    cp_tags.reserve(snap.checkpoints.size());
    for (const auto& cp : snap.checkpoints) {
        cp_tags.push_back({cp.pos, cp.mtp_pos, cp.tokens.data(), cp.tokens.size()});
    }
    out_hex = nc_hash_slot_state_sha256(snap.cur_pos, snap.mtp_loaded, snap.mtp_pos,
                                        dsa_views, gdp_views,
                                        snap.has_mtp_kv ? &mtp_view : nullptr, cp_tags);
    return true;
}

bool NcEngine::reset_slot_state(int slot_id, std::string& err) {
    if (!validate_slot_id(slot_id, err)) return false;
    auto& sl = impl_->slot_ref(slot_id);
    sl.cur_pos = 0;
    sl.active_tokens.clear();
    sl.active_images.clear();
    sl.active_has_images = false;
    sl.checkpoints.clear();
    sl.prefix_kv.clear();
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    sl.mtp_accept_ema = 0.70;
    sl.mtp_eff_depth = opts_.mtp_depth;
    sl.mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, strm);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, strm);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, strm);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), strm);
        }
    }
    if (impl_->mtp.loaded) impl_->slot_mtp_pos_ref(sl) = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, sl.stats);
    for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
        cudaSetDevice(impl_->gpus[(size_t)gi].dev_id);
        cudaStreamSynchronize(impl_->exec_stream(gi, sl));
    }
    sync_public_from_slot(slot_id);
    return true;
}

void NcEngine::reset_state() {
    std::string err;
    (void)reset_slot_state(active_slot_, err);
}

NcConversationCacheTelemetry NcEngine::cache_telemetry() const {
    std::lock_guard<std::mutex> lk(impl_->conv_telem_mu);
    return impl_->conv_telem_snapshot;
}

bool NcEngine::save_prefix_checkpoint(bool pinned, bool cache_pinned) {
    return save_prefix_checkpoint_slot(active_slot_, pinned, cache_pinned);
}

bool NcEngine::save_prefix_checkpoint_slot(int slot_id, bool pinned, bool cache_pinned) {
    std::string err;
    if (!validate_slot_id(slot_id, err)) return false;
    auto& sl = impl_->slot_ref(slot_id);
    // Vision safety guard: never save an image-bearing sequence as a text-only checkpoint.
    if (sl.active_has_images) return false;
    if (sl.cur_pos <= 0 || (int)sl.active_tokens.size() != sl.cur_pos) return false;
    if ((int)sl.prefix_kv.kv_tokens.size() < sl.cur_pos) return false;
    for (int i = 0; i < sl.cur_pos; ++i) {
        int t = sl.active_tokens[(size_t)i];
        if (t < 0 || sl.prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->slot_mtp_pos_ref(sl) < 0 || impl_->slot_mtp_pos_ref(sl) > (int)sl.prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = sl.cur_pos;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->slot_mtp_pos_ref(sl) : 0;
    cp.tokens = sl.active_tokens;
    cp.has_images = false;
    cp.pinned = pinned;
    cp.cache_pinned = cache_pinned;
    cp.used = ++sl.ckpt_clock;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(sl.prefix_kv.mtp_kv_tokens.begin(),
                             sl.prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, strm));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, strm));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, strm));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, strm));
    }

    auto& gl = impl_->gpus.back();
    cudaStream_t lstrm = impl_->exec_stream((int)impl_->gpus.size() - 1, sl);
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), sl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, lstrm));

    for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)gi].dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(impl_->exec_stream(gi, sl)));
    }

    for (auto& existing : sl.checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens && existing.has_images == cp.has_images) {
            cp.pinned = cp.pinned || existing.pinned;
            cp.cache_pinned = cp.cache_pinned || existing.cache_pinned;
            existing = std::move(cp);
            return true;
        }
    }
    if (sl.checkpoints.size() >= Impl::kMaxCheckpoints) {
        nc_evict_checkpoint_ring_one(sl.checkpoints);
    }
    sl.checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    return reuse_prefix_slot(active_slot_, token_ids, prompt_len, err);
}

int NcEngine::reuse_prefix_slot(int slot_id, const int* token_ids, int prompt_len, std::string& err) {
    if (!validate_slot_id(slot_id, err)) return -1;
    auto& sl = impl_->slot_ref(slot_id);
    auto reset_slot_state_unchecked = [&]() {
        std::string rerr_tmp;
        (void)reset_slot_state(slot_id, rerr_tmp);
    };
    if (!token_ids || prompt_len <= 1) {
        reset_slot_state_unchecked();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback).
    // Vision safety guard: text-only reuse never matches an image-bearing active sequence.
    if (!sl.active_has_images && sl.cur_pos > 0 && sl.cur_pos <= max_match &&
        (int)sl.active_tokens.size() == sl.cur_pos &&
        (int)sl.prefix_kv.kv_tokens.size() >= sl.cur_pos &&
        (!impl_->mtp.loaded || (impl_->slot_mtp_pos_ref(sl) >= 0 && impl_->slot_mtp_pos_ref(sl) <= (int)sl.prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < sl.cur_pos; ++i) {
            if (sl.active_tokens[(size_t)i] < 0 ||
                sl.active_tokens[(size_t)i] != token_ids[i] ||
                sl.prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) { sync_public_from_slot(slot_id); return sl.cur_pos; }
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = (size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_slot_state_unchecked();
        return false;
    };

    // Search active checkpoint ring for longest matching text-only prefix whose physical DSA & MTP KV is intact.
    int best_active_idx = -1;
    int best_active_pos = 0;
    if (!sl.active_has_images) {
        for (size_t idx = 0; idx < sl.checkpoints.size(); ++idx) {
            const auto& cp = sl.checkpoints[idx];
            if (cp.has_images || cp.pos <= best_active_pos || cp.pos > max_match) continue;
            if (!sl.prefix_kv.checkpoint_valid(cp, impl_->mtp.loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) { best_active_idx = (int)idx; best_active_pos = cp.pos; }
        }
    }

    // Search non-destructive RAM conversation cache and NVMe spill tier (if enabled).
    // Declare conv_lk BEFORE telem_guard so LIFO destruction runs ~ConvTelemGuard()
    // while conv_mu is still held (P0-2).
    const bool use_conv_cache = impl_->conv_cache.enabled() || (impl_->conv_spill && impl_->conv_spill->enabled());
    std::unique_lock<std::mutex> conv_lk(impl_->conv_mu, std::defer_lock);
    if (use_conv_cache && num_slots_ > 1) conv_lk.lock();
    struct ConvTelemGuard {
        Impl* impl;
        ~ConvTelemGuard() { impl->refresh_conv_telemetry(); }
    } telem_guard{impl_.get()};
    std::vector<int> prompt_vec;
    NcConversationCache::Match ram_m{};
    NcConversationSpillStore::Match spill_m{};
    if (use_conv_cache) {
        prompt_vec.assign(token_ids, token_ids + prompt_len);
        if (impl_->conv_cache.enabled()) {
            ram_m = impl_->conv_cache.best(prompt_vec, {}, false);
        }
        if (impl_->conv_spill && impl_->conv_spill->enabled()) {
            spill_m = impl_->conv_spill->best(prompt_vec, {}, false);
        }
    }
    const bool convdbg = std::getenv("STRATA_NC_CONV_DEBUG") != nullptr;
    if (convdbg) {
        std::fprintf(stderr, "[nc-convdbg] reuse len=%d conv_en=%d spill_en=%d best_active=%d ram=%d live=%d spill=%d\n",
                     prompt_len, (int)impl_->conv_cache.enabled(),
                     (int)(impl_->conv_spill && impl_->conv_spill->enabled()),
                     best_active_pos, (int)ram_m.tokens, (int)ram_m.live, (int)spill_m.tokens);
    }

    // Helper: capture current active text-only conversation (all 8 DSA + 32 GDP + MTP KV + checkpoints).
    auto capture_outgoing = [&](NcSavedConversation& out) -> bool {
        auto cap_fail = [&](const char* why) -> bool {
            if (std::getenv("STRATA_NC_CONV_DEBUG")) {
                std::fprintf(stderr, "[nc-convdbg] capture FAIL (%s) pos=%d act_sz=%zu kv_sz=%zu img=%d mtp_pos=%d mtp_sz=%zu\n",
                             why, sl.cur_pos, sl.active_tokens.size(), sl.prefix_kv.kv_tokens.size(),
                             (int)sl.active_has_images, impl_->slot_mtp_pos_ref(sl), sl.prefix_kv.mtp_kv_tokens.size());
            }
            return false;
        };
        if (sl.active_has_images || sl.cur_pos <= 0 || (int)sl.active_tokens.size() != sl.cur_pos) return cap_fail("size/active");
        if ((int)sl.prefix_kv.kv_tokens.size() < sl.cur_pos) return cap_fail("kv_short");
        for (int i = 0; i < sl.cur_pos; ++i) {
            if (sl.active_tokens[(size_t)i] < 0 || sl.prefix_kv.kv_tokens[(size_t)i] != sl.active_tokens[(size_t)i]) {
                return cap_fail((sl.active_tokens[(size_t)i] < 0) ? "neg_token" : "kv_token_mismatch");
            }
        }
        if (impl_->mtp.loaded && (impl_->slot_mtp_pos_ref(sl) < 0 || impl_->slot_mtp_pos_ref(sl) > (int)sl.prefix_kv.mtp_kv_tokens.size())) {
            return cap_fail("mtp_guard");
        }
        out = NcSavedConversation{};
        out.geometry = impl_->conv_geometry;
        out.live.pos = sl.cur_pos;
        out.live.mtp_pos = impl_->mtp.loaded ? impl_->slot_mtp_pos_ref(sl) : 0;
        out.live.tokens.assign(sl.active_tokens.begin(), sl.active_tokens.end());
        if (impl_->mtp.loaded && out.live.mtp_pos > 0) {
            out.live.mtp_tokens.assign(sl.prefix_kv.mtp_kv_tokens.begin(),
                                       sl.prefix_kv.mtp_kv_tokens.begin() + out.live.mtp_pos);
        }
        out.live.has_images = false;
        out.live.used = ++sl.ckpt_clock;
        out.live.gdp.resize((size_t)cfg_.num_gdp_layers);
        out.dsa_kv.resize((size_t)cfg_.num_dsa_layers);

        const size_t dsa_k_bytes = (size_t)sl.cur_pos * kv_row_b;
        const size_t dsa_idx_bytes = (size_t)sl.cur_pos * idx_row_b;

        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            if (cudaSetDevice(g.dev_id) != cudaSuccess) return false;
            if (bw.spec.mixer == MixerKind::GDP) {
                const auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                auto& snap = out.live.gdp[(size_t)bw.spec.gdp_idx];
                snap.q_conv.resize(q_bytes);
                snap.k_conv.resize(k_bytes);
                snap.v_conv.resize(v_bytes);
                snap.ssm.resize(s_bytes);
                cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
                if (cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, strm) != cudaSuccess ||
                    cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, strm) != cudaSuccess ||
                    cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, strm) != cudaSuccess ||
                    cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, strm) != cudaSuccess) {
                    return false;
                }
            } else {
                const auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
                auto& ds = out.dsa_kv[(size_t)bw.spec.dsa_idx];
                ds.pos = sl.cur_pos;
                ds.kv_row_bytes = kv_row_b;
                ds.idx_row_bytes = idx_row_b;
                ds.k.resize(dsa_k_bytes);
                ds.v.resize(dsa_k_bytes);
                ds.idx_k.resize(dsa_idx_bytes);
                cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
                if (cudaMemcpyAsync(ds.k.data(),     dc.k_cache,     dsa_k_bytes,   cudaMemcpyDeviceToHost, strm) != cudaSuccess ||
                    cudaMemcpyAsync(ds.v.data(),     dc.v_cache,     dsa_k_bytes,   cudaMemcpyDeviceToHost, strm) != cudaSuccess ||
                    cudaMemcpyAsync(ds.idx_k.data(), dc.idx_k_cache, dsa_idx_bytes, cudaMemcpyDeviceToHost, strm) != cudaSuccess) {
                    return false;
                }
            }
        }

        if (impl_->mtp.loaded && impl_->slot_mtp_pos_ref(sl) > 0) {
            auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
            if (cudaSetDevice(gm.dev_id) != cudaSuccess) return false;
            const size_t mk_bytes = (size_t)impl_->slot_mtp_pos_ref(sl) * kv_row_b;
            const size_t mi_bytes = (size_t)impl_->slot_mtp_pos_ref(sl) * idx_row_b;
            out.mtp_kv.pos = impl_->slot_mtp_pos_ref(sl);
            out.mtp_kv.kv_row_bytes = kv_row_b;
            out.mtp_kv.idx_row_bytes = idx_row_b;
            out.mtp_kv.k.resize(mk_bytes);
            out.mtp_kv.v.resize(mk_bytes);
            out.mtp_kv.idx_k.resize(mi_bytes);
            cudaStream_t mstrm = impl_->exec_stream(impl_->mtp.gpu_slot, sl);
            if (cudaMemcpyAsync(out.mtp_kv.k.data(),     sl.mtp_seq.cache.k_cache,     mk_bytes, cudaMemcpyDeviceToHost, mstrm) != cudaSuccess ||
                cudaMemcpyAsync(out.mtp_kv.v.data(),     sl.mtp_seq.cache.v_cache,     mk_bytes, cudaMemcpyDeviceToHost, mstrm) != cudaSuccess ||
                cudaMemcpyAsync(out.mtp_kv.idx_k.data(), sl.mtp_seq.cache.idx_k_cache, mi_bytes, cudaMemcpyDeviceToHost, mstrm) != cudaSuccess) {
                return false;
            }
        }

        auto& gl = impl_->gpus.back();
        if (cudaSetDevice(gl.dev_id) != cudaSuccess) return false;
        out.live.saved_last_h.resize((size_t)cfg_.dim);
        cudaStream_t lstrm = impl_->exec_stream((int)impl_->gpus.size() - 1, sl);
        if (cudaMemcpyAsync(out.live.saved_last_h.data(), sl.d_saved_last_h,
                            (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, lstrm) != cudaSuccess) {
            return false;
        }
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            if (cudaSetDevice(g.dev_id) != cudaSuccess) return false;
            if (cudaStreamSynchronize(impl_->exec_stream(gi, sl)) != cudaSuccess) return false;
        }

        out.checkpoints.reserve(sl.checkpoints.size());
        for (const auto& cp : sl.checkpoints) {
            if (cp.has_images || cp.pos <= 0 || cp.pos > sl.cur_pos) continue;
            NcConversationCheckpoint dst;
            dst.pos = cp.pos;
            dst.mtp_pos = cp.mtp_pos;
            dst.tokens.assign(cp.tokens.begin(), cp.tokens.end());
            dst.mtp_tokens.assign(cp.mtp_tokens.begin(), cp.mtp_tokens.end());
            dst.images = cp.images;
            dst.has_images = cp.has_images;
            dst.pinned = cp.pinned;
            dst.cache_pinned = cp.cache_pinned;
            dst.used = cp.used;
            dst.saved_last_h = cp.saved_last_h;
            dst.gdp.resize(cp.gdp.size());
            for (size_t gi = 0; gi < cp.gdp.size(); ++gi) {
                dst.gdp[gi].q_conv = cp.gdp[gi].q_conv;
                dst.gdp[gi].k_conv = cp.gdp[gi].k_conv;
                dst.gdp[gi].v_conv = cp.gdp[gi].v_conv;
                dst.gdp[gi].ssm = cp.gdp[gi].ssm;
            }
            out.checkpoints.push_back(std::move(dst));
        }
        return true;
    };

    // Helper: park an already-captured conversation into RAM cache (spilling evictions to NVMe).
    auto park_saved_image = [&](NcSavedConversation&& outgoing,
                                uint64_t protect_ram_serial,
                                uint64_t protect_spill_serial,
                                size_t held_bytes,
                                bool allow_direct_spill,
                                bool* out_guard_blocked,
                                NcSavedConversation* out_unsaved) -> bool {
        if (out_guard_blocked) *out_guard_blocked = false;
        if (impl_->conv_spill && impl_->conv_spill->enabled()) {
            impl_->conv_spill->drop_superseded(
                outgoing.live.tokens, outgoing.live.images, outgoing.live.has_images, outgoing.checkpoints);
        }
        const size_t incoming_bytes = outgoing.bytes();
        bool blocked = false;
        if (impl_->conv_cache.enabled()) {
            if (protect_ram_serial != 0) impl_->conv_cache.guard(protect_ram_serial);
            const uint64_t min_free = impl_->conv_cache.min_free_bytes();
            bool ram_ok = true;
            if (min_free > 0) {
                auto avail = nc_available_host_bytes();
                const uint64_t credit = (uint64_t)impl_->conv_cache.evictable_bytes();
                const std::optional<uint64_t> eff = avail ? std::optional<uint64_t>(*avail + credit) : std::nullopt;
                if (!nc_memory_admit(eff, (uint64_t)incoming_bytes, min_free)) {
                    if (std::getenv("STRATA_NC_CONV_DEBUG")) {
                        std::fprintf(stderr, "[nc-convdbg] RAM admit REFUSE incoming=%zu min_free=%llu eff_avail=%s\n",
                                     incoming_bytes, (unsigned long long)min_free,
                                     eff ? std::to_string(*eff).c_str() : "none");
                    }
                    ram_ok = false;
                    if (protect_ram_serial != 0 && !impl_->conv_cache.can_make_room(incoming_bytes, held_bytes)) {
                        blocked = true;
                    } else {
                        ++impl_->conv_ram_skipped_min_free;
                    }
                }
            }
            if (ram_ok) {
                auto on_evict = [&](NcSavedConversation& victim) {
                    if (impl_->conv_spill && impl_->conv_spill->enabled()) {
                        std::string serr;
                        if (!impl_->conv_spill->spill_image(victim, impl_->conv_identity, serr, protect_spill_serial)) {
                            std::fprintf(stderr, "[nc] spill-on-eviction warning: %s\n", serr.c_str());
                        }
                    }
                };
                if (impl_->conv_cache.put(std::move(outgoing), held_bytes, on_evict)) {
                    ++impl_->conv_ram_parks;
                    if (std::getenv("STRATA_NC_CONV_DEBUG")) {
                        std::fprintf(stderr, "[nc-convdbg] RAM parked bytes=%zu slots_used=%zu\n",
                                     incoming_bytes, impl_->conv_cache.size());
                    }
                    if (protect_ram_serial != 0) impl_->conv_cache.unguard();
                    return true;
                }
                if (protect_ram_serial != 0) blocked = impl_->conv_cache.guard_blocked();
            }
            if (protect_ram_serial != 0) impl_->conv_cache.unguard();
        }
        if (out_guard_blocked) *out_guard_blocked = blocked;
        if (!allow_direct_spill && blocked && out_unsaved) {
            *out_unsaved = std::move(outgoing);
            return false;
        }
        // Fallback: RAM refused/disabled -> try direct spill to NVMe
        if (impl_->conv_spill && impl_->conv_spill->enabled()) {
            std::string serr;
            if (!impl_->conv_spill->spill_image(outgoing, impl_->conv_identity, serr, protect_spill_serial)) {
                std::fprintf(stderr, "[nc] direct spill warning: %s\n", serr.c_str());
            }
        }
        return false;
    };

    // Helper: capture & park the outgoing active conversation into RAM cache (spilling evictions to NVMe).
    auto park_outgoing = [&](uint64_t protect_ram_serial,
                             uint64_t protect_spill_serial,
                             size_t held_bytes,
                             bool allow_direct_spill = true,
                             bool* out_guard_blocked = nullptr,
                             NcSavedConversation* out_unsaved = nullptr) -> bool {
        if (out_guard_blocked) *out_guard_blocked = false;
        if (!use_conv_cache || sl.active_has_images || sl.cur_pos <= 0) {
            if (convdbg) std::fprintf(stderr, "[nc-convdbg] park SKIP (gate) conv=%d img=%d pos=%d\n",
                                      (int)use_conv_cache, (int)sl.active_has_images, sl.cur_pos);
            return false;
        }
        if (impl_->conv_cache.enabled() && !impl_->conv_cache.wants(sl.cur_pos)) {
            ++impl_->conv_ram_skipped_min_tokens;
            if (convdbg) std::fprintf(stderr, "[nc-convdbg] park SKIP (min_tokens) pos=%d\n", sl.cur_pos);
            return false;
        }
        NcSavedConversation outgoing;
        if (!capture_outgoing(outgoing)) return false;
        return park_saved_image(std::move(outgoing), protect_ram_serial, protect_spill_serial,
                                held_bytes, allow_direct_spill, out_guard_blocked, out_unsaved);
    };

    // Pure read-only validation: run BEFORE parking outgoing or taking/consuming any snapshot
    // so invalid entries never clobber the active conversation or leave stale state.
    auto validate_parked = [&](const NcSavedConversation& saved, int target_pos, bool from_live,
                               const NcConversationCheckpoint** out_cp, std::string& rerr) -> bool {
        if (out_cp) *out_cp = nullptr;
        if (target_pos <= 0 || target_pos > opts_.max_ctx) {
            rerr = "parked conversation target_pos out of range";
            return false;
        }
        const NcConversationCheckpoint* src_cp = nullptr;
        if (from_live) {
            src_cp = &saved.live;
        } else {
            for (const auto& c : saved.checkpoints) {
                if (c.pos == target_pos && !c.has_images) { src_cp = &c; break; }
            }
        }
        if (!src_cp || src_cp->has_images || (int)src_cp->tokens.size() != target_pos) {
            rerr = "parked conversation missing matching checkpoint";
            return false;
        }
        if ((int)saved.dsa_kv.size() != cfg_.num_dsa_layers ||
            (int)src_cp->gdp.size() != cfg_.num_gdp_layers ||
            src_cp->saved_last_h.size() != (size_t)cfg_.dim) {
            rerr = "parked conversation geometry mismatch";
            return false;
        }
        const size_t need_k = (size_t)target_pos * kv_row_b;
        const size_t need_idx = (size_t)target_pos * idx_row_b;
        for (const auto& d : saved.dsa_kv) {
            if (d.kv_row_bytes != kv_row_b || d.idx_row_bytes != idx_row_b ||
                d.k.size() < need_k || d.v.size() < need_k || d.idx_k.size() < need_idx) {
                rerr = "parked DSA KV snapshot too small";
                return false;
            }
        }
        for (const auto& snap : src_cp->gdp) {
            if (snap.q_conv.size() != q_bytes || snap.k_conv.size() != k_bytes ||
                snap.v_conv.size() != v_bytes || snap.ssm.size() != s_bytes) {
                rerr = "parked GDP state size mismatch";
                return false;
            }
        }
        const int target_mtp_pos = impl_->mtp.loaded ? src_cp->mtp_pos : 0;
        if (impl_->mtp.loaded && target_mtp_pos > 0) {
            const size_t need_mk = (size_t)target_mtp_pos * kv_row_b;
            const size_t need_mi = (size_t)target_mtp_pos * idx_row_b;
            if (saved.mtp_kv.kv_row_bytes != kv_row_b || saved.mtp_kv.idx_row_bytes != idx_row_b ||
                saved.mtp_kv.k.size() < need_mk || saved.mtp_kv.v.size() < need_mk || saved.mtp_kv.idx_k.size() < need_mi) {
                rerr = "parked MTP KV snapshot too small";
                return false;
            }
        }
        if (out_cp) *out_cp = src_cp;
        return true;
    };

    // Helper: restore a full parked conversation (DSA KV + GDP + MTP KV + saved_last_h + checkpoints).
    auto restore_parked = [&](const NcSavedConversation& saved, int target_pos, bool from_live, std::string& rerr) -> bool {
        const NcConversationCheckpoint* src_cp = nullptr;
        if (!validate_parked(saved, target_pos, from_live, &src_cp, rerr)) return false;
        const size_t need_k = (size_t)target_pos * kv_row_b;
        const size_t need_idx = (size_t)target_pos * idx_row_b;
        const int target_mtp_pos = impl_->mtp.loaded ? src_cp->mtp_pos : 0;
        if (!impl_->ensure_kv_mapped(target_pos, cfg_, opts_, sl.stats, rerr)) return false;

        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            if (!cuda_chk(cudaSetDevice(g.dev_id))) { rerr = err; return false; }
            if (bw.spec.mixer == MixerKind::GDP) {
                auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                const auto& snap = src_cp->gdp[(size_t)bw.spec.gdp_idx];
                cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
                if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, strm)) ||
                    !cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, strm)) ||
                    !cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, strm)) ||
                    !cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, strm))) {
                    rerr = err;
                    return false;
                }
            } else {
                auto& dc = sl.dsa_caches[(size_t)bw.spec.dsa_idx];
                const auto& ds = saved.dsa_kv[(size_t)bw.spec.dsa_idx];
                cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
                if (!cuda_chk(cudaMemcpyAsync(dc.k_cache,     ds.k.data(),     need_k,   cudaMemcpyHostToDevice, strm)) ||
                    !cuda_chk(cudaMemcpyAsync(dc.v_cache,     ds.v.data(),     need_k,   cudaMemcpyHostToDevice, strm)) ||
                    !cuda_chk(cudaMemcpyAsync(dc.idx_k_cache, ds.idx_k.data(), need_idx, cudaMemcpyHostToDevice, strm))) {
                    rerr = err;
                    return false;
                }
            }
        }

        if (impl_->mtp.loaded && target_mtp_pos > 0) {
            auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
            if (!cuda_chk(cudaSetDevice(gm.dev_id))) { rerr = err; return false; }
            const size_t need_mk = (size_t)target_mtp_pos * kv_row_b;
            const size_t need_mi = (size_t)target_mtp_pos * idx_row_b;
            cudaStream_t mstrm = impl_->exec_stream(impl_->mtp.gpu_slot, sl);
            if (!cuda_chk(cudaMemcpyAsync(sl.mtp_seq.cache.k_cache,     saved.mtp_kv.k.data(),     need_mk, cudaMemcpyHostToDevice, mstrm)) ||
                !cuda_chk(cudaMemcpyAsync(sl.mtp_seq.cache.v_cache,     saved.mtp_kv.v.data(),     need_mk, cudaMemcpyHostToDevice, mstrm)) ||
                !cuda_chk(cudaMemcpyAsync(sl.mtp_seq.cache.idx_k_cache, saved.mtp_kv.idx_k.data(), need_mi, cudaMemcpyHostToDevice, mstrm))) {
                rerr = err;
                return false;
            }
        }

        auto& gl = impl_->gpus.back();
        if (!cuda_chk(cudaSetDevice(gl.dev_id))) { rerr = err; return false; }
        cudaStream_t lstrm = impl_->exec_stream((int)impl_->gpus.size() - 1, sl);
        if (!cuda_chk(cudaMemcpyAsync(sl.d_saved_last_h, src_cp->saved_last_h.data(),
                                      (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, lstrm))) {
            rerr = err;
            return false;
        }
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            if (!cuda_chk(cudaSetDevice(g.dev_id))) { rerr = err; return false; }
            if (!cuda_chk(cudaStreamSynchronize(impl_->exec_stream(gi, sl)))) { rerr = err; return false; }
        }

        sl.cur_pos = target_pos;
        sl.active_tokens.assign(src_cp->tokens.begin(), src_cp->tokens.end());
        sl.active_images.clear();
        sl.active_has_images = false;
        sl.prefix_kv.kv_tokens = sl.active_tokens;
        if (impl_->mtp.loaded) {
            impl_->slot_mtp_pos_ref(sl) = target_mtp_pos;
            sl.prefix_kv.mtp_kv_tokens.assign(src_cp->mtp_tokens.begin(), src_cp->mtp_tokens.end());
        } else {
            sl.prefix_kv.mtp_kv_tokens.clear();
        }
        sl.checkpoints.clear();
        for (const auto& c : saved.checkpoints) {
            if (c.has_images || c.pos <= 0 || c.pos > target_pos) continue;
            Impl::PrefixCheckpoint cp;
            cp.pos = c.pos;
            cp.mtp_pos = c.mtp_pos;
            cp.tokens.assign(c.tokens.begin(), c.tokens.end());
            cp.mtp_tokens.assign(c.mtp_tokens.begin(), c.mtp_tokens.end());
            cp.images = c.images;
            cp.has_images = c.has_images;
            cp.pinned = c.pinned;
            cp.cache_pinned = c.cache_pinned;
            cp.used = ++sl.ckpt_clock;
            cp.saved_last_h = c.saved_last_h;
            cp.gdp.resize(c.gdp.size());
            for (size_t gi = 0; gi < c.gdp.size(); ++gi) {
                cp.gdp[gi].q_conv = c.gdp[gi].q_conv;
                cp.gdp[gi].k_conv = c.gdp[gi].k_conv;
                cp.gdp[gi].v_conv = c.gdp[gi].v_conv;
                cp.gdp[gi].ssm = c.gdp[gi].ssm;
            }
            sl.checkpoints.push_back(std::move(cp));
        }
        if (sl.suffix_drafter) {
            sl.suffix_drafter->reset();
            sl.suffix_synced_len = 0;
        }
        sl.mtp_accept_ema = 0.70;
        sl.mtp_eff_depth = opts_.mtp_depth;
        sl.mtp_cooldown = 0;
        return true;
    };

    // Choose best source: active checkpoint ring vs RAM cache vs NVMe spill (ties prefer active > RAM > NVMe).
    const bool prefer_ram = (ram_m.tokens > best_active_pos && ram_m.tokens >= spill_m.tokens);
    const bool prefer_spill = (!prefer_ram && spill_m.tokens > best_active_pos);
    bool outgoing_parked = false;

    if (prefer_ram) {
        const size_t idx_now = impl_->conv_cache.index_of(ram_m.serial);
        const NcSavedConversation* cand = (idx_now != SIZE_MAX) ? impl_->conv_cache.find(ram_m.serial) : nullptr;
        std::string verr;
        if (!cand || !validate_parked(*cand, (int)ram_m.tokens, ram_m.live, nullptr, verr)) {
            if (idx_now != SIZE_MAX) {
                std::fprintf(stderr, "[nc] conversation cache: discard invalid snapshot (%s)\n",
                             verr.empty() ? "gone" : verr.c_str());
                (void)impl_->conv_cache.take(idx_now);
            }
        } else {
            const bool is_borrow = impl_->conv_cache.borrows(ram_m);
            if (is_borrow) {
                bool was_guard_blocked = false;
                NcSavedConversation unsaved_outgoing;
                outgoing_parked = true;
                (void)park_outgoing(ram_m.serial, 0, 0, /*allow_direct_spill=*/false,
                                    &was_guard_blocked, &unsaved_outgoing);
                const size_t idx_after = impl_->conv_cache.index_of(ram_m.serial);
                if (idx_after == SIZE_MAX) {
                    if (unsaved_outgoing.live.pos > 0) {
                        (void)park_saved_image(std::move(unsaved_outgoing), 0, 0, 0, true, nullptr, nullptr);
                    }
                    reset_slot_state_unchecked();
                    return 0;
                }
                NcSavedConversation taken_donor;
                const NcSavedConversation* ptr = nullptr;
                if (was_guard_blocked) {
                    // Outgoing only fits in the donor's RAM slot: take donor whole and re-park outgoing into the freed slot.
                    std::fprintf(stderr, "[nc] conversation cache: no room beside donor; taking donor instead of borrowing\n");
                    taken_donor = impl_->conv_cache.take(idx_after);
                    if (unsaved_outgoing.live.pos > 0) {
                        (void)park_saved_image(std::move(unsaved_outgoing), 0, 0, taken_donor.bytes(),
                                               /*allow_direct_spill=*/true, nullptr, nullptr);
                    }
                    ptr = &taken_donor;
                } else {
                    ptr = impl_->conv_cache.find(ram_m.serial);
                    impl_->conv_cache.count_borrow();
                }
                std::string rerr;
                if (ptr && restore_parked(*ptr, (int)ram_m.tokens, ram_m.live, rerr)) {
                    ++impl_->conv_ram_hits;
                    sync_public_from_slot(slot_id);
                    return (int)ram_m.tokens;
                }
                std::fprintf(stderr, "[nc] conversation cache restore error: %s (falling back to cold prefill)\n",
                             rerr.c_str());
                reset_slot_state_unchecked();
                return 0;
            } else {
                NcSavedConversation target = impl_->conv_cache.take(idx_now);
                outgoing_parked = true;
                (void)park_outgoing(0, 0, target.bytes());
                std::string rerr;
                if (restore_parked(target, (int)ram_m.tokens, ram_m.live, rerr)) {
                    ++impl_->conv_ram_hits;
                    if (convdbg) std::fprintf(stderr, "[nc-convdbg] RAM RESTORE hit pos=%d live=%d\n",
                                              (int)ram_m.tokens, (int)ram_m.live);
                    sync_public_from_slot(slot_id);
                    return (int)ram_m.tokens;
                }
                std::fprintf(stderr, "[nc] conversation cache restore error: %s (falling back to cold prefill)\n",
                             rerr.c_str());
                reset_slot_state_unchecked();
                return 0;
            }
        }
    } else if (prefer_spill && impl_->conv_spill) {
        const auto* entry = impl_->conv_spill->find(spill_m.serial);
        if (entry) {
            NcSavedConversation restored;
            size_t rbytes = 0;
            std::string rerr;
            const auto limits = impl_->build_spill_read_limits(cfg_, opts_);
            if (nc_spill_read_file(entry->path, impl_->conv_identity, restored, rbytes, rerr, limits)) {
                std::string verr;
                if (!validate_parked(restored, (int)spill_m.tokens, spill_m.live, nullptr, verr)) {
                    ++impl_->conv_spill_corrupt_drops;
                    std::fprintf(stderr, "[nc] spill snapshot invalid (%s): %s (dropping and falling back)\n",
                                 entry->path.c_str(), verr.c_str());
                    impl_->conv_spill->drop(spill_m.serial);
                } else {
                    const bool is_borrow = impl_->conv_spill->borrows(spill_m);
                    outgoing_parked = true;
                    (void)park_outgoing(0, spill_m.serial, restored.bytes());
                    if (!is_borrow) impl_->conv_spill->consume(spill_m.serial);
                    std::string res_err;
                    if (restore_parked(restored, (int)spill_m.tokens, spill_m.live, res_err)) {
                        ++impl_->conv_spill_hits;
                        if (convdbg) std::fprintf(stderr, "[nc-convdbg] SPILL RESTORE hit pos=%d live=%d\n",
                                                  (int)spill_m.tokens, (int)spill_m.live);
                        sync_public_from_slot(slot_id);
                        return (int)spill_m.tokens;
                    }
                    std::fprintf(stderr, "[nc] spill restore error: %s (falling back to cold prefill)\n", res_err.c_str());
                    reset_slot_state_unchecked();
                    return 0;
                }
            } else {
                // Fail-closed: corrupt, foreign, symlink, or truncated file -> drop and fall back cleanly.
                ++impl_->conv_spill_corrupt_drops;
                std::fprintf(stderr, "[nc] spill read refused (%s): %s (falling back to prefix/cold prefill)\n",
                             entry->path.c_str(), rerr.c_str());
                impl_->conv_spill->drop(spill_m.serial);
            }
        }
    }

    const bool have_best = (best_active_idx >= 0 && (size_t)best_active_idx < sl.checkpoints.size());

    if (!have_best) {
        if (use_conv_cache && !outgoing_parked) {
            ++impl_->conv_ram_misses;
            (void)park_outgoing(0, 0, 0);
        }
        reset_slot_state_unchecked();
        return 0;
    }

    // Preserve the outgoing conversation in RAM cache/spill before rewinding active state to best_active_idx,
    // so alternating chats that share a system prompt do not clobber each other.
    if (use_conv_cache && !outgoing_parked) {
        ++impl_->conv_ram_misses;
        (void)park_outgoing(0, 0, 0);
    }

    const Impl::PrefixCheckpoint* best = &sl.checkpoints[(size_t)best_active_idx];
    sl.checkpoints[(size_t)best_active_idx].used = ++sl.ckpt_clock;

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        cudaStream_t strm = impl_->exec_stream(bw.gpu_slot, sl);
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, strm))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, strm))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, strm))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, strm))) return -1;
    }

    auto& gl = impl_->gpus.back();
    cudaStream_t lstrm = impl_->exec_stream((int)impl_->gpus.size() - 1, sl);
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(sl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, lstrm))) return -1;

    for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(impl_->exec_stream(gi, sl)))) return -1;
    }

    sl.cur_pos = best->pos;
    if (impl_->mtp.loaded) impl_->slot_mtp_pos_ref(sl) = best->mtp_pos;
    sl.active_tokens = best->tokens;
    sl.active_images = best->images;
    sl.active_has_images = best->has_images;
    if (sl.suffix_drafter) {
        sl.suffix_drafter->reset();
        sl.suffix_synced_len = 0;
    }
    sl.mtp_accept_ema = 0.70;
    sl.mtp_eff_depth = opts_.mtp_depth;
    sl.mtp_cooldown = 0;
    sync_public_from_slot(slot_id);
    return best->pos;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_tokens_slot(active_slot_, token_ids, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_tokens_slot(int slot_id,
                                   const int* token_ids, int T,
                                   bool need_full_logits,
                                   std::vector<float>* out_last_logits,
                                   int* out_greedy_id,
                                   std::string& err) {
    return forward_input_impl(slot_id, token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    return forward_and_sample_slot(active_slot_, token_ids, T, temp, top_p, min_p, top_k, rng_seed, out_id, err);
}

bool NcEngine::forward_and_sample_slot(int slot_id,
                                       const int* token_ids, int T,
                                       float temp, float top_p, float min_p, int top_k,
                                       uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (!validate_slot_id(slot_id, err)) return false;
    if (temp <= 0.0f) {
        return forward_tokens_slot(slot_id, token_ids, T, false, nullptr, out_id, err);
    }
    const bool is_prefill = (T > Impl::kDecodeArenaMaxT);
    std::unique_lock<std::mutex> pf_lk(impl_->prefill_mu, std::defer_lock);
    if (num_slots_ > 1 && is_prefill) pf_lk.lock();
    if (!forward_input_impl(slot_id, token_ids, nullptr, T, true, nullptr, nullptr, err,
                            /*prefill_mu_held=*/pf_lk.owns_lock())) return false;

    auto& sl = impl_->slot_ref(slot_id);
    const int last_gi = (int)impl_->gpus.size() - 1;
    auto& gl = impl_->exec_ctx(last_gi, sl, is_prefill);
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err) {
    return forward_embeddings_bf16_slot(active_slot_, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_embeddings_bf16_slot(int slot_id,
                                            const uint16_t* emb_bf16, int T,
                                            bool need_full_logits,
                                            std::vector<float>* out_last_logits,
                                            int* out_greedy_id,
                                            std::string& err) {
    return forward_input_impl(slot_id, nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_input_impl(int slot_id, const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err,
                                  bool prefill_mu_held) {
    if (!validate_slot_id(slot_id, err)) return false;
    auto& sl = impl_->slot_ref(slot_id);
    struct PublicSyncGuard {
        NcEngine* self;
        int sid;
        ~PublicSyncGuard() { self->sync_public_from_slot(sid); }
    } sync_guard{this, slot_id};
    if (T <= 0) return true;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    // Prefill (T > kDecodeArenaMaxT) uses the large shared arenas under prefill_mu;
    // decode/verify (T <= kDecodeArenaMaxT) runs concurrently on per-slot dec_ctxs with ZERO prefill_mu!
    const bool is_prefill = (T > Impl::kDecodeArenaMaxT);
    std::unique_lock<std::mutex> pf_lk(impl_->prefill_mu, std::defer_lock);
    if (num_slots_ > 1 && is_prefill && !prefill_mu_held) pf_lk.lock();
    const bool use_sl_scratch = (!is_prefill && num_slots_ > 1 && !sl.dec_ctxs.empty());
    uint16_t* emb_stage_buf = (use_sl_scratch && sl.h_emb_stage) ? sl.h_emb_stage : impl_->h_emb_stage;
    float* bridge_buf = (use_sl_scratch && sl.h_streams_bridge) ? sl.h_streams_bridge : impl_->h_streams_bridge;
    auto& bkt_gpu = use_sl_scratch ? sl.gpu_buckets : impl_->gpu_buckets;
    auto& bkt_peer = use_sl_scratch ? sl.peer_buckets : impl_->peer_buckets;
    auto& bkt_cpu = use_sl_scratch ? sl.cpu_buckets : impl_->cpu_buckets;
    std::vector<float>& emb_tmp = use_sl_scratch ? sl.tok_emb_f32_tmp : impl_->tok_emb_f32_tmp;
    if (num_slots_ > 1 && is_prefill) {
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            if ((size_t)gi < sl.dec_ctxs.size() && sl.dec_ctxs[(size_t)gi] && sl.dec_ctxs[(size_t)gi]->stream) {
                cudaSetDevice(impl_->gpus[(size_t)gi].dev_id);
                cudaStreamSynchronize(sl.dec_ctxs[(size_t)gi]->stream);
            }
        }
    }
    if (!token_ids && emb_bf16) {
        sl.active_has_images = true;
        sl.active_images.push_back({
            (int64_t)sl.cur_pos,
            nc_hash_bytes(emb_bf16, (size_t)T * (size_t)cfg_.dim * sizeof(uint16_t), 0xBEEF11017ULL)
        });
    }
    if (sl.cur_pos + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(sl.cur_pos) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    int done = 0;
    while (done < T) {
        const auto t_chunk_0 = std::chrono::steady_clock::now();
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(sl.cur_pos + chunk, cfg_, opts_, sl.stats, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        sl.prefix_kv.on_trunk_write(sl.cur_pos, token_ids ? (token_ids + done) : nullptr,
                                        chunk, sl.checkpoints);

        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, emb_stage_buf, emb_tmp);
        } else {
            std::memcpy(emb_stage_buf, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->exec_ctx(0, sl, is_prefill);
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, emb_stage_buf,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g_shared = impl_->gpus[(size_t)gi];
            auto& g = impl_->exec_ctx(gi, sl, is_prefill);
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->exec_ctx(gi - 1, sl, is_prefill);
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(bridge_buf, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, bridge_buf, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        impl_->queue_moe_router(g_shared, g, bw.moe, cfg_, g.d_shortcut, chunk, sl.capturing, sc_q8);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, sl.gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, sl.record_gdp_hist, attn_q8);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, sl.dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, sl.cur_pos, chunk, attn_q8);
                    }

                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = nc_make_segment_graph_key(slot_id, b, chunk, sl.record_gdp_hist, dec_q8);
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(g_shared, bw.moe);
                    if (!impl_->run_segment(g, sl, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                }

                if (spec.ffn == FfnKind::MOE) {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 sl.stats, moe_plan, sl.capturing,
                                                 bkt_gpu, bkt_peer, bkt_cpu);
                    impl_->finish_moe_routed(g_shared, g, bw.moe, cfg_, g.d_routed_out, chunk, sl.stats, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                }

                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (sl.cur_pos > 0);
        sl.cur_pos += chunk;
        auto& gl_shared = impl_->gpus[(size_t)(n_gpus - 1)];
        auto& gl = impl_->exec_ctx(n_gpus - 1, sl, is_prefill);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const bool do_mtp_update = nc_should_update_mtp(token_ids != nullptr, impl_->mtp.loaded, sl.skip_mtp_update);
        uint8_t* head_q8 = nc_should_prequant_head_q8(
                               chunk, is_last_chunk, token_ids != nullptr, impl_->mtp.loaded, sl.skip_mtp_update,
                               nc_qtype_is_kquant(gl_shared.head_vocab_active ? gl_shared.head_short.w_lo.qtype : gl_shared.output_w.qtype))
                           ? gl.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(gl.d_streams, gl_shared.d_readout_logit,
                             gl_shared.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (do_mtp_update) {
            if ((done > 0 || had_prev) && impl_->slot_mtp_pos_ref(sl) < opts_.max_ctx) {
                impl_->run_mtp_step(sl, gl_shared, gl, cfg_, token_ids[done], sl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, sl.stats);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->slot_mtp_pos_ref(sl));
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch(sl, gl_shared, gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, sl.stats);
                }
            }
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(sl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            sl.active_tokens.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            auto project_full_head_m1 = [&](const __nv_bfloat16* h_ptr, const uint8_t* hq8_in) {
                if (gl_shared.output_w_tail.raw != nullptr) {
                    const uint8_t* hq8 = hq8_in;
                    if (!hq8 && nc_qtype_is_kquant(gl_shared.output_w.qtype)) {
                        nc_quant_bf16_to_act_img(h_ptr, gl.d_act_q8, 1, cfg_.dim, gl.stream);
                        hq8 = gl.d_act_q8;
                    }
                    nc_linear_f32(gl.cublas, h_ptr, gl_shared.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, hq8, gl.d_act_q8, gl.fp8_deq_elems, cfg_.vocab_size);
                    nc_linear_f32(gl.cublas, h_ptr, gl_shared.output_w_tail, gl.d_logits + gl_shared.output_w_head_n, 1, gl.d_fp8_deq, gl.stream, hq8, gl.d_act_q8, gl.fp8_deq_elems, cfg_.vocab_size);
                } else {
                    nc_linear_f32(gl.cublas, h_ptr, gl_shared.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, hq8_in, gl.d_act_q8, gl.fp8_deq_elems);
                }
            };

            const uint8_t* hq8_1 = (chunk == 1) ? head_q8 : nullptr;
            bool shortlist_greedy_done = false;
            if (gl_shared.head_vocab_active && (need_full_logits || out_greedy_id != nullptr)) {
                if (!gl_shared.head_vocab_fallback) {
                    // Compact-only mode: always project shortlist; scatter -FLT_MAX outside subset if full logits needed.
                    nc_project_shortlist_head_f32(gl.cublas, last_h, gl_shared.head_short,
                                                  gl.d_short_logits, 1, gl.d_fp8_deq, gl.stream,
                                                  hq8_1, gl.d_act_q8, gl.fp8_deq_elems);
                    if (need_full_logits) {
                        nc_scatter_logits_f32(gl.d_short_logits, gl_shared.head_short.total_n,
                                              gl_shared.head_short.d_sub_to_id, gl.d_logits, cfg_.vocab_size, gl.stream);
                    } else if (out_greedy_id) {
                        nc_argmax_remap_f32(gl.d_short_logits, gl_shared.head_short.total_n,
                                            gl_shared.head_short.d_sub_to_id, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                        NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t),
                                                      cudaMemcpyDeviceToHost, gl.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                        sl.stats.head_vocab_hits++;
                        shortlist_greedy_done = true;
                    }
                } else if (!need_full_logits && out_greedy_id != nullptr) {
                    // Shortlist + fallback mode (greedy): project shortlist, check exact/margin trigger, fallback if needed.
                    if (gl_shared.head_vocab_exact) {
                        nc_bf16_row_norm_f32(last_h, cfg_.dim, gl.d_head_h_norm, gl.stream);
                    }
                    nc_project_shortlist_head_f32(gl.cublas, last_h, gl_shared.head_short,
                                                  gl.d_short_logits, 1, gl.d_fp8_deq, gl.stream,
                                                  hq8_1, gl.d_act_q8, gl.fp8_deq_elems);
                    nc_head_shortlist_trigger_f32(gl.d_short_logits, gl_shared.head_short.total_n,
                                                  gl_shared.head_short.d_sub_to_id,
                                                  gl_shared.head_vocab_exact ? gl.d_head_h_norm : nullptr,
                                                  gl_shared.head_short.tail_max_norm,
                                                  gl_shared.head_vocab_margin, gl_shared.head_vocab_exact,
                                                  gl.d_argmax_id, gl.d_argmax_val, gl.d_head_fb_flag,
                                                  gl.d_head_trig_val, gl.d_head_trig_id, gl.stream);
                    int32_t pred = 0, fb = 0;
                    NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(&fb, gl.d_head_fb_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    if (fb == 0) {
                        *out_greedy_id = pred;
                        sl.stats.head_vocab_hits++;
                    } else {
                        project_full_head_m1(last_h, hq8_1);
                        nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                        NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                        sl.stats.head_vocab_fallbacks++;
                    }
                    shortlist_greedy_done = true;
                } else {
                    project_full_head_m1(last_h, hq8_1);
                    sl.stats.head_vocab_fallbacks++;
                }
            } else if (need_full_logits || out_greedy_id != nullptr) {
                project_full_head_m1(last_h, hq8_1);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id && !shortlist_greedy_done) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!shortlist_greedy_done && (!sl.defer_final_sync || (num_slots_ > 1 && is_prefill))) {
                // Always sync shared prefill stream before releasing prefill_mu so per-slot decode streams see writes.
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
        PrefillProgressFn cb = nullptr;
        void* cb_user = nullptr;
        if (T > 1) {
            std::lock_guard<std::mutex> cblk(impl_->cb_mu);
            cb = sl.prefill_cb;
            cb_user = sl.prefill_cb_user;
        }
        if (cb && T > 1) {
            if (!is_last_chunk) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            const double c_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_chunk_0).count();
            cb(chunk, c_ms, cb_user);
        }
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_greedy_slot(active_slot_, last_token, depth, out_tokens, err);
}

bool NcEngine::step_mtp_greedy_slot(int slot_id, int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(slot_id, last_token, depth, nullptr, nullptr, out_tokens, err);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_sample_slot(active_slot_, last_token, depth, sp, rng, out_tokens, err);
}

bool NcEngine::step_mtp_sample_slot(int slot_id, int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                                    std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(slot_id, last_token, depth, &sp, &rng, out_tokens, err);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int slot_id, int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err) {
    if (!validate_slot_id(slot_id, err)) return false;
    auto& sl = impl_->slot_ref(slot_id);
    struct PublicSyncGuard {
        NcEngine* self;
        int sid;
        ~PublicSyncGuard() { self->sync_public_from_slot(sid); }
    } sync_guard{this, slot_id};
    out_tokens.clear();
    depth = std::min(depth, std::min(5, std::max(0, opts_.max_ctx - sl.cur_pos - 1))); // history holds up to 1 + 5 = 6 positions
    const bool have_lookup = (sl.suffix_drafter && opts_.lookup_min_match > 0 &&
                              nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(sl.mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++sl.mtp_cooldown >= 16) {
                sl.mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens_slot(slot_id, &last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens_slot(slot_id, &last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    const int last_gi = (int)impl_->gpus.size() - 1;
    auto& gl_shared = impl_->gpus[(size_t)last_gi];
    auto& gl = impl_->exec_ctx(last_gi, sl, /*is_prefill=*/false);
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = sl.cur_pos;
    const int saved_mtp_pos = impl_->slot_mtp_pos_ref(sl);

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(sl, sl.active_tokens, last_token);
        const int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5);
        int32_t lbuf[5] = {};
        const int ln = sl.suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens_slot(slot_id, &last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens_slot(slot_id, &last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(sl.cur_pos, impl_->slot_mtp_pos_ref(sl)) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, sl.stats, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = sl.d_saved_last_h;

        // When --mtp-draft-vocab is provided, project the gathered shortlist rows and remap back to canonical IDs.
        // Otherwise keep the existing Tekken v15 contiguous prefix heuristic (0..33791).
        static const int env_draft_v = []() {
            const char* e = std::getenv("STRATA_NC_DRAFT_VOCAB");
            return e ? std::atoi(e) : 33792;
        }();
        const bool use_draft_short = gl_shared.draft_short.valid();
        NcLinearWeight draft_out_w = gl_shared.output_w;
        if (!use_draft_short && env_draft_v > 0 && env_draft_v < draft_out_w.N && cfg_.vocab_size >= 131072) {
            draft_out_w.N = env_draft_v;
        }
        for (int d = 0; d < req_depth; ++d) {
            if (impl_->slot_mtp_pos_ref(sl) >= opts_.max_ctx) break;
            impl_->run_mtp_step(sl, gl_shared, gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, sl.stats, d > 0);
            cur_h = gl.d_final_h;
            if (use_draft_short) {
                nc_project_shortlist_head_f32(gl.cublas, gl.d_final_h, gl_shared.draft_short,
                                              gl.d_short_logits, 1, gl.d_fp8_deq, gl.stream,
                                              nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                nc_argmax_remap_f32(gl.d_short_logits, gl_shared.draft_short.total_n, gl_shared.draft_short.d_sub_to_id,
                                    gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            } else if (gl_shared.head_vocab_active && !gl_shared.head_vocab_fallback) {
                nc_project_shortlist_head_f32(gl.cublas, gl.d_final_h, gl_shared.head_short,
                                              gl.d_short_logits, 1, gl.d_fp8_deq, gl.stream,
                                              nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                nc_argmax_remap_f32(gl.d_short_logits, gl_shared.head_short.total_n, gl_shared.head_short.d_sub_to_id,
                                    gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            } else {
                nc_linear_f32(gl.cublas, gl.d_final_h, draft_out_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                nc_argmax_f32(gl.d_logits, draft_out_w.N, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            }
            int pred = 0;
            cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, sl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    sl.skip_mtp_update = true;
    sl.record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    sl.defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens_slot(slot_id, verify_in.data(), Vlen, false, nullptr, nullptr, err);
    sl.defer_final_sync = false;
    sl.record_gdp_hist = false;
    sl.skip_mtp_update = false;
    if (!ok) return false;

    // 3. Exact verification over all Vlen<=6 verify positions in ONE batched head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    auto project_verify_full_rows = [&](int rows) {
        const uint8_t* v_head_q8 = (rows <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl_shared.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        if (gl_shared.output_w_tail.raw != nullptr) {
            nc_linear_f32(gl.cublas, gl.d_final_h, gl_shared.output_w, gl.d_logits, rows, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems, cfg_.vocab_size);
            nc_linear_f32(gl.cublas, gl.d_final_h, gl_shared.output_w_tail, gl.d_logits + gl_shared.output_w_head_n, rows, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems, cfg_.vocab_size);
        } else {
            nc_linear_f32(gl.cublas, gl.d_final_h, gl_shared.output_w, gl.d_logits, rows, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
        }
    };
    const uint8_t* v_short_q8 = (Vlen <= 6 && impl_->is_gguf && gl_shared.head_vocab_active &&
                                 nc_qtype_is_kquant(gl_shared.head_short.w_lo.qtype)) ? gl.d_act_q8 : nullptr;
    int accepted = 0;
    if (!sp) {
        std::vector<int> target_ids((size_t)Vlen);
        if (gl_shared.head_vocab_active) {
            if (gl_shared.head_vocab_fallback && gl_shared.head_vocab_exact) {
                for (int i = 0; i < Vlen; ++i) {
                    nc_bf16_row_norm_f32(gl.d_final_h + (size_t)i * H, H, gl.d_head_h_norm + i, gl.stream);
                }
            }
            nc_project_shortlist_head_f32(gl.cublas, gl.d_final_h, gl_shared.head_short,
                                          gl.d_short_logits, Vlen, gl.d_fp8_deq, gl.stream,
                                          v_short_q8, gl.d_act_q8, gl.fp8_deq_elems);
            if (!gl_shared.head_vocab_fallback) {
                for (int i = 0; i < Vlen; ++i) {
                    nc_argmax_remap_f32(gl.d_short_logits + (size_t)i * gl_shared.head_short.total_n,
                                        gl_shared.head_short.total_n, gl_shared.head_short.d_sub_to_id,
                                        gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                sl.stats.head_vocab_hits += (uint64_t)Vlen;
            } else {
                for (int i = 0; i < Vlen; ++i) {
                    nc_head_shortlist_trigger_f32(gl.d_short_logits + (size_t)i * gl_shared.head_short.total_n,
                                                  gl_shared.head_short.total_n, gl_shared.head_short.d_sub_to_id,
                                                  gl_shared.head_vocab_exact ? (gl.d_head_h_norm + i) : nullptr,
                                                  gl_shared.head_short.tail_max_norm,
                                                  gl_shared.head_vocab_margin, gl_shared.head_vocab_exact,
                                                  gl.d_argmax_id + i, gl.d_argmax_val + i, gl.d_head_fb_flag + i,
                                                  gl.d_head_trig_val, gl.d_head_trig_id, gl.stream);
                }
                std::vector<int32_t> fb_flags((size_t)Vlen, 0);
                NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(fb_flags.data(), gl.d_head_fb_flag, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                for (int i = 0; i < Vlen; ++i) {
                    if (fb_flags[(size_t)i] == 0) {
                        sl.stats.head_vocab_hits++;
                    } else {
                        const __nv_bfloat16* row_h = gl.d_final_h + (size_t)i * H;
                        if (gl_shared.output_w_tail.raw != nullptr) {
                            const uint8_t* hq8 = nullptr;
                            if (nc_qtype_is_kquant(gl_shared.output_w.qtype)) {
                                nc_quant_bf16_to_act_img(row_h, gl.d_act_q8, 1, H, gl.stream);
                                hq8 = gl.d_act_q8;
                            }
                            nc_linear_f32(gl.cublas, row_h, gl_shared.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, hq8, gl.d_act_q8, gl.fp8_deq_elems, cfg_.vocab_size);
                            nc_linear_f32(gl.cublas, row_h, gl_shared.output_w_tail, gl.d_logits + gl_shared.output_w_head_n, 1, gl.d_fp8_deq, gl.stream, hq8, gl.d_act_q8, gl.fp8_deq_elems, cfg_.vocab_size);
                        } else {
                            nc_linear_f32(gl.cublas, row_h, gl_shared.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                        }
                        nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                        NC_CUDA_CHECK(cudaMemcpyAsync(&target_ids[(size_t)i], gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                        sl.stats.head_vocab_fallbacks++;
                    }
                }
            }
        } else {
            project_verify_full_rows(Vlen);
            for (int i = 0; i < Vlen; ++i) {
                nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                              gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
            }
            // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
            NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        }

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        if (gl_shared.head_vocab_active && !gl_shared.head_vocab_fallback) {
            nc_project_shortlist_head_f32(gl.cublas, gl.d_final_h, gl_shared.head_short,
                                          gl.d_short_logits, Vlen, gl.d_fp8_deq, gl.stream,
                                          v_short_q8, gl.d_act_q8, gl.fp8_deq_elems);
            for (int i = 0; i < Vlen; ++i) {
                nc_scatter_logits_f32(gl.d_short_logits + (size_t)i * gl_shared.head_short.total_n,
                                      gl_shared.head_short.total_n, gl_shared.head_short.d_sub_to_id,
                                      gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size, gl.stream);
            }
            sl.stats.head_vocab_hits += (uint64_t)Vlen;
        } else {
            project_verify_full_rows(Vlen);
            if (gl_shared.head_vocab_active) sl.stats.head_vocab_fallbacks += (uint64_t)Vlen;
        }
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        constexpr int MAX_CAND = 1024;
        std::string copy_err;
        auto build_dist_gpu = [&](int i, NcSamplingDist& d) -> bool {
            const float* d_row = gl.d_logits + (size_t)i * V;
            if (sp->temp > 0.0f && sp->min_p > 0.0f && sp->min_p < 1.0f) {
                nc_filter_logits_f32(d_row, V, sp->temp, sp->min_p,
                                     gl.d_argmax_val, gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
                int32_t cnt = 0;
                float max_l = 0.0f;
                cudaError_t ce = cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
                if (ce == cudaSuccess) ce = cudaMemcpyAsync(&max_l, gl.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
                if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return false; }
                if (cnt > 0 && cnt <= MAX_CAND) {
                    float cvals[MAX_CAND];
                    int32_t cids[MAX_CAND];
                    ce = cudaMemcpyAsync(cvals, gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
                    if (ce == cudaSuccess) ce = cudaMemcpyAsync(cids, gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
                    if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return false; }
                    nc_sampling_dist_from_cands(cvals, cids, cnt, max_l, *sp, d);
                    return true;
                }
            }
            std::vector<float>& row = sl.h_spec_logits;
            row.resize((size_t)V);
            cudaError_t ce = cudaMemcpyAsync(row.data(), d_row, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return false; }
            nc_sampling_dist(row.data(), V, *sp, d);
            return true;
        };
        NcSamplingDist d_dist;
        accepted = 0;
        bool all_ok = true;
        for (size_t di = 0; di < draft_ids.size(); ++di) {
            if (!build_dist_gpu((int)di, d_dist)) {
                err = "MTP speculative sampling: GPU filter/copy failed: " + copy_err;
                return false;
            }
            bool ok_tok = false;
            out_tokens.push_back(nc_spec_accept_or_resample(d_dist, draft_ids[di], *rng, ok_tok));
            if (!ok_tok) { all_ok = false; break; }
            ++accepted;
        }
        if (all_ok) {
            if (!build_dist_gpu((int)draft_ids.size(), d_dist)) {
                err = "MTP speculative sampling: bonus GPU filter/copy failed: " + copy_err;
                return false;
            }
            out_tokens.push_back(nc_sample_dist(d_dist, *rng));
        }
    }

    if (used_lookup) {
        sl.suffix_drafter->observe((int)draft_ids.size(), accepted);
        sl.stats.lookup_drafted += (uint64_t)draft_ids.size();
        sl.stats.lookup_accepted += (uint64_t)accepted;
        sl.stats.lookup_steps += 1;
    } else {
        sl.stats.mtp_drafted += (uint64_t)draft_ids.size();
        sl.stats.mtp_accepted += (uint64_t)accepted;
        sl.stats.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            sl.mtp_accept_ema = 0.80 * sl.mtp_accept_ema + 0.20 * step_acc;
            if (sl.mtp_accept_ema >= 0.65) {
                sl.mtp_eff_depth = depth;
            } else if (sl.mtp_accept_ema >= 0.45) {
                sl.mtp_eff_depth = std::min(depth, 2);
            } else if (sl.mtp_accept_ema >= 0.25) {
                sl.mtp_eff_depth = 1;
            } else {
                sl.mtp_eff_depth = (sl.stats.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->exec_ctx(gi, sl, /*is_prefill=*/false);
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (sl.d_rb_desc[(size_t)gi] == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = sl.gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                sl.d_rb_desc[(size_t)gi] = d_tmp;                    // published only once complete
                sl.n_rb_desc[(size_t)gi] = (int)descs.size();
                sl.rb_max_bytes[(size_t)gi] = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(sl.d_rb_desc[(size_t)gi], sl.n_rb_desc[(size_t)gi], accepted, sl.rb_max_bytes[(size_t)gi], g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        sl.cur_pos = saved_pos + accepted + 1;
        sl.active_tokens.resize((size_t)sl.cur_pos);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (impl_->slot_mtp_pos_ref(sl) < opts_.max_ctx) {
                    impl_->run_mtp_step(sl, gl_shared, gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, sl.stats);
                }
                if (accepted > 0 && impl_->slot_mtp_pos_ref(sl) < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - impl_->slot_mtp_pos_ref(sl));
                    impl_->run_mtp_batch(sl, gl_shared, gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, sl.stats);
                }
            } else {
                impl_->slot_mtp_pos_ref(sl) = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(sl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (impl_->slot_mtp_pos_ref(sl) < opts_.max_ctx) {
                impl_->run_mtp_step(sl, gl_shared, gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, sl.stats);
            }
            if (accepted > 0 && impl_->slot_mtp_pos_ref(sl) < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - impl_->slot_mtp_pos_ref(sl));
                impl_->run_mtp_batch(sl, gl_shared, gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, sl.stats);
            }
        } else {
            impl_->slot_mtp_pos_ref(sl) = saved_mtp_pos + accepted;
            if (impl_->slot_mtp_pos_ref(sl) < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(sl, gl_shared, gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    gl.d_mtp_x, false, 0, sl.stats);
            }
        }
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk
