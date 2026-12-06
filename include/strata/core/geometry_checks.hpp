#pragma once

#include "strata/core/geometry.hpp"

namespace strata::core::geometry_checks {

inline constexpr const ModelGeometry& g = kCompiledGeometry;

static_assert(g.ssm_state_size == 128, "geometry: ssm.state_size must be 128");
static_assert(g.ssm_k_heads == 16, "geometry: ssm.group_count must be 16");
static_assert(g.ssm_d_conv == 4, "geometry: ssm.conv_kernel must be 4");
static_assert(g.head_dim == 256, "geometry: attention.key_length must be 256");
static_assert(g.n_rot == 64, "geometry: rope.dimension_count must be 64");
static_assert(g.qsa_interval == 4, "geometry: full_attention_interval must be 4");
static_assert(g.hc == 4, "geometry: hyper_connection.count must be 4");
static_assert(g.idx_q_heads == 4 && g.idx_key_dim == 128, "geometry: indexer must be 4 heads x 128");
static_assert(g.idx_block == 4, "geometry: indexer pooling block must be 4");

static_assert(g.n_embd % 256 == 0 && g.n_embd >= 1024 && g.n_embd <= 4096, "geometry: n_embd % 256 == 0 in 1024..4096");
static_assert(g.n_ff % 64 == 0 && g.n_ff >= 256 && g.n_ff <= 1100, "geometry: n_ff % 64 == 0 in 256..1100");
static_assert(g.n_ff_shexp == g.n_ff, "geometry: n_ff_shexp == n_ff");
static_assert(g.hc_lr % 64 == 0 && g.hc_lr / 8 >= 32 && g.hc_lr / 8 <= 64 && g.hc_lr % 8 == 0,
              "geometry: hc_lr % 64 == 0 with 32 <= hc_lr/8 <= 64");
static_assert(g.n_head_kv >= 1 && g.n_head % g.n_head_kv == 0 && g.n_head / g.n_head_kv <= 16,
              "geometry: n_head / n_head_kv <= 16");
static_assert(g.ssm_v_heads % g.ssm_k_heads == 0 && g.ssm_v_heads / g.ssm_k_heads >= 1 && g.ssm_v_heads / g.ssm_k_heads <= 4,
              "geometry: ssm_v_heads / ssm_k_heads in 1..4");
static_assert(g.n_expert % 32 == 0 && g.n_expert >= 32 && g.n_expert <= 512, "geometry: n_expert % 32 == 0");
static_assert(g.n_expert_used >= 1 && g.n_expert_used <= 16 && g.n_expert_used <= g.n_expert, "geometry: top-k in 1..16");
static_assert(g.n_layers % g.qsa_interval == 0 && g.n_layers >= g.qsa_interval, "geometry: n_layers % qsa_interval == 0");
static_assert(g.ssm_conv_channels == 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads,
              "geometry: ssm_conv_channels mismatch");
static_assert(g.ssm_value_dim == g.ssm_state_size * g.ssm_v_heads, "geometry: ssm_value_dim mismatch");

}  // namespace strata::core::geometry_checks
