#pragma once

#include <cstddef>

namespace strata::kernels {

/// Grouped src1-sharing launch descriptor for 2 or 3 registered packed Q8_0 matrices
/// (e.g. gate/up, k/v, or Q/K/V including unequal n_out for GQA) sharing the identical x_q8_1 input.
struct MmvqPackedGroup {
    const void* w[3];
    float* y[3];
    int n_out[3];
    int count;
};

/// Shared production eligibility guard for grouped packed Q8_0 MMVQ dispatch.
/// Allows ncols == 1 regardless of multi_exact so T=1 decode hits the grouped path;
/// requires multi_exact only for ncols > 1.
inline bool q8_packed_group_eligible(const MmvqPackedGroup& group, int n_in, int ncols,
                                     bool multi_exact, bool has_x, bool has_stream) {
    if (group.count != 2 && group.count != 3) return false;
    if (ncols < 1 || ncols > 8) return false;
    if (ncols > 1 && !multi_exact) return false;
    if (n_in <= 0 || n_in % 32 != 0) return false;
    if (!has_x || !has_stream) return false;
    for (int m = 0; m < group.count; ++m) {
        if (!group.w[m] || !group.y[m] || group.n_out[m] <= 0) return false;
    }
    return true;
}

inline int q8_packed_group_max_n_out(const MmvqPackedGroup& group) {
    int max_n_out = 0;
    for (int m = 0; m < group.count; ++m) {
        if (group.n_out[m] > max_n_out) max_n_out = group.n_out[m];
    }
    return max_n_out;
}

struct Q8PackedGroupTilePlan {
    int grid;
    int row_step;
    bool persist;
};

inline Q8PackedGroupTilePlan q8_packed_group_grid(int max_n_out, int persist_max_in, int persist_grid, int n_in) {
    const bool persist = n_in <= persist_max_in;
    const int grid = persist ? (max_n_out < persist_grid ? max_n_out : persist_grid) : max_n_out;
    return Q8PackedGroupTilePlan{grid, persist ? grid : max_n_out, persist};
}

inline bool q8_packed_group_row_in_bounds(int row, int n_out) {
    return row >= 0 && row < n_out;
}

inline std::size_t q8_packed_group_output_offset(int col, int n_out, int row) {
    return static_cast<std::size_t>(col) * static_cast<std::size_t>(n_out) + static_cast<std::size_t>(row);
}

inline std::size_t q8_packed_group_x_offset(int col, int nb, int kbx) {
    return static_cast<std::size_t>(col) * static_cast<std::size_t>(nb) + static_cast<std::size_t>(kbx);
}

}  // namespace strata::kernels
