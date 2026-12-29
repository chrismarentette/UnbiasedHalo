// include/strata/core/defer_commit_policy.hpp - Pure policy helper for STRATA_DEFER_COMMIT default selection.
#pragma once

namespace strata::core {

/// Resolve whether deferred commit is enabled.
/// - Explicit env override "0" -> false, "1" -> true (always honored regardless of loop state).
/// - When env_val is unset / null / empty (or neither '0' nor '1'), defaults to false when
///   loop_active is true (`loop_adapter().loaded()`) and true otherwise.
inline bool resolve_defer_commit_enabled(const char* env_val, bool loop_active) noexcept {
    if (env_val != nullptr) {
        if (env_val[0] == '0') return false;
        if (env_val[0] == '1') return true;
    }
    return !loop_active;
}

}  // namespace strata::core
