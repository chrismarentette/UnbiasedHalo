// UnbiasedStrata: canonical --serve wire-protocol formatter & validator (header-only).
//
// Single source of truth for the line protocol spoken by every engine (`strata`, `strata-ik2`,
// `strata-dsv41`, `strata-hy4`, `strata-poly`) and parsed by `frontend/engine.hpp`:
//
//   READY <max_context> [stop]
//   INFO <key=value ...>
//   RESUME <n> / REUSED <n>
//   PP <done> <total> <ms> <tok_s> [<reused>]
//   T <tok>
//   BT <slot> <tok>
//   DONE <made> <prompt> <prompt_ms> <decode_ms> <finish> <d_acc> <d_off> <reused> [<verify_steps>]
//   BDONE <slot> <made> <finish> <decode_ms> <d_acc> <d_off> <verify_steps>
//   BADM <slot> <0|1>
//   ERR <msg>
//
// All formatters write into a fixed stack `Line` (zero heap allocation on hot paths) with `snprintf`
// bounded buffers. `ERR`/`INFO` payloads have embedded CR/LF replaced so an engine error message can
// never forge a second protocol line. `parse_batch_arg` strictly parses `--batch N`; `BgenErrorGuard`
// encodes the P0-1 invariant: a BGEN admission error emits ERR only, never a trailing DONE or BADM 0.
#pragma once

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>

namespace strata::serve_proto {

// Fixed-capacity protocol line. Enough for any line the engines emit; longer payloads truncate
// cleanly at a NUL boundary rather than allocating.
struct Line {
    static constexpr std::size_t kCap = 512;
    char buf[kCap] = {0};
    std::size_t len = 0;

    const char * c_str() const { return buf; }
    const char * data() const { return buf; }
    std::size_t size() const { return len; }
    bool empty() const { return len == 0; }
    std::string_view view() const { return std::string_view(buf, len); }
    std::string str() const { return std::string(buf, len); }
    operator std::string() const { return str(); }
};

namespace detail {

inline void finalize_line(Line & out, int n) {
    if (n <= 0) {
        out.buf[0] = '\0';
        out.len = 0;
        return;
    }
    const std::size_t written = static_cast<std::size_t>(n);
    out.len = written >= Line::kCap ? Line::kCap - 1 : written;
    out.buf[out.len] = '\0';
}

// Copies `src` into `dst` bounded, replacing CR/LF with spaces so a payload can never forge a
// protocol line. Keep the negative control branch deliberately unsanitized.
inline void copy_sanitized(char * dst, std::size_t cap, const char * src) {
    if (cap == 0) {
        return;
    }
    if (src == nullptr) {
        dst[0] = '\0';
        return;
    }
    std::size_t i = 0;
#ifdef STRATA_NEGCTL_PROTO_NEWLINE_INJECT
    for (; src[i] != '\0' && i + 1 < cap; ++i) {
        dst[i] = src[i];   // NEGCTL: embedded newlines pass through unsanitized
    }
#else
    for (; src[i] != '\0' && i + 1 < cap; ++i) {
        const char c = src[i];
        dst[i] = (c == '\n' || c == '\r') ? ' ' : c;
    }
#endif
    dst[i] = '\0';
}

inline const char * safe_finish(const char * finish) {
    return (finish != nullptr && finish[0] != '\0') ? finish : "stop";
}

}  // namespace detail

// READY <max_context> [stop]
inline Line format_ready(long long max_context, bool can_stop = false) {
    Line out;
    if (can_stop) {
        detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "READY %lld stop", max_context));
    } else {
        detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "READY %lld", max_context));
    }
    return out;
}

// INFO <key=value ...>
inline Line format_info(const char * kv_text) {
    Line out;
    char safe[Line::kCap];
    detail::copy_sanitized(safe, sizeof safe, kv_text);
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "INFO %s", safe));
    return out;
}

// RESUME <n>
inline Line format_resume(long long n) {
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "RESUME %lld", n));
    return out;
}

// PP <done> <total> <ms> <tok_s>
inline Line format_pp(long long done, long long total, double ms, double tok_s) {
    Line out;
    detail::finalize_line(out,
                          std::snprintf(out.buf, Line::kCap, "PP %lld %lld %.1f %.1f", done, total, ms, tok_s));
    return out;
}

// PP <done> <total> <ms> <tok_s> <reused>
inline Line format_pp(long long done, long long total, double ms, double tok_s, long long reused) {
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "PP %lld %lld %.1f %.1f %lld", done, total, ms,
                                              tok_s, reused));
    return out;
}

// T <tok>
inline Line format_token(std::int32_t token) {
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "T %d", static_cast<int>(token)));
    return out;
}

// DONE <made> <prompt> <prompt_ms> <decode_ms> <finish> <d_acc> <d_off> <reused>  (8-field legacy)
inline Line format_done(long long made, long long prompt, double prompt_ms, double decode_ms, const char * finish,
                        long long d_acc, long long d_off, long long reused) {
#ifdef STRATA_NEGCTL_PROTO_SWAP_DRAFT
    std::swap(d_acc, d_off);   // NEGCTL: draft counters cross places
#endif
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "DONE %lld %lld %.1f %.1f %s %lld %lld %lld", made,
                                              prompt, prompt_ms, decode_ms, detail::safe_finish(finish), d_acc, d_off,
                                              reused));
    return out;
}

// DONE <made> <prompt> <prompt_ms> <decode_ms> <finish> <d_acc> <d_off> <reused> <verify_steps>  (9-field, hy4 c78201)
inline Line format_done(long long made, long long prompt, double prompt_ms, double decode_ms, const char * finish,
                        long long d_acc, long long d_off, long long reused, long long verify_steps) {
#ifdef STRATA_NEGCTL_PROTO_SWAP_DRAFT
    std::swap(d_acc, d_off);   // NEGCTL: draft counters cross places
#endif
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap,
                                              "DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld", made, prompt, prompt_ms,
                                              decode_ms, detail::safe_finish(finish), d_acc, d_off, reused,
                                              verify_steps));
    return out;
}

// BT <slot> <tok>
inline Line format_btoken(int slot, std::int32_t token) {
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "BT %d %d", slot, static_cast<int>(token)));
    return out;
}

// BDONE <slot> <made> <finish> <decode_ms> <d_acc> <d_off> <verify_steps>
inline Line format_bdone(int slot, long long made, const char * finish, double decode_ms, long long d_acc,
                         long long d_off, long long verify_steps) {
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "BDONE %d %lld %s %.1f %lld %lld %lld", slot, made,
                                              detail::safe_finish(finish), decode_ms, d_acc, d_off, verify_steps));
    return out;
}

// BADM <slot> <0|1>
inline Line format_badm(int slot, bool ok) {
    Line out;
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "BADM %d %d", slot, ok ? 1 : 0));
    return out;
}

// ERR <msg> (CR/LF sanitized)
inline Line format_err(const char * msg) {
    Line out;
    char safe[Line::kCap];
    detail::copy_sanitized(safe, sizeof safe, msg);
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "ERR %s", safe));
    return out;
}

// ERR BGEN: <msg> (CR/LF sanitized) - the admission-error shape dsv41 emits.
inline Line format_bgen_err(const char * msg) {
    Line out;
    char safe[Line::kCap];
    detail::copy_sanitized(safe, sizeof safe, msg);
    detail::finalize_line(out, std::snprintf(out.buf, Line::kCap, "ERR BGEN: %s", safe));
    return out;
}

// Strict `--batch N` parser: N in [1, max_slots], no sign/whitespace/trailing garbage.
// Returns true and writes `out` on success; false leaves `out` untouched.
inline bool parse_batch_arg(const char * arg, int max_slots, int & out) {
    if (arg == nullptr || arg[0] == '\0' || max_slots < 1) {
        return false;
    }
    if (std::isspace(static_cast<unsigned char>(arg[0])) || arg[0] == '+') {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long v = std::strtol(arg, &end, 10);
#ifdef STRATA_NEGCTL_PROTO_LOOSE_BATCH
    if (end == arg) {
        return false;
    }
    if (v <= 0 || v > max_slots) {
        return false;
    }
#else
    if (end == arg || *end != '\0') {
        return false;
    }
    if (errno == ERANGE || v <= 0 || v > max_slots) {
        return false;
    }
#endif
    out = static_cast<int>(v);
    return true;
}

struct LineEmission {
    bool ok = false;
    Line line{};
};

// Protocol invariant guard for BGEN admission (card 652464 P0-1):
// once a BGEN admission error has been emitted, the request must produce ERR ONLY - never a
// trailing DONE or BADM 0. The latch clears on begin_request() for the next request.
class BgenErrorGuard {
public:
    void begin_request() { admission_failed_ = false; }
    bool admission_failed() const { return admission_failed_; }

    // Emits ERR and latches the guard so no terminal line can follow.
    Line fail_admission(const char * msg) {
        admission_failed_ = true;
        return format_bgen_err(msg);
    }

    LineEmission emit_done(const Line & line) const {
#ifdef STRATA_NEGCTL_PROTO_TRAILING_BADM
        return {true, line};   // NEGCTL: terminal lines leak after an admission error
#else
        if (admission_failed_) {
            return {};
        }
        return {true, line};
#endif
    }

    LineEmission emit_badm(int slot, bool ok) const {
#ifdef STRATA_NEGCTL_PROTO_TRAILING_BADM
        (void) admission_failed_;
        return {true, format_badm(slot, ok)};   // NEGCTL: trailing BADM 0 after ERR
#else
        if (admission_failed_) {
            return {};
        }
        return {true, format_badm(slot, ok)};
#endif
    }

private:
    bool admission_failed_ = false;
};

}  // namespace strata::serve_proto
