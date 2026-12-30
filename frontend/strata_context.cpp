// UnbiasedStrata: the server context with a Strata engine behind it. See strata_context.hpp.
//
// Where a function here mirrors one in llama.cpp's tools/server/server-context.cpp it says so; those are the places
// to look when the submodule pin moves.

#include "strata_context.hpp"
#include <cstdlib>
#include "engine.hpp"
#include "gguf_vocab.hpp"
#include "hy4_vocab.hpp"
#include "hy4_images.hpp"
#include "inkling.hpp"
#include "literals.hpp"
#include "request_guards.hpp"
#include "utf16_sanitize.hpp"
#include "picture_cache.hpp"
#include "vision_markers.hpp"

#include "server-common.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-stream.h"

#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "reasoning-budget.h"
#include "llama.h"
#include "log.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <map>
#include <set>
#include <sstream>
#include <chrono>
#include <thread>
#ifndef _WIN32
#include <fcntl.h>
#endif
#include <unistd.h>

using strata_frontend::Engine;
using strata_frontend::EngineLine;

namespace {

// Hy4's template accepts three effort strings (Strata terminal/serve/hy4_dialect.py).
std::string hy4_effort(const std::string & effort) {
    if (effort == "none" || effort == "no_think" || effort == "off" || effort == "disabled" || effort == "false") return "no_think";
    if (effort == "max" || effort == "xhigh" || effort == "maximum") return "max";
    return "high";
}

// Qwen4 Jinja accepts only ('xhigh', 'high', 'low', 'off').
std::string qwen4_effort(const std::string & effort) {
    if (effort == "none" || effort == "no_think" || effort == "off" || effort == "disabled" || effort == "false") return "off";
    if (effort == "minimal" || effort == "low") return "low";
    if (effort == "max" || effort == "xhigh" || effort == "maximum") return "xhigh";
    return "high";
}

// how long update_slots() waits for an engine line before returning to the queue (which then sees cancels)
constexpr int ENGINE_POLL_MS = 20;

// the engine keeps this many context slots back; a prompt plus max_new may not reach the context (UnbiasedStrata 1,
// REGINA-112: every request without max_tokens got a 500 until the front end counted it)
constexpr int ENGINE_CONTEXT_RESERVE = 8;

// mirrors server_slot in server-context.cpp, for the one slot the engine is
struct Slot {
    std::unique_ptr<server_task> task;

    bool started    = false; // GEN written
    bool cancelled  = false; // the client went away: STOP sent, output is drained, no final result
    bool stop_sent  = false; // STOP sent for our own reason (stop string, limit); the final result is still sent

    std::string  generated_text;
    llama_tokens generated_tokens;
    size_t       n_sent_text = 0;

    server_slot_stats stats;
    stop_type   stop = STOP_TYPE_NONE;
    std::string stopping_word;
    bool        has_new_line = false;
    bool        truncated    = false;
    bool        has_next_token = true;

    int32_t n_predict = -1;
    int     bslot     = -1;    // >= 0 when this Slot belongs to multislot BGEN/BT/BDONE/BADM/BSTOP
    bool    admit_done = false; // BGEN: DONE arrived; awaiting BADM <slot> <0|1>
    std::string admit_finish;   // BGEN: finish string from DONE
    bool    batch_has_verify_steps = false; // BDONE carried field 7 (verify_steps)
    uint64_t batch_verify_steps    = 0;     // real per-slot batch verify/decode steps
    std::string head_vocab; // auto|subset|full, for head_vocab= on the GEN line (frontend-only)
    int loop_passes = 0;    // 0 = engine default, 1..3 = loop_passes= on the GEN line

    std::string images_path; // the request's picture rows for GENI (step 8); unlinked when the slot is released
    std::vector<uint64_t> image_keys; // one per picture, for img_keys= on the GENI line (0: none)
    std::vector<std::string> hy4_image_paths; // Hy4: temp files passed as GEN image=<path>; unlinked on release

    bool active() const { return task != nullptr; }

    void release() {
        if (!images_path.empty()) {
            ::unlink(images_path.c_str());
        }
        for (const auto & p : hy4_image_paths) {
            ::unlink(p.c_str());
        }
        *this = Slot{};
    }

    bool has_budget() const {
        return n_predict < 0 || (int32_t) stats.n_gen < n_predict;
    }

    // mirrors server_slot::find_stopping_strings
    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) const {
        size_t stop_pos = std::string::npos;
        for (const std::string & word : task->params.antiprompt) {
            size_t pos;
            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;
                pos = text.find(word, from_pos);
            } else {
                pos = string_find_partial_stop(text, word);
            }
            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    const_cast<Slot *>(this)->stop          = STOP_TYPE_WORD;
                    const_cast<Slot *>(this)->stopping_word = word;
                    const_cast<Slot *>(this)->has_next_token = false;
                }
                stop_pos = pos;
            }
        }
        return stop_pos;
    }
};

// mirrors server_res_generator in server-context.cpp
struct res_generator : server_res_spipe {
    server_response_reader rd;
    res_generator(server_queue & queue_tasks, server_response & queue_results)
            : rd(queue_tasks, queue_results, /* polling_interval_seconds */ 1) {}
    void ok(const json & response_data) {
        status = 200;
        data   = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data   = safe_json_to_str({{ "error", error_data }});
    }
};

// mirrors ex_wrapper in server.cpp: a handler never throws; an exception becomes an error response
server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            error   = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            error   = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error   = ERROR_TYPE_SERVER;
            message = "unknown error";
        }
        auto res    = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data   = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

std::string file_stem(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = name.rfind(".gguf");
    if (dot != std::string::npos) {
        name.erase(dot);
    }
    return name;
}

// Hy4 engine GEN image=<path> keys are space-separated and percent-decoded (hy4_serve.hip.h pct_decode).
std::string pct_encode_hy4_path(const std::string & s) {
    static const char hex[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
            out.push_back((char) c);
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        }
    }
    return out;
}

// Unlinks Hy4 picture temp files unless ownership was moved elsewhere (post failure/exception path).
struct Hy4TempGuard {
    std::vector<std::string> paths;
    bool armed = false;
    ~Hy4TempGuard() {
        if (!armed) return;
        for (const auto & p : paths) ::unlink(p.c_str());
    }
};

} // namespace

struct strata_context_impl {
    common_params params;

    llama_model *       model = nullptr;
    const llama_vocab * vocab = nullptr;

    // images (PLAN.md step 8): the model's vision encoder and projector (--mmproj) run in this process on the CPU
    // through llama.cpp's mtmd, as upstream's strata-vision did in a child; the rows go to the engine in a file named
    // by a GENI request. Without --mmproj mctx stays null and image_url parts are refused by
    // oaicompat_chat_params_parse with llama.cpp's own message.
    mtmd_context *        mctx = nullptr;
    mtmd_helper_init_opt  init_opt{};
    int32_t               vision_width = 0;  // the projector's output width, checked against the model's embedding
    int32_t               image_pad_id = -1; // the token whose runs in the ids the engine replaces with picture rows
    int32_t               vision_before_id = -1; // Gemma 4: <|image> before a picture's rows (mtmd already emits it)
    int32_t               vision_after_id = -1;  // Gemma 4: <image|> after a picture's rows
    bool                  p_mmproj_gpu = false;
    strata_frontend::PictureCache pictures; // encoded rows per picture (--picture-cache N; 64 pictures, 1 GiB)

    // the texts of the vocabulary's control tokens and marker-like added tokens: inside a message they are text
    // (literals.hpp, USTRAT-14)
    strata_frontend::Literals literals;

    bool                         inkling_chat = false;
    bool                         gemma4_chat = false;
    bool                  deepseek41_chat = false; // DeepSeek-V4.1: media_marker passthrough in the template
    bool                         qwen4_chat = false;
    server_chat_params           chat_params;
    std::map<std::string, bool>  chat_caps;
    std::mutex head_vocab_mtx;
    std::map<size_t, std::string> head_vocab_by_id; // task id -> auto|subset|full (frontend-only)
    std::map<size_t, int> loop_passes_by_id;        // task id -> 1..3 (frontend-only)
    std::vector<llama_logit_bias> logit_bias_eog; // empty: the engine applies logit bias itself

    std::string model_arch;
    std::string model_name;
    std::string model_path;

    server_queue    queue_tasks;
    server_response queue_results;

    Engine                   engine;
    std::string              engine_exe;
    std::vector<std::string> engine_args;
    bool                     engine_is_poly = false;
    bool                     engine_is_hy4 = false;
    bool                     engine_is_ik2 = false;
    bool                     engine_is_dsv41 = false;
    bool                     hy4_vision = false; // Hy4 engine started with --vision SHARD: GEN image=<path>
    std::mutex               hy4_images_mtx;
    std::map<size_t, std::vector<std::string>> hy4_images_by_id; // task id -> temp image files

    // Unlink any staged Hy4 picture files for a task that never reached its slot (post failure/cancel/shutdown).
    void cleanup_hy4_images(size_t id_task) {
        std::vector<std::string> paths;
        {
            std::lock_guard<std::mutex> lk(hy4_images_mtx);
            auto it = hy4_images_by_id.find(id_task);
            if (it != hy4_images_by_id.end()) {
                paths = std::move(it->second);
                hy4_images_by_id.erase(it);
            }
        }
        for (const auto & p : paths) ::unlink(p.c_str());
    }

    long long                n_ctx = 0;
    std::atomic<bool>        stopping{false};
    // streams whose generator is armed on a live HTTP response right now. On shutdown every one of them gets the
    // chance to emit its terminal error event before the sockets go away: main.cpp drains on this counter (id:9d391f).
    std::atomic<int>         live_streams{0};
    std::atomic<bool>        engine_dead{false};
    // ---- POST /v1/vram (halo-opt-5b): the engine's control line is its stdin, and three places speak it -
    // launch() (the queue thread), update_slots()'s bounded read (the queue thread), and the VRAM command (an
    // HTTP thread).  engine_io_mtx is the control lock the Python server takes before its VRAM command, with the
    // same rule: the command only runs while no request owns the engine.  The queue loop never spins while
    // idle (start_loop re-loops its inner wait), so a parked-job design would never be picked up - holding the
    // lock is both the pickup and the serialization.
    std::mutex engine_io_mtx;                     // held across launch(), each update_slots() read round, and a VRAM command
    std::mutex vram_op_mtx;                       // one VRAM call end to end at a time (the control lock is serial)
    std::mutex vram_mtx;                          // guards vram_last and the state file's contents
    json vram_last;                               // the last successful figures; null until the first (guarded too)
    std::string vram_state_file;                  // --vram-state-file: the reserve that outlives this process
    int vram_wait_s = 300;                        // --vram-wait-s: the busy wait a 409 follows (docs/VRAM_ELASTIC.md)

    Slot slot;
    // Concurrent batch decode slot router (--batch N when engine INFO advertises batch_slots > 1).
    // When batch_slots <= 1, solo `slot` / `GEN` remains 100% untouched.
    mutable std::mutex multislot_mtx;
    strata_frontend::MultiSlotRouter multislot_router{1};
    std::vector<Slot> batch_slots; // indexed by bslot 0..cap-1 when batch_mode()
    int admit_bslot = -1;          // bslot currently between BGEN and BADM (at most one at a time)

    bool batch_mode() const {
        return batch_slots.size() > 1;
    }

    bool any_batch_active() const {
        for (const auto & s : batch_slots) {
            if (s.active()) {
                return true;
            }
        }
        return false;
    }

    bool any_slot_active() const {
        return slot.active() || any_batch_active();
    }

    Slot * admit_slot_ptr() {
        if (admit_bslot >= 0 && admit_bslot < (int) batch_slots.size() && batch_slots[(size_t) admit_bslot].active()) {
            return &batch_slots[(size_t) admit_bslot];
        }
        return nullptr;
    }

    Slot * find_batch_slot(int bslot) {
        if (bslot >= 0 && bslot < (int) batch_slots.size() && batch_slots[(size_t) bslot].active()) {
            return &batch_slots[(size_t) bslot];
        }
        return nullptr;
    }

    Slot * find_batch_slot_by_task(int32_t task_id) {
        for (auto & s : batch_slots) {
            if (s.active() && s.task->id == task_id) {
                return &s;
            }
        }
        return nullptr;
    }

    struct TelemetrySnap {
        bool     is_processing             = false;
        int32_t  id_task                   = -1;
        uint64_t n_prompt_tokens           = 0;
        uint64_t n_prompt_tokens_processed = 0;
        uint64_t n_prompt_tokens_cache     = 0;
        uint64_t n_generated_tokens        = 0;
        int32_t  n_remain                  = -1;
        bool     has_next_token            = true;
        bool     has_new_line              = false;
        uint64_t last_kv_tokens            = 0;
        uint64_t last_cache_tokens         = 0;
        // Live /metrics accounting (prevents zero-then-spike jumps during prefill & decode)
        uint64_t prompt_metrics_accounted  = 0;
        uint64_t prompt_cached_accounted   = 0;
        int64_t  prompt_metrics_last_us    = 0;
        uint64_t gen_metrics_accounted     = 0;
        int64_t  gen_metrics_last_us       = 0;
        int64_t  last_pp_log_us            = 0;
        // --slots: the conversation slot the engine put the current request on (its SLOT line; -1: never reported)
        int64_t  engine_slot               = -1;
        int64_t  engine_slot_n             = 0;
        uint64_t engine_slot_held          = 0;
        uint64_t engine_slot_prompt_n      = 0;
    };
    mutable std::mutex telemetry_mtx;
    TelemetrySnap telemetry;

    json snapshot_slot_json() const {
        std::lock_guard<std::mutex> lk(telemetry_mtx);
        const uint64_t pt = telemetry.is_processing ? telemetry.n_prompt_tokens : telemetry.last_kv_tokens;
        const uint64_t pc = telemetry.is_processing ? telemetry.n_prompt_tokens_cache : telemetry.last_cache_tokens;
        const uint64_t gen = telemetry.is_processing ? telemetry.n_generated_tokens : 0;
        const uint64_t prefill_done = telemetry.is_processing
            ? (gen > 0 ? pt : std::min(pt, telemetry.n_prompt_tokens_processed))
            : 0;
        const uint64_t ctx_used = pt + gen;
        json s = {
            {"id", 0},
            {"id_task", telemetry.id_task},
            {"n_ctx", n_ctx},
            {"is_processing", telemetry.is_processing},
            {"n_prompt_tokens", pt},
            {"n_prompt_tokens_processed", telemetry.is_processing ? std::min(pt, telemetry.n_prompt_tokens_processed) : 0},
            {"n_prompt_tokens_cache", pc},
            {"prefill_done", prefill_done},
            {"ctx_used", ctx_used},
            {"n_generated_tokens", gen},
            // the --slots conversation the engine answered from (engine_slot -1: the engine has no slots)
            {"engine_slot", telemetry.engine_slot},
            {"engine_slot_n", telemetry.engine_slot_n},
            {"engine_slot_held", telemetry.is_processing ? telemetry.engine_slot_held : 0},
            {"engine_slot_prompt_n", telemetry.is_processing ? telemetry.engine_slot_prompt_n : 0},
            {"next_token", json::array({
                {
                    {"has_next_token", telemetry.is_processing ? telemetry.has_next_token : true},
                    {"has_new_line", telemetry.is_processing ? telemetry.has_new_line : false},
                    {"n_remain", telemetry.is_processing ? telemetry.n_remain : -1},
                    {"n_decoded", telemetry.is_processing ? telemetry.n_generated_tokens : 0},
                }
            })},
        };
        return s;
    }

    struct MetricsSnap {
        server_metrics metrics;
        int n_processing = 0;
    };

    MetricsSnap snapshot_metrics(bool reset_bucket = true) {
        int active_batch = 0;
        {
            std::lock_guard<std::mutex> mlk(multislot_mtx);
            if (multislot_router.enabled()) {
                active_batch = multislot_router.active_count();
            }
        }
        std::lock_guard<std::mutex> lk(telemetry_mtx);
        MetricsSnap out;
        out.metrics      = metrics;
        out.n_processing = active_batch > 0 ? active_batch : (telemetry.is_processing ? 1 : 0);
        if (reset_bucket) {
            metrics.reset_bucket();
        }
        return out;
    }

    const char * engine_name() const {
        if (engine_is_hy4) return "strata-hy4";
        if (engine_is_ik2) return "strata-ik2";
        if (engine_is_dsv41) return "strata-dsv41";
        return engine_is_poly ? "strata-poly" : "strata";
    }

    // ---- queue callbacks -------------------------------------------------------------------------------------------

    void send_error(int id_task, const std::string & error, enum error_type type, int32_t n_prompt_tokens = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());
        auto res = std::make_unique<server_task_result_error>();
        res->id       = id_task;
        res->err_type = type;
        res->err_msg  = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = (int32_t) n_ctx;
        queue_results.send(std::move(res));
    }

    void send_error(const server_task & task, const std::string & error, enum error_type type) {
        send_error(task.id, error, type, task.n_tokens());
    }

    // mirrors process_single_task in server-context.cpp, for the task types this front end has
    bool process_new_task(server_task && task, bool is_yielding) {
        (void) is_yielding; // never yields: the engine is not driven from this process
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
                if (batch_mode()) {
                    bool can_admit = (admit_bslot < 0);
                    if (can_admit) {
                        std::lock_guard<std::mutex> mlk(multislot_mtx);
                        can_admit = (multislot_router.find_free_slot() >= 0);
                    }
                    if (!can_admit) {
                        queue_tasks.defer(std::move(task));
                        return true;
                    }
                    launch(std::move(task));
                    return true;
                }
                if (slot.active()) {
                    queue_tasks.defer(std::move(task));
                    return true;
                }
                launch(std::move(task));
                return true;

            case SERVER_TASK_TYPE_CANCEL: {
                // A queued task cancelled before launch never reached a Slot, so drop any staged Hy4 files here.
                cleanup_hy4_images((size_t) task.id_target);
                if (batch_mode()) {
                    Slot * bs = find_batch_slot_by_task(task.id_target);
                    if (bs != nullptr) {
                        if (!bs->cancelled) {
                            const int cancel_bs = bs->bslot;
                            SRV_INF("task %d: cancelled by the client, stopping batch slot %d\n",
                                    bs->task->id, cancel_bs);
                            bs->cancelled = true;
                            bs->stop_sent = true;
                            bs->has_next_token = false;
                            {
                                std::lock_guard<std::mutex> mlk(multislot_mtx);
                                multislot_router.mark_stop_sent(cancel_bs);
                            }
                            bool ok = false;
                            {
                                std::lock_guard<std::mutex> io(engine_io_mtx);
                                ok = engine.bstop(cancel_bs);
                            }
                            if (!ok) {
                                finish_slot(*bs);
                            }
                        }
                        return true;
                    }
                }
                if (slot.active() && slot.task->id == task.id_target) {
                    cancel_current();
                }
                return true;
            }

            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                return true;

            case SERVER_TASK_TYPE_METRICS: {
                int active_batch = 0;
                {
                    std::lock_guard<std::mutex> mlk(multislot_mtx);
                    if (multislot_router.enabled()) {
                        active_batch = multislot_router.active_count();
                    }
                }
                auto res = std::make_unique<server_task_result_metrics>();
                res->id = task.id;
                res->n_processing_slots = active_batch > 0 ? active_batch : (slot.active() ? 1 : 0);
                res->n_tasks_deferred   = (int) queue_tasks.queue_tasks_deferred_size();
                res->metrics            = metrics;
                queue_results.send(std::move(res));
                return true;
            }

            default:
                send_error(task, "this request type is not supported by this server", ERROR_TYPE_NOT_SUPPORTED);
                return true;
        }
    }

    // ---- the VRAM control line (halo-opt-5b) -----------------------------------------------------------------------
    // "VRAM reserve_mib=8000 expert_slots=... ..." -> {reserve_mib: 8000, ...}; the keys are the engine's, the
    // reply shape docs/VRAM_ELASTIC.md pins.  An answer without a single key=value is not an answer.
    static json vram_figures(const std::string & reply) {
        json out = json::object();
        std::istringstream in(reply);
        std::string word;
        if (!(in >> word) || word != "VRAM") return json();
        while (in >> word) {
            const size_t eq = word.find('=');
            if (eq == std::string::npos || eq == 0) continue;
            try { out[word.substr(0, eq)] = std::stoll(word.substr(eq + 1)); } catch (...) {}
        }
        return out.empty() ? json() : out;
    }
    // --vram-state-file: the reserve the next process start replays.  Upstream's server forgets the reserve on a
    // restart (docs/VRAM_ELASTIC.md); a frontend whose engine dies takes this process with it (main.cpp), so the
    // file is what makes the reserve survive the restart.  Atomic: a tmp beside it, renamed over it.
    void save_vram_state_locked(long long reserve_mib) {   // caller holds vram_mtx
        if (vram_state_file.empty()) return;
        std::error_code ec;
        if (reserve_mib < 0) {   // null: the engine's own start reserve is the remembered answer
            std::filesystem::remove(vram_state_file, ec);
            return;
        }
        const std::string tmp = vram_state_file + ".tmp";
        std::ofstream out(tmp);
        if (!out) { SRV_WRN("the VRAM reserve could not be remembered in %s: write failed\n", vram_state_file.c_str()); return; }
        out << "reserve_mib=" << reserve_mib << "\n";
        out.close();
        std::filesystem::rename(tmp, vram_state_file, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            SRV_WRN("the VRAM reserve could not be remembered in %s: %s\n", vram_state_file.c_str(), ec.message().c_str());
        }
    }
    // at start (load(), with the engine READY and no route live yet): re-apply the remembered reserve.  A
    // failure is a window line, not a start failure: the engine runs with the cache it got, as upstream phrases
    // it for the after-restart apply it also does.
    void replay_vram_state() {
        if (vram_state_file.empty()) return;
        std::ifstream in(vram_state_file);
        if (!in) { LOG_INF("the VRAM state file %s is not there: starting with the engine's own reserve\n", vram_state_file.c_str()); return; }
        long long reserve = -1;
        std::string line;
        while (std::getline(in, line)) {
            long long v = -1;
            if (std::sscanf(line.c_str(), "reserve_mib=%lld", &v) == 1 && v >= 0) reserve = v;
        }
        if (reserve < 0) return;
        std::string reply, err;
        if (!engine.command("VRAM " + std::to_string(reserve), "VRAM", reply, err, 120000)) {
            LOG_WRN("the VRAM reserve (%lld MiB) was not applied: %s\n", reserve, err.c_str());
            return;
        }
        std::lock_guard<std::mutex> lk(vram_mtx);
        vram_last = vram_figures(reply);
        LOG_INF("the VRAM reserve (%lld MiB) was re-applied from %s\n", reserve, vram_state_file.c_str());
    }
    // the HTTP thread: take the engine's control line between requests and answer the documented codes:
    // 200 status ok / 409 model_busy (the wait, --vram-wait-s) / 400 the engine's refusal / 503 the engine gone.
    // engine_io_mtx is held by launch() and by each update_slots() read round, so winning it with no active slot
    // means this thread is the engine's only conversation right now; new requests queue behind the resize
    // instead of racing it, as the Python server's control lock does.
    std::unique_ptr<res_generator> run_vram_command(long long reserve_mib) {
        auto res = create_response();
        std::unique_lock<std::mutex> op(vram_op_mtx);   // serial VRAM calls: the engine's control line is one line
        const std::string line = reserve_mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(reserve_mib);
        const int64_t wait_until = Engine::now_ms() + (int64_t) vram_wait_s * 1000;
        std::string reply, err;
        bool ok = false, answered = false;   // answered: the engine spoke (whether or not it agreed); ok: it agreed
        while (!answered) {
            if (!engine.alive() || engine_dead) {
                res->error(format_error_response("the engine is not running", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
            // an update_slots() read round holds the lock for at most ENGINE_POLL_MS at a time, so a 25 ms retry
            // cadence takes the line within one round when the engine is idle and never sleeps long on a busy one
            for (int spin = 0; spin < 8 && !answered; ++spin) {
                if (engine_io_mtx.try_lock()) {
                    bool batch_busy = false;
                    {
                        std::lock_guard<std::mutex> mlk(multislot_mtx);
                        batch_busy = multislot_router.any_active();
                    }
                    if (!slot.active() && !batch_busy) {
                        std::unique_lock<std::mutex> io(engine_io_mtx, std::adopt_lock);
                        answered = true;   // the line is committed either way: a refusal is an answer, not a retry
                        ok = engine.command(line, "VRAM", reply, err, 120000);   // the documented 120 s ceiling
                        break;
                    }
                    engine_io_mtx.unlock();   // a request owns the engine: hand the read path its lock back
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
            }
            if (!answered && Engine::now_ms() >= wait_until) {
                json busy = format_error_response(
                    "a request is still running or queued (waited " + std::to_string(vram_wait_s) + " s)",
                    ERROR_TYPE_UNAVAILABLE);
                busy["code"] = 409;
                busy["type"] = "model_busy";
                res->error(busy);
                return res;
            }
        }
        if (ok) {
            json figures = vram_figures(reply);
            if (figures.empty()) {
                res->error(format_error_response("the engine's VRAM answer was not understood: " + reply,
                                                 ERROR_TYPE_UNAVAILABLE));
                return res;
            }
            {
                std::lock_guard<std::mutex> lk(vram_mtx);
                vram_last = figures;
                save_vram_state_locked(reserve_mib);
            }
            json out = figures;
            out["status"] = "ok";
            res->ok(out);
            return res;
        }
        const bool gone_err = err.find("not running") != std::string::npos ||
                              err.find("exited") != std::string::npos ||
                              err.find("no reply") != std::string::npos;
        res->error(format_error_response(err.empty() ? "the engine ended or did not answer" : err,
                                         gone_err ? ERROR_TYPE_UNAVAILABLE : ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    // mirrors update_slots in server-context.cpp: called by the queue after each round of tasks
    void update_slots() {
        if (!any_slot_active()) {
            return;
        }
        // keep the loop coming back while a request runs
        {
            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        }

        // read what the engine has, for a bounded time, so a cancel posted meanwhile is seen within ENGINE_POLL_MS.
        // the round holds the control lock: a VRAM command never reads the pipe across one of these (halo-opt-5b)
        std::lock_guard<std::mutex> io(engine_io_mtx);
        const int64_t until = Engine::now_ms() + ENGINE_POLL_MS;
        EngineLine line;
        while (any_slot_active()) {
            const int left = (int) (until - Engine::now_ms());
            if (!engine.next_line(line, std::max(left, 0))) {
                break; // nothing more right now
            }
            handle_line(line);
            if (left <= 0) {
                break;
            }
        }
    }

    // ---- one request --------------------------------------------------------------------------------------------

    // mirrors launch_slot_with_task.  The control lock spans the takeover and the GEN send: a VRAM command that
    // won it first keeps requests queued behind the resize (docs/VRAM_ELASTIC.md's control lock), and this never
    // reads the pipe, so the lock is never waited on across a read by both parties at once (halo-opt-5b)
    void launch(server_task && task) {
        std::lock_guard<std::mutex> io(engine_io_mtx);
        int bslot = -1;
        strata_frontend::SlotSelection batch_sel;
        if (batch_mode()) {
            const std::vector<int32_t> prompt_ids = task.tokens.has_mtmd
                ? std::vector<int32_t>{}
                : task.tokens.get_text_tokens();
            std::lock_guard<std::mutex> mlk(multislot_mtx);
            // Donor-aware admission: reuse the free slot with the longest exact cached prompt prefix
            // (fewest uncached tokens), and carry active-sibling donor metadata when it shares one.
            batch_sel = multislot_router.pick_slot_for_tokens(prompt_ids);
            bslot = batch_sel.slot;
        }
        if (batch_mode() && bslot < 0) {
            queue_tasks.defer(std::move(task));
            return;
        }
        Slot & s = (bslot >= 0) ? batch_slots[(size_t) bslot] : slot;
        s.release();
        s.bslot = bslot;
        s.task = std::make_unique<server_task>(std::move(task));
        if (bslot >= 0) {
            admit_bslot = bslot;
        }
        const server_task & t = *s.task;
        if (engine_is_hy4) {
            std::lock_guard<std::mutex> lk(hy4_images_mtx);
            auto it = hy4_images_by_id.find(t.id);
            if (it != hy4_images_by_id.end()) {
                s.hy4_image_paths = std::move(it->second);
                hy4_images_by_id.erase(it);
            }
        }

        // the request's head_vocab & loop_passes (frontend-only: the parser keeps its own copy per task id)
        {
            std::lock_guard<std::mutex> lk(head_vocab_mtx);
            auto it_hv = head_vocab_by_id.find(t.id);
            if (it_hv != head_vocab_by_id.end()) {
                s.head_vocab = it_hv->second;
                head_vocab_by_id.erase(it_hv);
            }
            auto it_lp = loop_passes_by_id.find(t.id);
            if (it_lp != loop_passes_by_id.end()) {
                s.loop_passes = it_lp->second;
                loop_passes_by_id.erase(it_lp);
            }
        }

        auto abort_launch = [&]() {
            if (admit_bslot == bslot && bslot >= 0) {
                admit_bslot = -1;
            }
            s.release();
            if (bslot >= 0) {
                queue_tasks.pop_deferred_task(-1);
            }
        };

        if (!engine.alive()) {
            send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            abort_launch();
            return;
        }

        const int32_t n_prompt = t.n_tokens();
        if (n_prompt == 0) {
            send_error(t, "the prompt is empty", ERROR_TYPE_INVALID_REQUEST);
            abort_launch();
            return;
        }
        std::vector<int32_t> ids;
        if (t.tokens.has_mtmd) {
            std::string ierr;
            if (!encode_pictures(s, t, ids, ierr)) {
                send_error(t, ierr, ERROR_TYPE_SERVER);
                abort_launch();
                return;
            }
        } else {
            ids = t.tokens.get_text_tokens();
        }
        // Both Hy4 backends reserve one position in their native serve loop.
        const int reserve = engine_is_hy4 ? 1 : ENGINE_CONTEXT_RESERVE;
        const long long room = n_ctx - n_prompt - reserve;
        if (room <= 0) {
            send_error(t, string_format("the request exceeds the available context size: %d prompt tokens, context %lld (%d kept back)",
                                        n_prompt, n_ctx, reserve), ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            abort_launch();
            return;
        }
        // n_predict: -1 and anything past the context become what is left, as llama-server does
        s.n_predict = t.params.n_predict;
        if (s.n_predict < 0 || s.n_predict > room) {
            if (s.n_predict > room) {
                SRV_WRN("n_predict %d exceeds the room left in the context, lowered to %lld\n", s.n_predict, room);
            }
            s.n_predict = (int32_t) room;
        }
        if (!t.params.sampling.grammar.grammar.empty()) {
            // the engine samples inside its own process and exposes no logits: a grammar (tools, json_schema,
            // tool_choice=required) cannot constrain it. Same as upstream PolyStrata. The parser still runs on the output.
            SRV_WRN("task %d: a grammar was requested (%zu chars); this engine does not constrain sampling, parsing only\n",
                    t.id, t.params.sampling.grammar.grammar.size());
        }

        const std::string header = gen_header(t, s.n_predict, s.images_path, s.image_keys, s.hy4_image_paths, s.head_vocab, s.loop_passes);
        bool sent = false;
        if (bslot >= 0) {
            bool admitted = false;
            {
                std::lock_guard<std::mutex> mlk(multislot_mtx);
                admitted = multislot_router.try_admit(bslot, t.id, s.n_predict, (uint64_t) n_prompt);
            }
            if (!admitted) {
                send_error(t, "no free batch slot available", ERROR_TYPE_UNAVAILABLE);
                abort_launch();
                return;
            }
            sent = engine.send_bgen(bslot, header, ids);
            if (!sent) {
                std::lock_guard<std::mutex> mlk(multislot_mtx);
                multislot_router.release(bslot);
            } else {
                std::lock_guard<std::mutex> mlk(multislot_mtx);
                multislot_router.record_prompt_prefix(bslot, ids);
            }
        } else {
            sent = engine.send_request(header, ids);
        }
        if (!sent) {
            send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            abort_launch();
            return;
        }
        s.started = true;
        s.stats.update_prompt_start();
        {
            std::lock_guard<std::mutex> lk(telemetry_mtx);
            telemetry.is_processing             = true;
            telemetry.id_task                   = t.id;
            telemetry.n_prompt_tokens           = (uint64_t) n_prompt;
            telemetry.n_prompt_tokens_processed = 0;
            telemetry.n_prompt_tokens_cache     = 0;
            telemetry.n_generated_tokens        = 0;
            telemetry.n_remain                  = s.n_predict;
            telemetry.has_next_token            = true;
            telemetry.has_new_line              = false;
            telemetry.prompt_metrics_accounted  = 0;
            telemetry.prompt_cached_accounted   = 0;
            telemetry.prompt_metrics_last_us    = ggml_time_us();
            telemetry.gen_metrics_accounted     = 0;
            telemetry.gen_metrics_last_us       = 0;
            telemetry.last_pp_log_us            = 0;
            telemetry.engine_slot               = -1;   // until this request's SLOT line says otherwise
            telemetry.engine_slot_n             = 0;
            telemetry.engine_slot_held          = 0;
            telemetry.engine_slot_prompt_n      = 0;
        }
        SRV_INF("task %d: %s prompt=%d n_predict=%d bslot=%d cached_prefix=%zu active_donor=%d donor_prefix=%zu\n",
                t.id, header.c_str(), n_prompt, s.n_predict, bslot,
                batch_sel.cached_prefix_len, batch_sel.active_donor_slot, batch_sel.active_donor_prefix_len);

        if (t.params.stream) {
            // the HTTP side sends the 200 and the stream headers on this, before the first token
            send_partial_response(s, completion_token_output{}, /* is_progress */ false, /* is_begin */ true);
        }
    }

    // `GEN <max_new> key=value...` from the request's sampling parameters. Absent keys mean greedy to the engine
    // (generate.cpp: "Absent = greedy"), so temperature <= 0 sends none of them.
    std::string gen_header(const server_task & t, int32_t max_new, const std::string & images_path,
                           const std::vector<uint64_t> & image_keys, const std::vector<std::string> & hy4_image_paths,
                           const std::string & head_vocab, int loop_passes = 0) const {
        const auto & s = t.params.sampling;
        std::string h = (images_path.empty() ? "GEN " : "GENI ") + std::to_string(max_new);
        char b[128];
        if (s.temp > 0.0f) {
            std::snprintf(b, sizeof b, " temperature=%g", (double) s.temp); h += b;
            if (s.top_p > 0.0f && s.top_p < 1.0f) { std::snprintf(b, sizeof b, " top_p=%g", (double) s.top_p); h += b; }
            // Hy4 supports the whole vocabulary. Inkling bounds sampling to its candidate buffer.
            int32_t top_k = std::max<int32_t>(0, s.top_k);
            if (!engine_is_hy4 && !engine_is_ik2) top_k = top_k == 0 ? 64 : std::min<int32_t>(top_k, 64);
            std::snprintf(b, sizeof b, " top_k=%d", top_k); h += b;
            if (s.min_p > 0.0f) { std::snprintf(b, sizeof b, " min_p=%g", (double) s.min_p); h += b; }
            if (s.seed != LLAMA_DEFAULT_SEED) { std::snprintf(b, sizeof b, " seed=%u", s.seed); h += b; }
        }
        const bool penalties = s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f;
        if (penalties && s.penalty_last_n != 0) {
            std::snprintf(b, sizeof b, " penalty_last_n=%d penalty_repeat=%g penalty_freq=%g penalty_present=%g",
                          s.penalty_last_n < 0 ? (int) n_ctx : s.penalty_last_n,
                          (double) s.penalty_repeat, (double) s.penalty_freq, (double) s.penalty_present);
            h += b;
        }
        if (!s.logit_bias.empty() && !engine_is_poly && !engine_is_hy4) {
            std::string lb = " logit_bias=";
            for (size_t i = 0; i < s.logit_bias.size(); ++i) {
                if (i) lb += ',';
                std::snprintf(b, sizeof b, "%d:%g", s.logit_bias[i].token, (double) s.logit_bias[i].bias);
                lb += b;
            }
            h += lb;
        }
        if (!head_vocab.empty()) {
            h += " head_vocab=" + head_vocab;
        }
        if (loop_passes > 0) {
            h += " loop_passes=" + std::to_string(loop_passes);
        }
        if (s.reasoning_budget_tokens >= 0 && !s.reasoning_budget_start.empty() &&
            !s.reasoning_budget_end.empty() && !s.reasoning_budget_forced.empty() &&
            !engine_is_poly && !engine_is_hy4 && !engine_is_ik2) {
            int init_state = 0;
            if (llama_sampler * rb = common_reasoning_budget_init(
                    vocab, {s.reasoning_budget_start}, s.reasoning_budget_end,
                    s.reasoning_budget_forced, s.reasoning_budget_tokens)) {
                if (!s.generation_prompt.empty()) {
                    const auto prefill = common_tokenize(vocab, s.generation_prompt, false, true);
                    for (llama_token tok : prefill) {
                        llama_sampler_accept(rb, tok);
                    }
                }
                switch (common_reasoning_budget_get_state(rb)) {
                    case REASONING_BUDGET_IDLE:         init_state = 0; break;
                    case REASONING_BUDGET_COUNTING:
                    case REASONING_BUDGET_WAITING_UTF8: init_state = 1; break;
                    case REASONING_BUDGET_FORCING:      init_state = 2; break;
                    case REASONING_BUDGET_DONE:         init_state = 3; break;
                }
                llama_sampler_free(rb);
            }
            if (init_state == 0 && !s.generation_prompt.empty()) {
                const std::string start_str = common_detokenize(vocab, s.reasoning_budget_start, true);
                const size_t pos = !start_str.empty() ? s.generation_prompt.rfind(start_str) : std::string::npos;
                if (pos != std::string::npos) {
                    bool closed = false;
                    for (const auto & eseq : s.reasoning_budget_end) {
                        const std::string end_str = common_detokenize(vocab, eseq, true);
                        if (!end_str.empty() && s.generation_prompt.find(end_str, pos + start_str.size()) != std::string::npos) {
                            closed = true;
                            break;
                        }
                    }
                    if (!closed) {
                        init_state = s.reasoning_budget_tokens == 0 ? 2 : 1;
                    }
                }
            }
            auto append_ids = [&](const std::vector<llama_token> & seq) {
                for (size_t i = 0; i < seq.size(); ++i) {
                    if (i) h += ',';
                    h += std::to_string((int) seq[i]);
                }
            };
            h += " rb_tokens=" + std::to_string(s.reasoning_budget_tokens);
            h += " rb_state=" + std::to_string(init_state);
            h += " rb_start="; append_ids(s.reasoning_budget_start);
            h += " rb_end=";
            for (size_t j = 0; j < s.reasoning_budget_end.size(); ++j) {
                if (j) h += ';';
                append_ids(s.reasoning_budget_end[j]);
            }
            h += " rb_forced="; append_ids(s.reasoning_budget_forced);
        }

        if (!hy4_image_paths.empty()) {
            // Hy4 protocol 1.6b: GEN ... image=<file> ... <ids>, one image key per picture in prompt order. The
            // engine decodes/resizes the file, expands the single <|image_pad|> token to the picture's run of pads
            // and encodes the rows lazily on the first picture request.
            for (const auto & p : hy4_image_paths) {
                h += " image=" + pct_encode_hy4_path(p);
            }
        }
        if (!images_path.empty()) {
            // GENI <max_new> [key=value ...] image_pad=<id> <file> <ids>: the engine reads strata-vision records from the
            // file and places them at the runs of image_pad (src/poly/main.cpp take_pictures, generate.cpp for strata)
            // img_keys= (#2228): the conversation cache matches a picture by its key and grid, not its rows
            const std::string keys = strata_frontend::PictureCache::hex_list(image_keys);
            if (!keys.empty()) {
                h += " img_keys=" + keys;
            }
            h += " image_pad=" + std::to_string(image_pad_id) + " " + images_path;
        }
        return h;
    }

    // ---- pictures (step 8) ------------------------------------------------------------------------------------------

    // The projector file and the vision encoder, on the CPU: the GPU is the engine's. Fails when the projector's
    // output width is not the model's embedding width (the wrong mmproj for this model) or the vocabulary has no
    // picture placeholder token for its architecture (vision_markers.hpp).
    bool init_vision(const common_params & p, std::string & err) {
        int32_t proj_width = 0;
        std::string projector_type;
        {
            gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
            gguf_context * gg = gguf_init_from_file(p.mmproj.path.c_str(), gp);
            if (gg == nullptr) {
                err = "cannot read the projector file " + p.mmproj.path;
                return false;
            }
            const int64_t k = gguf_find_key(gg, "clip.vision.projection_dim");
            if (k >= 0) {
                proj_width = (int32_t) gguf_get_val_u32(gg, k);
            }
            // llama.cpp's converter writes clip.projector_type; some mmproj files carry clip.vision.projector_type
            int64_t type_key = gguf_find_key(gg, "clip.vision.projector_type");
            if (type_key < 0) type_key = gguf_find_key(gg, "clip.projector_type");
            if (type_key >= 0 && gguf_get_kv_type(gg, type_key) == GGUF_TYPE_STRING) {
                projector_type = gguf_get_val_str(gg, type_key);
            }
            gguf_free(gg);
        }
        if (proj_width <= 0) {
            err = "the projector file has no clip.vision.projection_dim: " + p.mmproj.path;
            return false;
        }
        // the vocab-only model has no hparams; the embedding width comes from the GGUF's metadata
        char val[32] = {0};
        int32_t want = 0;
        if (!model_arch.empty() &&
            llama_model_meta_val_str(model, (model_arch + ".embedding_length").c_str(), val, sizeof val) > 0) {
            want = std::atoi(val);
        }
        if (want <= 0) {
            gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
            gguf_context * mg = gguf_init_from_file(p.model.path.c_str(), gp);
            if (mg != nullptr) {
                const std::string key = model_arch + ".embedding_length";
                const int64_t mk = gguf_find_key(mg, key.c_str());
                if (mk >= 0) {
                    const gguf_type mt = gguf_get_kv_type(mg, mk);
                    if (mt == GGUF_TYPE_UINT32) want = (int32_t) gguf_get_val_u32(mg, mk);
                    else if (mt == GGUF_TYPE_INT32) want = (int32_t) gguf_get_val_i32(mg, mk);
                    else if (mt == GGUF_TYPE_UINT64) want = (int32_t) gguf_get_val_u64(mg, mk);
                    else if (mt == GGUF_TYPE_INT64) want = (int32_t) gguf_get_val_i64(mg, mk);
                }
                gguf_free(mg);
            }
        }
        if (want <= 0) {
            err = "cannot read the model's embedding width from " + p.model.path;
            return false;
        }
        if (proj_width != want) {
            err = string_format("the projector writes rows of %d values but the model's embedding width is %d: %s is not this model's mmproj",
                                proj_width, want, p.mmproj.path.c_str());
            return false;
        }
        const std::string_view arch_view = model_arch;
        const bool inkling = arch_view == "inkling2" || arch_view == "inkling2_loop";
        if (inkling != (projector_type == "inkling2v")) {
            err = "the vision projector type " + projector_type + " does not match the model architecture " + model_arch;
            return false;
        }
        const bool deepseek41 = arch_view == "deepseek41";
        if (deepseek41 != (projector_type == "deepseek41v")) {
            err = "the vision projector type " + projector_type + " does not match the model architecture " + model_arch;
            return false;
        }
        const strata_frontend::VisionMarkers markers = strata_frontend::vision_markers_for_arch(arch_view);
        const llama_tokens pad = common_tokenize(vocab, std::string(markers.pad), false, true);
        if (pad.size() != 1) {
            err = "the model has no image placeholder token " + std::string(markers.pad);
            return false;
        }
        auto marker_token = [&](std::string_view text, int32_t & out, const char * what) -> bool {
            if (text.empty()) {
                out = -1;
                return true;
            }
            const llama_tokens toks = common_tokenize(vocab, std::string(text), false, true);
            if (toks.size() != 1) {
                err = std::string("the model has no ") + what + " token " + std::string(text);
                return false;
            }
            out = toks[0];
            return true;
        };
        if (!marker_token(markers.before, vision_before_id, "picture begin") ||
            !marker_token(markers.after, vision_after_id, "picture end")) {
            return false;
        }
        if (p.mmproj_use_gpu && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) == nullptr) {
            // ggml in this build has no GPU backend (the engines bring their own CUDA; llama.cpp's ggml is built
            // without it), so mtmd would silently run on the CPU
            err = "--mmproj-gpu: this build's ggml has no GPU backend; the encoder can only run on the CPU";
            return false;
        }
        // mtmd's default logger writes every level to stderr, its debug line add_text() among them: the whole
        // rendered prompt, once per request, into the journal (USTRAT-14). Through the common log instead, where
        // debug lines need the server's verbosity raised.
        mtmd_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_DEBUG && common_log_get_verbosity_thold() < LOG_DEFAULT_DEBUG) return;
            common_log_add(common_log_main(), level, "%s", text);
        }, nullptr);
        mtmd_context_params cp = mtmd_context_params_default();
        // the request parser (server-common) replaces each image_url part by a marker that is random per process
        // (get_media_marker); mtmd must look for that same marker, as server-context.cpp sets it
        cp.media_marker  = get_media_marker();
        cp.use_gpu       = p.mmproj_use_gpu; // CPU unless --mmproj-gpu (main.cpp): the card is the engine's
        cp.print_timings = false;
        cp.warmup        = p.mmproj_use_gpu; // on the card, allocate the work buffers now, not at the first picture
        cp.n_threads     = p.cpuparams.n_threads > 0 ? p.cpuparams.n_threads
                                                     : std::max(1u, std::thread::hardware_concurrency() / 2);
        // the picture's row budget: upstream's installer gave the CPU encoder 300 tokens and the GPU one 1024
        // (setup.py VISION); the encoder's attention is quadratic in it (a 1920x1080 screenshot uncapped is 2040
        // rows: 146 s on a Ryzen 7 1700). --image-max-tokens overrides.
        cp.image_max_tokens = p.image_max_tokens > 0 ? p.image_max_tokens : (p.mmproj_use_gpu ? 1024 : 300);
        if (p.image_min_tokens > 0) {
            cp.image_min_tokens = p.image_min_tokens;
        }
        mctx = mtmd_init_from_file(p.mmproj.path.c_str(), model, cp);
        if (mctx == nullptr || !mtmd_support_vision(mctx)) {
            if (mctx) { mtmd_free(mctx); mctx = nullptr; }
            err = "cannot load the vision encoder " + p.mmproj.path;
            return false;
        }
#ifndef _WIN32
        if (p.mmproj_use_gpu) {
            const int mm_fd = ::open(p.mmproj.path.c_str(), O_RDONLY);
            if (mm_fd >= 0) {
                ::posix_fadvise(mm_fd, 0, 0, POSIX_FADV_DONTNEED);
                ::close(mm_fd);
            }
        }
#endif
        vision_width = proj_width;
        image_pad_id = pad[0];
        p_mmproj_gpu = p.mmproj_use_gpu;
        LOG_INF("vision: %s, rows of %d, encoder on the %s (%d CPU threads), at most %d rows a picture, image_pad=%d\n",
                p.mmproj.path.c_str(), vision_width, cp.use_gpu ? "GPU" : "CPU", cp.n_threads, cp.image_max_tokens, image_pad_id);
        LOG_INF("vision: the rows of the last %zu pictures (%zu MiB at most) are kept for the turns that resend them\n",
                pictures.max_entries(), pictures.max_bytes() >> 20);
        return true;
    }

    // Hy4: extract image_url/image parts from an OpenAI chat body into `files` and replace each with the
    // template's literal <image_start><image_pad><image_end> text, so the prompt carries one pad token per picture
    // (the engine expands it from GEN image=<file>). Runs before oaicompat_chat_params_parse, which would otherwise
    // collapse the picture into a media_marker string the Hy4 template does not render as an image.
    bool prepare_hy4_chat_images(json & body, std::vector<raw_buffer> & files, std::string & err) const {
        if (!body.is_object() || !body.contains("messages") || !body.at("messages").is_array()) {
            return true;
        }
        for (auto & msg : body.at("messages")) {
            if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) {
                continue;
            }
            for (auto & part : msg.at("content")) {
                if (!part.is_object()) {
                    continue;
                }
                const std::string type = part.value("type", std::string());
                if (type != "image_url" && type != "image") {
                    continue;
                }
                std::string url;
                if (part.contains("image_url")) {
                    const auto & iu = part.at("image_url");
                    if (iu.is_string()) url = iu.get<std::string>();
                    else if (iu.is_object()) url = iu.value("url", std::string());
                } else if (part.contains("url")) {
                    url = part.value("url", std::string());
                }
                if (url.empty()) {
                    err = "image part has no URL";
                    return false;
                }
                raw_buffer data;
                if (!strata_frontend::hy4_decode_image_url(
                        url, params.media_path, data, err,
                        [](const std::string & rel, bool allow) { return fs_validate_filename(rel, allow); })) {
                    return false;
                }
                files.push_back(std::move(data));
                part = json {{"type", "text"}, {"text", strata_frontend::hy4_image_tokens_text()}};
            }
        }
        return true;
    }

    // Hy4: write each request picture to a private temp file so the engine can read it with GEN image=<path>.
    std::vector<std::string> write_hy4_image_files(const std::vector<raw_buffer> & files, std::string & err) {
        std::vector<std::string> paths;
        auto cleanup = [&]() {
            for (const auto & p : paths) ::unlink(p.c_str());
            paths.clear();
        };
        for (const auto & buf : files) {
            char name[] = "/tmp/unbiased-strata-hy4-XXXXXX";
            const int fd = ::mkstemp(name);
            if (fd < 0) {
                err = "cannot create the Hy4 picture file";
                cleanup();
                return {};
            }
            size_t off = 0;
            bool ok = true;
            while (off < buf.size()) {
                const ssize_t n = ::write(fd, buf.data() + off, buf.size() - off);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) { ok = false; break; }
                off += (size_t) n;
            }
            if (::close(fd) != 0) ok = false;
            if (!ok) {
                ::unlink(name);
                err = "short write to the Hy4 picture file";
                cleanup();
                return {};
            }
            paths.emplace_back(name);
        }
        return paths;
    }

    // Encodes the request's pictures (the media chunks of its tokens) into one file of strata-vision records and
    // writes the ids the engine reads: the text tokens as they are, a run of image_pad per picture, one per row.
    bool encode_pictures(Slot & s, const server_task & t, std::vector<int32_t> & ids, std::string & err) {
        if (mctx == nullptr) {
            err = "images need the server started with --mmproj";
            return false;
        }
        std::FILE * f = open_pictures_file(s, err);
        if (f == nullptr) {
            return false;
        }
        const bool filled = fill_pictures(s, t, f, ids, err);
        const bool closed = std::fclose(f) == 0;
        if (!filled) {
            return false;
        }
        if (!closed) {
            err = "cannot write the pictures file";
            return false;
        }
        if (!ids.empty() && ids.back() == image_pad_id) {
            err = "a prompt cannot end in a picture";
            return false;
        }
        if (s.image_keys.empty()) {
            // has_mtmd is true for EVERY request of a --mmproj server (llama.cpp sets it from mctx, not from the
            // request's content), so plain text prompts reach here with zero pictures encoded.  Drop the empty
            // file: GENI pushed the engine through upload_mrope (a 3 MiB H2D copy and the multimodal position
            // path) on every text-only request (#e7b036).
            ::unlink(s.images_path.c_str());
            s.images_path.clear();
        }
        return true;
    }

    // the request's pictures file (s.images_path, unlinked when the slot is released)
    std::FILE * open_pictures_file(Slot & s, std::string & err) {
        char name[] = "/tmp/unbiased-strata-pictures-XXXXXX";
        const int fd = ::mkstemp(name);
        if (fd < 0) {
            err = "cannot create the pictures file";
            return nullptr;
        }
        s.images_path = name;
        std::FILE * f = ::fdopen(fd, "wb");
        if (f == nullptr) {
            ::close(fd);
            err = "cannot open the pictures file";
        }
        return f;
    }

    // the ids with every picture's rows written to `f` and image_pad in their place; s.image_keys for the GENI line
    bool fill_pictures(Slot & s, const server_task & t, std::FILE * f, std::vector<int32_t> & ids, std::string & err) {
        const size_t n = t.tokens.size();
        ids.reserve(n);
        s.image_keys.clear();
        for (size_t i = 0; i < n;) {
            if (t.tokens[i] != LLAMA_TOKEN_NULL) {
                ids.push_back(t.tokens[i]);
                ++i;
                continue;
            }
            const mtmd_input_chunk * ch = image_chunk(t, i);
            if (ch == nullptr) {
                err = "only pictures are supported, not audio or video";
                return false;
            }
            const auto rows = picture_rows(ch, t.id, (int) s.image_keys.size() + 1, err);
            if (rows == nullptr) {
                return false;
            }
            if (!write_rows(f, *rows)) {
                err = "short write to the pictures file";
                return false;
            }
            const size_t next = i + (size_t) rows->n_tok;
            const bool next_is_after = vision_after_id >= 0 && next < n && t.tokens[next] == vision_after_id;
            strata_frontend::append_picture_rows(ids, image_pad_id, rows->n_tok,
                                                 vision_before_id, vision_after_id, next_is_after);
            s.image_keys.push_back(strata_frontend::PictureCache::engine_key(chunk_id(ch)));
            i = next;
        }
        return true;
    }

    // the image chunk at position i of the task's tokens, nullptr for anything else
    static const mtmd_input_chunk * image_chunk(const server_task & t, size_t i) {
        const mtmd_input_chunk * ch = nullptr;
        try {
            ch = t.tokens.find_chunk(i).get();
        } catch (const std::exception &) {
            return nullptr;
        }
        if (ch == nullptr || mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return nullptr;
        }
        return ch;
    }

    // mtmd names a bitmap by the SHA-256 of its bytes; the chunk carries it (empty for a placeholder)
    static std::string chunk_id(const mtmd_input_chunk * ch) {
        const char * id = mtmd_input_chunk_get_id(ch);
        return id == nullptr ? std::string() : std::string(id);
    }

    // one picture's rows: the cache's copy when the picture was seen before, else encoded now and remembered
    strata_frontend::PictureCache::Rows picture_rows(const mtmd_input_chunk * ch, int task_id, int index, std::string & err) {
        const std::string key = chunk_id(ch);
        if (auto hit = pictures.find(key)) {
            SRV_INF("task %d: picture %d: %d rows (%dx%d) from the cache\n", task_id, index, hit->n_tok, hit->nx, hit->ny);
            return hit;
        }
        const auto t0 = std::chrono::steady_clock::now();
        strata_frontend::PictureRows rows;
        if (!encode_rows(ch, index, rows, err)) {
            return nullptr;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        SRV_INF("task %d: picture %d: %d rows (%dx%d) encoded in %.0f ms on the %s\n", task_id, index, rows.n_tok, rows.nx, rows.ny, ms,
                p_mmproj_gpu ? "GPU" : "CPU");
        return pictures.put(key, std::move(rows));
    }

    // the projector's output for one chunk
    bool encode_rows(const mtmd_input_chunk * ch, int index, strata_frontend::PictureRows & rows, std::string & err) {
        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(ch);
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            err = "the vision encoder failed";
            return false;
        }
        const float * embd = mtmd_get_output_embd(mctx);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        if (embd == nullptr || it == nullptr || n_tok < 1) {
            err = "the vision encoder returned nothing";
            return false;
        }
        if (!picture_grid(it, n_tok, rows.nx, rows.ny)) {
            err = string_format("picture %d: %d rows are not a grid (tiled encoders are not supported)", index, n_tok);
            return false;
        }
        rows.n_tok = n_tok;
        rows.width = vision_width;
        rows.embd.assign(embd, embd + (size_t) n_tok * (size_t) vision_width);
        return true;
    }

    // the grid from the decoder positions of the last row (strata-vision does the same)
    static bool picture_grid(const mtmd_image_tokens * it, int32_t n_tok, int32_t & nx, int32_t & ny) {
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n_tok - 1);
        nx = (int32_t) last.x + 1;
        ny = (int32_t) last.y + 1;
        if (n_tok > 1 && nx == n_tok && ny == n_tok) {
            ny = 1;
        }
        return (int64_t) nx * ny == n_tok;
    }

    // one strata-vision record: the header, then the rows
    static bool write_rows(std::FILE * f, const strata_frontend::PictureRows & r) {
        const int32_t hdr[5] = {0x31455653, r.n_tok, r.nx, r.ny, r.width};
        if (std::fwrite(hdr, sizeof hdr, 1, f) != 1) {
            return false;
        }
        return std::fwrite(r.embd.data(), sizeof(float), r.embd.size(), f) == r.embd.size();
    }

    void cancel_current() {
        if (!slot.active() || slot.cancelled) {
            return;
        }
        SRV_INF("task %d: cancelled by the client, stopping the engine's request\n", slot.task->id);
        slot.cancelled = true;
        if (!engine.stop()) {
            // the engine is gone; the supervisor will report it
            slot.release();
        }
    }

    void handle_line(const EngineLine & line) {
        Slot * cur_admit = batch_mode() ? admit_slot_ptr() : (slot.active() ? &slot : nullptr);
        switch (line.kind) {
            case EngineLine::TOKEN:
                if (cur_admit && !cur_admit->cancelled && cur_admit->has_next_token) {
                    if (batch_mode() && cur_admit->bslot >= 0) {
                        std::lock_guard<std::mutex> mlk(multislot_mtx);
                        multislot_router.record_token(cur_admit->bslot);
                    }
                    on_token(*cur_admit, line.token);
                }
                break;

            case EngineLine::RESUME:
                if (!cur_admit) {
                    break;
                }
                {
                    uint64_t cached = (uint64_t) std::max<long long>(0, line.n);
                    const uint64_t prompt_total = cur_admit->task
                        ? (uint64_t) std::max<int32_t>(0, cur_admit->task->n_tokens()) : 0;
                    if (prompt_total > 0 && cached > prompt_total) {
                        cached = prompt_total;
                    }
                    cur_admit->stats.n_prompt_cached = cached;
                    if (batch_mode() && cur_admit->bslot >= 0) {
                        std::lock_guard<std::mutex> mlk(multislot_mtx);
                        multislot_router.record_prefill_progress(cur_admit->bslot, cached);
                    }
                    {
                        std::lock_guard<std::mutex> lk(telemetry_mtx);
                        uint64_t t_cached = cached;
                        if (telemetry.n_prompt_tokens > 0 && t_cached > telemetry.n_prompt_tokens) {
                            t_cached = telemetry.n_prompt_tokens;
                        }
                        telemetry.n_prompt_tokens_cache = t_cached;
                        if (t_cached > telemetry.n_prompt_tokens_processed) {
                            telemetry.n_prompt_tokens_processed = t_cached;
                        }
                        if (t_cached > telemetry.prompt_cached_accounted) {
                            metrics.add_prompt_cached(t_cached - telemetry.prompt_cached_accounted);
                            telemetry.prompt_cached_accounted = t_cached;
                        }
                        telemetry.prompt_metrics_last_us = ggml_time_us();
                    }
                    if (line.n > 0 && cur_admit->task) {
                        SRV_INF("slot %d: task %d: prompt cache hit %llu/%llu tokens (fresh=%llu)\n",
                                cur_admit->bslot >= 0 ? cur_admit->bslot : 0, cur_admit->task->id,
                                (unsigned long long) cached, (unsigned long long) prompt_total,
                                (unsigned long long) (prompt_total > cached ? prompt_total - cached : 0));
                    }
                }
                break;

            case EngineLine::PP:
                if (!cur_admit) {
                    break;
                }
                {
                    bool log_pp = false;
                    uint64_t log_done = 0, log_total = 0, log_fresh = 0;
                    double log_tps = 0.0;
                    uint64_t router_prog = (uint64_t) std::max<long long>(0, line.pp_done);
                    if (line.pp_has_reused) {
                        const uint64_t reused = (uint64_t) std::max<long long>(0, line.pp_reused);
                        if (reused > router_prog) {
                            router_prog = reused;
                        }
                    }
                    if (batch_mode() && cur_admit->bslot >= 0) {
                        std::lock_guard<std::mutex> mlk(multislot_mtx);
                        multislot_router.record_prefill_progress(cur_admit->bslot, router_prog);
                    }
                    {
                        std::lock_guard<std::mutex> lk(telemetry_mtx);
                        const int64_t now_us = ggml_time_us();
                        if (line.pp_has_reused) {
                            uint64_t cached = (uint64_t) std::max<long long>(0, line.pp_reused);
                            if (telemetry.n_prompt_tokens > 0 && cached > telemetry.n_prompt_tokens) {
                                cached = telemetry.n_prompt_tokens;
                            }
                            if (cached > telemetry.n_prompt_tokens_cache) {
                                telemetry.n_prompt_tokens_cache = cached;
                            }
                            if (cached > cur_admit->stats.n_prompt_cached) {
                                cur_admit->stats.n_prompt_cached = cached;
                            }
                            if (cached > telemetry.n_prompt_tokens_processed) {
                                telemetry.n_prompt_tokens_processed = cached;
                            }
                            if (cached > telemetry.prompt_cached_accounted) {
                                metrics.add_prompt_cached(cached - telemetry.prompt_cached_accounted);
                                telemetry.prompt_cached_accounted = cached;
                            }
                        }
                        uint64_t done = (uint64_t) std::max<long long>(0, line.pp_done);
                        if (telemetry.n_prompt_tokens > 0 && done > telemetry.n_prompt_tokens) {
                            done = telemetry.n_prompt_tokens;
                        }
                        if (done > telemetry.n_prompt_tokens_processed) {
                            telemetry.n_prompt_tokens_processed = done;
                        }
                        const uint64_t fresh = done > telemetry.n_prompt_tokens_cache
                            ? (done - telemetry.n_prompt_tokens_cache) : 0;
                        if (fresh > telemetry.prompt_metrics_accounted) {
                            const uint64_t dtok = fresh - telemetry.prompt_metrics_accounted;
                            const int64_t  dus  = now_us > telemetry.prompt_metrics_last_us
                                ? (now_us - telemetry.prompt_metrics_last_us) : 1;
                            metrics.add_prompt(dtok, (uint64_t) dus);
                            telemetry.prompt_metrics_accounted = fresh;
                            telemetry.prompt_metrics_last_us   = now_us;
                            if (telemetry.last_pp_log_us == 0 || (now_us - telemetry.last_pp_log_us) >= 2000000 ||
                                (telemetry.n_prompt_tokens > 0 && done >= telemetry.n_prompt_tokens)) {
                                telemetry.last_pp_log_us = now_us;
                                log_pp    = true;
                                log_done  = done;
                                log_total = telemetry.n_prompt_tokens;
                                log_fresh = fresh;
                                log_tps   = dus > 0 ? (double) dtok * 1e6 / (double) dus : 0.0;
                            }
                        }
                    }
                    if (log_pp && cur_admit->task && log_total > 0) {
                        SRV_INF("slot %d: task %d: prompt eval progress %llu/%llu (%.1f%%, fresh=%llu, %.1f tok/s)\n",
                                cur_admit->bslot >= 0 ? cur_admit->bslot : 0, cur_admit->task->id,
                                (unsigned long long) log_done, (unsigned long long) log_total,
                                100.0 * (double) log_done / (double) log_total,
                                (unsigned long long) log_fresh, log_tps);
                    }
                }
                if (!cur_admit->cancelled && cur_admit->task->params.stream && cur_admit->task->params.return_progress) {
                    send_partial_response(*cur_admit, completion_token_output{}, /* is_progress */ true, false, line.pp_done);
                }
                break;

            case EngineLine::DONE:
                if (!cur_admit) {
                    break;
                }
                if (batch_mode()) {
                    on_bgen_done(*cur_admit, line);
                } else {
                    on_done(*cur_admit, line, /* is_bdone */ false);
                }
                break;

            case EngineLine::ERR:
                if (cur_admit && cur_admit->task) {
                    SRV_ERR("task %d: engine: %s\n", cur_admit->task->id, line.message.c_str());
                    if (!cur_admit->cancelled) {
                        send_error(*cur_admit->task, "engine: " + line.message, ERROR_TYPE_SERVER);
                    }
                    finish_slot(*cur_admit);
                } else {
                    SRV_ERR("engine: %s\n", line.message.c_str());
                }
                break;

            case EngineLine::EOF_:
                SRV_ERR("%s", "the engine closed its output during a request\n");
                if (batch_mode()) {
                    for (Slot & s : batch_slots) {
                        if (s.active()) {
                            if (!s.cancelled) {
                                send_error(*s.task, "the engine exited during the request", ERROR_TYPE_UNAVAILABLE);
                            }
                            finish_slot(s);
                        }
                    }
                } else if (slot.active()) {
                    if (!slot.cancelled) {
                        send_error(*slot.task, "the engine exited during the request", ERROR_TYPE_UNAVAILABLE);
                    }
                    finish_slot(slot);
                }
                engine_dead = true;
                queue_tasks.terminate();
                break;

            case EngineLine::SLOT:
                {
                    std::lock_guard<std::mutex> lk(telemetry_mtx);
                    telemetry.engine_slot          = line.slot;
                    telemetry.engine_slot_n        = line.slot_n;
                    telemetry.engine_slot_held     = (uint64_t) std::max<long long>(0, line.slot_held);
                    telemetry.engine_slot_prompt_n = (uint64_t) std::max<long long>(0, line.slot_prompt_n);
                }
                if (cur_admit && cur_admit->task) {
                    SRV_INF("slot %d: task %d: engine slot %lld of %lld: %lld of %lld prompt tokens held\n",
                            cur_admit->bslot >= 0 ? cur_admit->bslot : 0, cur_admit->task->id,
                            line.slot, line.slot_n, line.slot_held, line.slot_prompt_n);
                }
                break;

            case EngineLine::INFO:
                LOG_INF("engine: %s\n", line.raw.c_str());
                break;

            case EngineLine::BTOKEN: {
                {
                    std::lock_guard<std::mutex> mlk(multislot_mtx);
                    multislot_router.route_line(line.raw);
                }
                Slot * bs = find_batch_slot(line.bslot);
                if (bs && !bs->cancelled && bs->has_next_token) {
                    on_token(*bs, line.token);
                }
                break;
            }

            case EngineLine::BDONE: {
                {
                    std::lock_guard<std::mutex> mlk(multislot_mtx);
                    multislot_router.route_line(line.raw);
                }
                Slot * bs = find_batch_slot(line.bslot);
                if (bs) {
                    on_done(*bs, line, /* is_bdone */ true);
                }
                break;
            }

            case EngineLine::BADM: {
                {
                    std::lock_guard<std::mutex> mlk(multislot_mtx);
                    multislot_router.route_line(line.raw);
                }
                Slot * bs = find_batch_slot(line.bslot);
                if (admit_bslot == line.bslot) {
                    admit_bslot = -1;
                }
                if (!bs) {
                    if (line.badm_ok) {
                        // Desync guard: stop an orphaned slot if the engine confirms admission.
                        engine.bstop(line.bslot);
                    }
                    queue_tasks.pop_deferred_task(-1);
                    break;
                }
                if (line.badm_ok) {
                    // Handoff succeeded: the admitting lane is now free for the next BGEN while this slot decodes.
                    // If CANCEL/BSTOP arrived during prefill/handoff, re-send BSTOP because engines reset per-slot flags on BADM 1.
                    bool stop_sent = false;
                    {
                        std::lock_guard<std::mutex> mlk(multislot_mtx);
                        const auto * e = multislot_router.get(bs->bslot);
                        stop_sent = e && e->stop_sent;
                    }
                    if (bs->cancelled || stop_sent) {
                        {
                            std::lock_guard<std::mutex> mlk(multislot_mtx);
                            multislot_router.mark_stop_sent(bs->bslot);
                        }
                        engine.bstop(bs->bslot);
                    }
                    queue_tasks.pop_deferred_task(-1);
                } else {
                    // BADM <slot> 0: only 503 on a true refusal (no preceding DONE).
                    // A 1-token / EOS / stop / cancel completion follows DONE with BADM 0 and completes cleanly.
                    if (!bs->admit_done) {
                        if (!bs->cancelled) {
                            send_error(*bs->task, "engine refused batch slot admission", ERROR_TYPE_UNAVAILABLE);
                        }
                        finish_slot(*bs);
                    } else if (bs->cancelled) {
                        finish_slot(*bs);
                    } else if (bs->admit_finish == "nonfinite") {
                        send_error(*bs->task, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
                        finish_slot(*bs);
                    } else {
                        if (bs->stop == STOP_TYPE_NONE) {
                            if (bs->admit_finish == "length") {
                                bs->stop      = STOP_TYPE_LIMIT;
                                bs->truncated = false;
                            } else {
                                bs->stop = STOP_TYPE_EOS;
                            }
                        }
                        send_final_response(*bs);
                        finish_slot(*bs);
                    }
                }
                break;
            }

            case EngineLine::REUSED:
            case EngineLine::OTHER:
            case EngineLine::NONE:
                break;
        }
    }

    bool accept_special_token(const Slot & s, llama_token token) const {
        return params.special ||
            s.task->params.sampling.preserved_tokens.find(token) != s.task->params.sampling.preserved_tokens.end();
    }

    // mirrors post_decode + process_token in server-context.cpp
    void on_token(Slot & s, llama_token tok) {
        if (s.stats.n_gen == 0) {
            s.stats.update_prompt_last();
        }
        const int64_t prev_gen_us = s.stats.t_gen_last;
        s.stats.n_gen++;
        s.stats.update_gen_last();
        {
            std::lock_guard<std::mutex> lk(telemetry_mtx);
            const int64_t now_us = ggml_time_us();
            if (s.bslot >= 0) {
                const int64_t  ref = prev_gen_us > 0 ? prev_gen_us : now_us;
                const uint64_t dus = (uint64_t) std::max<int64_t>(1, now_us - ref);
                metrics.predict.add(1, 1, dus);
                metrics.predict_bucket.add(1, 1, dus);
            } else {
                // Flush any remaining fresh prompt tokens into /metrics on first generated token
                const uint64_t fresh_total = telemetry.n_prompt_tokens > telemetry.n_prompt_tokens_cache
                    ? (telemetry.n_prompt_tokens - telemetry.n_prompt_tokens_cache) : 0;
                if (fresh_total > telemetry.prompt_metrics_accounted) {
                    const uint64_t dtok = fresh_total - telemetry.prompt_metrics_accounted;
                    const int64_t  dus  = now_us > telemetry.prompt_metrics_last_us
                        ? (now_us - telemetry.prompt_metrics_last_us) : 1;
                    metrics.add_prompt(dtok, (uint64_t) dus);
                    telemetry.prompt_metrics_accounted = fresh_total;
                    telemetry.prompt_metrics_last_us   = now_us;
                }
                telemetry.n_prompt_tokens_processed = telemetry.n_prompt_tokens;
                telemetry.n_generated_tokens        = s.stats.n_gen;
                telemetry.n_remain = s.n_predict >= 0
                    ? std::max<int32_t>(0, s.n_predict - (int32_t) s.stats.n_gen)
                    : -1;
                // Credit generated tokens live into /metrics so curves & gauges move smoothly during decode
                if (s.stats.n_gen > telemetry.gen_metrics_accounted) {
                    const uint64_t dgen = s.stats.n_gen - telemetry.gen_metrics_accounted;
                    const int64_t  ref  = telemetry.gen_metrics_last_us > 0 ? telemetry.gen_metrics_last_us : now_us;
                    const uint64_t dus  = (uint64_t) std::max<int64_t>(1, now_us - ref);
                    metrics.predict.add(dgen, dgen, dus);
                    metrics.predict_bucket.add(dgen, dgen, dus);
                    telemetry.gen_metrics_accounted = s.stats.n_gen;
                    telemetry.gen_metrics_last_us   = now_us;
                }
                metrics.n_decode++;
                metrics.n_busy_slots++;
            }
        }

        completion_token_output result;
        result.tok          = tok;
        result.prob         = 1.0f;
        result.text_to_send = common_token_to_piece(vocab, tok, accept_special_token(s, tok));

        const std::string token_str = result.text_to_send;
        s.generated_text += token_str;
        if (s.task->params.return_tokens) {
            s.generated_tokens.push_back(tok);
        }
        s.has_next_token = true;

        const bool incomplete = validate_utf8(s.generated_text) < s.generated_text.size();

        if (!incomplete) {
            size_t pos = std::min(s.n_sent_text, s.generated_text.size());
            const std::string str_test = s.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = s.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                s.generated_text.erase(s.generated_text.begin() + pos + stop_pos, s.generated_text.end());
                pos = std::min(s.n_sent_text, s.generated_text.size());
            } else if (s.has_next_token && !llama_vocab_is_eog(vocab, tok)) {
                stop_pos  = s.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            if (send_text) {
                result.text_to_send = s.generated_text.substr(pos, std::string::npos);
                s.n_sent_text += result.text_to_send.size();
            } else {
                result.text_to_send = "";
            }
        } else {
            // A token can end mid-character. Its ID is ready even while its text is buffered.
            result.text_to_send.clear();
        }
        if (s.task->params.stream && (!incomplete || s.task->params.return_tokens)) {
            send_partial_response(s, result, false, false);
        }

        if (s.stats.n_gen > 0 && s.has_next_token && !s.has_budget()) {
            s.stop           = STOP_TYPE_LIMIT;
            s.has_next_token = false;
        }
        if (result.text_to_send.find('\n') != std::string::npos) {
            s.has_new_line = true;
        }
        if (llama_vocab_is_eog(vocab, tok)) {
            s.stop           = STOP_TYPE_EOS;
            s.has_next_token = false;
        }

        // a stop the engine does not know about (stop string, our limit): tell it, keep draining to its DONE/BDONE
        if (!s.has_next_token && s.stop != STOP_TYPE_EOS && !s.stop_sent) {
            s.stop_sent = true;
            if (s.bslot >= 0) {
                {
                    std::lock_guard<std::mutex> mlk(multislot_mtx);
                    multislot_router.mark_stop_sent(s.bslot);
                }
                engine.bstop(s.bslot);
            } else {
                engine.stop();
            }
        }
    }

    bool prompt_n_matches(const server_task & t, const Slot & s, long long prompt_n) const {
        if (prompt_n == (long long) t.n_tokens()) return true;
        // A Hy4 picture prompt carries one pad token per picture and the engine expands it to the picture's rows
        // in its DONE count. Accept only a larger count; anything smaller is still a mismatch.
        return engine_is_hy4 && !s.hy4_image_paths.empty() && prompt_n >= (long long) t.n_tokens();
    }

    // Real BGEN wire protocol: T -> DONE -> BADM <slot> <0|1>.
    // Record DONE metadata and defer finalization vs batch-decode handoff until BADM arrives.
    void on_bgen_done(Slot & s, const EngineLine & d) {
        if (!s.active()) {
            return;
        }
        const server_task & t = *s.task;
        SRV_INF("task %d: BGEN DONE slot=%d produced=%lld prompt=%lld prompt_ms=%.1f decode_ms=%.1f finish=%s drafts=%lld/%lld reused=%lld\n",
                t.id, s.bslot, d.produced, d.prompt_n, d.prompt_ms, d.decode_ms, d.finish.c_str(), d.draft_accepted, d.draft_offered, d.reused);
        {
            const long long fresh_n = std::max<long long>(0, d.prompt_n - d.reused);
            const double pp_ms_tok  = fresh_n > 0 ? d.prompt_ms / (double) fresh_n : 0.0;
            const double pp_tps     = d.prompt_ms > 0.0 ? (double) fresh_n * 1e3 / d.prompt_ms : 0.0;
            const double tg_ms_tok  = d.produced > 0 ? d.decode_ms / (double) d.produced : 0.0;
            const double tg_tps     = d.decode_ms > 0.0 ? (double) d.produced * 1e3 / d.decode_ms : 0.0;
            SRV_INF("slot %d: task %d: prompt eval time = %9.2f ms / %6lld tokens (%6.2f ms/tok, %7.2f tok/s) [cached=%lld]\n",
                    s.bslot, t.id, d.prompt_ms, fresh_n, pp_ms_tok, pp_tps, d.reused);
            SRV_INF("slot %d: task %d:        eval time = %9.2f ms / %6lld tokens (%6.2f ms/tok, %7.2f tok/s)\n",
                    s.bslot, t.id, d.decode_ms, d.produced, tg_ms_tok, tg_tps);
        }

        if (!prompt_n_matches(t, s, d.prompt_n)) {
            SRV_ERR("task %d: engine prompt size mismatch: sent %d, engine reports %lld; refusing the response\n",
                    t.id, t.n_tokens(), d.prompt_n);
            if (!s.cancelled) {
                send_error(t, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
            }
            // Wait for BADM <slot> <0|1> before tearing down the slot so slot state stays synchronized.
            // BADM 0 releases cleanly; BADM 1 sees cancelled=true and issues BSTOP.
            s.cancelled    = true;
            s.admit_done   = true;
            s.admit_finish = "prompt_mismatch";
            return;
        }

        s.stats.n_prompt_cached    = (uint64_t) std::max<long long>(d.reused, (long long) s.stats.n_prompt_cached);
        s.stats.n_prompt_processed = (uint64_t) std::max<long long>(0, d.prompt_n - (long long) s.stats.n_prompt_cached);
        s.stats.n_draft_tokens     = (uint64_t) d.draft_offered;
        s.stats.n_draft_accepted   = (uint64_t) d.draft_accepted;
        if (s.stats.t_prompt_last == 0) {
            s.stats.update_prompt_last();
        }
        if (s.stats.t_gen_last == 0 && s.stats.n_gen > 0) {
            s.stats.update_gen_last();
        }
        s.admit_done   = true;
        s.admit_finish = d.finish;
        if (s.bslot >= 0) {
            std::lock_guard<std::mutex> mlk(multislot_mtx);
            multislot_router.mark_prefill_done(s.bslot);
        }
        {
            std::lock_guard<std::mutex> lk(telemetry_mtx);
            const int64_t now_us = ggml_time_us();
            if (s.stats.n_prompt_processed > telemetry.prompt_metrics_accounted) {
                const uint64_t rem = s.stats.n_prompt_processed - telemetry.prompt_metrics_accounted;
                const uint64_t dus = (uint64_t) std::max<int64_t>(1, now_us - telemetry.prompt_metrics_last_us);
                metrics.add_prompt(rem, dus);
                telemetry.prompt_metrics_accounted = s.stats.n_prompt_processed;
            }
            if (s.stats.n_prompt_cached > telemetry.prompt_cached_accounted) {
                metrics.add_prompt_cached(s.stats.n_prompt_cached - telemetry.prompt_cached_accounted);
                telemetry.prompt_cached_accounted = s.stats.n_prompt_cached;
            }
        }
    }

    void on_done(Slot & s, const EngineLine & d, bool is_bdone) {
        if (!s.active()) {
            return;
        }
        const server_task & t = *s.task;
        // the engine's own clock: prompt and decode times as it measured them
        SRV_INF("task %d: %s produced=%lld prompt=%lld prompt_ms=%.1f decode_ms=%.1f finish=%s drafts=%lld/%lld reused=%lld\n",
                t.id, is_bdone ? "BDONE" : "DONE", d.produced, d.prompt_n, d.prompt_ms, d.decode_ms, d.finish.c_str(),
                d.draft_accepted, d.draft_offered, d.reused);
        if (!is_bdone) {
            const long long fresh_n = std::max<long long>(0, d.prompt_n - d.reused);
            const double pp_ms_tok  = fresh_n > 0 ? d.prompt_ms / (double) fresh_n : 0.0;
            const double pp_tps     = d.prompt_ms > 0.0 ? (double) fresh_n * 1e3 / d.prompt_ms : 0.0;
            const double tg_ms_tok  = d.produced > 0 ? d.decode_ms / (double) d.produced : 0.0;
            const double tg_tps     = d.decode_ms > 0.0 ? (double) d.produced * 1e3 / d.decode_ms : 0.0;
            SRV_INF("slot %d: task %d: prompt eval time = %9.2f ms / %6lld tokens (%6.2f ms/tok, %7.2f tok/s) [cached=%lld]\n",
                    s.bslot >= 0 ? s.bslot : 0, t.id, d.prompt_ms, fresh_n, pp_ms_tok, pp_tps, d.reused);
            SRV_INF("slot %d: task %d:        eval time = %9.2f ms / %6lld tokens (%6.2f ms/tok, %7.2f tok/s)\n",
                    s.bslot >= 0 ? s.bslot : 0, t.id, d.decode_ms, d.produced, tg_ms_tok, tg_tps);

            // A Hy4 picture prompt carries one pad token per picture before the engine expands it to the
            // picture's rows; the engine DONE reports the expanded count, so the mismatch is expected there.
            if (!prompt_n_matches(t, s, d.prompt_n)) {
                // the engine answered for another prompt: never pass that off as this request's reply
                SRV_ERR("task %d: engine prompt size mismatch: sent %d, engine reports %lld; refusing the response\n", t.id, t.n_tokens(), d.prompt_n);
                if (!s.cancelled) {
                    send_error(t, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
                }
                finish_slot(s);
                return;
            }

            s.stats.n_prompt_cached    = (uint64_t) std::max<long long>(d.reused, (long long) s.stats.n_prompt_cached);
            s.stats.n_prompt_processed = (uint64_t) std::max<long long>(0, d.prompt_n - (long long) s.stats.n_prompt_cached);
            if (engine_is_hy4 && !s.hy4_image_paths.empty() && d.prompt_n > (long long) t.n_tokens()) {
                std::lock_guard<std::mutex> lk(telemetry_mtx);
                telemetry.n_prompt_tokens = (uint64_t) d.prompt_n;
            }
            s.stats.n_draft_tokens     = (uint64_t) d.draft_offered;
            s.stats.n_draft_accepted   = (uint64_t) d.draft_accepted;
            // strata-hy4's solo DONE carries the exact verify-step count as field 9 (card c78201); the other
            // engines' field 9 is engine-specific tail data (strata-poly's expert-cache hits, ...), so only
            // hy4's is consumed here. Without field 9 the per-request fallback in send_final_response still
            // counts one verify step per request that drafted.
            // strata-dsv41 also appends verify_steps as field 9 now (DSpark round telemetry), same slot as hy4.
            if ((engine_is_hy4 || engine_is_dsv41) && d.has_verify_steps) {
                s.stats.n_draft_verif_steps = (uint64_t) std::max<long long>(0, d.verify_steps);
            }
        } else {
            if (d.draft_offered > 0 || d.draft_accepted > 0) {
                s.stats.n_draft_tokens      += (uint64_t) std::max<long long>(0, d.draft_offered);
                s.stats.n_draft_accepted    += (uint64_t) std::max<long long>(0, d.draft_accepted);
                s.stats.n_draft_verif_steps += (uint64_t) std::max<long long>(0, d.verify_steps);
            }
            if (d.has_verify_steps) {
                s.batch_has_verify_steps = true;
                s.batch_verify_steps     = (uint64_t) std::max<long long>(0, d.verify_steps);
            }
        }
        if (s.stats.t_prompt_last == 0) {
            s.stats.update_prompt_last();
        }
        if (s.stats.t_gen_last == 0 && s.stats.n_gen > 0) {
            s.stats.update_gen_last();
        }

        if (s.cancelled) {
            finish_slot(s);
            return;
        }
        if (d.finish == "nonfinite") {
            send_error(t, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
            finish_slot(s);
            return;
        }
        if (s.stop == STOP_TYPE_NONE) {
            if (d.finish == "length") {
                s.stop      = STOP_TYPE_LIMIT;
                s.truncated = false;
            } else {
                s.stop = STOP_TYPE_EOS;
            }
        }
        send_final_response(s);
        finish_slot(s);
    }

    void finish_slot(Slot & s) {
        const int finished_bslot = s.bslot;
        if (finished_bslot >= 0) {
            {
                std::lock_guard<std::mutex> mlk(multislot_mtx);
                multislot_router.release(finished_bslot);
            }
            if (admit_bslot == finished_bslot) {
                admit_bslot = -1;
            }
        }
        {
            std::lock_guard<std::mutex> lk(telemetry_mtx);
            if (!s.cancelled && s.task) {
                telemetry.last_kv_tokens    = (uint64_t) s.task->n_tokens() + s.stats.n_gen;
                telemetry.last_cache_tokens = s.stats.n_prompt_cached;
            }
            if (finished_bslot < 0 || telemetry.id_task == (s.task ? s.task->id : -2)) {
                telemetry.is_processing             = false;
                telemetry.id_task                   = -1;
                telemetry.n_prompt_tokens           = 0;
                telemetry.n_prompt_tokens_processed = 0;
                telemetry.n_prompt_tokens_cache     = 0;
                telemetry.n_generated_tokens        = 0;
                telemetry.n_remain                  = -1;
                telemetry.has_next_token            = true;
                telemetry.has_new_line              = false;
            }
        }
        s.release();
        queue_tasks.pop_deferred_task(-1);
    }

    // mirrors send_partial_response in server-context.cpp
    void send_partial_response(const Slot & s, const completion_token_output & tkn, bool is_progress, bool is_begin, long long pp_done = 0) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();
        const server_task & t = *s.task;

        res->id    = t.id;
        res->index = t.index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = t.n_tokens();
            res->progress.cache     = (int32_t) s.stats.n_prompt_cached;
            res->progress.processed = (int32_t) pp_done;
            res->progress.time_ms   = s.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded             = (int32_t) s.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) s.stats.n_prompt_cached;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        if (s.stop != STOP_TYPE_NONE || t.params.timings_per_token) {
            res->stats = s.stats;
        }
        queue_results.send(std::move(res));
    }

    // mirrors send_final_response in server-context.cpp
    void send_final_response(Slot & s) {
        auto res = std::make_unique<server_task_result_cmpl_final>();
        server_task & t = *s.task;

        res->id      = t.id;
        res->id_slot = s.bslot >= 0 ? s.bslot : 0;
        res->index   = t.index;

        if (t.params.stream) {
            res->content = "";
            res->tokens  = llama_tokens{};
        } else {
            res->content = std::move(s.generated_text);
            res->tokens  = std::move(s.generated_tokens);
        }
        res->stats           = s.stats;
        res->prompt          = tokens_to_str(vocab, t.tokens.get_text_tokens());
        res->response_fields = std::move(t.params.response_fields);

        res->truncated             = s.truncated;
        res->n_decoded             = (int32_t) s.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) s.stats.n_prompt_cached;
        res->n_tokens_cached       = t.n_tokens() + (int32_t) s.stats.n_gen;
        res->has_new_line          = s.has_new_line;
        res->stopping_word         = s.stopping_word;
        res->stop                  = s.stop;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->stream            = t.params.stream;
        // always report usage in the final streamed chunk: upstream PolyStrata's server does, and its clients
        // (tools/strata_bench.py reads prompt_tokens from it) do not send stream_options.include_usage
        res->include_usage     = true;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        res->generation_params = t.params;

        // cumulative server metrics (reconcile only what was not already credited live)
        {
            std::lock_guard<std::mutex> lk(telemetry_mtx);
            const int64_t now_us = ggml_time_us();
            if (s.bslot < 0) {
                if (s.stats.n_prompt_processed > telemetry.prompt_metrics_accounted) {
                    const uint64_t rem = s.stats.n_prompt_processed - telemetry.prompt_metrics_accounted;
                    const uint64_t dus = (uint64_t) std::max<int64_t>(1, now_us - telemetry.prompt_metrics_last_us);
                    metrics.add_prompt(rem, dus);
                    telemetry.prompt_metrics_accounted = s.stats.n_prompt_processed;
                }
                if (s.stats.n_prompt_cached > telemetry.prompt_cached_accounted) {
                    metrics.add_prompt_cached(s.stats.n_prompt_cached - telemetry.prompt_cached_accounted);
                    telemetry.prompt_cached_accounted = s.stats.n_prompt_cached;
                }
                if (s.stats.n_gen > telemetry.gen_metrics_accounted) {
                    const uint64_t rem = s.stats.n_gen - telemetry.gen_metrics_accounted;
                    const int64_t  ref = telemetry.gen_metrics_last_us > 0 ? telemetry.gen_metrics_last_us : now_us;
                    const uint64_t dus = (uint64_t) std::max<int64_t>(1, now_us - ref);
                    metrics.predict.add(rem, rem, dus);
                    metrics.predict_bucket.add(rem, rem, dus);
                    telemetry.gen_metrics_accounted = s.stats.n_gen;
                }
            }
            if (s.bslot >= 0) {
                const uint64_t decode_steps = s.batch_has_verify_steps ? s.batch_verify_steps : s.stats.n_gen;
                metrics.n_decode     += decode_steps;
                metrics.n_busy_slots += decode_steps;
            }
            metrics.n_tokens_max = std::max<uint64_t>(metrics.n_tokens_max, (uint64_t) t.n_tokens() + s.stats.n_gen);
            metrics.n_draft_tokens   += s.stats.n_draft_tokens;
            metrics.n_draft_accepted += s.stats.n_draft_accepted;
            if (s.stats.n_draft_tokens > 0) {
                metrics.n_draft_verif_steps += s.stats.n_draft_verif_steps > 0 ? s.stats.n_draft_verif_steps : 1;
            }
        }

        queue_results.send(std::move(res));
    }

    server_metrics metrics;

    // ---- routes ----------------------------------------------------------------------------------------------------

    std::unique_ptr<res_generator> create_response() {
        return std::make_unique<res_generator>(queue_tasks, queue_results);
    }

    json model_info_json() const {
        json modalities = json::array({"text"});
        if (chat_params.allow_image) {
            modalities.push_back("image");
        }
        return json {
            {"id",       model_name},
            {"object",   "model"},
            {"created",  std::time(0)},
            {"owned_by", "unbiasedstrata"},
            {"context_length",   n_ctx},
            {"input_modalities", modalities},
            {"meta", {
                {"vocab_type",  llama_vocab_type(vocab)},
                {"n_vocab",     llama_vocab_n_tokens(vocab)},
                {"n_ctx",       n_ctx},
                {"engine",      engine_name()},
            }},
        };
    }

    // ---- the literals of a request (literals.hpp) ----------------------------------------------------------------

    // the control tokens' texts and the marker-like added tokens' texts, from the vocabulary
    void init_literals() {
        std::vector<std::string> texts;
        const int32_t n = llama_vocab_n_tokens(vocab);
        for (int32_t id = 0; id < n; ++id) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, id);
            const char * text = llama_vocab_get_text(vocab, id);
            if (text == nullptr || *text == '\0') continue;
            if (attr & LLAMA_TOKEN_ATTR_CONTROL) {
                texts.emplace_back(text);
            } else if ((attr & LLAMA_TOKEN_ATTR_USER_DEFINED) && strata_frontend::Literals::marker_like(text)) {
                texts.emplace_back(text);
            }
        }
        literals = strata_frontend::Literals::from_texts(std::move(texts));
        LOG_INF("literals: %zu control-token texts are text inside a message%s\n", literals.tags.size(),
                literals.think_open.empty() ? "" : " (an assistant message keeps a leading <think> block)");
    }

    // the first UTF-8 character boundary at or after the middle of `s`; 0 when `s` is one character
    static size_t utf8_half(const std::string & s) {
        size_t cut = s.size() / 2;
        while (cut < s.size() && ((unsigned char) s[cut] & 0xC0) == 0x80) ++cut;
        return cut < s.size() ? cut : 0;
    }

    // Text inside a plain span, tokenized as text. parse_special=false keeps the control tokens as text; an added
    // token the tokenizer matches regardless (USER_DEFINED: <think>, <tool_call> in Qwen's vocabulary) is split in
    // two and each half tokenized again, until no piece is one. A one-character added token is that character.
    void tokenize_plain(const std::string & text, llama_tokens & out) const {
        for (llama_token t : common_tokenize(vocab, text, false, false)) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, t);
            if ((attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) == 0) {
                out.push_back(t);
                continue;
            }
            const std::string piece = common_token_to_piece(vocab, t, true);
            const size_t cut = utf8_half(piece);
            if (cut == 0) { // one character: that character
                out.push_back(t);
                continue;
            }
            tokenize_plain(piece.substr(0, cut), out);
            tokenize_plain(piece.substr(cut), out);
        }
    }

    // the rendered prompt tokenized: the plain spans (literals.hpp) as text, the rest with specials parsed and the
    // media markers resolved, as process_mtmd_prompt / tokenize_input_prompts do for a prompt without plain spans
    server_tokens tokenize_prompt(const std::string & prompt, const std::vector<std::pair<size_t, size_t>> & plain,
                                  const std::vector<raw_buffer> & files) const {
        server_tokens out(llama_tokens{}, mctx != nullptr);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        if (add_bos) {
            out.push_back(llama_vocab_bos(vocab));
        }
        const std::string marker = mctx != nullptr ? std::string(get_media_marker()) : std::string();
        size_t next_file = 0;
        auto special_segment = [&](const std::string & seg) {
            if (seg.empty()) return;
            size_t n_media = 0;
            if (!marker.empty()) {
                for (size_t p = seg.find(marker); p != std::string::npos; p = seg.find(marker, p + marker.size())) ++n_media;
            }
            if (n_media == 0) {
                for (llama_token t : common_tokenize(vocab, seg, false, true)) out.push_back(t);
                return;
            }
            if (next_file + n_media > files.size()) {
                throw std::invalid_argument("the prompt has more media markers than files");
            }
            const std::vector<raw_buffer> sub(files.begin() + (long) next_file, files.begin() + (long) (next_file + n_media));
            next_file += n_media;
            server_tokens part = process_mtmd_prompt(mctx, seg, sub, init_opt);
            // mtmd adds the BOS this prompt already has
            size_t i = (add_bos && part.size() > 0 && part[0] == llama_vocab_bos(vocab)) ? 1 : 0;
            while (i < part.size()) {
                if (part[i] == LLAMA_TOKEN_NULL) {
                    const mtmd_input_chunk * chunk = part.find_chunk(i).get();
                    out.push_back(chunk);
                    i += mtmd_input_chunk_get_n_tokens(chunk);
                } else {
                    out.push_back(part[i]);
                    ++i;
                }
            }
        };
        size_t pos = 0;
        llama_tokens plain_toks;
        for (const auto & span : plain) {
            special_segment(prompt.substr(pos, span.first - pos));
            plain_toks.clear();
            tokenize_plain(prompt.substr(span.first, span.second - span.first), plain_toks);
            for (llama_token t : plain_toks) out.push_back(t);
            pos = span.second;
        }
        special_segment(prompt.substr(pos));
        // Hy4 pictures use GEN image=<path>, not mtmd media markers (mctx is null there): nothing to account for.
        if (mctx != nullptr && next_file != files.size()) {
            throw std::invalid_argument("the prompt has fewer media markers than files");
        }
        return out;
    }

    // mirrors handle_completions_impl in server-context.cpp without the parts the engine has no use for
    // (n_cmpl > 1, prompt logging, message spans for checkpoints). `plain`: the prompt's byte spans that are text
    // (a control token's text inside a message, literals.hpp)
    std::unique_ptr<res_generator> handle_completions(const server_http_req & req, const json & data,
                                                      const std::vector<raw_buffer> & files, task_response_type res_type,
                                                      const std::vector<std::pair<size_t, size_t>> & plain = {}) {
        auto res = create_response();
        auto completion_id = gen_chatcmplid();
        auto & rd = res->rd;

        res->set_req(&req);

        int32_t sse_ping_interval = params.sse_ping_interval;

        try {
            const auto & prompt = data.at("prompt");

            std::vector<server_tokens> inputs;
            if (!plain.empty() && prompt.is_string()) {
                // Hy4 image buffers travel in GEN image=<path>, not through mtmd marker accounting.
                static const std::vector<raw_buffer> no_mtmd_files;
                inputs.push_back(tokenize_prompt(prompt.get<std::string>(), plain,
                                                 engine_is_hy4 ? no_mtmd_files : files));
            } else if (res_type != TASK_RESPONSE_TYPE_NONE && mctx != nullptr) {
                inputs.push_back(process_mtmd_prompt(mctx, prompt.get<std::string>(), files, init_opt));
            } else {
                inputs = tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt);
            }
            if (inputs.size() != 1) {
                throw std::invalid_argument("this server takes one prompt per request");
            }

            server_task task = server_task(SERVER_TASK_TYPE_COMPLETION);
            task.id     = rd.get_new_id();
            task.tokens = std::move(inputs[0]);
            task.params = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
            if (engine_is_hy4 && (!task.params.sampling.logit_bias.empty() || data.value("ignore_eos", false))) {
                throw std::invalid_argument("Hy4 does not implement logit_bias or ignore_eos");
            }
            if (task.params.sampling.reasoning_budget_tokens >= 0 &&
                (engine_is_hy4 || engine_is_ik2 || engine_is_poly)) {
                throw std::invalid_argument("this engine does not implement reasoning_budget_tokens");
            }
            if (engine_is_ik2) {
                const auto & s = task.params.sampling;
                if (!s.logit_bias.empty() || data.value("ignore_eos", false)) {
                    throw std::invalid_argument("Inkling does not implement logit_bias or ignore_eos");
                }
                if (s.penalty_last_n != 0 &&
                    (s.penalty_repeat != 1.0f || s.penalty_present != 0.0f || s.penalty_freq != 0.0f)) {
                    throw std::invalid_argument("Inkling does not implement repetition, presence, or frequency penalties");
                }
                const int limit = 1000;
                if (s.top_k > limit) {
                    throw std::invalid_argument("Inkling top_k exceeds the engine limit of " + std::to_string(limit));
                }
            }
            if (task.params.n_cmpl > 1) {
                throw std::invalid_argument("n > 1 is not supported by this server");
            }
            // after the last throw: launch() at dequeue is the only erase, so inserting before a refusal would leak
            // Frontend-only request field: auto|subset|full; anything else is a 400.
            if (data.contains("head_vocab")) {
                auto hv_it = data.at("head_vocab");
                if (!hv_it.is_string()) {
                    throw std::invalid_argument("head_vocab: expected auto, subset or full");
                }
                const std::string hv_mode = hv_it.get<std::string>();
                if (hv_mode != "auto" && hv_mode != "subset" && hv_mode != "full") {
                    throw std::invalid_argument("head_vocab: expected auto, subset or full");
                }
                {
                    std::lock_guard<std::mutex> lk(head_vocab_mtx);
                    head_vocab_by_id[task.id] = hv_mode;
                }
            }
            if (data.contains("loop_passes")) {
                auto lp_it = data.at("loop_passes");
                if (!lp_it.is_number_integer()) {
                    throw std::invalid_argument("loop_passes: expected integer 1, 2 or 3");
                }
                const int lp_val = lp_it.get<int>();
                if (lp_val < 1 || lp_val > 3) {
                    throw std::invalid_argument("loop_passes: expected integer 1, 2 or 3");
                }
                if (engine_is_poly || engine_is_hy4 || engine_is_ik2) {
                    throw std::invalid_argument("loop_passes is only supported on the strata engine");
                }
                {
                    std::lock_guard<std::mutex> lk(head_vocab_mtx);
                    loop_passes_by_id[task.id] = lp_val;
                }
            }
            sse_ping_interval = task.params.sse_ping_interval;

            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = model_name;

            if (engine_is_hy4 && hy4_vision && !files.empty()) {
                std::string ferr;
                Hy4TempGuard guard;
                guard.paths = write_hy4_image_files(files, ferr);
                if (guard.paths.size() != files.size()) {
                    throw std::runtime_error(ferr.empty() ? "cannot stage Hy4 pictures" : ferr);
                }
                guard.armed = true;
                {
                    std::lock_guard<std::mutex> lk(hy4_images_mtx);
                    hy4_images_by_id[task.id] = guard.paths;
                }
                guard.armed = false; // the map now owns the files
            }

            const int hy4_task_id = task.id;
            std::vector<server_task> tasks;
            tasks.push_back(std::move(task));
            try {
                rd.post_tasks(std::move(tasks));
            } catch (...) {
                if (engine_is_hy4) cleanup_hy4_images((size_t) hy4_task_id);
                throw;
            }
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        const auto should_stop = [this, &req] { return stopping.load() || req.should_stop(); };
        const bool stream = json_value(data, "stream", false);

        if (!stream) {
            auto all_results = rd.wait_for_all(should_stop);
            if (all_results.is_terminated) {
                return res; // connection closed
            } else if (all_results.error) {
                res->error(all_results.error->to_json());
                return res;
            } else {
                GGML_ASSERT(all_results.results.size() == 1);
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(all_results.results[0].get()) != nullptr);
                res->ok(all_results.results[0]->to_json());
            }
            return res;
        }

        // streaming: the first error is a plain (non-stream) error response, as OpenAI does
        auto first_result = rd.next(should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(should_stop());
            return res;
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // headers and status only
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status       = 200;
        res->content_type = "text/event-stream";
        // the stream is counted until its generator dies with the response (main.cpp drains on this at shutdown)
        ++live_streams;
        auto counting = std::shared_ptr<void>(nullptr, [this](void *) { --live_streams; });
        res->set_next([this, counting, res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            // the obligation (id:9d391f): a stream this server tears down ends with an explicit error event,
            // never with a silent clean close - and an OAI-format stream also gets its [DONE] terminator, so a
            // client that only watches for the terminator still sees an end it can distinguish from abandonment.
            // The counterparty's own teardown (a client that went away) is not a teardown this server causes.
            const auto format_error = [res_type](const json & res_json) -> std::string {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({{"event", "error"}, {"data", res_json}});
                }
                if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                    return format_oai_sse(json {{ "error", res_json }});
                }
                return format_oai_sse(json {{ "error", res_json }}) + "data: [DONE]\n\n";
            };
            const auto shutting_down_event = [format_error] {
                return format_error(format_error_response("the server is shutting down", ERROR_TYPE_UNAVAILABLE));
            };
            auto effective_should_stop = [this, res_this]() { return stopping.load() || res_this->should_stop(); };

            try {
                if (effective_should_stop()) {
                    if (stopping.load()) {
                        output = shutting_down_event();
                    }
                    return false;
                }
                if (!res_this->data.empty()) {
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }
                server_response_reader & rd = res_this->rd;
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;
                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    return false;
                }
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true;
                    }
                    if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t) sse_ping_interval * 1000) {
                        timeout = true;
                        return true;
                    }
                    return false;
                });
                if (timeout) {
                    // a client with an idle timeout (pi: 5 minutes) stays attached; a client that is gone fails this write
                    output = ":\n\n";
                    return true;
                }
                if (result == nullptr) {
                    GGML_ASSERT(effective_should_stop());
                    if (stopping.load()) {
                        output = shutting_down_event();
                    }
                    return false;
                }
                if (result->is_error()) {
                    output = format_error(result->to_json());
                    return false;
                }
                GGML_ASSERT(
                    dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr ||
                    dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                );
                json res_json = result->to_json();
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    output = format_anthropic_sse(res_json);
                } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                    output = format_oai_resp_sse(res_json);
                } else {
                    output = format_oai_sse(res_json);
                }
                return true;
            } catch (const std::exception & e) {
                output = format_error(format_error_response(e.what(), ERROR_TYPE_SERVER));
                return false;
            }
        });
        return res;
    }
};

// ---- strata_context -------------------------------------------------------------------------------------------------

strata_context::strata_context() : impl(std::make_unique<strata_context_impl>()) {}
strata_context::~strata_context() = default;

bool strata_context::start_engine(const common_params & params, const std::string & engine_exe,
                                  const std::vector<std::string> & engine_args, std::string & err) {
    impl->params      = params;
    impl->engine_exe  = engine_exe;
    impl->engine_args = engine_args;
    impl->engine_is_poly = engine_exe.find("strata-poly") != std::string::npos;

    const std::filesystem::path checkpoint(params.model.path);
    const bool is_pack = checkpoint.extension() == ".strata";
    impl->engine_is_hy4 = strata_frontend::hy4_engine_is_hy4(engine_exe, params.model.path);
    std::vector<std::string> argv;
    argv.push_back(engine_exe);
    argv.push_back("--serve");
    if (is_pack) {
        // The child must execute the same pack whose vocabulary the front end reads.
        for (size_t i = 0; i < engine_args.size(); ++i) {
            if ((engine_args[i] == "--model" || engine_args[i] == "--native") &&
                (i + 1 == engine_args.size() || engine_args[i + 1] != checkpoint)) {
                err = "for .strata packs, -m selects the checkpoint for both the front end and the runner";
                return false;
            }
        }
#ifndef STRATA_HY4_VOCAB
        err = "rebuild the front end with libzstd development files to read .strata checkpoints";
        return false;
#endif
        if (!params.mmproj.path.empty()) {
            err = "Hy4 text serving accepts a text checkpoint and its Engram shard";
            return false;
        }
        argv.insert(argv.end(), {"--model", checkpoint.string()});
        if (std::find(engine_args.begin(), engine_args.end(), "--engram") == engine_args.end()) {
            argv.insert(argv.end(), {"--engram", (checkpoint.parent_path() / "Hy4-Flash-Engram-Q8.strata").string()});
        }
    } else if (impl->engine_is_hy4) {
        if (!params.mmproj.path.empty()) {
            err = "Hy4 text serving accepts a text checkpoint and its Engram shard";
            return false;
        }
        const bool has_model =
            std::find(engine_args.begin(), engine_args.end(), "--model") != engine_args.end() ||
            std::find(engine_args.begin(), engine_args.end(), "--native") != engine_args.end();
        if (!has_model) {
            argv.insert(argv.end(), {"--model", checkpoint.string()});
        }
    }
    // Hy4 reads pictures from its own Vision shard (protocol 1.6b GEN image=<file>), not from a frontend
    // mmproj; images are enabled only when the engine is started with --vision FILE. Scan every Hy4 start:
    // both a .strata pack (-m model.strata -- --vision shard) and a GGUF/native checkpoint take this path.
    if (impl->engine_is_hy4) {
        impl->hy4_vision = strata_frontend::hy4_vision_requested(engine_args);
    }
    for (const auto & a : engine_args) {
        argv.push_back(a);
    }
    return impl->engine.start(engine_exe, argv, err);
}

void strata_context::set_picture_cache(size_t entries, size_t bytes) {
    impl->pictures.configure(entries, bytes);
}

std::map<std::string, std::string> strata_context::engine_info() const {
    return impl->engine.info();
}

void strata_context::set_vram_reserve_state(const std::string & path, int wait_s) {
    auto & I = *impl;
    std::lock_guard<std::mutex> lk(I.vram_mtx);
    I.vram_state_file = path;
    if (wait_s > 0) {
        I.vram_wait_s = wait_s;
    }
}

bool strata_context::load(common_params & params, std::string & err) {
    auto & I = *impl;
    auto apply_hy4_defaults = [&]() -> bool {
        auto & defaults = params.default_template_kwargs;
        if (defaults.count("enable_thinking") && defaults.at("enable_thinking") == "false") {
            defaults["reasoning_effort"] = json("no_think").dump();
        } else if (defaults.count("reasoning_effort")) {
            auto effort = json::parse(defaults.at("reasoning_effort"));
            if (!effort.is_string()) {
                err = "Hy4 reasoning_effort must be a string";
                return false;
            }
            defaults["reasoning_effort"] = json(hy4_effort(effort.get<std::string>())).dump();
        }
        return true;
    };
    if (I.engine_is_hy4 && !apply_hy4_defaults()) {
        return false;
    }
    I.params = params;

    // the vocabulary and the chat template, from the GGUF's metadata; no tensor is read
    const bool is_pack = std::filesystem::path(params.model.path).extension() == ".strata";
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
#ifdef STRATA_HY4_VOCAB
    if (is_pack) {
        I.model = load_hy4_vocab(params.model.path, mparams, err);
    } else
#endif
    if (I.engine_is_hy4) {
        // Hy4 GGUFs may omit tokenizer.ggml.eot_token_id and/or use custom ROCmFPX tensor types;
        // load via the 0-tensor KV-only path so EOT 120008 is registered consistently.
        I.model = load_gguf_vocab_only(params.model.path, mparams, err);
    } else {
        I.model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    }
    if (I.model == nullptr && !is_pack && !I.engine_is_hy4) {
        // An architecture this llama.cpp does not know (e.g. GLM 5.3 Flash's "glm5-next", Hy4's "hy_v4_flash")
        // or a GGUF whose tensor table uses custom ggml types (e.g. ROCmFPX 101/103) still has an ordinary
        // vocabulary and chat template; the engine, not llama.cpp, runs the tensors. Parse only the GGUF header
        // + KV section (skipping the tensor table) and load vocabulary-only.
        LOG_WRN("vocabulary load failed; retrying from GGUF KV metadata only (0 tensors, vocabulary only)\n");
        std::string kv_err;
        bool arch_is_hy4 = false;
        I.model = load_gguf_vocab_only(params.model.path, mparams, kv_err, &arch_is_hy4);
        if (I.model != nullptr && arch_is_hy4) {
            I.engine_is_hy4 = true;
            if (!I.hy4_vision) {
                I.hy4_vision = strata_frontend::hy4_vision_requested(I.engine_args);
            }
            if (!apply_hy4_defaults()) {
                llama_model_free(I.model);
                I.model = nullptr;
                return false;
            }
            I.params = params;
        }
        if (I.model == nullptr && err.empty()) {
            err = kv_err;
        }
    }
    if (I.model == nullptr) {
        if (err.empty()) err = "could not read the vocabulary from " + params.model.path;
        return false;
    }
    I.vocab      = llama_model_get_vocab(I.model);
    {
        char arch[64] = {0};
        if (llama_model_meta_val_str(I.model, "general.architecture", arch, sizeof arch) > 0) {
            I.model_arch = arch;
        }
        // An architecture llama.cpp does not know (deepseek41) was loaded through the vocabulary-only path, which
        // renames general.architecture to "llama"; read the real one from the GGUF header for the vision/chat hooks.
        const std::string & model_path = params.model.path;
        bool ends_gguf = model_path.size() > 5;
        for (size_t i = 0; ends_gguf && i < 5; ++i) {
            const char c = model_path[model_path.size() - 5 + i];
            ends_gguf = std::tolower((unsigned char) c) == ".gguf"[i];
        }
        if (ends_gguf) {
            gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
            gguf_context * gg = gguf_init_from_file(model_path.c_str(), gp);
            if (gg != nullptr) {
                const int64_t k = gguf_find_key(gg, "general.architecture");
                if (k >= 0 && gguf_get_kv_type(gg, k) == GGUF_TYPE_STRING) {
                    I.model_arch = gguf_get_val_str(gg, k);
                }
                gguf_free(gg);
            }
        }
    }
    I.init_literals();
    I.model_path = params.model.path;
    I.model_name = params.model_alias.empty() ? file_stem(params.model.path) : *params.model_alias.begin();

    if (!params.mmproj.path.empty()) {
        if (!I.init_vision(params, err)) {
            return false;
        }
    }

    // mirrors the chat template setup in server_context_impl::load_model
    {
        common_chat_templates_ptr chat_templates;
        bool enable_thinking = false;
        try {
            std::string chat_template = params.chat_template;
            const char * embedded = llama_model_chat_template(I.model, nullptr);
            const std::string_view source = chat_template.empty() && embedded
                ? std::string_view(embedded) : std::string_view(chat_template);
            I.inkling_chat = params.use_jinja && source.find("<|content_invoke_tool_json|>") != source.npos &&
                             source.find("<|content_thinking|>") != source.npos;
            I.gemma4_chat = params.use_jinja && I.model_arch == "gemma4";
            I.deepseek41_chat = params.use_jinja && I.model_arch == "deepseek41";
            I.qwen4_chat = params.use_jinja && source.find("('xhigh', 'high', 'low', 'off')") != source.npos;
            if (I.qwen4_chat) {
                auto & defaults = params.default_template_kwargs;
                if (defaults.count("enable_thinking") && defaults.at("enable_thinking") == "false") {
                    defaults["reasoning_effort"] = json("off").dump();
                } else if (defaults.count("reasoning_effort")) {
                    auto effort = json::parse(defaults.at("reasoning_effort"));
                    if (effort.is_string()) {
                        defaults["reasoning_effort"] = json(qwen4_effort(effort.get<std::string>())).dump();
                    }
                }
            }
            if (I.inkling_chat) {
                if (chat_template.empty()) chat_template = embedded;
                // The pinned Jinja supports compact JSON separators. The template
                // already constructs the tool descriptor's fields in sorted order.
                string_replace_all(chat_template, "tojson(sort_keys=true, ", "tojson(");
                // Hand the opaque request marker through to mtmd so it consumes the
                // corresponding file; keep the image in its own Inkling message.
                string_replace_all(chat_template, "part.type in (\"image\",", "part.type in (\"media_marker\", \"image\",");
                string_replace_all(chat_template, "\"<|content_image|><|unused_200054|><|end_message|>\"",
                    "\"<|content_image|>\" ~ (part.text if part.type == 'media_marker' else '<|unused_200054|>') ~ \"<|end_message|>\"");
            }
            if (I.gemma4_chat) {
                if (chat_template.empty() && embedded) chat_template = embedded;
                // Keep the media marker in the template's image branch: mtmd wraps its rows in <|image>/<image|>.
                strata_frontend::gemma4_chat_template_rewrite(chat_template);
            }
            if (I.deepseek41_chat) {
                if (chat_template.empty() && embedded) chat_template = embedded;
                // Hand the media marker through to mtmd (image parts arrive as media_marker).
                strata_frontend::deepseek41_chat_template_rewrite(chat_template);
            }
            chat_templates = common_chat_templates_init(I.model, chat_template);
            LOG_INF("chat template, example_format: '%s'\n",
                    common_chat_format_example(chat_templates.get(), params.use_jinja, params.default_template_kwargs).c_str());
            const bool template_supports_thinking = params.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            enable_thinking = params.enable_reasoning != 0 && template_supports_thinking;
            LOG_INF("chat template, thinking = %d\n", enable_thinking);
        } catch (const std::exception & e) {
            err = std::string("chat template parsing error: ") + e.what();
            return false;
        }
        I.chat_params = {
            /* use_jinja             */ params.use_jinja,
            /* prefill_assistant     */ params.prefill_assistant,
            /* reasoning_format      */ params.reasoning_format,
            /* chat_template_kwargs  */ params.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* allow_image           */ I.mctx != nullptr || (I.engine_is_hy4 && I.hy4_vision),
            /* allow_audio           */ false,
            /* allow_video           */ false,
            /* enable_thinking       */ enable_thinking,
            /* reasoning_budget      */ params.sampling.reasoning_budget_tokens,
            /* reasoning_budget_msg  */ params.sampling.reasoning_budget_message,
            /* media_path            */ params.media_path,
            /* force_pure_content    */ params.force_pure_content_parser
        };
        I.chat_caps = common_chat_templates_get_caps(I.chat_params.tmpls.get());
    }

    // the engine: READY carries the context it allocated
    LOG_INF("waiting for the engine (%s) to load\n", I.engine_exe.c_str());
    std::string eerr;
    if (!I.engine.wait_ready(eerr, /* timeout_s */ 3600)) {
        err = "engine: " + eerr;
        return false;
    }
    const auto & info = I.engine.info();
    I.engine_is_ik2 = info.count("engine_kind") && info.at("engine_kind") == "ik2";
    I.engine_is_dsv41 = info.count("engine_kind") && info.at("engine_kind") == "ds4";
    if (I.engine_is_hy4 && I.hy4_vision) {
        auto it = info.find("images");
        if (it == info.end() || it->second != "1") {
            err = "the Hy4 engine could not use the --vision shard (INFO images=" +
                  (it == info.end() ? std::string("missing") : it->second) + ")";
            return false;
        }
    }
    I.n_ctx = I.engine.max_context() > 0 ? I.engine.max_context() : params.n_ctx;
    if (I.n_ctx <= 0) {
        err = "the engine did not report its context size and -c was not given";
        return false;
    }
    {
        const int cap = I.engine.batch_slots();
        std::lock_guard<std::mutex> mlk(I.multislot_mtx);
        I.multislot_router.reset(cap);
        I.batch_slots.clear();
        if (I.multislot_router.enabled()) {
            I.batch_slots.resize((size_t) I.multislot_router.capacity());
        }
        I.admit_bslot = -1;
    }
    if (I.batch_mode()) {
        LOG_INF("engine multi-slot batch mode enabled: %zu slots\n", I.batch_slots.size());
    }
    if (!I.engine.can_stop()) {
        LOG_WRN("%s", "the engine does not honour STOP: a cancelled request runs to its end\n");
    }
    for (const auto & kv : I.engine.info()) {
        LOG_INF("engine info: %s=%s\n", kv.first.c_str(), kv.second.c_str());
    }
    LOG_INF("engine ready: context %lld tokens, model %s\n", I.n_ctx, I.model_name.c_str());

    I.queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
        return impl->process_new_task(std::move(task), is_yielding);
    });
    I.queue_tasks.on_update_slots([this]() {
        impl->update_slots();
    });
    I.metrics.init();
    // --vram-state-file (halo-opt-5b): the reserve the last process remembered, re-applied now that the engine
    // is READY - no route is live yet, so the direct command holds the control line to itself
    I.replay_vram_state();
    return true;
}

void strata_context::start_loop() {
    impl->queue_tasks.start_loop();
}

void strata_context::stop_loop() {
    impl->stopping.store(true);
    impl->queue_tasks.terminate();
}

void strata_context::wait_live_streams(const int timeout_ms) const {
    // give every armed stream generator one turn to emit its terminal error event before main() frees the
    // engine and the process exits (id:9d391f); a stream with no client simply fails its write and drops out
    const int64_t until_us = ggml_time_us() + (int64_t) timeout_ms * 1000;
    while (impl->live_streams.load() > 0 && ggml_time_us() < until_us) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

void strata_context::terminate() {
    impl->engine.quit();
    if (impl->mctx) {
        mtmd_free(impl->mctx);
        impl->mctx = nullptr;
    }
    if (impl->model) {
        llama_model_free(impl->model);
        impl->model = nullptr;
    }
}

bool strata_context::engine_exited(std::string & why) {
    if (impl->engine_dead) {
        why = "the engine closed its output";
        return true;
    }
    return impl->engine.reap_exit(why);
}

bool strata_context::engine_alive() const {
    return impl->engine.alive() && !impl->engine_dead;
}

long long strata_context::n_ctx() const {
    return impl->n_ctx;
}

void strata_context::init_routes(server_http_context & http) {
    strata_context_impl * I = impl.get();

    auto get_health = [I](const server_http_req &) {
        auto res = I->create_response();
        if (!I->engine.alive() || I->engine_dead) {
            res->error(format_error_response("the engine is not running", ERROR_TYPE_UNAVAILABLE));
            return res;
        }
        // llama.cpp's shape ("status") plus the fields upstream PolyStrata clients (tools/strata_bench.py,
        // its is_strata / wait_ready) look for: "service" and "loaded". The engine only serves once loaded.
        bool batch_busy = false;
        {
            std::lock_guard<std::mutex> mlk(I->multislot_mtx);
            batch_busy = I->multislot_router.any_active();
        }
        res->ok({{"status", "ok"}, {"busy", I->slot.active() || batch_busy},
                 {"service", "strata"}, {"loaded", true},
                 {"model", I->model_name}, {"max_context", I->n_ctx}});
        return res;
    };

    auto get_slots = [I](const server_http_req &) {
        auto res = I->create_response();
        bool batch_enabled = false;
        std::vector<strata_frontend::MultiSlotEntry> snapshot;
        {
            std::lock_guard<std::mutex> mlk(I->multislot_mtx);
            batch_enabled = I->multislot_router.enabled();
            if (batch_enabled) {
                snapshot = I->multislot_router.entries();
            }
        }
        if (batch_enabled) {
            json arr = json::array();
            for (const auto & e : snapshot) {
                const uint64_t pt = e.n_prompt_tokens;
                const uint64_t gen = e.produced > 0 ? (uint64_t) e.produced : 0;
                const uint64_t pd = e.active() ? (gen > 0 ? pt : std::min(pt, e.prefill_done)) : 0;
                arr.push_back({
                    {"id", e.id},
                    {"id_task", e.task_id},
                    {"n_ctx", I->n_ctx},
                    {"is_processing", e.active()},
                    {"n_prompt_tokens", pt},
                    {"n_prompt_tokens_processed", pd},
                    {"prefill_done", pd},
                    {"ctx_used", e.active() ? (pt + gen) : 0},
                    {"n_generated_tokens", e.produced},
                    {"stop_sent", e.stop_sent},
                });
            }
            res->ok(arr);
            return res;
        }
        res->ok(json::array({ I->snapshot_slot_json() }));
        return res;
    };

    auto get_metrics = [I](const server_http_req &) {
        auto res = I->create_response();
        auto snap = I->snapshot_metrics(true);
        server_task_result_metrics tmp;
        tmp.metrics            = std::move(snap.metrics);
        tmp.n_processing_slots = snap.n_processing;
        tmp.n_tasks_deferred   = (int) I->queue_tasks.queue_tasks_deferred_size();
        res->headers["Process-Start-Time-Unix"] = std::to_string(tmp.metrics.t_start);
        res->content_type = "text/plain; version=0.0.4";
        res->status       = 200;
        res->data         = tmp.to_metrics();
        // /metrics: expose the resident head geometry straight from the engine's INFO line
        const auto info = I->engine.info();
        if (info.count("head_vocab")) {
            res->data += "\n# HELP head_vocab_tokens number of resident head rows\n# TYPE head_vocab_tokens gauge\nhead_vocab_tokens " + info.at("head_vocab") + "\n";
        }
        if (info.count("head_vocab_fallback")) {
            // a start-up CAPABILITY, so a gauge: 1 = the full head stayed resident beside the compact subset
            // (--head-vocab-fallback) and a request may be served by it. It never moves at run time - what moves
            // is the counter below. It used to be called head_vocab_fallback_total, which every Prometheus reader
            // reads as a counter (docs/HEAD_VOCAB.md).
            res->data += "\n# HELP head_vocab_fallback_resident 1 if the full head stays resident beside the compact subset\n# TYPE head_vocab_fallback_resident gauge\nhead_vocab_fallback_resident " + info.at("head_vocab_fallback") + "\n";
        }
        // The per-request observable the gauge never was: how many requests the engine answered from the full
        // head while the compact subset was resident. The engine owns the number (docs/HEAD_VOCAB.md) and the
        // adapter keeps it current from the engine's INFO lines; -1 means this engine never reported one, so the
        // metric stays out of the exposition instead of claiming a zero the engine never promised.
        const long long hv_full = I->engine.head_vocab_full_head_requests();
        if (hv_full >= 0) {
            res->data += "\n# HELP head_vocab_full_head_requests_total requests this engine answered from the full LM head while the compact subset stayed resident (--head-vocab-fallback)\n# TYPE head_vocab_full_head_requests_total counter\nhead_vocab_full_head_requests_total " + std::to_string(hv_full) + "\n";
        }
        // Live aggregate KV cache usage ratio across active slots, clamped [0.0, 1.0], 0.0 when idle.
        double kv_ratio = 0.0;
        bool batch_enabled = false;
        {
            std::lock_guard<std::mutex> mlk(I->multislot_mtx);
            batch_enabled = I->multislot_router.enabled();
            if (batch_enabled) {
                kv_ratio = I->multislot_router.kv_cache_usage_ratio(I->n_ctx);
            }
        }
        if (!batch_enabled) {
            uint64_t kv_used = 0;
            {
                std::lock_guard<std::mutex> lk(I->telemetry_mtx);
                if (I->telemetry.is_processing) {
                    kv_used = I->telemetry.n_prompt_tokens + I->telemetry.n_generated_tokens;
                }
            }
            kv_ratio = strata_frontend::compute_kv_cache_usage_ratio(kv_used, I->n_ctx, 1);
        }
        char kv_buf[64];
        std::snprintf(kv_buf, sizeof(kv_buf), "%.6f", kv_ratio);
        res->data += "\n# HELP llamacpp:kv_cache_usage_ratio Ratio of KV cache used across active slots.\n# TYPE llamacpp:kv_cache_usage_ratio gauge\nllamacpp:kv_cache_usage_ratio " + std::string(kv_buf) + "\n";
        return res;
    };

    auto get_models = [I](const server_http_req &) {
        auto res = I->create_response();
        res->ok(json {
            {"object", "list"},
            {"data", json::array({ I->model_info_json() })},
        });
        return res;
    };

    // ---- POST /v1/vram (halo-opt-5b) ----
    // #533 in this front end, as the Python server serves it (docs/VRAM_ELASTIC.md): {"reserve_mib": N} keeps
    // N MiB free for other programs, {"reserve_mib": null} asks the engine for the reserve it started with.
    // Validation on this thread; run_vram_command takes the engine's control line between requests, and a
    // request still running past --vram-wait-s answers 409 model_busy, exactly the documented busy case.
    auto post_vram = [I](const server_http_req & req) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception &) {
            auto res = I->create_response();
            res->error(format_error_response("request body must be a JSON object", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!body.is_object() || !body.contains("reserve_mib")) {
            auto res = I->create_response();
            res->error(format_error_response("expected {\"reserve_mib\": N} or {\"reserve_mib\": null}",
                                             ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        const json & reserve = body.at("reserve_mib");
        if (reserve.is_null()) {
            return I->run_vram_command(-1);
        }
        if (!reserve.is_number_integer() || reserve.get<long long>() < 0) {
            auto res = I->create_response();
            res->error(format_error_response(
                "reserve_mib must be a whole number of MiB, 0 or more (null: the reserve the engine started with)",
                ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        return I->run_vram_command(reserve.get<long long>());
    };
    // GET: the engine's figures from the last successful sizing (null before the first one), plus where the
    // reserve is remembered, so a jig can check the state without moving the cache
    auto get_vram = [I](const server_http_req &) {
        auto res = I->create_response();
        json out;
        {
            std::lock_guard<std::mutex> lk(I->vram_mtx);
            out["vram"] = I->vram_last;
            out["remembered_in"] = I->vram_state_file.empty() ? json() : json(I->vram_state_file);
        }
        res->ok(out);
        return res;
    };

    auto get_props = [I](const server_http_req &) {
        auto res = I->create_response();
        json caps = json::object();
        for (const auto & kv : I->chat_caps) {
            caps[kv.first] = kv.second;
        }
        int total_slots = 1;
        {
            std::lock_guard<std::mutex> mlk(I->multislot_mtx);
            total_slots = I->multislot_router.capacity();
        }
        json out = json {
            {"default_generation_settings", {{"n_ctx", I->n_ctx}}},
            {"total_slots", total_slots},
            {"model_path", I->model_path},
            {"model_alias", I->model_name},
            {"modalities", {{"vision", I->chat_params.allow_image}, {"audio", false}}},
            {"chat_template", common_chat_templates_source(I->chat_params.tmpls.get())},
            {"chat_template_caps", caps},
            {"build_info", std::string(llama_build_info())},
            {"engine", I->engine_name()},
        };
        json vram_now;
        {   // the last VRAM figures, null until the first successful sizing (GET /v1/vram has the same object)
            std::lock_guard<std::mutex> lk(I->vram_mtx);
            out["vram"] = I->vram_last;
            vram_now = I->vram_last;
        }
        {   // ExpertCache residency (id:2ed2ee, docs/EXPERT_CACHE_RESIDENCY.md): the three fields the house
            // probes read natively, null when this engine never reported them so their journal fallback keeps
            // working. After a VRAM sizing, expert_slots tracks the live figure and a cache below its full
            // size reads degraded: an elastic shrink must not hide as "up full" either.
            json slots = json(), requested = json(), degraded = json();
            const auto info = I->engine.info();
            auto ll = [&info](const char * key) -> long long {
                const auto it = info.find(key);
                return it == info.end() ? 0 : std::strtoll(it->second.c_str(), nullptr, 10);
            };
            if (info.count("expert_slots")) {
                slots  = ll("expert_slots");
                degraded = ll("cache_degraded") != 0;
            }
            if (info.count("expert_slots_requested")) {
                requested = ll("expert_slots_requested");
                if (!info.count("cache_degraded") && info.count("expert_slots"))
                    degraded = ll("expert_slots") < ll("expert_slots_requested");
            }
            if (vram_now.is_object() && vram_now.contains("expert_slots")) {
                const long long live = vram_now.at("expert_slots").get<long long>();
                slots = live;
                if (vram_now.contains("expert_slots_full") &&
                    live < vram_now.at("expert_slots_full").get<long long>())
                    degraded = true;
            }
            out["expert_slots"] = slots;
            out["expert_slots_requested"] = requested;
            out["cache_degraded"] = degraded;
        }
        res->ok(out);
        return res;
    };

    // a control token's text inside a message stays text (literals.hpp): marked before the template renders,
    // unmarked after, and the spans it covered are tokenized as text
    auto parse_chat = [I](json & body, std::vector<raw_buffer> & files, std::vector<std::pair<size_t, size_t>> & plain) {
        if (I->engine_is_hy4) {
            auto kwargs = body.value("chat_template_kwargs", json::object());
            std::string effort = json_value(body, "reasoning_effort", json_value(kwargs, "reasoning_effort", std::string()));
            if (!kwargs.value("enable_thinking", true)) effort = "no_think";
            if (!effort.empty()) {
                body["reasoning_effort"] = hy4_effort(effort);
                body["chat_template_kwargs"]["enable_thinking"] = body["reasoning_effort"] != "no_think";
            }
        } else if (I->qwen4_chat) {
            auto kwargs = body.value("chat_template_kwargs", json::object());
            std::string effort = json_value(body, "reasoning_effort", json_value(kwargs, "reasoning_effort", std::string()));
            if (kwargs.contains("enable_thinking") && kwargs.at("enable_thinking").is_boolean() && !kwargs.at("enable_thinking").get<bool>()) {
                effort = "off";
            }
            if (!effort.empty()) {
                const std::string qe = qwen4_effort(effort);
                body["reasoning_effort"] = qe;
                body["chat_template_kwargs"]["reasoning_effort"] = qe;
                body["chat_template_kwargs"]["enable_thinking"] = qe != "off";
            }
        }
        strata_frontend::normalize_max_tokens_aliases(body);
        strata_frontend::normalize_continue_final_message(body, I->qwen4_chat);
        if (body.contains("tools")) {
            strata_frontend::sanitize_tool_enums(body.at("tools"));
        }
        bool marked = false;
        if (body.contains("messages")) {
            json * tools = body.contains("tools") ? &body.at("tools") : nullptr;
            marked = I->literals.mark_request(body.at("messages"), tools);
        }
        if (I->engine_is_hy4 && I->hy4_vision) {
            std::string ierr;
            if (!I->prepare_hy4_chat_images(body, files, ierr)) {
                throw std::invalid_argument(ierr);
            }
        }
        // The generic server translates effort "none" into enable_thinking=false.
        // Inkling's template reads the effort itself and renders it as level zero.
        const bool no_thinking = I->inkling_chat &&
            strata_frontend::prepare_inkling_chat(body, I->params.default_template_kwargs);
        json data = oaicompat_chat_params_parse(body, I->chat_params, files);
        // Frontend-only request fields: the OpenAI parsers rebuild their json and would drop them.
        if (body.contains("head_vocab")) { data["head_vocab"] = body.at("head_vocab"); }
        if (body.contains("loop_passes")) { data["loop_passes"] = body.at("loop_passes"); }
        if (I->inkling_chat && !I->params.force_pure_content_parser) {
            auto tools = body.value("tools", json::array());
            if (body.value("tool_choice", json("auto")) == "none") tools.clear();
            auto format = body.contains("reasoning_format")
                ? common_reasoning_format_from_name(body.at("reasoning_format").get<std::string>())
                : I->chat_params.reasoning_format;
            strata_frontend::inkling_chat_parser(data, tools, format != COMMON_REASONING_FORMAT_NONE);
            // Open the text block for effort zero. With tools the first block may be a call.
            if (no_thinking && tools.empty() && data.value("generation_prompt", std::string()).empty() &&
                body.value("add_generation_prompt", true)) {
                const std::string prefix = "<|message_model|><|content_text|>";
                data["prompt"] = data.at("prompt").get<std::string>() + prefix;
                data["generation_prompt"] = prefix;
            }
        }
        if (marked) {
            std::string prompt = data.at("prompt").get<std::string>();
            plain = I->literals.unmark(prompt);
            data["prompt"] = std::move(prompt);
            SRV_INF("%zu control-token texts inside the messages are sent as text\n", plain.size());
        }
        if (data.contains("prompt") && data.at("prompt").is_string()) {
            std::string prompt = data.at("prompt").get<std::string>();
            const size_t before = prompt.size();
            strata_frontend::dedupe_assistant_prefill_trailing_ws(body, prompt, I->params.prefill_assistant);
            if (prompt.size() != before) {
                data["prompt"] = std::move(prompt);
            }
        }
        return data;
    };

    auto post_chat_completions = [I, parse_chat](const server_http_req & req) {
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(strata_frontend::sanitize_json_surrogates(req.body));
        json body_parsed = parse_chat(body, files, plain);
        return I->handle_completions(req, body_parsed, files, TASK_RESPONSE_TYPE_OAI_CHAT, plain);
    };

    auto post_completions_oai = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        json body = json::parse(strata_frontend::sanitize_json_surrogates(req.body));
        strata_frontend::normalize_max_tokens_aliases(body);
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    auto post_completions = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        json body = json::parse(strata_frontend::sanitize_json_surrogates(req.body));
        strata_frontend::normalize_max_tokens_aliases(body);
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_NONE);
    };

    auto post_apply_template = [I, parse_chat](const server_http_req & req) {
        auto res = I->create_response();
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(strata_frontend::sanitize_json_surrogates(req.body));
        json data = parse_chat(body, files, plain);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    auto post_tokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(strata_frontend::sanitize_json_surrogates(req.body));
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special   = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces   = json_value(body, "with_pieces", false);
            llama_tokens tokens = tokenize_mixed(I->vocab, body.at("content"), add_special, parse_special);
            if (with_pieces) {
                for (const auto & token : tokens) {
                    std::string piece = common_token_to_piece(I->vocab, token);
                    json piece_json;
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }
                    tokens_response.push_back({{"id", token}, {"piece", piece_json}});
                }
            } else {
                tokens_response = tokens;
            }
        }
        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    auto post_detokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = strata_frontend::sanitize_utf8(tokens_to_str(I->vocab, tokens));
        }
        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    http.get ("/",                    ex_wrapper(get_health));
    http.get ("/health",              ex_wrapper(get_health));
    http.get ("/v1/health",           ex_wrapper(get_health));
    http.get ("/props",               ex_wrapper(get_props));
    http.get ("/slots",               ex_wrapper(get_slots));
    http.get ("/metrics",             ex_wrapper(get_metrics));
    http.get ("/models",              ex_wrapper(get_models));
    http.get ("/v1/models",           ex_wrapper(get_models));
    http.get ("/v1/vram",             ex_wrapper(get_vram));    // #533 (halo-opt-5b, docs/VRAM_ELASTIC.md)
    http.post("/v1/vram",             ex_wrapper(post_vram));   // idem
    http.post("/completion",          ex_wrapper(post_completions));
    http.post("/completions",         ex_wrapper(post_completions));
    http.post("/v1/completions",      ex_wrapper(post_completions_oai));
    http.post("/chat/completions",    ex_wrapper(post_chat_completions));
    http.post("/v1/chat/completions", ex_wrapper(post_chat_completions));
    http.post("/tokenize",            ex_wrapper(post_tokenize));
    http.post("/detokenize",          ex_wrapper(post_detokenize));
    http.post("/apply-template",      ex_wrapper(post_apply_template));
}
