// UnbiasedStrata: the front end's program. Mirrors llama.cpp's tools/server/server.cpp without router mode, MCP,
// server-side tools, the web UI and model downloads.
//
//   unbiased-strata --engine build/bin/strata-poly -m model.gguf [llama-server options] -- <engine options>
//
// Options before `--` are llama-server's (common_params_parse): -m/--model gives the GGUF the vocabulary and chat
// template are read from, --host/--port/--api-key/--threads-http the listener, --temp/--top-k/... the sampling
// defaults, --reasoning-format/--chat-template-kwargs/--jinja the chat handling. Options after `--` go to the engine
// as they are; `--serve` is added. The engine's READY line gives the context size.

#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <filesystem>
#endif

#include "strata_context.hpp"
#include "cache_floor.hpp"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "server-common.h"
#include "server-stream.h"

#include <atomic>
#include <clocale>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

std::atomic<bool> shutdown_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void signal_handler(int) {
    if (shutdown_requested.exchange(true)) {
        std::_Exit(1);
    }
}

void usage() {
    std::fprintf(stderr,
        "usage: unbiased-strata --engine <strata|strata-poly|strata-hy4|strata-ik2|strata-inkling|path> -m <model> [llama-server options] -- <engine options>\n"
        "\n"
        "  --engine PATH          the engine binary; a bare name is looked up beside this program\n"
        "  -m, --model FILE       vocabulary and chat template from a GGUF or a Hy4 or Inkling .strata text checkpoint\n"
        "  --host, --port, --api-key, --threads-http, --temp, --top-k, --top-p, --min-p, --reasoning-format,\n"
        "  --chat-template-kwargs, --alias ...   llama-server options (see llama-server --help)\n"
        "  --mmproj FILE          the model's vision projector: image_url parts are encoded in this process and\n"
        "                         handed to the engine (Qwen or Inkling); on the CPU (--threads N) unless --mmproj-gpu\n"
        "  --mmproj-gpu           encode on the card: about 1 GB of VRAM plus work buffers, taken before the engine\n"
        "                         sizes its expert cache only if the encoder loads first; for cards with room\n"
        "  --slots N              engine conversation slots (1..16): N chats held on the engine at once, a\n"
        "                         request going on with the one that holds most of its prompt (strata-ik2)\n"
        "  --picture-cache N      keep the encoded rows of the last N pictures (default 64, up to 1 GiB) so a chat\n"
        "                         that resends its pictures every turn encodes each once; 0 turns it off\n"
        "  --vram-state-file PATH keep POST /v1/vram's reserve in PATH and re-apply it at the next start (default:\n"
        "                         off; docs/VRAM_ELASTIC.md)   \n"
        "  --vram-wait-s N        seconds POST /v1/vram waits out a running request before answering 409 (default 300)\n"
        "  --fail-on-degraded-cache  refuse to serve when the engine reports its expert cache came up degraded\n"
        "                         (expert_slots below expert_slots_requested): exit 75 after the cooldown below\n"
        "  --min-expert-slots N   refuse to serve with fewer than N expert slots resident (0 = off, the default)\n"
        "  --cache-floor-cooldown-s N\n"
        "                         seconds a refusal waits before exiting, so llama-swap/systemd retries of a\n"
        "                         full model load stay spaced apart under pressure (default 60; 0..3600)\n"
        "                         (docs/EXPERT_CACHE_RESIDENCY.md)\n"
        "  --                     everything after it is passed to the engine; --serve is added\n"
        "\n"
        "example (Qwen3.6-35B-A3B from its GGUF):\n"
        "  unbiased-strata --engine strata-poly -m Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --port 8080 \\\n"
        "      -- --model Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 32768\n");
}

std::string self_dir() {
#ifdef __APPLE__
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size) != 0) return ".";
    return std::filesystem::canonical(path.data()).parent_path().string();
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) {
        return ".";
    }
    buf[n] = 0;
    std::string p(buf);
    const size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? "." : p.substr(0, slash);
#endif
}

bool file_exists(const std::string & p) {
    return ::access(p.c_str(), X_OK) == 0;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif

    // split: ours (--engine), llama-server's, and after `--` the engine's
    std::string engine_exe;
    std::vector<std::string> engine_args;
    std::vector<char *> llama_argv;
    bool mmproj_gpu = false; // the vision encoder on the card: only where the engine leaves room (a 48 GB card)
    long picture_cache = 64; // --picture-cache N: encoded pictures kept for the turns that resend them
    std::string vram_state_file;   // --vram-state-file: where POST /v1/vram remembers the reserve (halo-opt-5b)
    int vram_wait_s = 300;         // --vram-wait-s: the busy wait a 409 follows (docs/VRAM_ELASTIC.md)
    bool fail_on_degraded_cache = false;  // --fail-on-degraded-cache: refuse a degraded ExpertCache (id:2ed2ee)
    long long min_expert_slots = 0;       // --min-expert-slots N: refuse to serve below N resident slots (0 = off)
    int cache_floor_cooldown_s = 60;      // --cache-floor-cooldown-s: the pause before a refusal exits
    llama_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--") {
            for (++i; i < argc; ++i) {
                engine_args.push_back(argv[i]);
            }
            break;
        }
        if (a == "--engine") {
            if (i + 1 >= argc) { usage(); return 2; }
            engine_exe = argv[++i];
            continue;
        }
        if (a.rfind("--engine=", 0) == 0) {
            engine_exe = a.substr(9);
            continue;
        }
        if (a == "--mmproj-gpu") {
            mmproj_gpu = true;
            continue;
        }
        if (a == "--drafting") {
            if (i + 1 >= argc) { usage(); return 2; }
            engine_args.push_back("--drafting");
            engine_args.push_back(argv[++i]);
            continue;
        }
        if (a.rfind("--drafting=", 0) == 0) {
            engine_args.push_back("--drafting");
            engine_args.push_back(a.substr(11));
            continue;
        }
        if (a == "--slots" || a.rfind("--slots=", 0) == 0) {   // (forwarded: the engine holds and picks the slots)
            std::string v = a.rfind("--slots=", 0) == 0 ? a.substr(8) : (i + 1 < argc ? argv[++i] : "");
            const int n_slots = std::atoi(v.c_str());
            if (n_slots < 1 || n_slots > 16) { usage(); return 2; }
            engine_args.push_back("--slots");
            engine_args.push_back(std::to_string(n_slots));
            continue;
        }
        if (a == "--picture-cache") {
            if (i + 1 >= argc) { usage(); return 2; }
            picture_cache = std::strtol(argv[++i], nullptr, 10);
            if (picture_cache < 0) { usage(); return 2; }
            continue;
        }
        if (a == "--vram-state-file") {
            if (i + 1 >= argc) { usage(); return 2; }
            vram_state_file = argv[++i];
            continue;
        }
        if (a.rfind("--vram-state-file=", 0) == 0) {
            vram_state_file = a.substr(18);
            continue;
        }
        if (a == "--vram-wait-s") {
            if (i + 1 >= argc) { usage(); return 2; }
            vram_wait_s = std::atoi(argv[++i]);
            if (vram_wait_s < 1 || vram_wait_s > 3600) { usage(); return 2; }
            continue;
        }
        if (a.rfind("--vram-wait-s=", 0) == 0) {
            vram_wait_s = std::atoi(a.c_str() + 14);
            if (vram_wait_s < 1 || vram_wait_s > 3600) { usage(); return 2; }
            continue;
        }
        if (a == "--fail-on-degraded-cache") {   // id:2ed2ee, docs/EXPERT_CACHE_RESIDENCY.md
            fail_on_degraded_cache = true;
            continue;
        }
        if (a == "--min-expert-slots" || a.rfind("--min-expert-slots=", 0) == 0) {
            const std::string v = a.rfind("--min-expert-slots=", 0) == 0 ? a.substr(19) : (i + 1 < argc ? argv[++i] : "");
            char * ce = nullptr;
            const long long n = std::strtoll(v.c_str(), &ce, 10);
            if (v.empty() || ce == v.c_str() || *ce != 0 || n < 0) { usage(); return 2; }
            min_expert_slots = n;
            continue;
        }
        if (a == "--cache-floor-cooldown-s" || a.rfind("--cache-floor-cooldown-s=", 0) == 0) {
            const std::string v = a.rfind("--cache-floor-cooldown-s=", 0) == 0 ? a.substr(25) : (i + 1 < argc ? argv[++i] : "");
            char * ce = nullptr;
            const long long n = std::strtoll(v.c_str(), &ce, 10);
            if (v.empty() || ce == v.c_str() || *ce != 0 || n < 0 || n > 3600) { usage(); return 2; }
            cache_floor_cooldown_s = (int) n;
            continue;
        }
        llama_argv.push_back(argv[i]);
    }
    if (engine_exe.empty()) {
        usage();
        return 2;
    }
    if (engine_exe.find('/') == std::string::npos) {
        const std::string beside = self_dir() + "/" + engine_exe;
        if (file_exists(beside)) {
            engine_exe = beside;
        }
    }
    if (!file_exists(engine_exe)) {
        std::fprintf(stderr, "unbiased-strata: engine not found or not executable: %s\n", engine_exe.c_str());
        return 2;
    }

    common_params params;
    common_init();
    server_stream_session_manager_start();

    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    // llama-server encodes images on the GPU unless --no-mmproj-offload; here the card is the engine's, so the
    // encoder runs on the CPU unless --mmproj-gpu asks for the card (upstream PolyStrata's choice as well)
    params.mmproj_use_gpu = mmproj_gpu;
    if (params.model.path.empty()) {
        std::fprintf(stderr, "unbiased-strata: -m <model> is required (the vocabulary and chat template come from it)\n");
        return 2;
    }
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    strata_context ctx_server;
    ctx_server.set_picture_cache((size_t) picture_cache, (size_t) 1 << 30);
    ctx_server.set_vram_reserve_state(vram_state_file, vram_wait_s);   // halo-opt-5b, docs/VRAM_ELASTIC.md
    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // routes first (handlers are not called until is_ready), then the engine (forked before any thread exists),
    // then the HTTP thread, which answers /health with 503 while the engine loads
    ctx_server.init_routes(ctx_http);

    std::string err;
    if (!ctx_server.start_engine(params, engine_exe, engine_args, err)) {
        SRV_ERR("could not start the engine: %s\n", err.c_str());
        return 1;
    }

    auto clean_up = [&]() {
        SRV_INF("%s", "cleaning up before exit...\n");
        // stop the loop first and let every attached stream emit its explicit error event while the sockets are
        // still alive: a shutdown that ends a live stream silently looks like a server fault to its clients (id:9d391f)
        ctx_server.stop_loop();
        ctx_server.wait_live_streams(2000);
        server_stream_session_manager_stop();
        ctx_http.stop();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        ctx_server.terminate();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    if (!ctx_server.load(params, err)) {
        SRV_ERR("%s\n", err.c_str());
        clean_up();
        return 1;
    }
    // ExpertCache residency floor (id:2ed2ee, docs/EXPERT_CACHE_RESIDENCY.md). Opt-in, default off: production
    // turns it on so a silent shrink under memory pressure cannot become the new normal. The refusal is an
    // orderly exit 75 (EX_TEMPFAIL) after the cooldown, never an abort: llama-swap fails the pending request
    // cleanly and retries on the next one, and the cooldown keeps consecutive full-model loads spaced apart,
    // so transient pressure retries with backoff instead of crash-looping.
    {
        const auto floor = strata_frontend::evaluate_cache_floor(ctx_server.engine_info(),
                                                                  fail_on_degraded_cache, min_expert_slots);
        if (floor.unknown)
            SRV_WRN("cache floor: %s -- serving anyway\n", floor.reason.c_str());
        if (floor.violate) {
            SRV_ERR("refusing to serve: %s -- exiting with 75 after %d s so the supervisor retries with backoff "
                    "(docs/EXPERT_CACHE_RESIDENCY.md)\n", floor.reason.c_str(), cache_floor_cooldown_s);
            clean_up();
            std::fflush(nullptr);
            if (cache_floor_cooldown_s > 0)
                std::this_thread::sleep_for(std::chrono::seconds(cache_floor_cooldown_s));
            return 75;
        }
    }
    ctx_http.is_ready.store(true);
    SRV_INF("listening on %s, context %lld tokens\n", ctx_http.listening_address.c_str(), ctx_server.n_ctx());

    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT,  &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);

    // the engine's exit ends this process too, with a non-zero code, so a unit with Restart=on-failure brings both
    // back. A replacement engine is not forked from this multithreaded process (UnbiasedStrata 1 main.cpp:873).
    std::atomic<bool> engine_died{false};
    std::atomic<bool> stop_supervisor{false};
    std::thread supervisor([&]() {
        std::string why;
        while (!stop_supervisor) {
            if (shutdown_requested.load()) {
                ctx_server.stop_loop();
            } else if (ctx_server.engine_exited(why)) {
                SRV_ERR("%s; shutting down so the service manager can restart\n", why.c_str());
                engine_died = true;
                shutdown_requested = true;
                ctx_server.stop_loop();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    ctx_server.start_loop(); // blocks until stop_loop()

    stop_supervisor = true;
    supervisor.join();
    clean_up();
    return engine_died ? 1 : 0;
}
