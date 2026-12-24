# Persistent NVMe KV Spill — NemoChonk Port Spec (follow-up to `id:ce92db` / `id:181a2a`)

Status: **spec only** — `third_party/strata-nemochonk` is NOT present in this branch (`agy-ce92db`).
This document captures exact live receipts and the minimal port checklist once `id:181a2a` merges.

## Live Pre-flight Receipts (2026-12-24)

1. In `agy-ce92db` (`ecad266`):
   - `third_party/` contains only `ggml`, `llama.cpp`, `project-maya`, `strata-inkling`.
   - QFN's spill tier is `include/strata/core/conversation_spill.hpp` + `src/core/conversation_spill.cpp`,
     backed by `src/core/conversation_file.{hpp,cpp}` (`STRSESS\x01`).
   - QFN's `SessionFileIdentity{model, config}` was **already** deterministic (role + file size +
     first/last 1 MiB + `SessionConfig` covering `STRATA_VERSION`, backend, KV dtype, context, RoPE,
     `cvec`, `loop_adapter`, arithmetic switches), NOT a random per-launch nonce.
2. In `/home/ctmar/scratch/nemo-hip-bringup/wt-unbiased-halo` (`feat/nemochonk-native-hip`, `8faa4b4`,
   read-only inspection):
   - `third_party/strata-nemochonk/src/nemochonk/nc_conversation_cache.hpp` does **not** exist at that path.
   - Instead, NemoChonk carries its own copy of `third_party/strata-nemochonk/include/strata/core/conversation_spill.hpp`
     which **already** implements `SpillNamespace` with:
     - `spill_detail::persist_name(uint64_t fingerprint)` -> `fp-<16 hex>`
     - `SpillNamespace::open(root, error, cleaned, const uint64_t* persist_fp)`
     - `SpillNamespace::clean_dead(root, persist, keep)`
     - `SpillNamespace::close()` preserving `dir_` when `persistent_ == true`
     - `SpillNamespace::open_readonly(...)` for `--conversation-spill-peer`
   - `third_party/strata-nemochonk/src/nemochonk/` (`nc_main.cpp`, `nc_engine.cu`, `nc_http_server.hpp`)
     had **no** references to `conversation_spill`, `SpillNamespace`, or `persist`.

## Port Steps Once `id:181a2a` Merges

1. **Confirm active spill path in the merged NemoChonk tree**:
   - Locate whether NemoChonk uses `include/strata/core/conversation_spill.hpp` (`SpillNamespace`) or a
     newly introduced `src/nemochonk/nc_conversation_cache.hpp`.
   - Confirm whether NemoChonk's identity field is deterministic (`SessionFileIdentity{model, config}`)
     or still uses a per-launch random nonce. If a random nonce exists, replace it with a deterministic
     digest of: model input roles/sizes/head+tail (or path+size+mtime if packless), KV dtype, layer
     geometry, RoPE config, and format ABI version.
2. **CLI Flag (default OFF)**:
   - Wire `--conversation-spill-persist` (default `false`) into `nc_config.hpp` / `nc_main.cpp`.
   - Pass the deterministic `model` fingerprint as `persist_fp` into `SpillNamespace::open(...)` (or
     append `spill_model_subdir(id.model)` = `fp-<16 hex>` under `--conversation-spill-dir`).
3. **Startup Re-index (<10 ms)**:
   - Reuse QFN's `session_file_read_metadata()` (no `O_DIRECT`, header + identity + `STRSEND\x01` +
     metadata-only `pread` skipping state/KV blobs, honoring geometry/layer_range/max_tokens/max_checkpoints).
   - Scan the per-model folder on boot, ignore symlinks/non-regular files, sweep only corrupt,
     mismatched-fingerprint, mismatched-geometry, malformed-name, orphaned-temp (`.tmp`), and
     over-budget/over-slot files (oldest `mtime` first).
   - Set `next_serial_ = max_serial + 1` so newly spilled files never overwrite re-indexed entries.
   - Sort surviving entries by `(mtime asc, serial asc)` to preserve LRU order across restarts.
4. **Graceful `SIGTERM` / `SIGINT` / `QUIT` Flush**:
   - Arm async-signal-safe `SIGTERM`/`SIGINT` handler (setting `volatile sig_atomic_t` + writing 1 byte
     to a non-blocking self-pipe waking `poll()`) **only** when `--conversation-spill-persist` is enabled.
   - On exit:
     1. Drain RAM cache oldest-first (including pinned shared prefixes via `pop_oldest_any()`), dropping
        superseded copies before each atomic write, releasing each entry's RAM immediately after write.
     2. Drop any retained K/V reuse copy to maximize RAM preflight headroom.
     3. Flush the live session **last** (MRU position) if clean (`live_ok && !live.empty()`).
   - Keep `clear()` purging disk files even in persist mode (for NaN/poison safety).
   - On `~SpillStore()` / `SpillNamespace::close()`, leave persisted files on disk.
5. **Verification (ASan + UBSan)**:
   - Mirror QFN's `src/core/conversation_spill_test.cpp` coverage:
     - Default mode (`persist=false`) unchanged (sweeps on boot, unlinks on exit).
     - Simulated process restart preserves files, re-indexes in `<10 ms`, preserves LRU mtime order,
       monotonic `next_serial_`, exact payload read-back, checkpoint borrow semantics.
     - Wrong model fingerprint, wrong config fingerprint, wrong geometry, bad magic, corrupt header,
       truncated trailer, malformed filename, orphaned `.tmp`, and symlink handling.
     - Over-budget / over-slots sweep removes oldest first.
     - `flush_cache()` drains pinned + normal entries, drops superseded copies, skips over-budget
       entries without aborting newer ones.
     - `clear()` still purges disk files even in persist mode.
