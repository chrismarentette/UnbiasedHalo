// Host-only tests for the NVMe spill tier: bounded store (budget, slots, disk floor), atomic publish and
// checksummed read-back, loop_passes round-trip, LRU disk eviction with a protected entry, corrupt-file
// refusal, stale-file sweep, borrow/whole-take semantics, drop_superseded, and opt-in persistent mode
// (simulated process restart, <10ms header re-index, fingerprint/geometry mismatch rejection, corrupt/tmp/
// over-budget sweep, LRU mtime ordering, per-model subdir isolation, and graceful shutdown RAM-cache flush).
// No GPU, no model.
#include "strata/core/conversation_spill.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}

SavedConversation image(std::initializer_list<int32_t> ids, size_t state = 1 << 20, int loop_passes = 1) {
    SavedConversation s;
    s.live.ids = ids;
    s.live.gdn.resize(state, 7);
    s.cvec = true;
    s.loop_passes = loop_passes;
    return s;
}

SpillOptions opts(const std::string& dir, uint64_t budget, size_t slots, uint64_t min_free = 0) {
    SpillOptions o;
    o.dir = dir;
    o.budget_bytes = budget;
    o.slots = slots;
    o.min_free_bytes = min_free;
    o.durable = false;
    return o;
}

SpillOptions persist_opts(const std::string& dir, uint64_t budget, size_t slots, const SessionFileIdentity& id) {
    SpillOptions o = opts(dir, budget, slots, 0);
    o.persist = true;
    o.identity = id;
    return o;
}

const SessionFileIdentity kId{0x0b0b0b0b0b0b0b0bULL, 0x1616161616161616ULL};
} // namespace

int main() {
    std::error_code ec;
    const std::string root = (std::filesystem::temp_directory_path(ec) / "strata_conversation_spill_test").string();
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root, ec);
    const std::string dir = root + "/spill";

    {   // disabled forms: no dir, no budget, no slots
        ConversationSpillStore off;
        check(!off.enabled(), "a default store is off");
        std::string err;
        check(!off.spill_image(image({1,2,3}), kId, err), "a disabled store refuses writes");
        ConversationSpillStore zero_budget(opts(dir + "/zb", 0, 4));
        check(!zero_budget.enabled(), "--conversation-spill-mib 0 with a dir is off");
        ConversationSpillStore zero_slots(opts(dir + "/zs", 1 << 20, 0));
        check(!zero_slots.enabled(), "--conversation-spill-slots 0 is off");
    }

    {   // startup sweep: a previous run's spill files and temp files are gone
        std::filesystem::create_directories(dir, ec);
        { std::ofstream f(dir + "/spill-99.strsess"); f << "stale"; }
        { std::ofstream f(dir + "/.spill-1.strsess.7ztmp"); f << "temp"; }
        { std::ofstream f(dir + "/keep.txt"); f << "not mine"; }
        ConversationSpillStore store(opts(dir, 8 << 20, 4));
        check(store.enabled(), "the store starts with a usable folder");
        check(!std::filesystem::exists(dir + "/spill-99.strsess"), "stale spill files from a previous launch are swept");
        check(!std::filesystem::exists(dir + "/.spill-1.strsess.7ztmp"), "interrupted temp files are swept");
        check(std::filesystem::exists(dir + "/keep.txt"), "anything the store does not own is kept");
    }

    {   // spill, find, and read the entry back whole (identity-bound, checksummed), loop_passes included
        ConversationSpillStore store(opts(dir, 8 << 20, 4));
        auto a = image({1,2,3,4,5}, 1 << 20, 2);
        a.checkpoints.push_back(ConversationCheckpoint{});
        a.checkpoints.back().ids = {1,2,3};
        a.checkpoints.back().gdn.resize(4096, 9);
        std::string err;
        check(store.spill_image(a, kId, err), "an evicted conversation is spilled to NVMe");
        check(store.size() == 1 && store.bytes() > 0, "the index counts the entry");
        const auto m = store.best(std::vector<int32_t>{1,2,3,4,5,99}, {}, true, 2);
        check(m.tokens == 5 && m.live, "best() finds the spilled live state without reading the file");
        check(store.best(std::vector<int32_t>{1,2,3,4,5,99}, {}, true, 1).tokens == 0,
              "loop_passes isolates spilled entries like the RAM cache");
        const auto* entry = store.find(m.serial);
        check(entry != nullptr && entry->path == dir + "/spill-" + std::to_string(m.serial) + ".strsess",
              "the entry names its file");
        check(std::filesystem::exists(entry->path), "the file is on disk");
        SavedConversation back;
        size_t bytes = 0;
        std::string rerr;
        check(session_file_read(entry->path, kId, back, bytes, rerr), "the spill file reads back with the session identity");
        check(back.loop_passes == 2 && back.live.ids == a.live.ids && back.live.gdn == a.live.gdn &&
              back.checkpoints.size() == 1 && back.checkpoints[0].ids == std::vector<int32_t>({1,2,3}) &&
              back.checkpoints[0].gdn == a.checkpoints[0].gdn,
              "the whole image round-trips, loop_passes included");
        SavedConversation foreign;
        std::string ferr;
        check(!session_file_read(entry->path, SessionFileIdentity{1, 2}, foreign, bytes, ferr),
              "another engine's fingerprint cannot read the spill back");
        // a byte flip in the payload is refused, then the entry drops without harming the store
        { std::fstream f(entry->path, std::ios::in | std::ios::out);
          f.seekp(static_cast<std::streamoff>(bytes / 2));
          const char flip = static_cast<char>(0xa5); f.write(&flip, 1); }
        SavedConversation bad;
        std::string berr;
        check(!session_file_read(entry->path, kId, bad, bytes, berr), "a corrupted spill file is refused");
        const std::string entry_path = entry->path;
        store.drop(m.serial);
        check(store.size() == 0 && !std::filesystem::exists(entry_path),
              "a refused entry unlinks: cold prefill takes over");
    }

    {   // bounded store: the byte budget and the slot count evict the oldest from DISK, newest survive
        ConversationSpillStore store(opts(dir, 0, 3));   // placeholder budget set below by re-checking sizes
        (void) store;
        auto x = image({7,8,9});
        const size_t est = x.bytes();
        ConversationSpillStore tight(opts(dir, est * 2 + 1024, 3));
        std::string err;
        std::vector<uint64_t> serials;
        for (int k = 0; k < 3; ++k) {
            check(tight.spill_image(image({7,8,9}), kId, err), "a spill fits the tight store");
            serials.push_back(tight.best(std::vector<int32_t>{7,8,9,99}, {}, true).serial);
        }
        check(tight.size() == 2, "the byte budget keeps at most what fits: the oldest left the disk");
        check(tight.best(std::vector<int32_t>{7,8,9,99}, {}, true).tokens == 3, "the newest spill is found");
        ConversationSpillStore one_slot(opts(dir, 64ull << 20, 1));
        check(one_slot.spill_image(x, kId, err) && one_slot.spill_image(image({1,2}), kId, err) &&
              one_slot.size() == 1, "the slot count bounds the store too");
    }

    {   // disk free-space floor: refuse before writing anything
        ConversationSpillStore store(opts(dir, 64ull << 20, 4, UINT64_MAX / 4));
        std::string err;
        check(!store.spill_image(image({1,2,3}), kId, err), "a spill that would breach the free-space floor refuses");
        check(!err.empty() && store.size() == 0 && store.failed() == 1, "the refusal says why and changes nothing");
    }

    {   // an image over the whole budget never enters the store
        ConversationSpillStore store(opts(dir, 16, 4));
        std::string err;
        check(!store.spill_image(image({1,2,3}), kId, err), "an over-budget conversation is not spilled");
        check(err.find("over the spill budget") != std::string::npos, "and the error names the budget");
    }

    {   // disk LRU honors a protected entry: the file a reader is about to take is never the victim
        auto x = image({4,5,6});
        ConversationSpillStore store(opts(dir, x.bytes() * 2 + 1024, 4));
        std::string err;
        check(store.spill_image(x, kId, err), "first spill");
        const uint64_t first = store.best(std::vector<int32_t>{4,5,6,99}, {}, true).serial;
        check(store.spill_image(image({7,8,9}), kId, err), "second spill fills the budget");
        check(store.spill_image(image({1,2}), kId, err, first), "third spill with the first protected");
        check(store.find(first) != nullptr, "the protected entry survived the disk eviction");
        check(store.size() == 2, "and the store stayed inside its budget");
    }

    {   // borrow vs whole-take, and drop_superseded on the spill tier
        ConversationSpillStore store(opts(dir, 64ull << 20, 8));
        auto conv = image({1,2,3,4,5,6,7,8,9,10});
        conv.checkpoints.push_back(ConversationCheckpoint{});
        conv.checkpoints.back().ids = {1,2,3,4,5,6,7};
        conv.checkpoints.back().gdn.resize(4096, 3);
        conv.checkpoints.push_back(ConversationCheckpoint{});
        conv.checkpoints.back().ids = {1,2,3,4,5};
        conv.checkpoints.back().gdn.resize(4096, 4);
        std::string err;
        check(store.spill_image(conv, kId, err), "a conversation with a checkpoint chain is spilled");
        const auto m = store.best(std::vector<int32_t>{1,2,3,4,5,6,99}, {}, true);
        check(m.tokens == 5 && !m.live, "the chain's checkpoint matches");
        check(store.borrows(m), "a match below the deepest checkpoint borrows: the spill must stay");
        const auto w = store.best(std::vector<int32_t>{1,2,3,4,5,6,7,8,9,10,99}, {}, true);
        check(w.live && !store.borrows(w), "the live state is taken whole");
        std::vector<ConversationCheckpoint> newer;
        newer.push_back(ConversationCheckpoint{});
        newer.back().ids = {1,2,3,4,5,6,7};   // the outgoing chain now holds the spilled copy's deepest checkpoint
        check(store.drop_superseded(std::vector<int32_t>{1,2,3,4,5,6,7,8}, {}, newer, true, 1) == 1,
              "drop_superseded removes the spilled copy the outgoing chain already holds");
        check(store.size() == 0, "and its file is unlinked");
    }

    {   // Path B plumbing: a meta image with streamed sources (even none) spills and reads back
        ConversationSpillStore store(opts(dir, 64ull << 20, 4));
        auto meta = image({11,12,13});
        std::string err;
        check(store.spill_direct(meta, {}, kId, err), "a sourceless meta spills like any other image");
        const auto m = store.best(std::vector<int32_t>{11,12,13,99}, {}, true);
        const auto* entry = store.find(m.serial);
        SavedConversation back;
        size_t bytes = 0;
        std::string rerr;
        check(entry != nullptr && session_file_read(entry->path, kId, back, bytes, rerr) &&
              back.live.ids == meta.live.ids, "it reads back");
        store.consume(m.serial);
        check(store.size() == 0, "consume unlinks the taken-whole spill");
    }

    {   // default mode destructor unlinks files (behavior unchanged)
        const std::string ndir = root + "/nonpersist";
        std::string saved_path;
        {
            ConversationSpillStore store(opts(ndir, 64ull << 20, 4));
            std::string err;
            check(store.spill_image(image({1,2,3}), kId, err), "non-persist spill succeeds");
            const auto m = store.best(std::vector<int32_t>{1,2,3,99}, {}, true);
            saved_path = store.find(m.serial)->path;
            check(!store.persistent() && std::filesystem::exists(saved_path), "non-persist file exists while alive");
        }
        check(!std::filesystem::exists(saved_path), "non-persist destructor still unlinks spill files");
    }

    {   // per-model subdir isolation helper
        const std::string sa = spill_model_subdir(0x0011223344556677ULL);
        const std::string sb = spill_model_subdir(0x8899aabbccddeeffULL);
        check(sa == "fp-0011223344556677" && sb == "fp-8899aabbccddeeff" && sa != sb,
              "spill_model_subdir formats deterministic 16-hex per-model directories");
    }

    {   // persist=true without identity fails safe (sweeps instead of admitting unvalidated files)
        const std::string udir = root + "/persist_noid";
        std::filesystem::create_directories(udir, ec);
        std::string err;
        size_t wbytes = 0;
        check(session_file_write(udir + "/spill-1.strsess", image({1,2,3}), kId, wbytes, err),
              "seed file for no-identity persist test");
        SpillOptions bad = opts(udir, 64ull << 20, 4);
        bad.persist = true;   // identity intentionally unset
        ConversationSpillStore store(bad);
        check(!store.persistent() && store.size() == 0 && !std::filesystem::exists(udir + "/spill-1.strsess"),
              "persist without identity fails safe and sweeps unvalidated files");
    }

    {   // simulated process restart: persist, re-index (<10ms), preserve LRU order & next_serial_, verify readback
        const std::string pdir = root + "/persist_root/" + spill_model_subdir(kId.model);
        auto old_img = image({10,20,30}, 1 << 20, 1);
        auto mid_img = image({40,50,60,70}, 1 << 20, 2);
        mid_img.live.imgs.push_back({1, 0xabcdef0123456789ULL});
        mid_img.checkpoints.push_back(ConversationCheckpoint{});
        mid_img.checkpoints.back().ids = {40,50,60};
        mid_img.checkpoints.back().gdn.resize(4096, 6);
        mid_img.checkpoints.push_back(ConversationCheckpoint{});
        mid_img.checkpoints.back().ids = {40,50};
        mid_img.checkpoints.back().gdn.resize(4096, 5);
        auto new_img = image({80,90,100}, 1 << 20, 1);
        std::string p_old, p_mid, p_new;
        uint64_t max_serial = 0;
        {   // Process 1
            ConversationSpillStore s1(persist_opts(pdir, 64ull << 20, 4, kId));
            check(s1.persistent() && s1.size() == 0, "process 1 starts empty in persist mode");
            std::string err;
            check(s1.spill_image(old_img, kId, err), "process 1 spills old");
            check(s1.spill_image(mid_img, kId, err), "process 1 spills mid");
            check(s1.spill_image(new_img, kId, err), "process 1 spills new");
            const auto m_old = s1.best(std::vector<int32_t>{10,20,30,99}, {}, true, 1);
            const auto m_mid = s1.best(std::vector<int32_t>{40,50,60,70,99}, {{1, 0xabcdef0123456789ULL}}, true, 2);
            const auto m_new = s1.best(std::vector<int32_t>{80,90,100,99}, {}, true, 1);
            p_old = s1.find(m_old.serial)->path;
            p_mid = s1.find(m_mid.serial)->path;
            p_new = s1.find(m_new.serial)->path;
            max_serial = std::max({m_old.serial, m_mid.serial, m_new.serial});
            // Set explicit mtimes so LRU ordering is deterministic (old < mid < new)
            const auto now = std::filesystem::file_time_type::clock::now();
            std::filesystem::last_write_time(p_old, now - std::chrono::seconds(30), ec);
            std::filesystem::last_write_time(p_mid, now - std::chrono::seconds(20), ec);
            std::filesystem::last_write_time(p_new, now - std::chrono::seconds(10), ec);
        }
        check(std::filesystem::exists(p_old) && std::filesystem::exists(p_mid) && std::filesystem::exists(p_new),
              "persist destructor keeps all valid spill files on disk");
        {   // Process 2: full restart re-index
            const auto t0 = std::chrono::steady_clock::now();
            ConversationSpillStore s2(persist_opts(pdir, 64ull << 20, 4, kId));
            const double reindex_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            check(s2.persistent() && s2.reindexed() == 3 && s2.swept() == 0 && s2.size() == 3,
                  "process 2 re-indexes all 3 valid spill files");
            check(reindex_ms < 10.0, "startup metadata re-index completes in < 10 ms");
            const auto m_mid = s2.best(std::vector<int32_t>{40,50,60,70,99}, {{1, 0xabcdef0123456789ULL}}, true, 2);
            check(m_mid.tokens == 4 && m_mid.live, "re-indexed entry matches live tokens + image key + loop_passes");
            check(s2.best(std::vector<int32_t>{40,50,60,70,99}, {{1, 0x9999ULL}}, true, 2).tokens == 0,
                  "re-indexed entry rejects wrong image key");
            check(s2.best(std::vector<int32_t>{40,50,60,70,99}, {{1, 0xabcdef0123456789ULL}}, true, 1).tokens == 0,
                  "re-indexed entry preserves loop_passes isolation");
            const auto m_ckpt = s2.best(std::vector<int32_t>{40,50,99}, {}, true, 2);
            check(m_ckpt.tokens == 2 && !m_ckpt.live && s2.borrows(m_ckpt),
                  "re-indexed entry preserves checkpoint borrow semantics");
            SavedConversation back;
            size_t rbytes = 0;
            std::string rerr;
            check(session_file_read(s2.find(m_mid.serial)->path, kId, back, rbytes, rerr) &&
                  back.live.ids == mid_img.live.ids && back.live.gdn == mid_img.live.gdn &&
                  back.live.imgs == mid_img.live.imgs && back.loop_passes == 2 &&
                  back.checkpoints.size() == 2 && back.checkpoints[1].gdn == mid_img.checkpoints[1].gdn,
                  "re-indexed spill file reads back identically");
            // New spill after restart must allocate serial > max_serial (never clobber existing files)
            std::string err;
            check(s2.spill_image(image({101,102}), kId, err), "process 2 writes a new spill after restart");
            const auto m_extra = s2.best(std::vector<int32_t>{101,102,99}, {}, true, 1);
            check(m_extra.serial > max_serial && s2.size() == 4,
                  "next_serial_ resumes strictly above re-indexed max serial");
            const auto now = std::filesystem::file_time_type::clock::now();
            std::filesystem::last_write_time(s2.find(m_extra.serial)->path, now, ec);
        }
        {   // Process 3: tight budget/slots sweeps oldest mtime first, keeps newest
            ConversationSpillStore s3(persist_opts(pdir, 64ull << 20, 2, kId));
            check(s3.reindexed() == 2 && s3.swept() == 2 && s3.size() == 2,
                  "over-slots re-index sweeps oldest entries and keeps the 2 newest");
            check(!std::filesystem::exists(p_old) && !std::filesystem::exists(p_mid),
                  "oldest mtime files were swept");
            check(std::filesystem::exists(p_new), "newer file survived over-slots sweep");
        }
        {   // byte-budget sweep on boot
            const size_t one_sz = std::filesystem::file_size(p_new, ec);
            ConversationSpillStore s4(persist_opts(pdir, one_sz + 16, 8, kId));
            check(s4.size() == 1 && s4.swept() == 1, "over-budget re-index sweeps oldest entry to fit byte budget");
        }
    }

    {   // fingerprint/geometry mismatch, corrupt, truncated, malformed, tmp, symlink & foreign file handling
        const std::string mdir = root + "/persist_reject";
        const std::string outside = root + "/outside.strsess";
        std::filesystem::create_directories(mdir, ec);
        std::string err;
        size_t wbytes = 0;
        auto good = image({7,8,9}, 4096);
        good.geometry[0] = 42;
        check(session_file_write(mdir + "/spill-10.strsess", good, kId, wbytes, err), "write valid matching file");
        check(session_file_write(mdir + "/spill-11.strsess", good, SessionFileIdentity{kId.model ^ 1, kId.config}, wbytes, err),
              "write wrong-model file");
        check(session_file_write(mdir + "/spill-12.strsess", good, SessionFileIdentity{kId.model, kId.config ^ 1}, wbytes, err),
              "write wrong-config file");
        auto bad_geo = good;
        bad_geo.geometry[0] = 99;
        check(session_file_write(mdir + "/spill-13.strsess", bad_geo, kId, wbytes, err), "write wrong-geometry file");
        { std::ofstream f(mdir + "/spill-50.strsess"); f << "not a session file at all, definitely longer than 80 bytes................................"; }
        check(session_file_write(mdir + "/spill-51.strsess", good, kId, wbytes, err), "write header-corrupt target");
        { std::fstream f(mdir + "/spill-51.strsess", std::ios::in | std::ios::out | std::ios::binary);
          f.seekp(20); const char x = 0x5a; f.write(&x, 1); }
        check(session_file_write(mdir + "/spill-52.strsess", good, kId, wbytes, err), "write truncated target");
        { std::filesystem::resize_file(mdir + "/spill-52.strsess", wbytes - 4, ec); }
        { std::ofstream f(mdir + "/spill-abc.strsess"); f << "malformed name"; }
        { std::ofstream f(mdir + "/spill-01.strsess"); f << "leading zero"; }
        check(session_file_write(mdir + "/spill-18446744073709551615.strsess", good, kId, wbytes, err),
              "write UINT64_MAX serial file");
        { std::ofstream f(mdir + "/.spill-9.strsess.deadbeef.tmp"); f << "orphaned tmp"; }
        { std::ofstream f(mdir + "/keep.txt"); f << "unrelated"; }
        check(session_file_write(outside, good, kId, wbytes, err), "write symlink target outside dir");
        std::filesystem::create_symlink(outside, mdir + "/spill-99.strsess", ec);
        SpillOptions ro = persist_opts(mdir, 64ull << 20, 16, kId);
        ro.reindex_limits.geometry = good.geometry;
        ConversationSpillStore store(ro);
        check(store.reindexed() == 1 && store.size() == 1, "only the single valid matching file is re-indexed");
        check(std::filesystem::exists(mdir + "/spill-10.strsess"), "matching valid file survived");
        for (const char* gone : {"spill-11.strsess", "spill-12.strsess", "spill-13.strsess",
                                 "spill-50.strsess", "spill-51.strsess", "spill-52.strsess",
                                 "spill-abc.strsess", "spill-01.strsess", "spill-18446744073709551615.strsess",
                                 ".spill-9.strsess.deadbeef.tmp"}) {
            check(!std::filesystem::exists(mdir + "/" + gone), gone);
        }
        check(std::filesystem::exists(mdir + "/keep.txt"), "unrelated file is preserved");
        check(std::filesystem::exists(outside), "symlink target outside dir is never touched");
        // Verify #879 clear() still deletes disk files even in persist mode
        check(store.clear() == 1 && store.size() == 0 && !std::filesystem::exists(mdir + "/spill-10.strsess"),
              "clear() purges disk files even in persist mode (poison safety)");
    }

    {   // flush_cache: drains normal + pinned + drops superseded, survives restart
        const std::string fdir = root + "/persist_flush";
        ConversationCache cache(64ull << 20, 8, 0);
        auto disk_old_a = image({1,2,3,4,5}, 8192);
        disk_old_a.checkpoints.push_back(ConversationCheckpoint{});
        disk_old_a.checkpoints.back().ids = {1,2,3};
        disk_old_a.checkpoints.back().gdn.resize(1024, 1);
        auto pinned = image({9,8,7,6}, 8192);
        pinned.checkpoints.push_back(ConversationCheckpoint{});
        pinned.checkpoints.back().ids = {9,8};
        pinned.checkpoints.back().pinned = true;
        pinned.checkpoints.back().gdn.resize(1024, 2);
        auto new_a = image({1,2,3,4,5,6}, 8192);
        new_a.checkpoints.push_back(ConversationCheckpoint{});
        new_a.checkpoints.back().ids = {1,2,3};
        new_a.checkpoints.back().gdn.resize(1024, 3);
        auto huge = image({99,98}, 4 << 20);   // over the 1 MiB spill budget: must not block newer entries
        check(cache.put(std::move(pinned)), "cache put pinned");
        check(cache.put(std::move(huge)), "cache put over-budget entry");
        check(cache.put(std::move(new_a)), "cache put new_a");
        {
            ConversationSpillStore s1(persist_opts(fdir, 1 << 20, 8, kId));
            std::string ferr;
            check(s1.spill_image(disk_old_a, kId, ferr), "seed disk_old_a on spill store");
            ferr.clear();
            const size_t flushed = s1.flush_cache(cache, kId, ferr);
            check(cache.size() == 0, "flush_cache drained every RAM entry including pinned");
            check(flushed == 2 && !ferr.empty(), "flush_cache wrote valid entries and skipped over-budget without aborting");
            check(s1.size() == 2, "superseded disk_old_a was dropped before persisting new_a");
        }
        {
            ConversationSpillStore s2(persist_opts(fdir, 1 << 20, 8, kId));
            check(s2.reindexed() == 2, "flushed RAM cache (pinned + newest) re-indexed across restart");
            check(s2.best(std::vector<int32_t>{9,8,7,6,5}, {}, true).tokens == 4, "pinned entry survived flush + restart");
            check(s2.best(std::vector<int32_t>{1,2,3,4,5,6,7}, {}, true).tokens == 6, "newest entry survived flush + restart");
        }
        {
            ConversationCache kept_cache(64ull << 20, 4, 0);
            check(kept_cache.put(image({5,6,7}, 4096)), "cache put for disabled flush_cache");
            SpillOptions disabled_opt;
            ConversationSpillStore off_store(disabled_opt);
            std::string ferr;
            check(!off_store.enabled() && off_store.flush_cache(kept_cache, kId, ferr) == 0 && kept_cache.size() == 1,
                  "disabled flush_cache returns 0 without draining cache");
        }
    }

    {   // fast metadata scan speed over 8 x 4 MiB = 32 MiB of spill files (< 10 ms)
        const std::string bdir = root + "/persist_bench";
        {
            ConversationSpillStore s1(persist_opts(bdir, 128ull << 20, 16, kId));
            std::string err;
            for (int i = 0; i < 8; ++i)
                check(s1.spill_image(image({1000 + i, 2000 + i, 3000 + i}, 4u << 20), kId, err),
                      "bench spill 4 MiB file");
        }
        const auto t0 = std::chrono::steady_clock::now();
        ConversationSpillStore s2(persist_opts(bdir, 128ull << 20, 16, kId));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check(s2.reindexed() == 8 && ms < 10.0, "re-indexing 8 x 4 MiB spill files takes < 10 ms");
        std::printf("conversation_spill_test: persist re-index 8x4MiB in %.3f ms\n", ms);
    }

    {   // session_file_read_metadata rejects crafted/corrupt payload metadata cleanly
        const std::string cdir = root + "/meta_corrupt";
        std::filesystem::create_directories(cdir, ec);
        std::string err;
        size_t wbytes = 0;
        const std::string p = cdir + "/crafted.strsess";
        check(session_file_write(p, image({1,2,3}, 4096), kId, wbytes, err), "write file to mutate");
        // Corrupt the live.gdn byte count (after header 64 + geometry 144 + range/cvec 24 + ids(8+12) + imgs(8))
        {
            std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
            const uint64_t huge = UINT64_MAX / 2;
            f.seekp(64 + 144 + 24 + 20 + 8);
            f.write(reinterpret_cast<const char*>(&huge), 8);
        }
        SessionFileMetadata meta;
        check(!session_file_read_metadata(p, kId, meta, err),
              "session_file_read_metadata rejects insane blob length without reading/allocating");
        SessionReadLimits lim;
        lim.max_tokens = 2;
        check(session_file_write(p, image({1,2,3}, 4096), kId, wbytes, err), "rewrite valid file");
        check(!session_file_read_metadata(p, kId, meta, err, lim),
              "session_file_read_metadata honors max_tokens limit");
    }

    {   // Bug 5 (ccd4df / Strata@96c093d4): persist mode must NOT unlink an equal-length identical snapshot
        const std::string pdir2 = root + "/persist_same_snapshot";
        ConversationSpillStore pstore(persist_opts(pdir2, 64ull << 20, 8, kId));
        auto snap = image({1,2,3,4,5}, 8192, 2);
        snap.live.imgs.push_back({1, 0x123456789abcdef0ULL});
        snap.checkpoints.push_back(ConversationCheckpoint{});
        snap.checkpoints.back().ids = {1,2,3,4,5};
        snap.checkpoints.back().imgs = snap.live.imgs;
        snap.checkpoints.back().gdn.resize(1024, 11);
        std::string err;
        check(pstore.spill_image(snap, kId, err), "seed persistent equal-length snapshot");
        const auto m_before = pstore.best(std::vector<int32_t>{1,2,3,4,5,99}, snap.live.imgs, true, 2);
        check(m_before.tokens == 5 && m_before.live, "seeded persistent snapshot found");
        const std::string snap_path = pstore.find(m_before.serial)->path;
        // Identical conversation parked again without extension (matching live_ids, live_imgs, cvec, loop_passes)
        check(pstore.drop_superseded(snap.live.ids, snap.live.imgs, snap.checkpoints, true, 2) == 0,
              "persist drop_superseded must preserve equal-length identical snapshot");
        check(pstore.size() == 1 && std::filesystem::exists(snap_path),
              "persistent SSD snapshot file must remain on disk");
        // Different cvec or loop_passes must also remain untouched
        check(pstore.drop_superseded(snap.live.ids, snap.live.imgs, snap.checkpoints, false, 2) == 0,
              "mismatched cvec must not drop persistent snapshot");
        check(pstore.drop_superseded(snap.live.ids, snap.live.imgs, snap.checkpoints, true, 1) == 0,
              "mismatched loop_passes must not drop persistent snapshot");
        check(pstore.size() == 1 && std::filesystem::exists(snap_path),
              "persistent snapshot untouched by mismatched modes");
        // Negative control: strictly longer extension MUST still drop the superseded prefix
        std::vector<ConversationCheckpoint> ext_ckpts = snap.checkpoints;
        check(pstore.drop_superseded(std::vector<int32_t>{1,2,3,4,5,6}, snap.live.imgs, ext_ckpts, true, 2) == 1,
              "strictly longer extension must still drop superseded persistent prefix");
        check(pstore.size() == 0 && !std::filesystem::exists(snap_path),
              "superseded persistent prefix file unlinked when genuinely extended");
    }

    {   // Bug 5 R2 (ccd4df): deduplicate identical persistent snapshots so capacity is never bloated
        // and unrelated persistent conversations are never evicted by re-spilling / flush_cache / spill_direct.
        auto count_strsess = [](const std::string& d) {
            size_t n = 0;
            std::error_code e;
            for (const auto& de : std::filesystem::directory_iterator(d, e)) {
                const std::string name = de.path().filename().string();
                if (name.rfind("spill-", 0) == 0 && name.size() > 14 &&
                    name.compare(name.size() - 8, 8, ".strsess") == 0)
                    ++n;
            }
            return n;
        };
        const std::string ddir = root + "/persist_dedup";
        auto conv_a = image({10,11,12,13,14}, 1 << 16, 2);
        conv_a.live.imgs.push_back({1, 0xaaaabbbbccccddddULL});
        conv_a.checkpoints.push_back(ConversationCheckpoint{});
        conv_a.checkpoints.back().ids = conv_a.live.ids;
        conv_a.checkpoints.back().imgs = conv_a.live.imgs;
        conv_a.checkpoints.back().gdn.resize(2048, 21);

        auto conv_b = image({20,21,22,23,24}, 1 << 16, 1);
        conv_b.checkpoints.push_back(ConversationCheckpoint{});
        conv_b.checkpoints.back().ids = conv_b.live.ids;
        conv_b.checkpoints.back().gdn.resize(2048, 33);

        auto conv_c = image({30,31,32,33,34}, 1 << 16, 1);

        std::string err;
        size_t a_bytes = 0, b_bytes = 0;
        {
            ConversationSpillStore probe(persist_opts(ddir + "_probe", 64ull << 20, 4, kId));
            check(probe.spill_image(conv_a, kId, err), "probe spill A");
            a_bytes = probe.bytes();
            check(probe.spill_image(conv_b, kId, err), "probe spill B");
            b_bytes = probe.bytes() - a_bytes;
        }
        // Tight byte budget AND exact slot cap (2): any duplicate write would trigger evict_disk_() and evict B.
        ConversationSpillStore dstore(persist_opts(ddir, a_bytes + b_bytes + 64, 2, kId));
        check(dstore.spill_image(conv_a, kId, err), "dedup seed A");
        check(dstore.spill_image(conv_b, kId, err), "dedup seed B (fills exact slots=2 and tight budget)");
        const size_t full_bytes = dstore.bytes();
        const uint64_t serial_a = dstore.best(std::vector<int32_t>{10,11,12,13,14,99}, conv_a.live.imgs, true, 2).serial;
        const uint64_t serial_b = dstore.best(std::vector<int32_t>{20,21,22,23,24,99}, {}, true, 1).serial;
        check(dstore.size() == 2 && count_strsess(ddir) == 2 && serial_a != 0 && serial_b != 0,
              "dedup store starts full with exactly 2 files");

        // Re-spill identical A via spill_image: must NOT duplicate, bloat bytes, or evict unrelated B.
        check(dstore.spill_image(conv_a, kId, err), "re-spill identical A via spill_image succeeds");
        check(dstore.size() == 2, "re-spill identical A must keep entries_.size() == 2");
        check(count_strsess(ddir) == 2, "re-spill identical A must keep exactly 2 .strsess files on disk");
        check(dstore.bytes() == full_bytes, "re-spill identical A must keep total_bytes_ at 1x");
        check(dstore.find(serial_b) != nullptr, "re-spill identical A must NOT evict unrelated B");
        {
            SavedConversation back_b;
            size_t rbytes = 0;
            std::string rerr;
            check(session_file_read(dstore.find(serial_b)->path, kId, back_b, rbytes, rerr) &&
                  back_b.live.ids == conv_b.live.ids && back_b.live.gdn == conv_b.live.gdn,
                  "unrelated B still restores cleanly after re-spilling A");
        }

        // Re-park identical A via flush_cache: must NOT duplicate, bloat bytes, or evict unrelated B.
        ConversationCache fcache(64ull << 20, 4, 0);
        auto conv_a_copy = conv_a;
        check(fcache.put(std::move(conv_a_copy)), "put identical A into RAM cache");
        std::string ferr;
        const size_t flushed = dstore.flush_cache(fcache, kId, ferr);
        check(flushed == 1 && fcache.size() == 0 && ferr.empty(), "flush_cache handles identical A cleanly");
        check(dstore.size() == 2 && count_strsess(ddir) == 2 && dstore.bytes() == full_bytes,
              "flush_cache of identical A must keep 2 entries, 2 files, and 1x bytes");
        check(dstore.find(serial_b) != nullptr && dstore.find(serial_a) != nullptr,
              "both A and unrelated B survive flush_cache of identical A");

        // Re-spill identical A via spill_direct: must NOT duplicate, bloat bytes, or evict unrelated B.
        check(dstore.spill_direct(conv_a, {}, kId, err), "re-spill identical A via spill_direct succeeds");
        check(dstore.size() == 2 && count_strsess(ddir) == 2 && dstore.bytes() == full_bytes &&
              dstore.find(serial_b) != nullptr,
              "spill_direct of identical A must keep 2 entries, 2 files, 1x bytes, and B intact");

        // MRU refresh: A was refreshed after B, so spilling distinct C must evict B (oldest), keeping A.
        check(dstore.spill_image(conv_c, kId, err), "spill distinct C into full store");
        check(dstore.size() == 2 && count_strsess(ddir) == 2, "store stays bounded at 2 after C");
        check(dstore.find(serial_a) != nullptr && dstore.find(serial_b) == nullptr,
              "MRU refresh kept A and evicted oldest unrelated B when C arrived");

        // Mismatched cvec / loop_passes at equal length must NOT be falsely deduped.
        const std::string mddir = root + "/persist_dedup_mismatch";
        ConversationSpillStore mstore(persist_opts(mddir, 64ull << 20, 8, kId));
        auto base_m = image({41,42,43}, 8192, 2);
        auto diff_cvec = base_m;
        diff_cvec.cvec = false;
        auto diff_lp = base_m;
        diff_lp.loop_passes = 1;
        check(mstore.spill_image(base_m, kId, err) && mstore.size() == 1, "seed base_m");
        check(mstore.spill_image(diff_cvec, kId, err) && mstore.size() == 2,
              "equal-length mismatched cvec must NOT be deduped");
        check(mstore.spill_image(diff_lp, kId, err) && mstore.size() == 3,
              "equal-length mismatched loop_passes must NOT be deduped");
        check(mstore.spill_image(base_m, kId, err) && mstore.size() == 3 && count_strsess(mddir) == 3,
              "exact match with base_m IS deduped");

        // Externally deleted or header-corrupted persistent file must NOT be skipped (rewrite cleanly).
        const std::string rdir = root + "/persist_dedup_recover";
        ConversationSpillStore rstore(persist_opts(rdir, 64ull << 20, 4, kId));
        auto rec = image({51,52,53}, 8192, 1);
        check(rstore.spill_image(rec, kId, err) && rstore.size() == 1, "seed recoverable persistent snapshot");
        const uint64_t rser1 = rstore.best(std::vector<int32_t>{51,52,53,99}, {}, true, 1).serial;
        const std::string rpath1 = rstore.find(rser1)->path;
        std::filesystem::remove(rpath1, ec);
        check(!std::filesystem::exists(rpath1), "externally deleted file");
        check(rstore.spill_image(rec, kId, err) && rstore.size() == 1 && count_strsess(rdir) == 1,
              "re-spill after external delete rewrites fresh valid file without stale duplicate");
        const uint64_t rser2 = rstore.best(std::vector<int32_t>{51,52,53,99}, {}, true, 1).serial;
        const std::string rpath2 = rstore.find(rser2)->path;
        {
            std::fstream f(rpath2, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(16);
            const char flip = static_cast<char>(0x5a);
            f.write(&flip, 1);
        }
        check(rstore.spill_image(rec, kId, err) && rstore.size() == 1 && count_strsess(rdir) == 1,
              "re-spill after same-size header corruption rewrites fresh valid file");
        const uint64_t rser3 = rstore.best(std::vector<int32_t>{51,52,53,99}, {}, true, 1).serial;
        {
            SavedConversation back_rec;
            size_t rbytes = 0;
            std::string rerr;
            check(session_file_read(rstore.find(rser3)->path, kId, back_rec, rbytes, rerr) &&
                  back_rec.live.ids == rec.live.ids && back_rec.live.gdn == rec.live.gdn,
                  "rewritten snapshot reads back cleanly after header corruption");
        }
    }

    std::filesystem::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks passed\n", checks);
}
