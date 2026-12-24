// The NVMe tier under the RAM conversation cache (--conversation-spill-dir): a conversation that RAM
// eviction drops, or that physical-RAM admission refuses to park, is written to disk as a session file
// (the same fail-closed STRSESS\x01 format, identity-bound: session_file_write) and fast-resumed from
// there instead of cold-prefilled.  The index is in RAM and process-local: entry metadata (the token and
// image lists and the checkpoint chain WITHOUT their tensors, so prefix matching and borrow decisions
// never read the file) ordered least-recently-spilled first; the files live in a bounded store
// (total-byte budget, slot count, a disk free-space floor) and are LRU-evicted from disk the same way
// the RAM cache evicts.  Entries are reconstructible by cold prefill, so the default write skips the
// synchronous flushes (durable = false) while keeping the atomic temp-file + rename publish and the
// checksummed read.
//
// A corrupt, missing or foreign file is refused by session_file_read exactly as for a manual RESTORE;
// the store drops the entry and the caller falls back to the ordinary prefix / cold-prefill path.
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace strata::core {

struct SpillOptions {
    std::string dir;               // empty (or budget 0) disables the store
    uint64_t budget_bytes = 0;     // --conversation-spill-mib: total bytes of spilled files
    size_t slots = 16;             // --conversation-spill-slots
    uint64_t min_free_bytes = 0;   // --conversation-spill-min-free-mib: free space to leave on the disk
    bool durable = false;          // --conversation-spill-durable: flush the file and folder before the rename
    bool persist = false;          // --conversation-spill-persist: keep valid files across restarts & re-index on boot
    std::optional<SessionFileIdentity> identity;   // required when persist=true (header & fingerprint check on boot)
    SessionReadLimits reindex_limits;              // optional geometry/layer_range/token/ckpt bounds for boot scan
};

// Stable per-model subdirectory name under a shared spill root ("fp-<16 hex model fp>"), so distinct models
// sharing --conversation-spill-dir do not interfere with each other's persisted spill files.
std::string spill_model_subdir(uint64_t model_fingerprint);

// A checkpoint's identity without its tensors: everything best() and borrows() need, kept in RAM.
struct SpillCkptMeta {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    bool pinned = false;
    size_t bytes() const { return ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey); }
};

struct SpillEntry {
    uint64_t serial = 0;           // store-local identity, never reused in this process
    std::string path;              // <dir>/spill-<serial>.strsess
    uint64_t file_bytes = 0;       // what the last successful write reported
    bool cvec = true;
    int loop_passes = 1;
    std::vector<int32_t> live_ids;
    std::vector<ConversationImageKey> live_imgs;
    std::vector<SpillCkptMeta> checkpoints;
    size_t meta_bytes() const {
        size_t n = live_ids.capacity() * sizeof(int32_t) + live_imgs.capacity() * sizeof(ConversationImageKey) +
                   checkpoints.capacity() * sizeof(SpillCkptMeta) + path.capacity();
        for (const auto& c : checkpoints) n += c.bytes();
        return n;
    }
};

class ConversationSpillStore {
public:
    // Mirrors ConversationCache::Match: the entry's index shifts when entries before it go, the serial is its identity.
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;
    };

    // With a non-empty dir: creates it (0700).  When persist=false (default), sweeps all files a previous engine
    // left behind.  When persist=true and identity is set, scans the dir, validates headers + fingerprint (plus
    // reindex_limits), re-admits valid .strsess entries ordered oldest-mtime first, and sweeps only corrupt,
    // mismatched, malformed, orphaned-tmp, or over-budget/over-slot files.
    explicit ConversationSpillStore(SpillOptions opt = {});
    ~ConversationSpillStore();   // unlinks owned files unless persist mode is active

    ConversationSpillStore(const ConversationSpillStore&) = delete;
    ConversationSpillStore& operator=(const ConversationSpillStore&) = delete;

    bool enabled() const { return !opt_.dir.empty() && opt_.budget_bytes != 0 && opt_.slots != 0; }
    bool persistent() const { return persist_active_; }
    const std::string& dir() const { return opt_.dir; }
    size_t size() const { return entries_.size(); }
    size_t bytes() const { return total_bytes_; }
    size_t slots() const { return opt_.slots; }
    size_t failed() const { return failed_; }   // spill writes that failed (non-fatal: the entry stayed in RAM or went)
    size_t reindexed() const { return reindexed_; }   // valid entries admitted from disk on startup (persist mode)
    size_t swept() const { return swept_; }           // stale/corrupt/mismatched/tmp/over-budget files swept on startup

    const SpillEntry* find(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return &entries_[i];
        return nullptr;
    }

    // The longest spilled prefix of this prompt, with the same matching rules as ConversationCache::best
    // (token equality, image identity, cvec and loop_passes); ties prefer the most recently spilled entry.
    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               int loop_passes = 1) const {
        // conversation_prefix() over a (ids, imgs) pair without building a checkpoint: the same rules, no copies
        auto prefix = [&](const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs) {
            const size_t n = ids.size();
            if (n == 0 || n >= prompt.size() || !std::equal(ids.begin(), ids.end(), prompt.begin())) return 0LL;
            size_t j = 0;
            for (const auto& image : images) {
                if (image.start >= (int64_t) n) continue;
                if (j == imgs.size() || !(imgs[j++] == image)) return 0LL;
            }
            return j == imgs.size() ? (int64_t) n : 0LL;
        };
        Match best;
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec || e.loop_passes != loop_passes) continue;
            auto consider = [&](const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                bool live) {
                const int64_t n = prefix(ids, imgs);
                if (n > best.tokens) best = {i, n, live, e.serial};
            };
            consider(e.live_ids, e.live_imgs, true);
            for (const auto& c : e.checkpoints) consider(c.ids, c.imgs, false);
        }
        return best;
    }

    // Same rule as ConversationCache::borrows: a match that stops above the entry's deepest checkpoint (and
    // does not reach a pinned prefix) is a new conversation starting from the spilled one - restore its
    // prefix and KEEP the spill file; a whole-take consumes it.
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || entries_[m.index].serial != m.serial)
            return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index].checkpoints) {
            if (c.pinned && (int64_t) c.ids.size() <= m.tokens) return false;
            deepest = std::max(deepest, c.ids.size());
        }
        return (size_t) m.tokens < deepest;
    }

    // Path A: spill an already-captured parked conversation (whole: its K/V and every checkpoint).  The
    // write is atomic and identity-bound; `protect_serial` names an entry disk-LRU must not evict (a read
    // in flight).  Failure leaves the index unchanged and says why; the entry stays in RAM or is dropped.
    bool spill_image(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
                     uint64_t protect_serial = 0);

    // Path B: stream the live session straight to disk without a host capture (meta.kv empty, `sources`
    // supplies the layers).  RAM stays at the writer's 16 MiB staging peak.
    bool spill_direct(const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                      const SessionFileIdentity& id, std::string& error, uint64_t protect_serial = 0);

    // The file is consumed (whole-take resume): unlink it and drop the record. A borrowed restore keeps both.
    void consume(uint64_t serial);
    // The file proved corrupt, missing or foreign: unlink what is there and drop the record.
    void drop(uint64_t serial);
    // #879: every spill file may carry the poison: they all go (even in persist mode). Returns how many were parked on disk.
    size_t clear();

    // Drain every entry from `cache` (oldest first, including pinned prefixes) into the spill store, atomic
    // tmp+rename and bounded by budget/slots.  Superseded older copies are dropped before each write; each
    // popped entry's RAM is released as soon as its write completes.  Returns how many entries were written.
    size_t flush_cache(ConversationCache& cache, const SessionFileIdentity& id, std::string& last_error);

    // Same rule as ConversationCache::drop_superseded: a spilled copy of THIS conversation whose deepest
    // checkpoint the outgoing chain already holds adds nothing; drop it before parking the newer copy.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec, int loop_passes = 1);

private:
    bool write_entry_(const SavedConversation& meta, const std::vector<SessionKvSource>* sources,
                      const SessionFileIdentity& id, uint64_t estimate, uint64_t protect_serial, std::string& error);
    void evict_disk_(uint64_t incoming_estimate, uint64_t protect_serial);
    void unlink_entry_(size_t index);
    SpillOptions opt_;
    std::deque<SpillEntry> entries_;   // least recently spilled first
    uint64_t total_bytes_ = 0, next_serial_ = 1, failed_ = 0;
    size_t reindexed_ = 0, swept_ = 0;
    bool persist_active_ = false;
};

} // namespace strata::core
