// Host-only tests for the NVMe spill tier: bounded store (budget, slots, disk floor), atomic publish and
// checksummed read-back, loop_passes round-trip, LRU disk eviction with a protected entry, corrupt-file
// refusal, stale-file sweep, borrow/whole-take semantics and drop_superseded.  No GPU, no model.
#include "strata/core/conversation_spill.hpp"

#include <cstdio>
#include <cstdlib>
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
        store.drop(m.serial);
        check(store.size() == 0 && !std::filesystem::exists(entry->path),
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

    std::filesystem::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks passed\n", checks);
}
