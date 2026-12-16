#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <filesystem>
#include <system_error>

namespace strata::core {
namespace {

constexpr const char* kSpillPrefix = "spill-";
constexpr const char* kSpillSuffix = ".strsess";

bool is_spill_name(const std::string& name) {
    return name.rfind(kSpillPrefix, 0) == 0 && name.size() > std::string(kSpillPrefix).size() + std::string(kSpillSuffix).size() &&
           name.compare(name.size() - std::string(kSpillSuffix).size(), std::string(kSpillSuffix).size(), kSpillSuffix) == 0;
}

// The writer's temp names are hidden (a leading dot): an interrupted previous run leaves them behind.
bool is_temp_name(const std::string& name) { return !name.empty() && name[0] == '.'; }

std::vector<SpillCkptMeta> spill_meta_of(const std::vector<ConversationCheckpoint>& checks) {
    std::vector<SpillCkptMeta> out;
    out.reserve(checks.size());
    for (const auto& c : checks) out.push_back({c.ids, c.imgs, c.pinned});
    return out;
}

uint64_t disk_free_bytes(const std::string& dir) {
    std::error_code ec;
    const auto s = std::filesystem::space(dir, ec);
    return ec ? 0 : s.available;   // unparsable: fail closed (0 free: refuse)
}

} // namespace

ConversationSpillStore::ConversationSpillStore(SpillOptions opt) : opt_(std::move(opt)) {
    if (!enabled()) return;
    std::error_code ec;
    const bool created = std::filesystem::create_directories(opt_.dir, ec);
    if (created && !ec)
        std::filesystem::permissions(opt_.dir, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
    if (ec) { opt_.budget_bytes = 0; return; }   // a folder that cannot be made or swept: the store stays off
    // The index is process-local and the identity fingerprints are bound to this engine launch: nothing a
    // previous run left behind can ever be read back.  Sweep it so a crash does not strand gigabytes.
    std::filesystem::directory_iterator it{opt_.dir, std::filesystem::directory_options::skip_permission_denied, ec};
    if (ec) { opt_.budget_bytes = 0; return; }
    for (const auto& de : it) {
        if (!de.is_regular_file(ec) || de.is_symlink(ec)) continue;
        const std::string name = de.path().filename().string();
        if (is_spill_name(name) || is_temp_name(name)) std::filesystem::remove(de.path(), ec);
    }
}

ConversationSpillStore::~ConversationSpillStore() {
    (void) clear();
}

void ConversationSpillStore::unlink_entry_(size_t index) {
    std::error_code ec;
    std::filesystem::remove(entries_[index].path, ec);   // a file already gone from outside is exactly as gone
    total_bytes_ -= entries_[index].file_bytes;
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
}

void ConversationSpillStore::evict_disk_(uint64_t incoming_estimate, uint64_t protect_serial) {
    // the oldest entry that is not the protected one leaves, until the incoming file fits the budget and the slots
    for (size_t i = 0; i < entries_.size();) {
        const bool over_slots = entries_.size() >= opt_.slots;
        const bool over_bytes = incoming_estimate > opt_.budget_bytes - std::min(total_bytes_, opt_.budget_bytes);
        if (!over_slots && !over_bytes) return;
        if (entries_[i].serial == protect_serial) { ++i; continue; }
        unlink_entry_(i);
        // re-check from the front: `incoming_estimate` accounting did not change
    }
}

bool ConversationSpillStore::write_entry_(const SavedConversation& meta, const std::vector<SessionKvSource>* sources,
                                          const SessionFileIdentity& id, uint64_t estimate, uint64_t protect_serial,
                                          std::string& error) {
    if (!enabled() || !meta.stage_images.empty()) return false;   // layer-split parking never spills
    if (estimate > opt_.budget_bytes) {
        ++failed_;
        error = "over the spill budget (" + std::to_string(estimate >> 20) + " MiB, budget " +
                std::to_string(opt_.budget_bytes >> 20) + " MiB)";
        return false;
    }
    const uint64_t free_now = disk_free_bytes(opt_.dir);
    if (estimate + opt_.min_free_bytes > free_now || free_now == 0) {
        ++failed_;   // a preflight refusal is a spill that did not happen, counted like a write failure
        error = "not enough free disk (needs " + std::to_string((estimate + opt_.min_free_bytes) >> 20) +
                " MiB, " + std::to_string(free_now >> 20) + " MiB free)";
        return false;
    }
    evict_disk_(estimate, protect_serial);
    const uint64_t serial = next_serial_++;
    const std::string path = opt_.dir + "/" + kSpillPrefix + std::to_string(serial) + kSpillSuffix;
    SessionWriteOptions wo;
    wo.min_free_bytes = opt_.min_free_bytes;
    wo.durable = opt_.durable;   // spill entries are reconstructible by cold prefill: no sync-stall per eviction
    SessionStatus st;
    size_t bytes = 0;
    bool ok = false;
    try {
        if (sources != nullptr)
            ok = session_file_write(path, meta, *sources, id, bytes, error, wo, &st);
        else
            ok = session_file_write(path, meta, id, bytes, error, wo, &st);
    } catch (const std::bad_alloc&) {
        error = "out of memory staging the spill write";
        ok = false;
    }
    if (!ok) {
        ++failed_;
        // a failure after the publish renamed a previous temp onto this name cannot happen: O_EXCL temp, unique name
        std::error_code ec;
        std::filesystem::remove(path, ec);
        error = "spill write of " + path + " failed: " + error;
        return false;
    }
    SpillEntry e;
    e.serial = serial;
    e.path = path;
    e.file_bytes = bytes;
    e.cvec = meta.cvec;
    e.loop_passes = meta.loop_passes;
    e.live_ids = meta.live.ids;
    e.live_imgs = meta.live.imgs;
    e.checkpoints = spill_meta_of(meta.checkpoints);
    entries_.push_back(std::move(e));
    total_bytes_ += bytes;
    // the true size may overshoot the estimate: trim from the LRU head (never the protected or the fresh entry)
    for (size_t i = 0; i + 1 < entries_.size() && (entries_.size() > opt_.slots || total_bytes_ > opt_.budget_bytes);) {
        if (entries_[i].serial == protect_serial) { ++i; continue; }
        unlink_entry_(i);
    }
    return true;
}

bool ConversationSpillStore::spill_image(const SavedConversation& image, const SessionFileIdentity& id,
                                         std::string& error, uint64_t protect_serial) {
    if (!enabled()) return false;
    return write_entry_(image, nullptr, id, image.bytes(), protect_serial, error);
}

bool ConversationSpillStore::spill_direct(const SavedConversation& meta, const std::vector<SessionKvSource>& sources,
                                          const SessionFileIdentity& id, std::string& error, uint64_t protect_serial) {
    if (!enabled()) return false;
    // the streamed bytes are the same image's K/V: estimate = its running state and checkpoints + its K/V sources
    uint64_t estimate = meta.bytes();
    for (const auto& s : sources)
        for (size_t part = 0; part < 5; ++part) estimate += s.sizes[part];
    return write_entry_(meta, &sources, id, estimate, protect_serial, error);
}

void ConversationSpillStore::consume(uint64_t serial) {
    for (size_t i = 0; i < entries_.size(); ++i)
        if (entries_[i].serial == serial) { (void) unlink_entry_(i); return; }
}

void ConversationSpillStore::drop(uint64_t serial) { consume(serial); }

size_t ConversationSpillStore::clear() {
    const size_t n = entries_.size();
    while (!entries_.empty()) (void) unlink_entry_(0);
    return n;
}

size_t ConversationSpillStore::drop_superseded(const std::vector<int32_t>& ids,
                                               const std::vector<ConversationImageKey>& images,
                                               const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                               int loop_passes) {
    if (!enabled()) return 0;
    auto held = [&](const std::vector<int32_t>& cids, const std::vector<ConversationImageKey>& cimgs) {
        if (cids == ids && cimgs == images) return true;
        for (const auto& k : checkpoints)
            if (k.ids == cids && k.imgs == cimgs) return true;
        return false;
    };
    size_t dropped = 0;
    for (size_t i = 0; i < entries_.size();) {
        const auto& e = entries_[i];
        const SpillCkptMeta* deepest = nullptr;
        for (const auto& c : e.checkpoints)
            if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
        if (e.cvec == cvec && e.loop_passes == loop_passes && deepest && !deepest->ids.empty() &&
            held(deepest->ids, deepest->imgs)) {
            (void) unlink_entry_(i);
            ++dropped;
            continue;
        }
        ++i;
    }
    return dropped;
}

} // namespace strata::core
