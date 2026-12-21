// UnbiasedStrata: the ExpertCache residency floor (id:2ed2ee, docs/EXPERT_CACHE_RESIDENCY.md).
//
// Pure decision logic over the engine's start-up INFO geometry, so the refusal rules of
// --fail-on-degraded-cache / --min-expert-slots are unit-testable without an engine or a GPU
// (frontend/tests/cache_floor_test.cpp). main.cpp owns the enforcement: the verdict decides whether
// the process refuses to serve, after this cooldown, with which exit code.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>

namespace strata_frontend {

struct CacheFloorVerdict {
    bool violate = false;   // refuse to serve: the cache came up below the floor the operator asked for
    bool unknown = false;   // a floor was asked for but the engine gave nothing to judge it against (warn, serve)
    std::string reason;     // what was seen; empty when the verdict is a clean pass
};

// info: the engine's start-up INFO key=value pairs (Engine::info()). Rules, in order
// (docs/EXPERT_CACHE_RESIDENCY.md):
//   * no flag and no floor: always a clean pass - the default changes nothing;
//   * the cache is degraded when the engine says so (cache_degraded=1/true); when an engine lacks that
//     field it is derived: expert_slots < expert_slots_requested. When cache_degraded IS present it wins
//     over the derivation - the engine owns the number, the adapter does not second-guess it;
//   * --fail-on-degraded-cache refuses a degraded cache;
//   * --min-expert-slots N (N > 0) refuses expert_slots < N, degraded or not;
//   * an engine that reports no parseable expert_slots at all cannot be judged: `unknown`. The caller
//     warns and serves, because refusing every engine predating the field would trade a false alarm
//     for an outage - the floor protects against a SILENT degradation, not against an old binary.
inline CacheFloorVerdict evaluate_cache_floor(const std::map<std::string, std::string> & info,
                                              bool fail_on_degraded, long long min_expert_slots) {
    CacheFloorVerdict v;
    if (!fail_on_degraded && min_expert_slots <= 0) {
        return v;
    }
    const auto slots_it = info.find("expert_slots");
    if (slots_it == info.end()) {
        v.unknown = true;
        v.reason = "the engine reported no expert_slots, so the requested cache floor cannot be judged";
        return v;
    }
    char * end = nullptr;
    const long long slots = std::strtoll(slots_it->second.c_str(), &end, 10);
    if (end == nullptr || end == slots_it->second.c_str() || *end != '\0') {
        v.unknown = true;
        v.reason = "the engine reported expert_slots=\"" + slots_it->second + "\", which is not a number";
        return v;
    }
    bool degraded = false;
    const auto deg_it = info.find("cache_degraded");
    if (deg_it != info.end()) {
        degraded = deg_it->second == "1" || deg_it->second == "true";
    } else {
        const auto req_it = info.find("expert_slots_requested");
        if (req_it != info.end()) {
            char * re = nullptr;
            const long long requested = std::strtoll(req_it->second.c_str(), &re, 10);
            degraded = re != nullptr && re != req_it->second.c_str() && *re == '\0' && slots < requested;
        }
    }
    if (fail_on_degraded && degraded) {
        v.violate = true;
        const auto req_it = info.find("expert_slots_requested");
        v.reason = "the expert cache is degraded: " + std::to_string(slots) + " slots resident" +
                   (req_it != info.end() ? " of " + req_it->second + " requested" : "");
        return v;
    }
    if (min_expert_slots > 0 && slots < min_expert_slots) {
        v.violate = true;
        v.reason = "expert_slots=" + std::to_string(slots) +
                   " is below the --min-expert-slots floor " + std::to_string(min_expert_slots);
        return v;
    }
    return v;
}

} // namespace strata_frontend
