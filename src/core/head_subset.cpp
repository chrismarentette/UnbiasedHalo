// src/core/head_subset.cpp — see include/strata/core/head_subset.hpp.
#include "strata/core/head_subset.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <fstream>

namespace strata::core {

HeadSubset::~HeadSubset() { unload_device(); }

HeadSubset::HeadSubset(HeadSubset&& o) noexcept { swap(o); }

HeadSubset& HeadSubset::operator=(HeadSubset&& o) noexcept {
    if (this != &o) {
        unload_device();
        sub_to_id_.clear();
        id_to_sub_.clear();
        n_vocab_ = 0;
        swap(o);
    }
    return *this;
}

void HeadSubset::swap(HeadSubset& o) noexcept {
    sub_to_id_.swap(o.sub_to_id_);
    id_to_sub_.swap(o.id_to_sub_);
    std::swap(n_vocab_, o.n_vocab_);
    std::swap(d_sub_, o.d_sub_);
    std::swap(d_inv_, o.d_inv_);
}

bool HeadSubset::load_file(const char* path, int32_t n_vocab, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = std::string("head_vocab: cannot open ") + path;
        return false;
    }
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) {
        err = std::string("head_vocab: ") + path + ": file size " + std::to_string((long long) bytes) +
              " is not a positive multiple of 4 (expected a headerless int32 id array)";
        return false;
    }
    std::vector<int32_t> ids((size_t) bytes / 4);
    f.seekg(0);
    if (!f.read((char*) ids.data(), bytes)) {
        err = std::string("head_vocab: ") + path + ": short read";
        return false;
    }
    return load_ids(std::move(ids), n_vocab, err);
}

bool HeadSubset::load_ids(std::vector<int32_t> ids, int32_t n_vocab, std::string& err) {
    if (n_vocab <= 0) {
        err = "head_vocab: the model's n_vocab must be positive";
        return false;
    }
    if (ids.empty()) {
        err = "head_vocab: the subset is empty (a head must have at least one row)";
        return false;
    }
    // Same diagnostics as tools/head_vocab.py, so a bin rejected at generation time says the same
    // thing here as it did where it was made.  Checking per position keeps the message specific
    // (which id, where) instead of a bare "malformed file".
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab) {
            err = "head_vocab: id " + std::to_string(ids[i]) + " at position " + std::to_string(i) +
                  " is out of range [0, " + std::to_string(n_vocab) + ")";
            return false;
        }
        if (i == 0) continue;
        if (ids[i] == ids[i - 1]) {
            err = "head_vocab: duplicate id " + std::to_string(ids[i]) + " at position " + std::to_string(i);
            return false;
        }
        if (ids[i] < ids[i - 1]) {
            err = "head_vocab: ids are not strictly ascending (position " + std::to_string(i) + ": " +
                  std::to_string(ids[i - 1]) + " >= " + std::to_string(ids[i]) + ")";
            return false;
        }
    }
    clear();
    n_vocab_ = n_vocab;
    sub_to_id_ = std::move(ids);
    id_to_sub_.assign((size_t) n_vocab, -1);
    for (size_t i = 0; i < sub_to_id_.size(); ++i) id_to_sub_[(size_t) sub_to_id_[i]] = (int32_t) i;
    return true;
}

bool HeadSubset::upload(std::string& err) const {
    if (!loaded()) {
        err = "head_vocab::upload: no subset loaded";
        return false;
    }
    if (d_sub_ != nullptr && d_inv_ != nullptr) return true;    // idempotent
    unload_device();                                            // never half-uploaded
    if (cudaMalloc(&d_sub_, sub_to_id_.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_inv_, id_to_sub_.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(d_sub_, sub_to_id_.data(), sub_to_id_.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        cudaMemcpy(d_inv_, id_to_sub_.data(), id_to_sub_.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
        err = "head_vocab::upload: the device tables failed";
        unload_device();
        return false;
    }
    return true;
}

void HeadSubset::unload_device() const {
    if (d_sub_ != nullptr) cudaFree(d_sub_);
    if (d_inv_ != nullptr) cudaFree(d_inv_);
    d_sub_ = d_inv_ = nullptr;
}

void HeadSubset::clear() {
    unload_device();
    sub_to_id_.clear();
    id_to_sub_.clear();
    n_vocab_ = 0;
}

bool HeadSubset::contains(int32_t id) const {
    if (id < 0 || id >= n_vocab_) return false;
    if (!id_to_sub_.empty()) return id_to_sub_[(size_t) id] >= 0;
    return std::binary_search(sub_to_id_.begin(), sub_to_id_.end(), id);
}

bool HeadSubset::prompt_covered(const int32_t* ids, int64_t n) const {
    if (!loaded()) return false;
    if (ids == nullptr) return n <= 0;
    for (int64_t i = 0; i < n; ++i)
        if (!contains(ids[i])) return false;
    return true;
}

bool HeadSubset::intersect_ids(const std::vector<int32_t>& other, std::vector<int32_t>& out,
                               std::string& err) const {
    if (!loaded()) {
        err = "head_vocab::intersect_ids: no subset loaded";
        return false;
    }
    // `other` carries the same contract as a subset file (it IS one: the draft vocab lists use it),
    // so it gets the same validation - a malformed list must fail here, not silently shrink the set.
    for (size_t i = 0; i < other.size(); ++i) {
        if (other[i] < 0 || other[i] >= n_vocab_) {
            err = "head_vocab: intersect id " + std::to_string(other[i]) + " at position " +
                  std::to_string(i) + " is out of range [0, " + std::to_string(n_vocab_) + ")";
            return false;
        }
        if (i > 0 && other[i] <= other[i - 1]) {
            err = "head_vocab: intersect ids must be strictly ascending (position " + std::to_string(i) + ")";
            return false;
        }
    }
    std::vector<int32_t> both;
    both.reserve(std::min(sub_to_id_.size(), other.size()));
    std::set_intersection(sub_to_id_.begin(), sub_to_id_.end(), other.begin(), other.end(),
                          std::back_inserter(both));
    out.swap(both);
    return true;
}

}  // namespace strata::core
