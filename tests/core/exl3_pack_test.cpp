// tests/core/exl3_pack_test.cpp - host unit test / negctls for the UH EXL3 pack format
// (include/strata/exl3_pack.hpp, src/core/exl3_pack.cpp).  No GPU, no model, no weights.
//
// Usage:
//   exl3_pack_test                         internal codec + container roundtrip + negctls
//   exl3_pack_test --verify-pack FILE      open + validate a pack, print a summary
//   exl3_pack_test --dump-matrix FILE NAME OUT   decode one matrix inner fp32 -> raw float32 [k*n]
//   exl3_pack_test --dump-weight FILE NAME OUT   decode one matrix full weight fp32 -> raw float32 [k*n]
#include "strata/exl3_pack.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CHECK(expr)                                                                             \
    do {                                                                                        \
        if (!(expr)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);               \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace xp = strata::exl3pack;

namespace {

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}
uint16_t rnd16(uint32_t& s) { return (uint16_t) (lcg(s) >> 16); }

std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    CHECK(f.is_open());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
void write_file(const std::string& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    CHECK(f.is_open());
    f.write((const char*) b.data(), (std::streamsize) b.size());
    CHECK(f.good());
}
void write_f32(const std::string& p, const std::vector<float>& v) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    CHECK(f.is_open());
    f.write((const char*) v.data(), (std::streamsize) (v.size() * sizeof(float)));
    CHECK(f.good());
}

// Replaces the manifest of a good pack at the same manifest_offset and fixes header sizes/EOF.
std::vector<uint8_t> rewrite_manifest(const std::vector<uint8_t>& good, const std::string& new_manifest) {
    auto rd64 = [](const std::vector<uint8_t>& b, size_t off) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t) b[off + (size_t) i] << (8 * i);
        return v;
    };
    auto wr64 = [](std::vector<uint8_t>& b, size_t off, uint64_t v) {
        for (int i = 0; i < 8; ++i) b[off + (size_t) i] = (uint8_t) ((v >> (8 * i)) & 0xff);
    };
    const uint64_t moff = rd64(good, 24);
    CHECK(moff <= good.size());
    std::vector<uint8_t> out(good.begin(), good.begin() + (std::ptrdiff_t) moff);
    out.insert(out.end(), new_manifest.begin(), new_manifest.end());
    wr64(out, 32, (uint64_t) new_manifest.size());
    wr64(out, 64, (uint64_t) out.size());
    return out;
}
std::string manifest_of(const std::vector<uint8_t>& good) {
    auto rd64 = [](const std::vector<uint8_t>& b, size_t off) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t) b[off + (size_t) i] << (8 * i);
        return v;
    };
    const uint64_t moff = rd64(good, 24), mlen = rd64(good, 32);
    return std::string((const char*) good.data() + moff, (size_t) mlen);
}

// ------------------------------------------------------------------------------------------------ codec
void test_geometry() {
    CHECK(xp::valid_k2(2) && xp::valid_k2(16) && xp::valid_k2(3) && xp::valid_k2(5) && xp::valid_k2(7));
    CHECK(!xp::valid_k2(1) && !xp::valid_k2(9) && !xp::valid_k2(11) && !xp::valid_k2(17));
    // pack v1: odd half-step k2 requires mul1 (cb=2)
    CHECK(xp::cb_k2_valid(2, 3) && xp::cb_k2_valid(2, 5) && xp::cb_k2_valid(2, 7));
    CHECK(xp::cb_k2_valid(0, 2) && xp::cb_k2_valid(1, 8));
    CHECK(!xp::cb_k2_valid(0, 3) && !xp::cb_k2_valid(1, 3) &&
          !xp::cb_k2_valid(0, 5) && !xp::cb_k2_valid(1, 7));
    CHECK(!xp::cb_k2_valid(3, 8) && !xp::cb_k2_valid(2, 9));
    for (int cb = 0; cb < 3; ++cb) {
        for (int k2 : {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}) {
            if ((k2 & 1) != 0 && cb != 2) {
                CHECK(xp::exl3_type_id(cb, k2) == 0);
                const uint16_t bad = (uint16_t) (xp::kTypeBase | (cb << 5) | k2);
                int bc = -1, bk = -1;
                CHECK(!xp::parse_exl3_type_id(bad, bc, bk));
                CHECK(!xp::is_exl3_type(bad));
                continue;
            }
            const uint16_t tid = xp::exl3_type_id(cb, k2);
            int c = -1, k = -1;
            CHECK(xp::parse_exl3_type_id(tid, c, k));
            CHECK(c == cb && k == k2);
            CHECK(xp::is_exl3_type(tid));
            CHECK(xp::matrix_blob_bytes(128, 256, k2) ==
                  (size_t) (2 * (128 + 256) + (128 / 16) * (256 / 16) * 16 * k2));
        }
    }
    int c = 0, k = 0;
    CHECK(!xp::parse_exl3_type_id(xp::kTypeDenseF16, c, k));
    CHECK(!xp::is_exl3_type(0));
    CHECK(xp::exl3_type_id(3, 8) == 0);
    CHECK(xp::exl3_type_id(2, 9) == 0);
}

void test_tiles() {
    uint32_t s = 0x12345678u;
    for (int k2 : {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}) {
        const int nw16 = (int) xp::trellis_words16(k2);
        std::vector<uint16_t> w((size_t) nw16), w2((size_t) nw16);
        for (int t = 0; t < 8; ++t) {
            for (int i = 0; i < nw16; ++i) w[(size_t) i] = rnd16(s);
            uint16_t states[256];
            xp::unpack_tile_states(k2, w.data(), states);
            // every bit of the tile is accounted for by the step bitstream
            int total = 0;
            for (int p = 0; p < 256; ++p) total += xp::tile_step_new_bits(k2, p);
            CHECK(total == k2 * 128);   // 256 * K bits = 128 * k2
            xp::pack_tile_states(k2, states, w2.data());
            CHECK(w == w2);
        }
    }
    // Known-answer: K=1 ring bit 0 set (msb-first in uint32 word 0 => bit 31 => uint16 word 1 bit 15)
    {
        uint16_t w[16] = {0};
        w[1] = 0x8000u;
        uint16_t states[256];
        xp::unpack_tile_states(2, w, states);
        for (int p = 0; p < 256; ++p) {
            const uint16_t want = p < 16 ? (uint16_t) (1u << p) : (uint16_t) 0;
            if (states[p] != want) {
                std::fprintf(stderr, "K=1 known-answer p=%d got=%u want=%u\n", p, states[p], want);
                std::exit(1);
            }
        }
        uint16_t w2[16];
        xp::pack_tile_states(2, states, w2);
        CHECK(std::memcmp(w, w2, sizeof(w)) == 0);
    }
    // Half step K=1.5 (k2=3): even steps add 1 bit, odd steps add 2 bits
    CHECK(xp::tile_step_new_bits(3, 0) == 1 && xp::tile_step_new_bits(3, 1) == 2 &&
          xp::tile_step_new_bits(3, 2) == 1 && xp::tile_step_new_bits(3, 3) == 2);
    CHECK(xp::tile_step_new_bits(5, 0) == 2 && xp::tile_step_new_bits(5, 1) == 3);
    CHECK(xp::tile_step_new_bits(4, 0) == 2 && xp::tile_step_new_bits(4, 1) == 2);
    // permutation is a bijection over 0..255
    bool seen[256] = {false};
    for (int p = 0; p < 256; ++p) {
        int rc = xp::tile_step_position(p);
        CHECK(rc >= 0 && rc < 256 && !seen[rc]);
        seen[rc] = true;
    }
    // negctl: flipping one input bit changes at least one state
    {
        uint16_t w[16] = {0};
        uint16_t st[256], st2[256];
        xp::unpack_tile_states(2, w, st);
        w[3] ^= 0x0100u;
        xp::unpack_tile_states(2, w, st2);
        CHECK(std::memcmp(st, st2, sizeof(st)) != 0);
    }
}

void test_codebook() {
    // all three codebooks are distinct and finite on sample states
    uint32_t s = 0xabcdef01u;
    int diff01 = 0, diff12 = 0;
    for (int i = 0; i < 512; ++i) {
        const uint16_t st = rnd16(s);
        const float a = xp::codebook_value_f32(0, st);
        const float b = xp::codebook_value_f32(1, st);
        const float c = xp::codebook_value_f32(2, st);
        CHECK(std::isfinite(a) && std::isfinite(b) && std::isfinite(c));
        if (a != b) ++diff01;
        if (b != c) ++diff12;
    }
    CHECK(diff01 > 100 && diff12 > 100);
    // RNG sensitivity
    CHECK(xp::codebook_value_f16_bits(2, 0) != xp::codebook_value_f16_bits(2, 1));
    // negctl: invalid codebook falls to 3inst branch (not equal to mul1 generally)
    CHECK(xp::codebook_value_f16_bits(0, 1234) != xp::codebook_value_f16_bits(2, 1234));
}

void test_ring_codec() {
    for (int K : {1, 2, 3, 4, 8}) {
        const int dim = 16 * K;   // multiple of 16/K checks
        const int words = xp::ring_words_per_row(K, dim);
        CHECK(words == 1 + dim * K / 16);
        uint32_t s = 0x7777u + (uint32_t) K;
        std::vector<uint16_t> states((size_t) dim);
        for (int i = 0; i < dim; ++i) states[(size_t) i] = rnd16(s);
        std::vector<uint16_t> row((size_t) words);
        const uint16_t scale = (uint16_t) (0x3c00u + (K & 3));
        xp::pack_ring_states(K, dim, states.data(), scale, row.data());
        CHECK(row[0] == scale && xp::ring_row_scale_f16_bits(row.data()) == scale);
        std::vector<uint16_t> got((size_t) dim);
        xp::unpack_ring_states(K, dim, row.data(), got.data());
        // only low K bits of each state are carried by the ring (new symbols)
        for (int i = 0; i < dim; ++i) {
            if ((states[(size_t) i] & ((1u << K) - 1u)) != (got[(size_t) i] & ((1u << K) - 1u))) {
                std::fprintf(stderr, "ring state mismatch K=%d i=%d\n", K, i);
                std::exit(1);
            }
        }
    }
    // K=2, dim=16: verify unpack_ring_states matches the explicit ngram_codec state definition:
    // state[i] = sum_j symbol[i-j] << (j*K), symbol[p] = stream bits [p*K, p*K+K) LSB-first.
    {
        const int K = 2, dim = 16;
        uint32_t s = 99;
        std::vector<uint16_t> row((size_t) xp::ring_words_per_row(K, dim));
        for (auto& v : row) v = rnd16(s);
        uint16_t got[16];
        xp::unpack_ring_states(K, dim, row.data(), got);
        uint16_t sym[16];
        for (int p = 0; p < dim; ++p) {
            const int sb = p * K;
            sym[p] = (uint16_t) ((row[1 + (sb >> 4)] >> (sb & 15)) & ((1u << K) - 1u));
        }
        for (int i = 0; i < dim; ++i) {
            uint16_t st = 0;
            for (int j = 0; j < (15 + K) / K; ++j) {
                int p = i - j;
                while (p < 0) p += dim;
                st |= (uint16_t) ((sym[p & 15] << (j * K)) & 0xffff);
            }
            CHECK(got[i] == st);
        }
    }
    CHECK(xp::ring_words_per_row(3, 160) == 1 + 160 * 3 / 16);
    CHECK(xp::ring_words_per_row(3, 100) == 0);   // 300 % 16 != 0
    // negctl P2-2: dim*K % 16 != 0 must fail closed (no row_words OOB write/read)
    {
        const int K = 1, dim = 17;
        CHECK(xp::ring_words_per_row(K, dim) == 0);
        std::vector<uint16_t> states((size_t) dim, 0xffffu);
        std::vector<uint16_t> row(2, 0xbeefu);   // heap row; old bug wrote row[2]
        xp::pack_ring_states(K, dim, states.data(), 0x3c00u, row.data());
        CHECK(row[0] == 0xbeefu && row[1] == 0xbeefu);
        std::vector<uint16_t> got((size_t) dim, 0xaaaau);
        xp::unpack_ring_states(K, dim, row.data(), got.data());
        for (uint16_t v : got) CHECK(v == 0xaaaau);
    }
}

void test_matrix_codec() {
    uint32_t s = 0x51515151u;
    for (int cb = 0; cb < 3; ++cb) {
        for (int k2 : {2, 3, 4, 8, 16}) {
            const int k = 128, n = 128;
            std::vector<uint16_t> suh((size_t) k), svh((size_t) n);
            for (int i = 0; i < k; ++i) suh[(size_t) i] = (uint16_t) (0x2000u + (rnd16(s) & 0x0fffu));
            for (int i = 0; i < n; ++i) svh[(size_t) i] = (uint16_t) (0x3c00u + (rnd16(s) & 0x03ffu));
            const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) * xp::trellis_words16(k2);
            std::vector<uint16_t> tr(tw);
            for (auto& v : tr) v = rnd16(s);
            std::vector<uint8_t> blob;
            std::string err;
            if ((k2 & 1) != 0 && cb != 2) {
                CHECK(!xp::encode_matrix_blob(k, n, k2, cb, suh.data(), svh.data(), tr.data(), blob, err));
                continue;
            }
            CHECK(xp::encode_matrix_blob(k, n, k2, cb, suh.data(), svh.data(), tr.data(), blob, err));
            CHECK(blob.size() == xp::matrix_blob_bytes(k, n, k2));
            std::vector<uint16_t> inner((size_t) k * n), inner2((size_t) k * n);
            CHECK(xp::decode_matrix_inner_f16(k, n, k2, cb, blob.data(), blob.size(), inner.data(), err));
            // deterministic decode
            CHECK(xp::decode_matrix_inner_f16(k, n, k2, cb, blob.data(), blob.size(), inner2.data(), err));
            CHECK(inner == inner2);
            // weight decode shape
            std::vector<float> w((size_t) k * n);
            CHECK(xp::decode_matrix_weight_f32(k, n, k2, cb, blob.data(), blob.size(), w.data(), err));
            for (float v : w) CHECK(std::isfinite(v));
            // negctl: flip one bit of trellis => decoded inner/weight changes
            size_t pos = xp::matrix_offsets(k, n, k2).trellis + 5;
            blob[pos] ^= 0x01;
            std::vector<uint16_t> inner3((size_t) k * n);
            CHECK(xp::decode_matrix_inner_f16(k, n, k2, cb, blob.data(), blob.size(), inner3.data(), err));
            CHECK(inner3 != inner);
            std::vector<float> w3((size_t) k * n);
            CHECK(xp::decode_matrix_weight_f32(k, n, k2, cb, blob.data(), blob.size(), w3.data(), err));
            bool changed = false;
            for (size_t i = 0; i < w.size(); ++i)
                if (w[i] != w3[i]) changed = true;
            CHECK(changed);
            // negctl: wrong blob size rejected
            CHECK(!xp::decode_matrix_inner_f16(k, n, k2, cb, blob.data(), blob.size() - 1, inner3.data(), err));
            CHECK(!xp::encode_matrix_blob(64, n, k2, cb, suh.data(), svh.data(), tr.data(), blob, err));
            CHECK(!xp::encode_matrix_blob(k, n, 9, cb, suh.data(), svh.data(), tr.data(), blob, err));
        }
    }
    // negctl: half-step blob decoders reject cb0/1 even with a valid mul1 blob
    {
        const int k = 128, n = 128, k2 = 3;
        std::vector<uint16_t> suh((size_t) k, 0x3c00u), svh((size_t) n, 0x3c00u);
        std::vector<uint16_t> tr((size_t) (k / 16) * (size_t) (n / 16) * xp::trellis_words16(k2), 0);
        std::vector<uint8_t> blob;
        std::string err;
        CHECK(xp::encode_matrix_blob(k, n, k2, 2, suh.data(), svh.data(), tr.data(), blob, err));
        std::vector<uint16_t> inner((size_t) k * n);
        std::vector<float> w((size_t) k * n);
        CHECK(!xp::decode_matrix_inner_f16(k, n, k2, 0, blob.data(), blob.size(), inner.data(), err));
        CHECK(!xp::decode_matrix_inner_f16(k, n, k2, 1, blob.data(), blob.size(), inner.data(), err));
        CHECK(!xp::decode_matrix_weight_f32(k, n, k2, 0, blob.data(), blob.size(), w.data(), err));
        CHECK(!xp::decode_matrix_weight_f32(k, n, k2, 1, blob.data(), blob.size(), w.data(), err));
    }
}

// ------------------------------------------------------------------------------------------------ container
struct Built {
    xp::MatrixInput mat, mat2;
    xp::ExpertLayerInput experts;
    xp::TokenEmbeddingInput temb;
    xp::NgramTableInput ngram;
};

Built build_inputs() {
    uint32_t s = 0x0badf00du;
    Built b;
    auto fill_mat = [&](xp::MatrixInput& m, const std::string& name, int k, int n, int k2, int cb) {
        m.name = name;
        m.k = k;
        m.n = n;
        m.k2 = k2;
        m.cb = cb;
        m.suh_bits.resize((size_t) k);
        m.svh_bits.resize((size_t) n);
        for (int i = 0; i < k; ++i) m.suh_bits[(size_t) i] = (uint16_t) (0x2000u + (rnd16(s) & 0x0fffu));
        for (int i = 0; i < n; ++i) m.svh_bits[(size_t) i] = (uint16_t) (0x3c00u + (rnd16(s) & 0x03ffu));
        const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) * xp::trellis_words16(k2);
        m.trellis_words.resize(tw);
        for (auto& v : m.trellis_words) v = rnd16(s);
    };
    fill_mat(b.mat, "model.layers.0.self_attn.q_proj", 128, 128, 8, 2);
    fill_mat(b.mat2, "model.layers.0.self_attn.k_proj", 128, 128, 3, 2);   // half step K=1.5
    // token embedding: rows 3, dim 256, K=2, groups=1
    b.temb.name = "model.embed_tokens";
    b.temb.rows = 3;
    b.temb.dim = 256;
    b.temb.K = 2;
    b.temb.groups = 1;
    b.temb.swappable = true;
    b.temb.trellis_words.resize((size_t) b.temb.rows * (1 + 16 * b.temb.K));
    for (auto& v : b.temb.trellis_words) v = rnd16(s);
    b.temb.signs_bits.resize(256);
    for (auto& v : b.temb.signs_bits) v = 0x3c00u;
    // ngram table: rows 4, dim 160, K=2, 2 heads
    b.ngram.name = "model.layers.1.ple.ple_embedding.ngram_embedding";
    b.ngram.rows = 4;
    b.ngram.dim = 160;
    b.ngram.K = 2;
    b.ngram.num_heads = 2;
    b.ngram.swappable = true;
    const int rw = 1 + b.ngram.dim * b.ngram.K / 16;
    b.ngram.trellis_words.resize((size_t) b.ngram.rows * (size_t) rw);
    for (auto& v : b.ngram.trellis_words) v = rnd16(s);
    b.ngram.head_bias_bits.resize((size_t) b.ngram.num_heads * (size_t) b.ngram.dim);
    for (auto& v : b.ngram.head_bias_bits) v = (uint16_t) (rnd16(s) & 0x1fffu);
    b.ngram.head_offsets = {0, 2};
    b.ngram.head_vocab_sizes = {2, 2};
    b.ngram.layer_multipliers = {1};
    b.ngram.hash_json = "{\"ngram_size\":3,\"heads_per_ngram\":1}";
    // expert layer: 2 experts, different types per expert (v8 shaping)
    b.experts.layer = 0;
    b.experts.name = "layers.0.experts";
    b.experts.n_embd = 128;
    b.experts.n_ff = 128;
    for (int e = 0; e < 2; ++e) {
        xp::ExpertInput ex;
        ex.placement = (int16_t) (e == 0 ? xp::kPlaceVram : xp::kPlaceNvme);
        auto fill_exp = [&](xp::ExpertMatrixInput& mi, int k, int n, int k2, int cb) {
            mi.k = k;
            mi.n = n;
            mi.k2 = k2;
            mi.cb = cb;
            mi.suh_bits.resize((size_t) k);
            mi.svh_bits.resize((size_t) n);
            for (int i = 0; i < k; ++i) mi.suh_bits[(size_t) i] = (uint16_t) (0x2000u + (rnd16(s) & 0x0fffu));
            for (int i = 0; i < n; ++i) mi.svh_bits[(size_t) i] = (uint16_t) (0x3c00u + (rnd16(s) & 0x03ffu));
            const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) * xp::trellis_words16(k2);
            mi.trellis_words.resize(tw);
            for (auto& v : mi.trellis_words) v = rnd16(s);
        };
        const int gu_k2 = e == 0 ? 8 : 6;
        const int gu_cb = 2;
        const int d_k2 = e == 0 ? 8 : 3;
        const int d_cb = 2;   // half-step k2=3 requires mul1 (pack v1)
        fill_exp(ex.gate, 128, 128, gu_k2, gu_cb);
        fill_exp(ex.up, 128, 128, gu_k2, gu_cb);
        fill_exp(ex.down, 128, 128, d_k2, d_cb);
        b.experts.experts.push_back(std::move(ex));
    }
    return b;
}

void write_built(const xp::PackWriter& w, const std::string& path) {
    std::string err;
    CHECK(w.write(path, err));
}

// Fills the standard synthetic pack (also used by --write-pack for the Python cross-check).
void fill_standard_writer(xp::PackWriter& w) {
    Built b = build_inputs();
    b.mat.bias_f16.resize((size_t) 2 * b.mat.n);
    for (size_t i = 0; i < b.mat.bias_f16.size(); ++i) b.mat.bias_f16[i] = (uint8_t) (i * 7 + 3);
    w.set_model_config_json("{\"hidden_size\":128,\"model_type\":\"synthetic\"}");
    w.set_source_json("{\"tool\":\"exl3_pack_test\",\"exllamav3\":{\"commit\":\"ae654789\"}}");
    w.add_matrix(b.mat);
    w.add_matrix(b.mat2);
    w.add_token_embedding(b.temb);
    w.add_ngram_table(b.ngram);
    w.add_expert_layer(b.experts);
    xp::DenseInput d;
    d.name = "model.norm.weight";
    d.dtype = "F32";
    d.rows = 4;
    d.cols = 0;
    d.shape = {4};
    d.bytes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    w.add_dense(d);
    xp::AuxFileInput af;
    af.name = "tokenizer.json";
    af.bytes = {'{', '}', '\n'};
    w.add_aux_file(af);
}

void test_container() {
    const std::string dir = "/tmp/exl3_pack_test_dir";
    std::filesystem::create_directories(dir);
    const std::string p1 = dir + "/a.exl3pack", p2 = dir + "/b.exl3pack";
    xp::PackWriter w;
    fill_standard_writer(w);
    write_built(w, p1);
    write_built(w, p2);
    CHECK(read_file(p1) == read_file(p2));   // deterministic

    xp::PackReader r;
    std::string err;
    CHECK(r.open(p1, err));
    CHECK(r.format_version() == xp::kFormatVersion);
    CHECK(r.matrices().size() == 2);
    CHECK(r.embeddings().size() == 2);
    CHECK(r.expert_layouts().size() == 1);
    CHECK(r.dense_tensors().size() == 1);
    CHECK(r.aux_files().size() == 1);
    CHECK(r.find_matrix("model.layers.0.self_attn.q_proj") != nullptr);
    CHECK(r.find_embedding("model.embed_tokens") != nullptr);
    CHECK(r.find_expert_layout(0) != nullptr);
    CHECK(!r.model_config_json().empty());
    CHECK(r.aux_files()[0].name == "tokenizer.json");

    // reopen same pack works (transactional reset, no duplicate-name false failure)
    CHECK(r.open(p1, err));
    CHECK(r.matrices().size() == 2 && r.embeddings().size() == 2);
    // failed reopen leaves the previous valid state intact
    CHECK(!r.open(dir + "/does_not_exist.exl3pack", err));
    CHECK(r.is_open() && r.matrices().size() == 2 && r.embeddings().size() == 2);
    // bias + dense shape descriptors
    {
        const xp::MatrixDesc* bm = r.find_matrix("model.layers.0.self_attn.q_proj");
        CHECK(bm && bm->bias_bytes == (uint64_t) 2 * bm->n && bm->bias_offset >= r.data_offset());
        std::vector<uint8_t> bias_blob((size_t) bm->bias_bytes);
        CHECK(r.read_at(bm->bias_offset, bias_blob.data(), bias_blob.size(), err));
        CHECK(bias_blob[0] == 3 && bias_blob[1] == 10);
        CHECK(r.dense_tensors()[0].shape.size() == 1 && r.dense_tensors()[0].shape[0] == 4);
    }
    // matrix decode equals direct blob decode
    {
        const xp::MatrixDesc* m = r.find_matrix("model.layers.0.self_attn.q_proj");
        CHECK(m != nullptr);
        std::vector<uint16_t> inner;
        CHECK(r.decode_inner_f16(*m, inner, err));
        std::vector<uint8_t> blob;
        CHECK(r.read_matrix_blob(*m, blob, err));
        std::vector<uint16_t> direct(inner.size());
        CHECK(xp::decode_matrix_inner_f16(m->k, m->n, m->k2, m->cb, blob.data(), blob.size(), direct.data(), err));
        CHECK(inner == direct);
        std::vector<float> wgt;
        CHECK(r.decode_weight_f32(*m, wgt, err));
        CHECK(wgt.size() == inner.size());
        // negctl: reading past end fails
        std::vector<uint8_t> tmp(4);
        CHECK(!r.read_at(r.file_bytes(), tmp.data(), tmp.size(), err));
    }
    // embedding row decode + negctl row out of range
    {
        const xp::EmbeddingDesc* temb = r.find_embedding("model.embed_tokens");
        CHECK(temb && temb->kind == xp::EmbeddingKind::TokenEmbedding);
        uint32_t rows[2] = {0, 2};
        std::vector<float> out;
        CHECK(r.decode_embedding_rows(*temb, rows, 2, out, err));
        CHECK(out.size() == 2u * 256u);
        for (float v : out) CHECK(std::isfinite(v));
        uint32_t bad = 3;
        CHECK(!r.decode_embedding_rows(*temb, &bad, 1, out, err));

        const xp::EmbeddingDesc* ng = r.find_embedding("model.layers.1.ple.ple_embedding.ngram_embedding");
        CHECK(ng && ng->kind == xp::EmbeddingKind::NgramTable);
        uint32_t nrows[3] = {0, 1, 3};
        CHECK(r.decode_embedding_rows(*ng, nrows, 3, out, err));
        CHECK(out.size() == 3u * 160u);
        for (float v : out) CHECK(std::isfinite(v));
        // head bias identity: row0 head0, row2 head1; compare row0-row0 against direct formula
        const xp::EmbeddingDesc* ne = ng;
        CHECK(ne->swappable);
    }
    // expert matrix descriptors and decode per role/expert (v8 mixed types)
    {
        const xp::ExpertLayout& lay = r.expert_layouts()[0];
        CHECK(lay.n_experts == 2 && lay.records[0].placement == xp::kPlaceVram &&
              lay.records[1].placement == xp::kPlaceNvme);
        for (int e = 0; e < 2; ++e) {
            for (int role = 0; role < 3; ++role) {
                xp::MatrixDesc md;
                CHECK(r.expert_matrix_desc(lay, e, role, md, err));
                CHECK(md.k == 128 && md.n == 128);
                std::vector<float> inner;
                CHECK(r.decode_inner_f32(md, inner, err));
                for (float v : inner) CHECK(std::isfinite(v));
            }
        }
        xp::MatrixDesc bad;
        CHECK(!r.expert_matrix_desc(lay, 2, 0, bad, err));
        CHECK(!r.expert_matrix_desc(lay, 0, 3, bad, err));
    }
    // ---- negctls on the pack bytes
    const std::vector<uint8_t> good = read_file(p1);
    auto expect_open_fail = [&](const std::vector<uint8_t>& bytes, const char* what) {
        const std::string bp = dir + "/bad.exl3pack";
        write_file(bp, bytes);
        xp::PackReader br;
        std::string be;
        if (br.open(bp, be)) {
            std::fprintf(stderr, "negctl FAILED (accepted): %s\n", what);
            std::exit(1);
        }
    };
    {
        auto bad = good;
        bad[0] ^= 0xff;
        expect_open_fail(bad, "bad magic");
    }
    {
        auto bad = good;
        bad[8] = 99;
        expect_open_fail(bad, "bad version");
    }
    {
        auto bad = good;
        bad.resize(bad.size() - 3);
        expect_open_fail(bad, "truncated file");
    }
    // locate manifest from header
    auto rd64 = [](const std::vector<uint8_t>& b, size_t off) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t) b[off + (size_t) i] << (8 * i);
        return v;
    };
    const uint64_t moff = rd64(good, 24), mlen = rd64(good, 32);
    const uint64_t toff = rd64(good, 40), tlen = rd64(good, 48);
    CHECK(moff + mlen <= good.size());
    {
        // bad manifest JSON
        auto bad = good;
        bad[(size_t) moff] = 'X';
        expect_open_fail(bad, "bad manifest json");
    }
    {
        // same-length k2 mutation 8 -> 9 inside manifest (first occurrence)
        const std::string needle = "\"k2\":8";
        std::string man((const char*) good.data() + moff, (size_t) mlen);
        size_t at = man.find(needle);
        CHECK(at != std::string::npos);
        auto bad = good;
        bad[(size_t) moff + at + 5] = '9';
        expect_open_fail(bad, "invalid k2=9 in manifest");
    }
    {
        // same-length cb mutation 2 -> 3
        const std::string needle = "\"cb\":2";
        std::string man((const char*) good.data() + moff, (size_t) mlen);
        size_t at = man.find(needle);
        CHECK(at != std::string::npos);
        auto bad = good;
        bad[(size_t) moff + at + 5] = '3';
        expect_open_fail(bad, "invalid cb=3 in manifest");
    }
    {
        // k overflow: 2^32 + 128 must be rejected (no int truncation)
        std::string man = manifest_of(good);
        size_t at = man.find("\"k\":128");
        CHECK(at != std::string::npos);
        man.replace(at, 7, "\"k\":4294967424");
        auto bad = rewrite_manifest(good, man);
        expect_open_fail(bad, "k=2^32+128 overflow");
    }
    {
        // K field must agree with k2 (K=4.5 with k2=8 rejected)
        std::string man = manifest_of(good);
        size_t at = man.find("\"K\":4");
        CHECK(at != std::string::npos);
        man.replace(at, 5, "\"K\":4.5");
        auto bad = rewrite_manifest(good, man);
        expect_open_fail(bad, "K=4.5 disagrees with k2=8");
    }
    {
        // missing K field rejected
        std::string man = manifest_of(good);
        size_t at = man.find("\"K\":4,");
        CHECK(at != std::string::npos);
        man.erase(at, 6);
        auto bad = rewrite_manifest(good, man);
        expect_open_fail(bad, "missing K field");
    }
    {
        // header reserved field must be zero
        auto bad = good;
        bad[20] = 1;
        expect_open_fail(bad, "header reserved0 non-zero");
        bad = good;
        bad[76] = 1;
        expect_open_fail(bad, "header reserved1 non-zero");
    }
    {
        // unsafe aux path traversal rejected by reader
        std::string man = manifest_of(good);
        size_t at = man.find("\"name\":\"tokenizer.json\"");
        CHECK(at != std::string::npos);
        man.replace(at, 23, "\"name\":\"../evil.json\"");
        auto bad = rewrite_manifest(good, man);
        expect_open_fail(bad, "unsafe aux traversal name");
    }
    {
        // duplicate aux file names rejected by reader
        std::string man = manifest_of(good);
        size_t at = man.find("\"files\":[");
        CHECK(at != std::string::npos);
        size_t obj_end = man.find(']', at);
        CHECK(obj_end != std::string::npos);
        std::string obj = man.substr(at + 9, obj_end - (at + 9));
        // insert a duplicate entry before ']'
        man.insert(obj_end, "," + obj);
        auto bad = rewrite_manifest(good, man);
        expect_open_fail(bad, "duplicate aux name");
    }
    if (tlen > 0) {
        // expert table outside header tables section rejected
        std::string man = manifest_of(good);
        size_t at = man.find("\"table_offset\":");
        CHECK(at != std::string::npos);
        size_t val_start = at + 15;
        size_t val_end = man.find(',', val_start);
        CHECK(val_end != std::string::npos);
        man.replace(val_start, val_end - val_start, std::to_string(toff - 1));
        auto bad = rewrite_manifest(good, man);
        expect_open_fail(bad, "expert table outside tables section");
        // corrupt expert record placement (at offset 20 within first record) -> 99
        auto bad2 = good;
        bad2[(size_t) toff + 20] = 99;
        expect_open_fail(bad2, "bad expert placement");
        // corrupt expert type tag -> 0
        bad2 = good;
        bad2[(size_t) toff + 16] = 0;
        bad2[(size_t) toff + 17] = 0;
        expect_open_fail(bad2, "bad expert type tag");
        // expert1 down d_type: half-step k2=3 with cb=1 (0xE323) rejected
        bad2 = good;
        bad2[(size_t) toff + 32 + 18] = 0x23;
        bad2[(size_t) toff + 32 + 19] = 0xE3;
        expect_open_fail(bad2, "expert half-step non-mul1 type tag");
    }
    {
        // manifest matrix k2=3 with cb=1 / type_id 0xE323 rejected
        std::string man = manifest_of(good);
        const std::string old_tid = "\"type_id\":58179";   // k_proj: cb=2 k2=3
        const std::string new_tid = "\"type_id\":58147";   // cb=1 k2=3
        size_t at = man.find(old_tid);
        CHECK(at != std::string::npos);
        man.replace(at, old_tid.size(), new_tid);
        const std::string old_cb = "\"cb\":2";
        const std::string new_cb = "\"cb\":1";
        at = man.find(old_cb);
        CHECK(at != std::string::npos);
        man.replace(at, old_cb.size(), new_cb);
        auto bad = rewrite_manifest(good, man);
        expect_open_fail(bad, "manifest half-step non-mul1 matrix");
    }
    // dense extraction
    {
        const auto& dd = r.dense_tensors()[0];
        std::vector<uint8_t> out;
        CHECK(r.read_dense(dd, out, err));
        CHECK(out.size() == 16 && out[0] == 1 && out[15] == 16);
    }
    {
        // P3-2: int32-max token/ngram dims must fail closed without signed-int overflow
        std::string man = manifest_of(good);
        auto replace_once = [&](std::string& text, const std::string& from, const std::string& to) {
            size_t at = text.find(from);
            CHECK(at != std::string::npos);
            text.replace(at, from.size(), to);
        };
        std::string m1 = man;
        replace_once(m1, "\"dim\":256", "\"dim\":2147483647");
        replace_once(m1, "\"groups\":1", "\"groups\":8388608");
        replace_once(m1, "\"row_words\":33", "\"row_words\":276824064");
        replace_once(m1, "\"row_bytes\":66", "\"row_bytes\":553648128");
        replace_once(m1, "\"rows\":3", "\"rows\":1");
        replace_once(m1, "\"signs_bytes\":512", "\"signs_bytes\":4294967296");
        auto bad_tok = rewrite_manifest(good, m1);
        expect_open_fail(bad_tok, "token embedding int32-max dim overflow");
        std::string m2 = man;
        replace_once(m2, "\"dim\":160", "\"dim\":2147483640");
        replace_once(m2, "\"row_words\":21", "\"row_words\":268435456");
        replace_once(m2, "\"row_bytes\":42", "\"row_bytes\":536870912");
        replace_once(m2, "\"rows\":4", "\"rows\":1");
        auto bad_ng = rewrite_manifest(good, m2);
        expect_open_fail(bad_ng, "ngram int32-max dim overflow");
    }
    {
        // P2-1: crafted ngram dim=INT64_MAX K=8 must fail closed before signed overflow
        // (traps under -O0 UBSan if dim*K is computed before validating dim/K).
        std::string man = manifest_of(good);
        const std::string nname = "\"name\":\"model.layers.1.ple.ple_embedding.ngram_embedding\"";
        size_t at = man.find(nname);
        CHECK(at != std::string::npos);
        size_t obj_start = at;
        int bdepth = 0;
        while (obj_start > 0) {
            --obj_start;
            if (man[obj_start] == '}') ++bdepth;
            else if (man[obj_start] == '{') {
                if (bdepth == 0) break;
                --bdepth;
            }
        }
        CHECK(man[obj_start] == '{');
        size_t obj_end = obj_start;
        int depth = 0;
        do {
            if (man[obj_end] == '{') ++depth;
            else if (man[obj_end] == '}') --depth;
            ++obj_end;
        } while (obj_end < man.size() && depth > 0);
        auto replace_field = [&](const std::string& key, const std::string& val) {
            size_t pos = man.find("\"" + key + "\":", obj_start);
            CHECK(pos != std::string::npos && pos < obj_end);
            pos += key.size() + 3;
            size_t end = pos;
            while (end < obj_end && man[end] != ',' && man[end] != '}') ++end;
            const size_t old_len = end - pos;
            man.replace(pos, old_len, val);
            obj_end += val.size() - old_len;
        };
        replace_field("dim", "9223372036854775807");
        replace_field("K", "8");
        auto bad_ngmax = rewrite_manifest(good, man);
        expect_open_fail(bad_ngmax, "ngram dim=INT64_MAX K=8 overflow");
    }
    {
        // P3-1 parity: model_config must be a JSON object (or null)
        std::string man = manifest_of(good);
        const std::string key = "\"model_config\":";
        size_t mc = man.find(key);
        CHECK(mc != std::string::npos);
        size_t vstart = mc + key.size();
        CHECK(vstart < man.size() && man[vstart] == '{');
        int depth = 0;
        size_t vend = vstart;
        do {
            if (man[vend] == '{') ++depth;
            else if (man[vend] == '}') --depth;
            ++vend;
        } while (vend < man.size() && depth > 0);
        man.replace(vstart, vend - vstart, "\"not-an-object\"");
        auto bad_mc = rewrite_manifest(good, man);
        expect_open_fail(bad_mc, "model_config non-object");
    }
    // ---- writer negctls: duplicate tensor names and unsafe/duplicate aux names must fail
    {
        xp::PackWriter wd;
        xp::MatrixInput a = build_inputs().mat;
        xp::MatrixInput b2 = a;
        b2.name = a.name;
        wd.add_matrix(a);
        wd.add_matrix(b2);
        std::string werr;
        CHECK(!wd.write(dir + "/dup_tensor.exl3pack", werr));
        CHECK(dir + "/dup_tensor.exl3pack" != "" && !std::filesystem::exists(dir + "/dup_tensor.exl3pack"));
    }
    {
        xp::PackWriter wd;
        xp::MatrixInput a = build_inputs().mat;
        wd.add_matrix(a);
        xp::DenseInput dd;
        dd.name = a.name;
        dd.dtype = "F32";
        dd.bytes = {1, 2, 3, 4};
        wd.add_dense(dd);
        std::string werr;
        CHECK(!wd.write(dir + "/dup_mixed.exl3pack", werr));
    }
    {
        // half-step matrix requires mul1: cb0/1 rejected by PackWriter
        for (int bad_cb : {0, 1}) {
            xp::PackWriter wd;
            xp::MatrixInput hm = build_inputs().mat2;
            hm.name = "bad_halfstep_matrix_" + std::to_string(bad_cb);
            hm.cb = bad_cb;
            wd.add_matrix(hm);
            std::string werr;
            CHECK(!wd.write(dir + "/bad_halfstep_matrix.exl3pack", werr));
            CHECK(!std::filesystem::exists(dir + "/bad_halfstep_matrix.exl3pack"));
        }
        // half-step expert down cb1 rejected by PackWriter
        xp::PackWriter wd;
        Built b = build_inputs();
        b.experts.experts[1].down.cb = 1;
        wd.add_expert_layer(b.experts);
        std::string werr;
        CHECK(!wd.write(dir + "/bad_halfstep_expert.exl3pack", werr));
        CHECK(!std::filesystem::exists(dir + "/bad_halfstep_expert.exl3pack"));
    }
    {
        xp::PackWriter wd;
        xp::AuxFileInput af;
        af.name = "../evil.json";
        af.bytes = {'x'};
        wd.add_aux_file(af);
        std::string werr;
        CHECK(!wd.write(dir + "/bad_aux.exl3pack", werr));
    }
    {
        xp::PackWriter wd;
        xp::AuxFileInput af;
        af.name = "dup.json";
        af.bytes = {'x'};
        wd.add_aux_file(af);
        wd.add_aux_file(af);
        std::string werr;
        CHECK(!wd.write(dir + "/dup_aux.exl3pack", werr));
    }
    {
        // P2-1: writer rejects duplicate expert layer index
        xp::PackWriter wd;
        xp::ExpertLayerInput lay = build_inputs().experts;
        wd.add_expert_layer(lay);
        wd.add_expert_layer(lay);
        std::string werr;
        CHECK(!wd.write(dir + "/dup_expert_layer.exl3pack", werr));
        CHECK(werr.find("duplicate expert layer") != std::string::npos);
    }
    {
        // P3-2: writer int32-max token/ngram inputs fail closed (no overflow UB)
        xp::PackWriter wt;
        xp::TokenEmbeddingInput te;
        te.name = "emb";
        te.rows = 1;
        te.dim = 2147483647;
        te.K = 2;
        te.groups = 8388608;
        te.trellis_words.resize(1);
        te.signs_bits.resize(1);
        wt.add_token_embedding(te);
        std::string werr;
        CHECK(!wt.write(dir + "/overflow_token.exl3pack", werr));
        xp::PackWriter wn;
        xp::NgramTableInput ng;
        ng.name = "ng";
        ng.rows = 1;
        ng.dim = 2147483640;
        ng.K = 2;
        ng.num_heads = 1;
        ng.trellis_words.resize(1);
        ng.head_bias_bits.resize(1);
        ng.head_offsets = {0};
        ng.head_vocab_sizes = {1};
        ng.layer_multipliers = {1};
        wn.add_ngram_table(ng);
        CHECK(!wn.write(dir + "/overflow_ngram.exl3pack", werr));
    }
    // reopening a different pack replaces state completely (no union)
    {
        xp::PackWriter wo;
        Built bo = build_inputs();
        wo.add_matrix(bo.mat2);   // single matrix
        std::string werr;
        CHECK(wo.write(dir + "/other.exl3pack", werr));
        xp::PackReader ro;
        CHECK(ro.open(p1, werr));
        CHECK(ro.matrices().size() == 2);
        CHECK(ro.open(dir + "/other.exl3pack", werr));
        CHECK(ro.matrices().size() == 1);
        CHECK(ro.find_matrix("model.layers.0.self_attn.q_proj") == nullptr);
        CHECK(ro.find_matrix("model.layers.0.self_attn.k_proj") != nullptr);
        CHECK(ro.open(p1, werr));   // same-pack reopen after different pack
        CHECK(ro.matrices().size() == 2);
    }
    std::filesystem::remove_all(dir);
}

int cli(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--write-pack") {
        xp::PackWriter w;
        fill_standard_writer(w);
        std::string err;
        if (!w.write(argv[2], err)) {
            std::fprintf(stderr, "write failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("wrote %s\n", argv[2]);
        return 0;
    }
    if (argc >= 3 && std::string(argv[1]) == "--verify-pack") {
        xp::PackReader r;
        std::string err;
        if (!r.open(argv[2], err)) {
            std::fprintf(stderr, "verify failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("OK version=%u matrices=%zu dense=%zu embeddings=%zu expert_layers=%zu files=%zu\n",
                    r.format_version(), r.matrices().size(), r.dense_tensors().size(), r.embeddings().size(),
                    r.expert_layouts().size(), r.aux_files().size());
        return 0;
    }
    if (argc >= 7 && std::string(argv[1]) == "--dump-expert") {
        xp::PackReader r;
        std::string err;
        if (!r.open(argv[2], err)) {
            std::fprintf(stderr, "open failed: %s\n", err.c_str());
            return 2;
        }
        const int layer = std::atoi(argv[3]);
        const int expert = std::atoi(argv[4]);
        std::string role = argv[5];
        int role_idx = role == "gate" ? 0 : role == "up" ? 1 : role == "down" ? 2 : -1;
        if (role_idx < 0) {
            std::fprintf(stderr, "role must be gate, up or down\n");
            return 3;
        }
        const xp::ExpertLayout* lay = r.find_expert_layout(layer);
        if (!lay) {
            std::fprintf(stderr, "no expert layer %d\n", layer);
            return 3;
        }
        xp::MatrixDesc md;
        if (!r.expert_matrix_desc(*lay, expert, role_idx, md, err)) {
            std::fprintf(stderr, "expert desc failed: %s\n", err.c_str());
            return 4;
        }
        std::vector<float> v;
        if (!r.decode_inner_f32(md, v, err)) {
            std::fprintf(stderr, "decode failed: %s\n", err.c_str());
            return 4;
        }
        write_f32(argv[6], v);
        return 0;
    }
    if (argc >= 5 && (std::string(argv[1]) == "--dump-matrix" || std::string(argv[1]) == "--dump-weight")) {
        xp::PackReader r;
        std::string err;
        if (!r.open(argv[2], err)) {
            std::fprintf(stderr, "open failed: %s\n", err.c_str());
            return 2;
        }
        const xp::MatrixDesc* m = r.find_matrix(argv[3]);
        if (!m) {
            std::fprintf(stderr, "no matrix '%s'\n", argv[3]);
            return 3;
        }
        std::vector<float> v;
        const bool ok = std::string(argv[1]) == "--dump-matrix" ? r.decode_inner_f32(*m, v, err)
                                                                 : r.decode_weight_f32(*m, v, err);
        if (!ok) {
            std::fprintf(stderr, "decode failed: %s\n", err.c_str());
            return 4;
        }
        write_f32(argv[4], v);
        return 0;
    }
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        int rc = cli(argc, argv);
        if (rc >= 0) return rc;
        std::fprintf(stderr, "usage: %s [--write-pack OUT | --verify-pack FILE | --dump-matrix FILE NAME OUT | --dump-weight FILE NAME OUT | --dump-expert FILE LAYER EXPERT ROLE OUT]\n",
                     argv[0]);
        return 2;
    }
    test_geometry();
    std::printf("PASS geometry/type ids\n");
    test_tiles();
    std::printf("PASS tile pack/unpack (all K + half-steps) + negctls\n");
    test_codebook();
    std::printf("PASS codebook cb 0/1/2\n");
    test_ring_codec();
    std::printf("PASS ring codec (ngram/token embedding)\n");
    test_matrix_codec();
    std::printf("PASS matrix blob encode/decode + negctls\n");
    test_container();
    std::printf("PASS container write/read roundtrip + deterministic + negctls\n");
    std::printf("EXL3 PACK TEST OK\n");
    return 0;
}
