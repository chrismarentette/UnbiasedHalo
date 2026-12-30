// Model-vocabulary parity check for the Gemma 4 vision markers (card 816e15).
//
// Loads llama.cpp's vocabulary-only Gemma 4 GGUF (no weights, no GPU) and checks the exact ids the audit recorded:
//   <|image>  = 255999   (mtmd gemma4v begin boundary around the rows)
//   <|image|> = 258880   (the row placeholder / GENI image_pad)
//   <image|>  = 258882   (mtmd gemma4v end boundary)
// and that <|image_pad|>, the Qwen placeholder, is not a single token in this vocabulary.
//
// Build & run:
//   g++-15 -std=c++20 -Wall -Wextra -Werror -I frontend -DSTRATA_GEMMA4_VOCAB_MODEL='"<path>/ggml-vocab-gemma-4.gguf"'
//       frontend/tests/vision_markers_vocab_test.cpp <build>/libllama.a ... -o /tmp/vision_markers_vocab_test
// (CMake wires the libraries and the model path.)
#include "../vision_markers.hpp"

#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, msg)                                                                                       \
    do {                                                                                                       \
        if (!(cond)) {                                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                             \
            ++g_fails;                                                                                         \
        }                                                                                                      \
    } while (0)

static void quiet_log(ggml_log_level, const char *, void *) {}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const char * text) {
    const int32_t len = (int32_t) std::char_traits<char>::length(text);
    int32_t n = llama_tokenize(vocab, text, len, nullptr, 0, false, true);
    if (n < 0) n = -n; // negative return is the required buffer size
    if (n == 0) return {};
    std::vector<llama_token> out((size_t) n);
    const int32_t got = llama_tokenize(vocab, text, len, out.data(), n, false, true);
    if (got < 0) return {};
    out.resize((size_t) got);
    return out;
}

int main() {
#ifndef STRATA_GEMMA4_VOCAB_MODEL
    std::fprintf(stderr, "STRATA_GEMMA4_VOCAB_MODEL not defined\n");
    return 2;
#else
    llama_log_set(quiet_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(STRATA_GEMMA4_VOCAB_MODEL, mp);
    if (model == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", STRATA_GEMMA4_VOCAB_MODEL);
        return 2;
    }
    char arch[64] = {0};
    CHECK(llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) > 0 &&
          std::string(arch) == "gemma4", "vocabulary model architecture is gemma4");
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const auto m = strata_frontend::vision_markers_for_arch(arch);
    CHECK(m.pad == "<|image|>" && m.before == "<|image>" && m.after == "<image|>",
          "gemma4 marker policy selected");
    const auto pad = tokenize(vocab, std::string(m.pad).c_str());
    const auto before = tokenize(vocab, std::string(m.before).c_str());
    const auto after = tokenize(vocab, std::string(m.after).c_str());
    CHECK(pad.size() == 1 && pad[0] == 258880, "<|image|> tokenizes to one id: 258880");
    CHECK(before.size() == 1 && before[0] == 255999, "<|image> tokenizes to one id: 255999");
    CHECK(after.size() == 1 && after[0] == 258882, "<image|> tokenizes to one id: 258882");
    const auto wrong_pad = tokenize(vocab, "<|image_pad|>");
    CHECK(wrong_pad.size() != 1, "<|image_pad|> is not a single token in Gemma 4's vocabulary");

    // A 3-row picture: the id run matches llama.cpp mtmd's <|image> ... <image|> framing with <|image|> rows.
    std::vector<int32_t> ids;
    strata_frontend::append_picture_rows(ids, pad.empty() ? -1 : pad[0], 3,
                                         before.empty() ? -1 : before[0],
                                         after.empty() ? -1 : after[0], /*next_is_after=*/false);
    CHECK(ids.size() == 5 && ids[0] == 255999 && ids[1] == 258880 && ids[2] == 258880 && ids[3] == 258880 &&
          ids[4] == 258882, "3-row Gemma 4 picture ids are <|image> + 3x<|image|> + <image|>");

    // The embedded chat template has the image branch the rewrite hook targets.
    const char * tmpl_cstr = llama_model_chat_template(model, nullptr);
    CHECK(tmpl_cstr != nullptr, "Gemma 4 model carries an embedded chat template");
    if (tmpl_cstr != nullptr) {
        std::string tmpl = tmpl_cstr;
        CHECK(tmpl.find("item['type'] == 'image'") != std::string::npos,
              "embedded Gemma 4 template has the image branch");
        CHECK(tmpl.find("<|image|>") != std::string::npos, "embedded Gemma 4 template writes <|image|>");
        strata_frontend::gemma4_chat_template_rewrite(tmpl);
        CHECK(tmpl.find("item['type'] in ('image', 'media_marker')") != std::string::npos,
              "rewrite accepts media_marker in the embedded template");
        CHECK(tmpl.find("item['text'] if item['type'] == 'media_marker'") != std::string::npos,
              "rewrite passes the marker through in the embedded template's image branch");
    }

    llama_model_free(model);
    if (g_fails == 0) {
        std::printf("vision_markers_vocab_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "vision_markers_vocab_test: %d failure(s)\n", g_fails);
    return 1;
#endif
}
