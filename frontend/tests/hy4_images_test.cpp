// Host unit test for frontend/hy4_images.hpp (card 9e9dbd): Hy4 vision argument scan for both GGUF and .strata
// starts, image token text, strict base64/data-URL decoding, and URL-scheme rejection. No model, no GPU, no llama.cpp.
//
//   g++-15 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -I frontend
//       frontend/tests/hy4_images_test.cpp -o /tmp/hy4_images_test && /tmp/hy4_images_test
//
// Planted negative controls (each build MUST fail RED rc=1):
//   -DHY4_IMAGES_NEGCTL_STRATA_TEXT_ONLY  assert the old buggy behavior (.strata pack is not Hy4 at all)
//   -DHY4_IMAGES_NEGCTL_ACCEPT_HTTP       assert the old buggy behavior (http:// URL accepted)
#include "hy4_images.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata_frontend;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static bool allow_all(const std::string &, bool) { return true; }

int main() {
    // 1. Engine-kind + --vision scan: both the .strata pack path and the GGUF/strata-hy4 path.
    {
        const std::vector<std::string> vision_args = {"--ctx", "4096", "--vision", "/models/Hy4-Flash-Vision.strata"};
        // .strata pack, documented docs/HY4.md invocation
#ifdef HY4_IMAGES_NEGCTL_STRATA_TEXT_ONLY
        CHECK(!hy4_engine_is_hy4("/opt/bin/strata-hy4", "/models/hy4/Hy4-Flash-SQ-64.strata"));
#else
        CHECK(hy4_engine_is_hy4("/opt/bin/strata-hy4", "/models/hy4/Hy4-Flash-SQ-64.strata"));
        CHECK(hy4_engine_is_hy4("/opt/bin/other-name", "/models/hy4/Hy4-Flash-SQ-64.strata"));
#endif
        CHECK(hy4_vision_requested(vision_args));
        // GGUF / native checkpoint with the strata-hy4 executable
        CHECK(hy4_engine_is_hy4("/opt/bin/strata-hy4", "/models/hy4/Hy4-Flash.gguf"));
        CHECK(hy4_vision_requested(vision_args));
        // no --vision or a bare --vision (no FILE) stays text-only
        CHECK(!hy4_vision_requested({"--ctx", "4096"}));
        CHECK(!hy4_vision_requested({"--vision"}));
        CHECK(!hy4_vision_requested({"--vision", "--ctx", "4096"}));
        CHECK(!hy4_engine_is_hy4("/opt/bin/unbiased-strata", "/models/Hy4-Flash.gguf"));
    }

    // 2. image token text matches the three Hy4 template tokens
    {
        const std::string t = hy4_image_tokens_text();
        CHECK(t.find("start:opensource") != std::string::npos);
        CHECK(t.find("pad:opensource") != std::string::npos);
        CHECK(t.find("end:opensource") != std::string::npos);
        CHECK(t.find("<") == 0);
    }

    // 3. strict base64
    {
        std::vector<uint8_t> out;
        std::string err;
        CHECK(hy4_base64_decode("aGVsbG8=", out, err));
        CHECK((out == std::vector<uint8_t>{'h', 'e', 'l', 'l', 'o'}));
        CHECK(hy4_base64_decode("iVBORw0KGgo=", out, err));
        CHECK(!out.empty());
        CHECK(!hy4_base64_decode("not*base64", out, err));
        CHECK(!hy4_base64_decode("abc", out, err));          // length % 4
        CHECK(!hy4_base64_decode("ab=c", out, err));         // misplaced padding
        CHECK(!hy4_base64_decode("aGVsbG8=AAAA", out, err)); // padding before end
        CHECK(!hy4_base64_decode("", out, err));
        CHECK(err.find("base64") != std::string::npos);
    }

    // 4. URL decoding: data:image, bare base64 accepted; bad MIME, missing base64, http(s), malformed rejected.
    {
        std::vector<uint8_t> out;
        std::string err;
        CHECK(hy4_decode_image_url("data:image/png;base64,aGVsbG8=", "", out, err, allow_all));
        CHECK((out == std::vector<uint8_t>{'h', 'e', 'l', 'l', 'o'}));
        CHECK(hy4_decode_image_url("aGVsbG8=", "", out, err, allow_all));
        CHECK((out == std::vector<uint8_t>{'h', 'e', 'l', 'l', 'o'}));
        // non-image MIME rejected
        CHECK(!hy4_decode_image_url("data:text/plain;base64,aGVsbG8=", "", out, err, allow_all));
        CHECK(err.find("image/") != std::string::npos);
        // no ;base64 rejected
        CHECK(!hy4_decode_image_url("data:image/png,hello", "", out, err, allow_all));
        CHECK(err.find("base64") != std::string::npos);
        // unsupported schemes rejected instead of falling through to raw base64
#ifdef HY4_IMAGES_NEGCTL_ACCEPT_HTTP
        CHECK(hy4_decode_image_url("http://example.com/a.png", "", out, err, allow_all));
#else
        CHECK(!hy4_decode_image_url("http://example.com/a.png", "", out, err, allow_all));
#endif
        CHECK(err.find("scheme") != std::string::npos);
        CHECK(!hy4_decode_image_url("https://example.com/a.png", "", out, err, allow_all));
        CHECK(err.find("scheme") != std::string::npos);
        // malformed bare base64 rejected (previously truncated into a garbage temp file)
        CHECK(!hy4_decode_image_url("iVBORw0KGgo=<|im_end|>", "", out, err, allow_all));
        CHECK(err.find("base64") != std::string::npos);
        // file:// requires --media-path; empty/nonexistent rejected
        CHECK(!hy4_decode_image_url("file://a.png", "", out, err, allow_all));
        CHECK(err.find("--media-path") != std::string::npos);
    }

    if (failures == 0) {
        std::printf("hy4_images_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "hy4_images_test: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
