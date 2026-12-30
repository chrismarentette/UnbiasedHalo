// Pure-host unit test for frontend/vision_markers.hpp (card 816e15, Gemma-4 vision marker parity).
//
// Gemma 4's vocabulary has no <|image_pad|>: its chat template writes <|image|> per image and llama.cpp's mtmd
// (gemma4v) puts <|image> before and <image|> after the picture's rows.  The row placeholder is <|image|>.
//
// Build & run without a model, GPU or llama.cpp:
//   g++-15 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -I frontend
//       frontend/tests/vision_markers_test.cpp -o /tmp/vision_markers_test && /tmp/vision_markers_test
//
// Planted negative controls (each build MUST exit RED rc=1):
//   -DVISION_MARKERS_NEGCTL_BAD_PAD       expects the Qwen pad token for gemma4
//   -DVISION_MARKERS_NEGCTL_DROP_BOUNDARY expects the after-boundary to be dropped
#include "../vision_markers.hpp"

#include <cstdio>
#include <string>
#include <vector>

using strata_frontend::append_picture_rows;
using strata_frontend::gemma4_chat_template_rewrite;
using strata_frontend::vision_markers_for_arch;
using strata_frontend::deepseek41_chat_template_rewrite;

static int g_fails = 0;

#define CHECK(cond, msg)                                                                                       \
    do {                                                                                                       \
        if (!(cond)) {                                                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                             \
            ++g_fails;                                                                                         \
        }                                                                                                      \
    } while (0)

static std::string joined(const std::vector<int32_t> & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    return s;
}

int main() {
    // 1. architecture policy (no new env switches: dispatch only on general.architecture)
    {
        const auto gemma = vision_markers_for_arch("gemma4");
        CHECK(gemma.pad == "<|image|>", "gemma4 row placeholder is <|image|> (258880)");
        CHECK(gemma.before == "<|image>", "gemma4 before-boundary is <|image> (255999)");
        CHECK(gemma.after == "<image|>", "gemma4 after-boundary is <image|> (258882)");
        const auto qwen = vision_markers_for_arch("qwen35moe");
        CHECK(qwen.pad == "<|image_pad|>" && qwen.before.empty() && qwen.after.empty(),
              "qwen keeps <|image_pad|> and adds no boundaries");
        const auto ink = vision_markers_for_arch("inkling2_loop");
        CHECK(ink.pad == "<|unused_200054|>" && ink.before.empty() && ink.after.empty(),
              "inkling keeps <|unused_200054|> and adds no boundaries");
        const auto ds = vision_markers_for_arch("deepseek41");
        CHECK(ds.pad == "<｜deepseek_image｜>" && ds.before.empty() && ds.after.empty(),
              "deepseek41 uses <｜deepseek_image｜> with no boundary tokens");
        const auto other = vision_markers_for_arch("unknown");
        CHECK(other.pad == "<|image_pad|>" && other.before.empty() && other.after.empty(),
              "unknown architectures keep the default <|image_pad|>");
    }

    // 2. Gemma 4 rows are wrapped by the two boundary tokens exactly once
    {
        const int32_t pad = 258880, before = 255999, after = 258882;
        // mtmd inserted neither boundary (fallback): append_picture_rows supplies both
        std::vector<int32_t> ids = {1};
        append_picture_rows(ids, pad, 3, before, after, /*next_is_after=*/false);
        CHECK(joined(ids) == "1,255999,258880,258880,258880,258882",
              "missing boundaries are inserted around the rows");
#ifdef VISION_MARKERS_NEGCTL_DROP_BOUNDARY
        CHECK(ids.size() == 5, "planted negctl: expects the after-boundary to be dropped");
#endif
        // mtmd's normal output: <|image> already emitted, <image|> comes next in the token stream
        std::vector<int32_t> with_mtmd = {1, before};
        append_picture_rows(with_mtmd, pad, 3, before, after, /*next_is_after=*/true);
        with_mtmd.push_back(after); // the text token that followed the chunk
        CHECK(joined(with_mtmd) == "1,255999,258880,258880,258880,258882",
              "mtmd boundaries are not doubled");
        // next token is ordinary text (not <image|>): the after-boundary is added
        std::vector<int32_t> no_after = {1, before};
        append_picture_rows(no_after, pad, 2, before, after, /*next_is_after=*/false);
        CHECK(joined(no_after) == "1,255999,258880,258880,258882",
              "after-boundary added when not already present");
        // Qwen/Inkling: no boundaries
        std::vector<int32_t> q = {7};
        append_picture_rows(q, 248056, 2, -1, -1, false);
        CHECK(joined(q) == "7,248056,248056", "qwen rows have no extra boundary tokens");
    }

    // 3. Gemma 4 chat-template rewrite keeps the opaque media marker in the image branch
    {
        std::string embedded =
            "{%- elif item['type'] == 'image' -%}\n"
            "    {{- '\\n\\n<|image|>\\n\\n' -}}\n"
            "    {%- set ns.prev_message_type = 'image' -%}\n";
        gemma4_chat_template_rewrite(embedded);
        CHECK(embedded.find("item['type'] in ('image', 'media_marker')") != std::string::npos,
              "embedded template image branch accepts media_marker");
        CHECK(embedded.find("item['text'] if item['type'] == 'media_marker' else '\\n\\n<|image|>\\n\\n'") != std::string::npos,
              "embedded template passes the marker through instead of a second <|image|>");
        CHECK(embedded.find("{{- '\\n\\n<|image|>\\n\\n' -}}") == std::string::npos,
              "old literal image branch is replaced");

        std::string upstream =
            "{%- elif item['type'] == 'image' -%}\n"
            "    {{- '<|image|>' -}}\n"
            "    {%- set ns.prev_message_type = 'image' -%}\n";
        gemma4_chat_template_rewrite(upstream);
        CHECK(upstream.find("item['type'] in ('image', 'media_marker')") != std::string::npos &&
              upstream.find("{{- (item['text'] if item['type'] == 'media_marker' else '<|image|>') -}}") != std::string::npos,
              "upstream template image branch is rewritten too");

        std::string other = "{%- if item['type'] == 'text' -%}{{ item['text'] }}{%- endif -%}";
        const std::string before = other;
        gemma4_chat_template_rewrite(other);
        CHECK(other == before, "non-gemma4 template is untouched");
    }

    // 4. DeepSeek-V4.1 template hook: image parts arrive as media_marker, must pass the marker text through.
    {
        std::string tmpl =
            "{%- macro joined_text(blocks) -%}\n"
            "        {%- elif b.type in [\"image\", \"image_url\"] -%}\n"
            "            {%- set jt.parts = jt.parts + [IMG] -%}\n"
            "{%- endmacro -%}\n"
            "            {%- elif b.type in [\"image\", \"image_url\"] -%}\n"
            "                {%- set up.parts = up.parts + [IMG] -%}\n"
            "                        {%- elif s.type in [\"image\", \"image_url\"] -%}{%- set sub.parts = sub.parts + [IMG] -%}\n"
            "{%- set IMG = \"<｜deepseek_image｜>\" -%}\n";
        deepseek41_chat_template_rewrite(tmpl);
        CHECK(tmpl.find("b.type in [\"image\", \"image_url\", \"media_marker\"]") != std::string::npos,
              "deepseek41 rewrite accepts media_marker in b branches");
        CHECK(tmpl.find("s.type in [\"image\", \"image_url\", \"media_marker\"]") != std::string::npos,
              "deepseek41 rewrite accepts media_marker in s branches");
        CHECK(tmpl.find("jt.parts = jt.parts + [(b.text if b.type == 'media_marker' else IMG)]") != std::string::npos &&
              tmpl.find("up.parts = up.parts + [(b.text if b.type == 'media_marker' else IMG)]") != std::string::npos &&
              tmpl.find("sub.parts = sub.parts + [(s.text if s.type == 'media_marker' else IMG)]") != std::string::npos,
              "deepseek41 rewrite passes the media marker text through");
        std::string other = "{%- if part.type == 'text' -%}{{ part.text }}{%- endif -%}";
        const std::string before = other;
        deepseek41_chat_template_rewrite(other);
        CHECK(other == before, "non-deepseek41 template is untouched");
    }

#ifdef VISION_MARKERS_NEGCTL_BAD_PAD
    {
        const auto gemma = vision_markers_for_arch("gemma4");
        CHECK(gemma.pad == "<|image_pad|>", "planted negctl: gemma4 must not use <|image_pad|>");
    }
#endif

    if (g_fails == 0) {
        std::printf("vision_markers_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "vision_markers_test: %d failure(s)\n", g_fails);
    return 1;
}
