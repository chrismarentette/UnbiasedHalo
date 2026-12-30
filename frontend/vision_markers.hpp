// UnbiasedStrata: the vision marker policy for a model architecture (no llama.cpp, no model).
//
// The front end puts one placeholder token in a prompt for each row of a picture, and sends GENI with that token's
// id as image_pad.  Families differ:
//
//   Qwen (default)   <|image_pad|>                        template already writes the tokens around it
//   Inkling 2        <|unused_200054|>                    its template writes <|content_image|> around it
//   Gemma 4          <|image|> for the rows,             llama.cpp's mtmd (gemma4v) wraps the rows of each
//                    wrapped by <|image> ... <image|>    picture in its boundary tokens; the chat template
//                                                        only writes one marker per image
//
// Gemma 4's template has an `image` branch that emits <|image|> (and quotes around it), but the server hands chat
// templates a media_marker content part, collapsed to text by llama.cpp's common chat layer.  The rewrite below lets
// that part survive if a template preserves typed parts (the Inkling hook's counterpart): the marker text passes
// through to mtmd, which turns it into its own boundary tokens around the rows, so we never add a second marker.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata_frontend {

struct VisionMarkers {
    std::string_view pad;    // token standing for each row in the GENI ids
    std::string_view before; // token before the rows, empty when the architecture has none
    std::string_view after;  // token after the rows, empty when the architecture has none
};

inline VisionMarkers vision_markers_for_arch(std::string_view arch) {
    if (arch == "gemma4") {
        return { "<|image|>", "<|image>", "<image|>" };
    }
    if (arch == "inkling2" || arch == "inkling2_loop") {
        return { "<|unused_200054|>", {}, {} };
    }
    if (arch == "deepseek41") {
        return { "<｜deepseek_image｜>", {}, {} };
    }
    return { "<|image_pad|>", {}, {} };
}

// Put one picture's `row_count` placeholder ids at the end of `ids`, wrapped by the architecture's boundary
// tokens when it has them.  `next_is_after` says the caller will emit the after-token next (mtmd already did), so
// the boundary is not doubled; a previous before-token in `ids` is likewise not doubled.  Returns how many ids
// were appended.
inline std::size_t append_picture_rows(std::vector<int32_t> & ids, int32_t pad_id, int32_t row_count,
                                       int32_t before_id, int32_t after_id, bool next_is_after) {
    const std::size_t start = ids.size();
    if (before_id >= 0 && (ids.empty() || ids.back() != before_id)) {
        ids.push_back(before_id);
    }
    if (row_count > 0) {
        ids.insert(ids.end(), static_cast<std::size_t>(row_count), pad_id);
    }
    if (after_id >= 0 && !next_is_after) {
        ids.push_back(after_id);
    }
    return ids.size() - start;
}

inline void vision_replace_all(std::string & s, std::string_view from, std::string_view to) {
    if (from.empty()) {
        return;
    }
    std::size_t pos = 0;
    while ((pos = s.find(from.data(), pos, from.size())) != std::string::npos) {
        s.replace(pos, from.size(), to.data(), to.size());
        pos += to.size();
    }
}

// Gemma 4 chat template hook: keep the media marker in its image branch and hand it through to mtmd.
inline void gemma4_chat_template_rewrite(std::string & tmpl) {
    if (tmpl.find("item['type'] == 'image'") == std::string::npos) {
        return;
    }
    vision_replace_all(tmpl, "item['type'] == 'image'", "item['type'] in ('image', 'media_marker')");
    vision_replace_all(tmpl, "{{- '\\n\\n<|image|>\\n\\n' -}}",
        "{{- (item['text'] if item['type'] == 'media_marker' else '\\n\\n<|image|>\\n\\n') -}}");
    vision_replace_all(tmpl, "{{- '<|image|>' -}}",
        "{{- (item['text'] if item['type'] == 'media_marker' else '<|image|>') -}}");
}

// DeepSeek-V4.1 chat template hook: the server turns an image content part into a media_marker part whose text is the
// opaque request marker; the template must emit that text once (not the literal <｜deepseek_image｜>),
// so mtmd can find the marker and expand it into the picture's token block.
inline void deepseek41_chat_template_rewrite(std::string & tmpl) {
    if (tmpl.find("deepseek_image") == std::string::npos) {
        return;
    }
    vision_replace_all(tmpl, "b.type in [\"image\", \"image_url\"]",
                       "b.type in [\"image\", \"image_url\", \"media_marker\"]");
    vision_replace_all(tmpl, "s.type in [\"image\", \"image_url\"]",
                       "s.type in [\"image\", \"image_url\", \"media_marker\"]");
    vision_replace_all(tmpl, "jt.parts = jt.parts + [IMG]",
                       "jt.parts = jt.parts + [(b.text if b.type == 'media_marker' else IMG)]");
    vision_replace_all(tmpl, "up.parts = up.parts + [IMG]",
                       "up.parts = up.parts + [(b.text if b.type == 'media_marker' else IMG)]");
    vision_replace_all(tmpl, "sub.parts = sub.parts + [IMG]",
                       "sub.parts = sub.parts + [(s.text if s.type == 'media_marker' else IMG)]");
}

} // namespace strata_frontend
