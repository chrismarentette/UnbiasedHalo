// UnbiasedStrata: frontend request guards (clean-room MIT).
//
// Header-only and free of llama.cpp (templated over nlohmann/json interface) so
// frontend/tests/frontend_hardening_test.cpp runs without a model.
#pragma once

#include <cstddef>
#include <string>

namespace strata_frontend {

// Returns true when `continue_final_message` is explicitly enabled in `body`.
template <class J>
bool is_continue_final_message_enabled(const J & body) {
    if (!body.is_object() || !body.contains("continue_final_message")) return false;
    const auto & v = body.at("continue_final_message");
    if (v.is_boolean()) return v.template get<bool>();
    if (v.is_string()) {
        const std::string s = v.template get<std::string>();
        return !s.empty() && s != "none" && s != "false";
    }
    return false;
}

// Guard 1: continue_final_message + add_generation_prompt & Qwen4 thinking.
// - If `continue_final_message` is enabled and `add_generation_prompt` was omitted,
//   default `add_generation_prompt` to false so llama.cpp does not reject the request.
// - For Qwen4 thinking models, when continuing an assistant message that has not closed
//   its <think> block (or is empty), avoid forcing reasoning_effort="off" / enable_thinking=false.
template <class J>
void normalize_continue_final_message(J & body, bool is_qwen4_chat) {
    if (!body.is_object()) return;
    if (!is_continue_final_message_enabled(body)) return;
    if (!body.contains("add_generation_prompt")) {
        body["add_generation_prompt"] = false;
    }
    if (!is_qwen4_chat) return;
    if (!body.contains("messages") || !body.at("messages").is_array() || body.at("messages").empty()) return;
    const auto & last = body.at("messages").back();
    if (!last.is_object() || last.value("role", std::string()) != "assistant") return;
    const std::string content = last.contains("content") && last.at("content").is_string()
        ? last.at("content").template get<std::string>() : std::string();
    const bool has_open_think = content.find("<think>") != std::string::npos &&
                                content.find("</think>") == std::string::npos;
    if (content.empty() || has_open_think) {
        if (body.contains("reasoning_effort") && body.at("reasoning_effort").is_string() &&
            body.at("reasoning_effort").template get<std::string>() == "off") {
            body.erase("reasoning_effort");
        }
        if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
            auto & kwargs = body["chat_template_kwargs"];
            if (kwargs.contains("enable_thinking") && kwargs.at("enable_thinking").is_boolean() &&
                !kwargs.at("enable_thinking").template get<bool>()) {
                kwargs.erase("enable_thinking");
            }
            if (kwargs.contains("reasoning_effort") && kwargs.at("reasoning_effort").is_string() &&
                kwargs.at("reasoning_effort").template get<std::string>() == "off") {
                kwargs.erase("reasoning_effort");
            }
        }
    }
}

// Guard 2: assistant prefill trailing-whitespace duplication guard.
// If the rendered prompt for a continued/prefilled assistant turn ends with "\n\n"
// while the assistant message's own content did not end with "\n\n", collapse the
// single duplicated trailing newline.
template <class J>
void dedupe_assistant_prefill_trailing_ws(const J & body, std::string & prompt, bool prefill_assistant = false) {
    if (!body.is_object() || !body.contains("messages") || !body.at("messages").is_array()) return;
    if (body.at("messages").empty()) return;
    const bool prefill = prefill_assistant ||
                         is_continue_final_message_enabled(body) ||
                         (body.contains("add_generation_prompt") &&
                          body.at("add_generation_prompt").is_boolean() &&
                          !body.at("add_generation_prompt").template get<bool>());
    if (!prefill) return;
    const auto & last = body.at("messages").back();
    if (!last.is_object() || last.value("role", std::string()) != "assistant") return;
    if (!last.contains("content") || !last.at("content").is_string()) return;
    const std::string content = last.at("content").template get<std::string>();
    const bool content_has_double_nl = content.size() >= 2 &&
        content[content.size() - 1] == '\n' && content[content.size() - 2] == '\n';
    if (!content_has_double_nl && prompt.size() >= 2 &&
        prompt[prompt.size() - 1] == '\n' && prompt[prompt.size() - 2] == '\n') {
        prompt.pop_back();
    }
}

// Guard 3: normalize max_tokens / max_completion_tokens / n_predict aliases.
// - Drop null alias fields so they do not shadow a valid sibling.
// - Promote max_completion_tokens -> max_tokens when neither max_tokens nor n_predict is set.
// - When both n_predict and max_tokens are present and differ, align max_tokens to n_predict
//   (matching llama.cpp's server-common.cpp precedence).
template <class J>
void normalize_max_tokens_aliases(J & body) {
    if (!body.is_object()) return;
    if (body.contains("max_tokens") && body.at("max_tokens").is_null()) body.erase("max_tokens");
    if (body.contains("n_predict") && body.at("n_predict").is_null()) body.erase("n_predict");
    if (body.contains("max_completion_tokens") && body.at("max_completion_tokens").is_null()) {
        body.erase("max_completion_tokens");
    }
    const bool has_max = body.contains("max_tokens");
    const bool has_np  = body.contains("n_predict");
    if (!has_max && !has_np && body.contains("max_completion_tokens")) {
        body["max_tokens"] = body.at("max_completion_tokens");
    }
    if (body.contains("n_predict") && body.contains("max_tokens") &&
        body.at("n_predict").is_number_integer() && body.at("max_tokens").is_number_integer()) {
        body["max_tokens"] = body.at("n_predict");
    }
}

// Guard 4: nullable tool schema enum guard.
// Recursively walks tool schemas and drops null entries from any JSON-Schema "enum" array
// (erasing "enum" if it becomes empty). Valid non-string entries (int/float/bool) are left
// intact so json-schema-to-grammar GBNF types are preserved. A property literally named
// "enum" inside a "properties" map is never confused with a schema "enum" keyword.
template <class J>
void sanitize_tool_enums(J & node, bool in_properties_map = false) {
    if (node.is_array()) {
        for (auto & item : node) sanitize_tool_enums(item, false);
        return;
    }
    if (!node.is_object()) return;
    if (!in_properties_map && node.contains("enum") && node.at("enum").is_array()) {
        bool has_null = false;
        for (const auto & e : node.at("enum")) {
            if (e.is_null()) { has_null = true; break; }
        }
        if (has_null) {
            J cleaned = J::array();
            for (const auto & e : node.at("enum")) {
                if (!e.is_null()) cleaned.push_back(e);
            }
            if (cleaned.empty()) node.erase("enum");
            else node["enum"] = std::move(cleaned);
        }
    }
    for (auto kv : node.items()) {
        if (!in_properties_map && kv.key() == "enum") continue;
        sanitize_tool_enums(kv.value(), !in_properties_map && kv.key() == "properties");
    }
}

} // namespace strata_frontend
