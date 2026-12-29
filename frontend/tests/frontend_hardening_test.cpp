// UnbiasedStrata: unit tests for frontend/utf16_sanitize.hpp and frontend/request_guards.hpp.
// Build & run without a model or llama.cpp:
//   g++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined
//       -I frontend -I third_party/llama.cpp/vendor
//       frontend/tests/frontend_hardening_test.cpp -o /tmp/frontend_hardening_test && /tmp/frontend_hardening_test
#include "request_guards.hpp"
#include "utf16_sanitize.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <string>

using json = nlohmann::json;

static int failures = 0;

static void check(bool ok, const char * name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++failures;
    }
}

int main() {
    using strata_frontend::dedupe_assistant_prefill_trailing_ws;
    using strata_frontend::normalize_continue_final_message;
    using strata_frontend::normalize_max_tokens_aliases;
    using strata_frontend::sanitize_json_surrogates;
    using strata_frontend::sanitize_tool_enums;
    using strata_frontend::sanitize_utf8;

    // 1. JSON lone UTF-16 surrogate sanitization
    {
        const std::string lone_hi = "{\"text\":\"a\\uD800b\"}";
        const std::string fixed_hi = sanitize_json_surrogates(lone_hi);
        check(fixed_hi == "{\"text\":\"a\\uFFFDb\"}", "lone high surrogate replaced");
        const auto j = json::parse(fixed_hi);
        check(j.at("text").get<std::string>() == "a\xEF\xBF\xBD" "b", "lone high surrogate parses to U+FFFD");

        const std::string lone_lo = "{\"text\":\"x\\uDC00y\"}";
        const std::string fixed_lo = sanitize_json_surrogates(lone_lo);
        check(fixed_lo == "{\"text\":\"x\\uFFFDy\"}", "lone low surrogate replaced");
        check(json::parse(fixed_lo).at("text").get<std::string>() == "x\xEF\xBF\xBD" "y", "lone low surrogate parses to U+FFFD");

        // Valid surrogate pair (U+1F600 grinning face) must be preserved
        const std::string pair = "{\"text\":\"\\uD83D\\uDE00\"}";
        check(sanitize_json_surrogates(pair) == pair, "valid surrogate pair preserved");
        check(json::parse(sanitize_json_surrogates(pair)).at("text").get<std::string>() == "\xF0\x9F\x98\x80",
              "valid surrogate pair parses to U+1F600");

        // Escaped backslash before uD800 is literal text, not a surrogate escape
        const std::string escaped = "{\"text\":\"\\\\uD800\"}";
        check(sanitize_json_surrogates(escaped) == escaped, "escaped backslash before uD800 preserved");

        // Unpaired high surrogate followed by valid pair
        const std::string mixed = "{\"text\":\"\\uD800\\uD83D\\uDE00\"}";
        const std::string fixed_mixed = sanitize_json_surrogates(mixed);
        check(fixed_mixed == "{\"text\":\"\\uFFFD\\uD83D\\uDE00\"}", "lone high before valid pair");
        check(json::parse(fixed_mixed).at("text").get<std::string>() == "\xEF\xBF\xBD\xF0\x9F\x98\x80",
              "lone high before valid pair parses cleanly");

        // R2: Raw WTF-8 3-byte surrogate bytes (ED A0 80..ED BF BF) in incoming JSON bodies
        const std::string raw_wtf8_hi = std::string("{\"text\":\"a") + "\xED\xA0\x80" + "b\"}";
        const std::string fixed_raw_hi = sanitize_json_surrogates(raw_wtf8_hi);
        check(fixed_raw_hi == "{\"text\":\"a\xEF\xBF\xBD" "b\"}", "raw WTF-8 high surrogate replaced in JSON");
        check(json::parse(fixed_raw_hi).at("text").get<std::string>() == "a\xEF\xBF\xBD" "b",
              "raw WTF-8 high surrogate parses to U+FFFD");

        const std::string raw_wtf8_lo = std::string("{\"text\":\"x") + "\xED\xBF\xBF" + "y\"}";
        const std::string fixed_raw_lo = sanitize_json_surrogates(raw_wtf8_lo);
        check(fixed_raw_lo == "{\"text\":\"x\xEF\xBF\xBD" "y\"}", "raw WTF-8 low surrogate replaced in JSON");
    }

    // 2. UTF-8 / WTF-8 surrogate byte sanitization
    {
        const std::string wtf8 = std::string("a") + "\xED\xA0\x80" + "b"; // U+D800 in CESU-8/WTF-8
        const std::string clean = sanitize_utf8(wtf8);
        check(clean == "a\xEF\xBF\xBD" "b", "WTF-8 high surrogate replaced with U+FFFD");

        const std::string bad_byte = std::string("hi") + '\xFF' + "!";
        check(sanitize_utf8(bad_byte) == "hi\xEF\xBF\xBD!", "invalid 0xFF byte replaced with U+FFFD");

        const std::string valid = "hello \xF0\x9F\x98\x80 \xC3\xA9 \xE2\x9C\x93";
        check(sanitize_utf8(valid) == valid, "valid multi-byte UTF-8 preserved");
    }

    // 3. continue_final_message + Qwen4 thinking guard
    {
        json body = {
            {"continue_final_message", true},
            {"reasoning_effort", "off"},
            {"chat_template_kwargs", {{"enable_thinking", false}}},
            {"messages", json::array({
                {{"role", "user"}, {"content", "hi"}},
                {{"role", "assistant"}, {"content", "<think>step 1"}}
            })}
        };
        normalize_continue_final_message(body, /*is_qwen4_chat=*/true);
        check(body.contains("add_generation_prompt") && body.at("add_generation_prompt").get<bool>() == false,
              "continue_final_message defaults add_generation_prompt=false");
        check(!body.contains("reasoning_effort"), "qwen4 open-think continue clears reasoning_effort=off");
        check(!body.at("chat_template_kwargs").contains("enable_thinking"),
              "qwen4 open-think continue clears enable_thinking=false");

        // R2: chat_template_kwargs.reasoning_effort="off" must also be cleared
        json kw_eff = {
            {"continue_final_message", true},
            {"reasoning_effort", "off"},
            {"chat_template_kwargs", {{"enable_thinking", false}, {"reasoning_effort", "off"}}},
            {"messages", json::array({
                {{"role", "user"}, {"content", "hi"}},
                {{"role", "assistant"}, {"content", "<think>step 1"}}
            })}
        };
        normalize_continue_final_message(kw_eff, /*is_qwen4_chat=*/true);
        check(!kw_eff.contains("reasoning_effort"), "qwen4 open-think continue clears top-level reasoning_effort=off");
        check(!kw_eff.at("chat_template_kwargs").contains("reasoning_effort"),
              "qwen4 open-think continue clears chat_template_kwargs.reasoning_effort=off");
        check(!kw_eff.at("chat_template_kwargs").contains("enable_thinking"),
              "qwen4 open-think continue clears chat_template_kwargs.enable_thinking=false");

        // R2: top-level reasoning_effort="off" cleared even without chat_template_kwargs
        json no_kw = {
            {"continue_final_message", true},
            {"reasoning_effort", "off"},
            {"messages", json::array({
                {{"role", "assistant"}, {"content", ""}}
            })}
        };
        normalize_continue_final_message(no_kw, /*is_qwen4_chat=*/true);
        check(!no_kw.contains("reasoning_effort"),
              "qwen4 empty-assistant continue clears reasoning_effort=off without chat_template_kwargs");

        // Closed think block should keep explicit off setting
        json closed = {
            {"continue_final_message", true},
            {"reasoning_effort", "off"},
            {"chat_template_kwargs", {{"enable_thinking", false}}},
            {"messages", json::array({
                {{"role", "assistant"}, {"content", "<think>done</think>ans"}}
            })}
        };
        normalize_continue_final_message(closed, /*is_qwen4_chat=*/true);
        check(closed.at("reasoning_effort") == "off", "qwen4 closed-think preserves reasoning_effort=off");
    }

    // 4. Assistant prefill trailing-whitespace duplication guard
    {
        json body = {
            {"continue_final_message", true},
            {"messages", json::array({
                {{"role", "assistant"}, {"content", "Hello\n"}}
            })}
        };
        std::string prompt = "<s>assistant\nHello\n\n";
        dedupe_assistant_prefill_trailing_ws(body, prompt);
        check(prompt == "<s>assistant\nHello\n", "duplicated trailing newline collapsed");

        json intentional = {
            {"continue_final_message", true},
            {"messages", json::array({
                {{"role", "assistant"}, {"content", "Hello\n\n"}}
            })}
        };
        std::string prompt2 = "<s>assistant\nHello\n\n";
        dedupe_assistant_prefill_trailing_ws(intentional, prompt2);
        check(prompt2 == "<s>assistant\nHello\n\n", "intentional double trailing newline preserved");

        // R2: implicit opt.prefill_assistant path (no continue_final_message, no add_generation_prompt=false)
        json implicit_prefill = {
            {"messages", json::array({
                {{"role", "assistant"}, {"content", "Hello\n"}}
            })}
        };
        std::string prompt3 = "<s>assistant\nHello\n\n";
        dedupe_assistant_prefill_trailing_ws(implicit_prefill, prompt3, /*prefill_assistant=*/true);
        check(prompt3 == "<s>assistant\nHello\n", "implicit prefill_assistant collapses duplicated trailing newline");
        std::string prompt4 = "<s>assistant\nHello\n\n";
        dedupe_assistant_prefill_trailing_ws(implicit_prefill, prompt4, /*prefill_assistant=*/false);
        check(prompt4 == "<s>assistant\nHello\n\n", "non-prefill assistant leaves prompt untouched");
    }

    // 5. Conflicting max_tokens / max_completion_tokens / n_predict aliases
    {
        json b1 = {{"max_tokens", 100}, {"n_predict", 42}};
        normalize_max_tokens_aliases(b1);
        check(b1.at("max_tokens").get<int>() == 42 && b1.at("n_predict").get<int>() == 42,
              "n_predict overrides conflicting max_tokens");

        json b2 = {{"max_completion_tokens", 64}, {"max_tokens", nullptr}};
        normalize_max_tokens_aliases(b2);
        check(b2.at("max_tokens").get<int>() == 64, "max_completion_tokens promoted when max_tokens is null");

        json b3 = {{"max_tokens", 32}, {"n_predict", nullptr}};
        normalize_max_tokens_aliases(b3);
        check(!b3.contains("n_predict") && b3.at("max_tokens").get<int>() == 32,
              "null n_predict dropped without shadowing max_tokens");
    }

    // 6. Nullable tool schema enum guard (preserves non-string types, drops null, erases all-null, skips property named "enum")
    {
        json tools = json::array({
            {{"type", "function"},
             {"function", {
                 {"name", "get_item"},
                 {"parameters", {
                     {"type", "object"},
                     {"properties", {
                         {"mode", {{"type", "string"}, {"enum", json::array({"fast", nullptr, 42, 3.5, true})}}},
                         {"all_null", {{"type", "string"}, {"enum", json::array({nullptr, nullptr})}}},
                         {"pure", {{"type", "string"}, {"enum", json::array({"a", "b"})}}},
                         {"enum", {{"type", "string"}, {"enum", json::array({"x", nullptr})}}}
                     }}
                 }}
             }}}
        });
        sanitize_tool_enums(tools);
        const auto & props = tools[0]["function"]["parameters"]["properties"];
        const auto & mode_enum = props["mode"]["enum"];
        check(mode_enum.size() == 4 && mode_enum[0] == "fast" &&
              mode_enum[1].is_number_integer() && mode_enum[1] == 42 &&
              mode_enum[2].is_number_float() && mode_enum[2] == 3.5 &&
              mode_enum[3].is_boolean() && mode_enum[3] == true,
              "nullable tool enum drops null and preserves int/float/bool types");
        check(!props["all_null"].contains("enum"),
              "all-null tool enum is erased");
        const auto & pure_enum = props["pure"]["enum"];
        check(pure_enum.size() == 2 && pure_enum[0] == "a" && pure_enum[1] == "b",
              "pure string tool enum untouched");
        check(props.contains("enum") && props["enum"].is_object() &&
              props["enum"]["enum"].size() == 1 && props["enum"]["enum"][0] == "x",
              "property literally named 'enum' preserved and its inner enum sanitized");
    }

    if (failures == 0) {
        std::printf("frontend_hardening_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "frontend_hardening_test: %d failure(s)\n", failures);
    return 1;
}
