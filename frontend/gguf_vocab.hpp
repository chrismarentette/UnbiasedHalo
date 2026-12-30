#pragma once

#include "gguf.h"
#include "llama.h"

#include <string>

// Parse only the GGUF header and KV metadata section from `path`, completely skipping
// the tensor info table and tensor data. This allows vocab-only loading of GGUF files
// whose tensor table contains custom ggml_type IDs (e.g. ROCmFPX 101/103) rejected by
// upstream gguf_init_from_file().
// Returns nullptr and sets `err` on invalid magic, unsupported version, truncated input,
// or malformed KV entries.
gguf_context * gguf_load_kv_only(const std::string & path, std::string & err);

// Load a vocabulary-only llama_model from a GGUF file using gguf_load_kv_only(),
// overriding general.architecture to "llama" (and tokenizer.ggml.pre when needed for
// known architectures). For Hy4 GGUFs (hy_v4_flash / hy_v4), registers EOT token 120008
// when tokenizer.ggml.eot_token_id is absent and sets *is_hy4_out (if non-null) to true.
// Returns nullptr and sets `err` on failure.
llama_model * load_gguf_vocab_only(const std::string & path, llama_model_params params, std::string & err,
                                   bool * is_hy4_out = nullptr);
