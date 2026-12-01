// src/ik2/ik2_head_vocab.hpp -- the part of the --head-vocab STARTUP decision that must not depend on
// which head a run holds.  It lives here, and not inside main(), so a test can evaluate it
// (tests/ik2_head_vocab_test.cu) instead of trusting one stdout line a harness has to remember to keep.
// See docs/HEAD_VOCAB.md ("Compact-only mode keeps the resident path").
//
// The resident and offload path gates demand that every dense matrix is kept as BLOCKS - the GGUF's whole
// blocks, or planar Q8_0 - because that is the layout their launches read.  The LM head is one of those
// matrices, and compact-only mode (--head-vocab without --head-vocab-fallback) FREES the full head's rows
// once the drafter's fold has read them.  Read off M.out_w after that release, "kept as blocks" is false by
// construction.  That was the B1 defect: the gate answered "a dense matrix is not kept as blocks", the one
// `g_fast = true` never fired, and a compact-only run silently lost the resident path AND speculative
// decoding (INFO path=cache dspark=0 lookup=0) - which moves the emitted bits and voids a differential.
//
// So: the term a gate uses for the head must be the layout the FULL head had when it was loaded, whatever
// head mode the run chose.  Every other term in those gates is head independent, so this single equality
// is what keeps path= and dspark= free of the head mode - and both gates check it and die rather than
// downgrade quietly.
#pragma once

namespace ik2 {
namespace hv {

/// "Kept as blocks", as the path gates read it, for anything with the Mat's shape: the GGUF's raw blocks,
/// or planar Q8_0 (value rows beside their F16 scales).  FP16 / FP32 heads answer false - the resident path
/// is off for them with or without a head subset, exactly as it always was.
template <class MatT>
inline bool blocks_layout(const MatT& m) { return m.raw || m.q8; }

/// The resident path's gate: every expert in the cache AND every dense matrix kept as blocks.
inline bool resident_gate(bool all_experts_resident, bool head_blocks, bool layers_blocks) {
    return all_experts_resident && head_blocks && layers_blocks;
}

/// The offload path's gate: the same block requirement (it launches the dense matrices straight from the
/// pinned host blocks), with no expert-residency term - the experts are deliberately not all resident.
inline bool offload_gate(bool head_blocks, bool layers_blocks) { return head_blocks && layers_blocks; }

/// True when the head MODE moved a layout gate: the head term the gate used (`head_blocks`, read from the
/// head the launches actually take) is not the layout the full head had at load (`full_head_blocks`).
/// A compact-only run whose gathered rows sit in the full head's own layout can never answer true; a gate
/// that reads the released M.out_w does (false against true) and must die instead of downgrading.
inline bool head_mode_moved_gate(bool head_blocks, bool full_head_blocks) {
    return head_blocks != full_head_blocks;
}

}   // namespace hv
}   // namespace ik2
