# Wave32 Dispatch Contracts — gfx1151 Reference Note

Reference note for UnbiasedHalo's Wave32 WMMA / dispatch path on `gfx1151`
(RDNA 3.5). Facts and contract summaries only — no code copied from upstream.
Source: **ROCm/hrx-system** (Apache-2.0 WITH LLVM Exceptions) at pinned commit
`ca2bea57ff07ab64cc8ec3b6ce21e08dd39e349b`, documentation tree
`docs/reference/amd/`. Upstream paths cited below are relative to that repo.

Why this note exists: UH's HIP Wave32 WMMA launches rely on these contracts
implicitly. Writing them down grounds future dispatch work (launch-config
policy, affinity, queue priority) and records one negative finding so nobody
re-derives it.

## 1. Wavefront modes on gfx1151

`docs/reference/amd/gpu/architectures.md` ("Wavefront modes"):

- The compiler target family table lists **GFX11.0 / GFX11.5 / GFX11.7 as
  supporting both wave32 and wave64**. `gfx1151` is an ISA 11.5 part (the
  physical-GC table maps 11.5.0–11.5.3 to `gfx1150`–`gfx1153`), so gfx1151
  supports **wave32 AND wave64** at the compiler level.
- LLVM's AMDGCN feature parser **defaults a dual-mode target to wave32** when
  neither mode is explicitly selected. A compiler default and the set of
  supported modes are separate facts.
- The compiled wave size **travels with the executable's resource
  requirements**; a raw PM4 launch realizes that mode together with the
  program binding and workgroup geometry. Changing only a dispatch bit does
  not adapt an executable to another wave size.
- Workgroup-residency table row for `gfx1100`/`gfx1101`/`gfx1151`/GFX12.0:
  1536 VGPRs per SIMD, 8 registers per encoded block, 24 per allocation
  unit, LDS allocation unit 1024 (the table uses wave32 for GFX10–12; for
  RDNA wave64, halve the register columns).
- Generation-rules table: the GFX11 family carries "Wave32 dispatch, compute
  queue setup, native SDMA IP, and completion/cache fields."

UH relevance: a wave32-compiled kernel is legal on gfx1151, and wave64 is
also available — but mixing widths per-launch is not free; the executable
carries its compiled width.

## 2. PM4 dispatch packet (`docs/reference/amd/gpu/pm4/dispatch.md`)

- The ordinary **`DISPATCH_DIRECT` packet, opcode `0x15`**, has five DWORDs
  in PAL's MEC, ME and PFP definitions. Word 0 is the type-3 header (type 3
  in bits 31:30, count 3 in bits 29:16, opcode in bits 15:8); words 1–3 are
  `dim_x`/`dim_y`/`dim_z`; word 4 is the `dispatch_initiator` containing
  `COMPUTE_DISPATCH_INITIATOR`.
- **`CS_W32_EN` is bit 15** of the dispatch initiator (added by the
  Mesa GFX10/GFX10.3 and Linux GC10.1/10.3 views, alongside bit 13
  `TUNNEL_ENABLE`; bit 12 stays reserved there). The GFX11 views add bit 16
  `AMP_SHADER_EN` and bit 17 `DISABLE_DISP_PREMPT_EN`. `CS_W32_EN`
  **realizes the compiled mode** — flipping that bit does not convert an
  executable between wave widths.
- **`SIMD_DEST_CNTL` policy** (in `COMPUTE_RESOURCE_LIMITS`, register
  interval `0x2e15`): PAL derives it from whether
  `ceil(workgroup_x * workgroup_y * workgroup_z / wavefront_size)` is a
  **multiple of four**, with settings that can override the choice. Example
  from the doc: a 128-workitem group contains four wave32 waves or two
  wave64 waves. This scheduling policy is separate from LDS allocation and
  does not make dispatch packets synchronous.
- The bound program's wave size must be legal for its target family: GFX11
  supports wave32 and wave64; GFX12.5 supports only wave32. Source-specific
  initiator layouts do not extend either mode's availability to another
  target.

UH relevance: wave32 launch configs whose total workitem count divided by 32
is a multiple of four land on the natural `SIMD_DEST_CNTL` policy; odd
remainders are a policy choice, not an error, but should be deliberate.

## 3. Compute affinity and queue priority (`docs/reference/amd/gpu/scheduling.md`)

- Linux path: **ROCr → libhsakmt → KFD** for a compute queue. KFD translates
  a logical mask into **`COMPUTE_STATIC_THREAD_MGMT_SE*` fields in the MQD**
  (memory queue descriptor); the queue manager updates hardware state via CP
  hardware scheduling, MES, or the non-HWS load/unload path.
- **`hsa_amd_queue_cu_set_mask`** accepts a `uint32_t` bit vector whose count
  is in **bits, in multiples of 32**. A zero count requests the default
  enabled set (still constrained by `HSA_CU_MASK`) — it is not an empty
  affinity set. The public API describes one bit per CU and requires
  even-indexed adjacent CU pairs on devices with workgroup processors.
- Native UAPI (`AMDKFD_IOC_SET_CU_MASK`): `num_cu_mask` is a nonzero bit
  count, **a multiple of 32**; KFD copies `num_cu_mask / 8` bytes into
  temporary kernel storage bounded to 1024 bits (an input-copy policy, not a
  CU-count statement). The updated MQD owns the persistent representation.
- **Queue-priority encodings belong to Linux KFD compute queues.** Windows
  WDDM priorities and DRM scheduled-IB context priorities have their own
  native interfaces; equal-looking integers are not interchangeable. The
  native `UPDATE_QUEUE` structure carries `queue_priority` as a native value
  **0–15** (plus `queue_percentage` bits 0–7 percentage, 8–15
  `pm4_target_xcc`).
- Runtime policy note: ROCr's `AqlQueue::SetCUMasking` intersects the
  requested mask with the agent's global mask and clips to the agent CU
  count; `HSA_CU_MASK` is looked up by agent enumeration index, and
  `HSA_CU_MASK_SKIP_INIT` changes that initialization path.

UH relevance: prefill/decode queue isolation via CU masks is a documented
runtime-policy lever on this stack; mask counts must be multiples of 32, and
priorities are KFD-native (0–15), not portable integers.

## 4. Negative finding — AQL metadata-prefetch rings do NOT transfer

`docs/reference/amd/gpu/aql/metadata.md`: ROCr's `AqlQueue` constructor
selects metadata version 0.0 for dispatch and barrier records only when its
native-interface capability predicate is true, the creation path requests
metadata, **and the reported agent ISA has major version 12 and minor
version at least 5**. Other paths keep the unsupported version value `0xFF`
and allocate no metadata ring.

- ISA 12.5+ is the **CDNA5** family (`gfx1250`/`gfx1251`, registered with
  ISA version 12.5.0 per `architectures.md`).
- **gfx1151 is ISA 11.5** → the metadata-prefetch ring is unavailable on
  gfx1151. This is a **non-transferable negative finding**: do not design
  UH paths (or expect wins) from AQL metadata prefetch on RDNA 3.5.
- Related detail: KFD copies `metadata_ring_size` only for
  `KFD_IOC_QUEUE_TYPE_COMPUTE_AQL`, and the GC12.1 MQD builder enables the
  metadata fetcher only when metadata bytes equal four times primary-ring
  bytes.

## 5. Provenance and license hygiene

- All facts above are summaries of upstream documentation at
  `hrx-system@ca2bea57ff07ab64cc8ec3b6ce21e08dd39e349b` (Apache-2.0 WITH
  LLVM Exceptions). No upstream code or verbatim text is copied into this
  repository; citations name upstream paths and sections so they can be
  re-verified against the pinned commit.
- Upstream repo: `https://github.com/ROCm/hrx-system` (tech preview; not an
  official ROCm-stack component per its README).

*End of reference note.*
