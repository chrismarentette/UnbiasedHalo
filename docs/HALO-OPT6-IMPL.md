# halo-opt-6 implementation: Strix Zen 5 affinity, zero-copy `ple_emb`, 128B doorbell granules, UMA probe skip

Card `id:89af9c` (L527), source audit `docs/HALO-OPT6-STRIX-AUDIT.md` (`id:1f8a74`) ranks 2, 3, 6, 7.
Strix Halo (`gfx1151` + dual-CCD Zen 5, coherent 256 GB/s LPDDR5X UMA). All four changes are
placement/alignment/allocation changes: no arithmetic moves, no output bit changes.

## Rank 3 - dual-CCD Zen 5 affinity (`src/kernels/cpu/pool.cpp`, `include/strata/platform/aux_cpus.hpp`, `src/program/generate.cpp`)
- `aux_cpus.hpp`: `LogicalCpu::l3` (domain id = first CPU of sysfs `cache/index3/shared_cpu_list`);
  `derive()` gains the multi-L3 rule: aux threads get the HOST CCD's spare CPUs (primaries then siblings),
  the host core's SMT sibling is never in the plan there, and the far domain is the fallback only when the
  host domain has nothing spare. `set_topology` records `host_sib`/`multi_l3`; `place_off_host` and the sweep
  target keep off the host sibling on multi-L3 CPUs. Single-domain machines (and no-L3-sysfs machines) keep
  the historical sibling-first rule bit for bit.
- `pool.cpp`: `detect_cpu_topology` orders `worker_cores` with the FAR L3 domain first on multi-domain CPUs
  (host still taken from the front: `--host-core first` = CPU 0). A full pool still covers every core; a
  capped pool lands on the far CCD.
- `generate.cpp`: park gate - integrated device + explicit `--expert-cache N >= n_layers * n_expert` +
  unforced worker count + no layer split/peer/remote cache -> the ExpertPool starts at 2 fallback workers
  (now on CCD1) and `--aux-cpus auto` engages by itself, putting the PLE reader, drafter, HIP callback and
  frontend threads on CCD0 cores 1-7 (CPU 16, the host spin-poll's SMT sibling, stays idle).
- Live on Strix Halo test host (probe): host_core=0, host_sibling=16, workers `8..15,1..7` (base: `1..15`);
  parked aux plan = `1-7,17-23`; full-pool aux plan = empty (was: everything on CPU 16).

## Rank 2 - zero-copy coherent `ple_emb` (`src/prefill/prefill.cpp`)
- `ple_emb_host[b]` is allocated `hipHostMalloc(Mapped | Coherent)` (HIP only, `STRATA_PLE_ZEROCOPY=0`
  opt-out, pageable fallback untouched); `ple_land()` points `m.ple_emb` at the mapped window - the up to
  320 MiB/chunk H2D copy and the 160 MiB device duplicate (no longer `carve()`-d) disappear. The per-buffer
  `ple_copied[b]` event now marks the GPU's READING done, recorded right after the layer-1 PLE block, so
  the SSD gather still never refills a buffer mid-read (read-once rule per the MALL cache-state audit).

## Rank 6 - 128B doorbell granules (`src/core/verify.cpp`, `src/core/mtp.cpp`, `src/core/layer.cpp`)
- The `mapped()` slot allocator (verify, mtp) and the `doorbell_init` region allocator (layer) round every
  allocation up to a 128-byte granule (hrx-system#3035: separately-updated coherent records must not share
  a gfx115x L2 line). Covers `h_seq_/h_flag_/h_flagA_/h_flagB_/h_plan_err_`, `h_row_/h_force_` and the
  4-byte seq/flag doorbells.

## Rank 7 - skip the PCIe probe on coherent UMA (`src/program/generate.cpp`)
- `integrated_uma_no_link()`: with `integrated != 0` the 4 x 256 MiB probe copies one LPDDR5X pool to
  itself, can only read far above the 20 GB/s knee of `pcie_frac_for_gbps` (so the share keeps its default),
  and costs ~50-100 ms + 512 MiB transient at start-up. Skipped at the main site and both layer-split sites.

## Gates (Strix Halo test host, base 49c523d)
- Build: HIP + PORTABLE + PREFILL_MMQ + geometry flash_next (prod-equivalent), 0 errors.
- `ctest -R "aux_cpus_test|pool_affinity_test|pool_tasks_test|pool_stress"`: 4/4 PASS
  (`aux_cpus_test` carries the new `test_derive_ccd` Strix-shape checks; `pool_affinity_test` passes against
  the live dual-CCD topology).
- `ctest -R "pool_test|expert_parity|ple_parity|nvfp4_cpu_parity|shared_expert_parity"`: PASS (bitwise).
- `tools/amd_audit/check_wave32_tripwire.py .` and `check_row33_basis.py .`: PASS.
- Spill gate: `u3_spillcount.py` capture of `strata` vs a fresh 49c523d base build, same config:
  `2545` kernels / `35` nonzero spills both sides, `new_or_grown {}`, verdict PASS
  (scratch receipts `halo-opt6/opt6_spill_{base,new}.json`).
- `doc_citation_guard`: PASS after the five line citations this diff shifted were re-pointed
  (`README.md`, `docs/ENGINEERING_NOTES.md`, `docs/POLY-POLY9-SYNC.md`, `tools/check_doc_citations.py`).
- `bench.ab.test_ab_run` (ctest `ab_run_test`) fails identically at pristine 49c523d on this host
  (the stub-run ROOM-OVERRIDE case), pre-existing, unrelated to this diff.
- Exclusive ABBA (pp/tg on `T={256..16384}`) is folded into `id:79896f`; GPU bitwise parity of the
  zero-copy prefill rides the same window.
