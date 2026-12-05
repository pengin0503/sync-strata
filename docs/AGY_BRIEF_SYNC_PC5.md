# AGY Brief — Sync PC Session 5: RX 7800 XT Deep Opt v2 (Decode / 64K Prefill / R0 Quality)

Target machine: Windows 11 / Ryzen 7 9700X (8C/16T Zen 5 AVX-512) / 32 GB DDR5-5600 / Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM).
Design reference: `docs/research/rx7800xt-deep-opt-design-v2.md`.
Baseline: Sync-M / 64K / KV `k8v4` / `STRATA_DEFAULTS=027` / 9-switch `sync-engine-gfx1101` (`d1c309c`) = **45.58 tok/s (R7)** / **33.26 tok/s (R0)**, 0% SSD spill.

## Hard Invariants (Never Violate)

1. All new switches default **OFF**.
2. Zero-Spill (0 B SSD I/O), Windows HIP pinned ceiling **14.50 GiB** (`STRATA_PARTIAL_PIN_GIB=13.42`), `GPU_MAX_HW_QUEUES=1`.
3. Exact / bitwise items must match token IDs / parity tests identically (**ΔKLD = 0**). Non-exact items must pass **`ΔKLD ≤ 0.004`** (hard cap `0.006`).
4. Two-failure stop per item; 3+ interleaved A/B pairs (A B A B A B) on same build & prompts.
5. Do **not** retest dead items (`SUMMARY.md` §8) or confirmed traps (`STRATA_HCD_EXACT=1`, `STRATA_MTP_CATCHUP_ALL=1`, `STRATA_PF_FUSED=1` on Sync-M, `STRATA_FUSE_WAIT=1`, `STRATA_QFUSE_HC=1`).

---

## Phase 0 — Diagnostic Breakdown (No Code Changes)

1. Run 1 short + 1 long (64K) Sync-M prompt on both **R0** and **R7** with:
   `STRATA_DRAFT_TIMING=1 STRATA_COMMIT_TIMING=1 STRATA_QL_HOSTSPLIT=1 STRATA_PREFILL_TIMING=1`
   Record exact split of:
   - `下書き` (~2.9 ms): GPU draft vs inter-step WDDM host gaps
   - `ほか` (~5.5 ms): commit GPU vs `cs_`/`copy_` sync vs host overhead
   - `64K Prefill`: GDN / QSA / HC / Dense / MoE share
2. Optional diagnostic: 1 short run with `STRATA_MTP_FULL_HEAD=1` to check whether 54.1% draft acceptance is capped by `draft_vocab.bin`.
3. Record baseline VGPR/LDS/Spill report once `STRATA_HIP_RESOURCE_REPORT=ON` is added in Phase 2.

---

## Phase 1 — Zero-Code Env A/B (Existing Untapped Knobs)

Test one variable at a time (3 interleaved pairs), promote winners to `arch_defaults.cpp` (`gfx1101` table) + `arch_defaults_test.cpp`:

### 1A. Decode + R0 Lossless (ΔKLD = 0)
- **CPU/Quant**: `STRATA_QL_UNPACK_ONCE=1`, `STRATA_QL_ACTQ_CPU_ROWS=1`, `STRATA_QL_CPU_NTFOLD=1`, `STRATA_TQ_BIH3_LANES=1` (compare NTFOLD vs BIH3_LANES)
- **Mixed-K PCIe/Swap**: `STRATA_QL_PCIE_MIXED=1`, `STRATA_QL_SWAP_MIXED=1`, `STRATA_PCIE_MIN1=1`
- **PCIe Auto Convergence**: `STRATA_QL_PCIE_AUTO=1 STRATA_QL_PCIE_AUTO_STATE=<path> STRATA_QL_PCIE_AUTO_FAST=6 STRATA_QL_PCIE_AUTO_FAST_EVERY=2 STRATA_QL_PCIE_AUTO_BAND=0.4`
- **Windows Priority**: `STRATA_QL_PRIO_CPU=above STRATA_QL_PRIO_GPU=high`
- **Commit / Draft**: `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_SPEC_COST=1` (test both R0 & R7), `STRATA_MTP_HIP_PRIO=1` (single check under `GPU_MAX_HW_QUEUES=1`)

### 1B. 64K Prefill — Tier 1 Bit-Identical (ΔKLD = 0)
- Test as a group, then ablate if negative:
  `STRATA_GDN_HEAD=1 STRATA_GDN_PP=2 STRATA_GDN_CONVL2=1 STRATA_GDN_NOY=1 STRATA_TOPK_REG_MIN_BLOCKS=4096 STRATA_CVEC_FUSE=1`
- Test WDDM copy sync reduction:
  `STRATA_PREFILL_COPY_EVENT_EVERY=4 STRATA_PREFILL_COPY_WAIT_DEDUPE=1`

### 1C. 64K Prefill — Tier 2 KL-Gated (`ΔKLD ≤ 0.004`, short-prompt protected)
Test **individually** on 64K prompt with `STRATA_DUMP_FIRST_LOGITS` KL check:
1. `STRATA_QL_PA_WMMA_K8V4=1` (experimental on AMD — verify stability & KL first)
2. `STRATA_PF_GEMM=1 STRATA_PF_PAD=1 STRATA_PF_SWITCH_MIN_T=4096`
3. `STRATA_HC_UPMIX=1` (first run with `STRATA_HC_UPMIX_CHECK=4`) + `STRATA_PF_HCDOWN=1`
4. `STRATA_GDN_CHUNKED=1` (A/B against Tier 1 `GDN_HEAD+PP=2`)

---

## Phase 2 — Consolidated Implementation Branch (`sync-opt/gfx1101-v2`)

Stack into **one consolidated branch** off `sync-engine-gfx1101` (do not split into many small PRs):

### Batch 1 (ΔKLD = 0, High-ROI / Low-Risk)
- `[P1]` `include/strata/kernels/cpu/pool.hpp:340`: `alignas(64)` on `wstate_` (fix 7-core false sharing).
- `[P2]` `src/kernels/cpu/pool.cpp:1197, 1348`: drop per-claim `now_ms()` and redundant trailing `wait_parked` (guard `numa_n_ > 0`).
- `[P3]` `src/kernels/cpu/pool.cpp:1228-1232`: 16-row (64B) aligned task split on `sb.ff` / `h_ymiss_`.
- `[C1]` `src/kernels/cpu/tq_avx512.cpp:105, 198, 281, 382`: hoist `tq_half_to_float(sc.colscale[i])` out of `r` loop.
- `[M3]` `src/core/expert_source.cpp:7547`: round `(nmiss * d.pcie_num + 128) >> 8`.
- `[M4]` `src/core/expert_cache.cpp:272-277` + `generate.cpp:12859`: `heat`-first `rank_learned_profile()` + byte-weighted adaptive swap gain; regenerate local JP+Code profile via `--expert-profile-save`.
- `[G1]` `src/kernels/cuda/qsa_decode_attn.cu:138-202`: `STRATA_ATTN_LANECELL_LOWREG=1` (`__brev(idx)>>27` + `tree[HPT][5]`, -81 VGPRs) + `STRATA_ATTN_LDS_PAD=1` (`sq[G][HD+4]`, `sp[G][CHUNK+1]`) + parity test.
- `[G8]` `cmake/hip_backend.cmake`: opt-in `-DSTRATA_HIP_RESOURCE_REPORT=ON` (`-Rpass-analysis=kernel-resource-usage`).

### Batch 2 (Deep Kernel Optimizations — Guided by Phase 0 & Batch 1 Results)
- `[G2]` `iq_kernels.cu`: `<STAGED, R1Q2, BIH3>` template split + `__launch_bounds__(256, 2)` + `bih3` `rch` decoupling.
- `[G3]` `iq_kernels.cu`: 32-bit `tq_states4` + 128-bit `q8` loads on HIP.
- `[G5]` `qsa_prompt_attn.cu`: `k8v4` WMMA `ah/al` reuse (-32 VGPRs), 4-bit transposed `S.v` (Occupancy +50%), `STRATA_PA_FAST=1` unlock for `vq4` (KL-gated).
- `[G6]` `fused_gr.cu`: `gr_up_fast` (`xor8` width=32) / `gr_up_wide` / `down_tg` unlock + single-buffer `gr_down`.
- `[G7]` `native_mmvq.cu` (`load_int_b2` 32-bit HIP) + `native_bf16.cu` (`__launch_bounds__`, remove init sync, `uint4`/`float4`).
- `[C2]` `tq_avx512.cpp`: `KB!=8` `VPSRLVD` removal, non-`VPHADDD` `reduce_halves`, `nt==1..2` 2-row unroll + `_mm_prefetch`.

---

## Reporting

Record all Phase 0–2 numbers (wins and losses) in `PROGRESS.md` and `SUMMARY.md` (§8 for losses), update `arch_defaults.cpp` + `arch_defaults_test.cpp` for adopted switches only. No release, no tag.
