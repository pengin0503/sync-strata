# AUDIT — RDNA3 (gfx1101) support-gap census of the Strata engine

Read-only static audit of `engine/` at `b864114` (branch `sync-engine-gfx1101`), the HIP engine
behind the Sync-Strata app, for pen's PC (Ryzen 7 9700X, 32 GB RAM, RX 7800 XT = **gfx1101 / RDNA3**,
Windows). No build and no run was made: every finding is **unconfirmed static analysis**, as
`engine/AGENTS.md` requires. Nothing under `engine/` was modified.

"RDNA3" here means gfx1100 / gfx1101 / gfx1102; the engine treats the three as one WMMA family in
`gfx_arch_is_gfx11_wmma()` but only **gfx1101** has a defaults table. gfx1103 (Phoenix iGPU) is
handled separately as an integrated part. The census target is gfx1101; gfx1100/gfx1102 are noted
where the family split matters.

Evidence strength (brief's legend): **HARD** = the default literally differs by architecture;
**STRUCTURAL** = an arch-keyed table/class has no RDNA3 entry, or the runtime class excludes gfx1101
(so an env switch cannot reach it); **NOTE** = comment/doc only, or a CUDA-only implementation with no
gfx1101 runtime path.

Category: fusion / memory traffic / attention / MoE / quant / build / other.

## 0. The two places that decide "which defaults gfx1101 gets"

1. **`src/core/arch_defaults.cpp`** — per-architecture env tables:
   - gfx1200/gfx1201 (RDNA4): `arch_defaults.cpp:27-54`. Prompt half: `STRATA_GDN_HEAD`,
     `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2`, `STRATA_GDN_NOY`, `STRATA_CVEC_FUSE`; decode half:
     `STRATA_ATTN_LANECELL`, `STRATA_ATTN_MERGE_V2`, `STRATA_TSUM`, `STRATA_EXPDEC`.
   - **gfx1101**: `arch_defaults.cpp:90-108`, exactly 8 switches: `MMVF_ROWS`, `ATTN_LANECELL`,
     `ATTN_MERGE_V2`, `EXPERT_V2`, `TSUM`, `LFUSE`, `PLE_BATCH`, `HEAD_MIX_MULTI` (matches the
     BRIEF's resolved list; `arch_defaults_test.cpp:155-179`).
   - gfx1151 (Strix Halo, RDNA3.5): `arch_defaults.cpp:109-145`, 21 switches incl. `HCD_EXACT`,
     `PF_PAD`, `TOPK_REG_MIN_BLOCKS=4096`, `Q8_PACKED`, `Q6_PACKED`, `GDN_SPLIT`, `QFUSE`,
     `SH_STREAM` (Linux only).
   - Integrated-only set (gfx1103/gfx1150/gfx1151): `igpu_default_env()` `arch_defaults.cpp:174-193`
     — `HIP_WMMA`, `PF_GEMM`, `PA_FAST`, `SELECT_WMMA`, `HC_UPMIX`.
   - **gfx1100 and gfx1102 get nothing**: `arch_defaults.cpp:109`
     `if (!gfx_arch_is_gfx1151(gcn_arch)) return t;`; `arch_defaults_test.cpp:34`
     `CHECK(arch_default_env("gfx1100").empty())`.
2. **Runtime arch predicates** — `include/strata/kernels/gfx_arch.hpp:23-36` (`gfx_arch_is_gfx11_wmma`
   includes gfx1101; `gfx_arch_is_gfx12` is gfx1200/1201 only) plus the per-engine rules:
   `src/dsv41/ds4_experts_rule.hpp` (`fast_attn_default`, `copy_pin_default`, `attn_slab_rows`,
   `staging_ring_mb`, `dspark_cum_value`, `dq_old_default`) and `include/strata/core/sm120_series.hpp`
   / `sm75_series.hpp` for CUDA. A HARD gap is born where one of these predicates takes a
   gfx12/CUDA/gfx1151 arm and gfx1101 falls to the generic arm.

The rest of this document is the census, grouped by family. Every row names the exact switch, the
literal evidence, where else it is ON, the exact gfx1101 state, the category, the RDNA3 plausibility,
the A/B switch, and the strength.

## 1. Census at a glance (top candidates, in expected-value order for pen's PC)

| # | Switch / feature | Class (brief) | gfx1101 state | A/B |
|---|---|---|---|---|
| A1 | `STRATA_FUSE_WAIT` | 1 env default | off (gfx12 on) | `=1` |
| A2 | `STRATA_FUSE_HITS` | 1 | off (gfx12 on) | `=1` |
| A3 | `STRATA_QFUSE_HC` | 1 | off (gfx12 on) | `=1` |
| A4 | `STRATA_GR_NORM_FAST` | 1 | off (gfx12 on) | `=1` |
| C1 | `STRATA_HIP_WMMA` | 1/4 | off (gfx12 Linux on) | `=1` |
| C2 | `STRATA_PF_FUSED` (native IQ) | 1 | off (gfx12 on) | `=1` |
| C9 | `DS4_FAST_ATTN` | 1 | off (gfx12 on) | `=1` |
| D2 | `STRATA_DS4_HIPK` | 1/3 | off (gfx12 + gfx1151 on) | `=1` |
| D1 | `STRATA_EXPERT_V2K` | 1 | off (gfx12 on) | `=1` |
| B1-B5 | `STRATA_GDN_HEAD/PP/CONVL2/NOY`, `CVEC_FUSE` | 1 | off (gfx12 + gfx1151 on) | each `=1`/`=2` |
| E1 | `STRATA_HC_Q8` | 1 | off (gfx12 + gfx1151 on) | `=1` |
| C3 | `STRATA_SCORES_THREAD` | 3 | **not offered at all** | needs a one-line widening |
| A12 | `STRATA_ONE_TOKEN_COMMIT` | 2 | off (CUDA on) | `=1` |
| C10 | `STRATA_ATTN_PRE75` | 2/3 | off (gfx103x on) | `=1` |
| E2 | `STRATA_PCIE_FRAC_DEFAULT=auto` | 1 | part-off (gfx12 on) | `=auto` + `--pcie-frac 0.15` |
| D4 | `STRATA_Q6_PACKED` | 1 | off (gfx1151 on) | `=1` |
| D5 | `STRATA_HCD_EXACT` | 4 | cannot engage (table solution) | no-op at tip |
| A13 | `STRATA_GR_FAST` (fast HC norm/up) | 2 | **not compiled** | rebuild |
| C11 | QSA indexer score scalar fallback | 2 | scalar (CUDA tensor cores) | rebuild |

Counts are in `SUMMARY.md`; the full rows follow.

## 2. Class 1 — env switches whose default is decided per architecture

### A1. STRATA_FUSE_WAIT — HARD (fusion)
- **What:** the host-flag wait folded into the copy that follows it: "same reads, same values, one
  kernel node fewer each" (`src/core/verify.cpp:427-431`).
- **Evidence:** `src/core/verify.cpp:493-508` —
  `if (env >= 0) return env != 0; ... per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess
  && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;` (`:504`).
- **ON:** HIP gfx12 (unset, any OS). **gfx1101:** OFF; `STRATA_FUSE_WAIT=1` forces it. The kernels
  it folds are generic HIP, compiled for gfx11.
- **Plausibility:** (RDNA3) the win is a graph-node/dependency cost (~2.4 µs per dependent node on
  gfx1201), not a wave/LDS property; HIP graphs are the same abstraction on RDNA3. The values/order
  are preserved. **A/B:** `STRATA_FUSE_WAIT=1`.
- **Category:** fusion. **Strength:** HARD.

### A2. STRATA_FUSE_HITS — HARD (fusion / MoE)
- **What:** `moe_hit_add` folded into the combine (`src/core/verify.cpp:536-560`); "the same output
  bits" per the comment (`:556-558`).
- **Evidence:** `src/core/verify.cpp:537-554`; same `... gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;`
  (`:552`). `combine_k10_vec4_hits` is "compiled for both" CUDA and HIP (`:556`).
- **ON:** HIP gfx12. **gfx1101:** OFF; `STRATA_FUSE_HITS=1`.
- **Plausibility:** (RDNA3) the decode window is 2–8 rows and launch-bound; folding one kernel per
  window is architecture-neutral. **A/B:** `STRATA_FUSE_HITS=1`.
- **Strength:** HARD.
- **Category:** fusion / MoE. **Plausibility:** launch-count reduction in a 2-8 row decode window; same adds/order. **A/B:** `STRATA_FUSE_HITS=1`.

### A3. STRATA_QFUSE_HC — HARD (fusion / quant)
- **What:** "only the hyper-connection read writes its consumer's q8_1 image (not the GDN
  recurrence)" (`src/core/verify.cpp:220`).
- **Evidence:** `src/core/verify.cpp:221-232`: explicit env wins, then
  `return cudaGetDevice(...) == cudaSuccess && cudaGetDeviceProperties(...) == cudaSuccess &&
  strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);` (`:228-229`).
- **ON:** gfx12. **gfx1101:** OFF; `STRATA_QFUSE_HC=1`. Related `STRATA_QFUSE_HC_LOCAL` defaults on
  everywhere (`src/kernels/cuda/fused_gr.cu:1279-1282`).
- **Plausibility:** (RDNA3) removes one q8_1 store/read per row; a 64 MB Infinity Cache makes the saved
  traffic more valuable, not less. **A/B:** `STRATA_QFUSE_HC=1`.
- **Strength:** HARD.
- **Category:** fusion / quant. **Plausibility:** one q8_1 write/read fewer; the 64 MB Infinity Cache makes saved traffic worth more. **A/B:** `STRATA_QFUSE_HC=1`.

### A4. STRATA_GR_NORM_FAST — HARD (fusion / memory)
- **What:** `gr_norm_split_fast_kernel`: the split norm held in registers ("the split norm with
  registers: on by default on gfx12" `src/kernels/cuda/fused_gr.cu:1257-1258`).
- **Evidence:** `fused_gr.cu:1258-1271`; `per_dev[dev] = ... gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;`
  (`:1269`).
- **ON:** gfx12. **gfx1101:** OFF; `STRATA_GR_NORM_FAST=1` (HIP reads the env first, `:1261-1263`).
- **Plausibility:** (RDNA3) a register-vs-shared reduction, same wave32/64 KiB-LDS shape; no
  gfx12-only instruction. **A/B:** `STRATA_GR_NORM_FAST=1`.
- **Strength:** HARD.
- **Category:** fusion / memory traffic. **Plausibility:** register-vs-shared reduction, same wave32/LDS shape. **A/B:** `STRATA_GR_NORM_FAST=1`.

### A5. STRATA_QFUSE — STRUCTURAL (gfx1151 table only)
- **What:** "activation q8_1 images written by their producers (the GDN output norm) — the same
  bytes" (`src/core/verify.cpp:193-195`).
- **Evidence:** `g_qfuse()` is opt-in on every card (`verify.cpp:318`); only the gfx1151 table sets it
  (`arch_defaults.cpp:132`). **ON:** gfx1151. **gfx1101:** OFF; `STRATA_QFUSE=1`.
- **Plausibility:** (RDNA3) same producer-writes-image idea as A3, generic HIP, measured on gfx1151
  only. **A/B:** `STRATA_QFUSE=1`. **Strength:** STRUCTURAL.
- **Category:** fusion / quant. **Plausibility:** producer-written q8_1, generic HIP; measured on gfx1151 only. **A/B:** `STRATA_QFUSE=1`.

### A6. STRATA_GU_SWIGLU — HARD (fusion / MoE; CUDA sm120 default)
- **What:** gate/up + SwiGLU + q8_1 blocks in one launch (`src/kernels/cuda/iq_kernels.cu:6688-6692`).
- **Evidence:** `iq_kernels.cu:6696-6711`: env first; `#if defined(__HIPCC__) return false;` else
  `sm120_default(...) ? 2 : 1`. **ON:** CUDA sm_120. **gfx1101:** OFF; `=1` works on HIP because
  the env is read before the `__HIPCC__` branch.
- **Plausibility:** (RDNA3) pure launch fusion over the same expert rows; bitwise per the comment.
  **A/B:** `STRATA_GU_SWIGLU=1`. **Strength:** HARD (default differs; CUDA-measured).
- **Category:** fusion / MoE. **Plausibility:** three kernels folded over the same expert rows; bitwise per the comment. **A/B:** `STRATA_GU_SWIGLU=1`.

### A7. STRATA_GR_V3 — HARD (memory traffic; CUDA sm120 default)
- **What:** the stream-split hyper-connection read, two kernels, another summation order
  (`fused_gr.cu:3487-3495`).
- **Evidence:** `gr_v3_default_on()` returns false under `__HIPCC__` (`:3496-3499`), but the caller
  uses `v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3)` (`:3548-3552`), so `=1` forces it.
  Default ON only for CUDA sm_120 >13 GiB (`sm120_series.hpp:64-69`).
- **ON:** CUDA sm_120. **gfx1101:** OFF; `STRATA_GR_V3=1` forces. Measured −3/−5.9% on sm_86 and
  mixed on an RTX 3060, so this is a true A/B, not a likely win. **A/B:** `STRATA_GR_V3=1`.
- **Strength:** HARD (default differs), plausibility low.
- **Category:** memory traffic. **Plausibility:** another summation order; measured mixed/negative on sm_86, so a true A/B. **A/B:** `STRATA_GR_V3=1`.

### A8. STRATA_SIDE_MIXER — HARD (fusion / scheduling; CUDA defaults)
- **What:** the mixer's input-only work on branches of the verify graph, `=1`/`=2`
  (`verify.cpp:268-272`).
- **Evidence:** `verify.cpp:272-288`: env wins; `#if defined(STRATA_USE_HIP) ... return 0;`
  otherwise `sm120_default` → 2. `nv_defaults.cpp:29,42` also sets 2 on sm_86/sm_60.
- **ON:** CUDA sm_120/sm_86/sm_60. **gfx1101:** OFF; `STRATA_SIDE_MIXER=2` works (env read first).
- **Plausibility:** (RDNA3) HIP graph branch nodes are supported; the win is scheduling, not MMA.
  **A/B:** `STRATA_SIDE_MIXER=2`. **Strength:** HARD.
- **Category:** fusion / scheduling. **Plausibility:** HIP graph branch nodes; scheduling not ISA. **A/B:** `STRATA_SIDE_MIXER=2`.

### A9. STRATA_GR_UP_WIDE — STRUCTURAL (CUDA-only)
- **Evidence:** `fused_gr.cu:453-456`: `#if defined(__HIPCC__) ... return false;` ("A HIP build never
  takes it"). Default on CUDA sm_120 (`sm120_series.hpp:97-99`). **gfx1101:** no path; needs a HIP
  port. **Strength:** STRUCTURAL.
- **Category:** memory traffic. **Plausibility:** latency-hiding is portable, but the CUDA kernel has no HIP path. **A/B:** none (rebuild/port).
- **ON:** CUDA sm_120 (default). **gfx1101:** no HIP path (hard false).

### A10. STRATA_GR_UP75 / STRATA_GR_DOWN_TG — STRUCTURAL (CUDA-only)
- **Evidence:** `fused_gr.cu:1287-1292` (`#if defined(__HIPCC__) return false;`) and
  `:1303-1310` (`#if defined(__HIPCC__) (void) ct; return 0;`). Defaults on sm_75/sm_120.
  **gfx1101:** compiled out. **Strength:** STRUCTURAL.
- **Category:** fusion / launch shape. **Plausibility:** CUDA-only kernels; no gfx1101 path. **A/B:** none (rebuild/port).
- **ON:** CUDA sm_75 / sm_120. **gfx1101:** compiled out (hard false / 0).

### A11. STRATA_PF_GEMM + STRATA_PF_PAD — STRUCTURAL / HARD (prompt GEMM)
- **What:** the gfx11 128×256 WMMA prompt GEMM and padded row strides. `PF_PAD` is inert without
  `PF_GEMM`.
- **Evidence:** `prefill/gemm.cu:1168-1176` (`pf_on` opt-in), `prefill/prefill.cpp:511-519` (pad
  needs both and the gfx11 product); table `arch_defaults.cpp:121` (PF_PAD on gfx1151) and
  `:185-191` (PF_GEMM in the integrated set). `docs/AMD_HIP.md:295`: "gfx11 only, Off".
- **ON:** gfx1151 (PF_PAD, with PF_GEMM when integrated), gfx1103/gfx1150 iGPUs.
  **gfx1101:** OFF, both opt-in; `strata_pf_gemm_f16_ld` runs on any `gfx_arch_is_gfx11_wmma` device.
- **Plausibility:** (RDNA3) the kernels are built for gfx11 and the gfx1151 measurement says hipBLAS
  runs 5 TFLOPS against 20–40 for this kernel; on a discrete 7800 XT with the new hipBLASLt table
  the comparison changes, but this is the biggest prompt-GEMM A/B. Bit-changing/rounding-level.
- **A/B:** `STRATA_PF_GEMM=1` (+ `STRATA_PF_PAD=1`, `STRATA_PF_SWITCH_MIN_T=4096`).
- **Strength:** STRUCTURAL (no gfx1101 default) with HARD sub-evidence for the gfx1151-only PF_PAD.
- **Category:** build / memory traffic. **Plausibility:** the gfx11 WMMA GEMM measured 20-40 vs hipBLAS 5 TFLOPS on gfx1151; rounding-level. **A/B:** `STRATA_PF_GEMM=1 STRATA_PF_PAD=1`.

### A12. STRATA_ONE_TOKEN_COMMIT — HARD (fusion / launch)
- **What:** a one-token window's graph advances its own GDN conv/recurrence state instead of
  launching the commit graph after it (`verify.cpp:565-580`, `:1385`, `:4043`, `:4218`).
- **Evidence:** `verify.cpp:566-573`: `#if defined(STRATA_USE_HIP) ... const char* v =
  std::getenv("STRATA_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1); return v != nullptr &&
  std::atoi(v) != 0;` versus CUDA `return v == nullptr || std::atoi(v) != 0;`.
- **ON:** CUDA (default on). **gfx1101:** OFF; `STRATA_ONE_TOKEN_COMMIT=1` is a live HIP opt-in.
- **Plausibility:** (RDNA3) one fewer graph launch per decode token; the same ~2.4 µs node argument
  as A1. The HIP default is conservative, not a measured hardware limit. **A/B:** `=1`.
- **Strength:** HARD.
- **Category:** fusion / launch. **Plausibility:** one fewer graph launch per decode token; the HIP default is conservative. **A/B:** `STRATA_ONE_TOKEN_COMMIT=1`.

### A13. STRATA_GR_FAST (the latency-hidden HC norm/up kernels) — HARD, compile-time
- **What:** `gr_norm_fast_kernel` / `gr_up_fast_kernel`: the norm's 10 float4 of R/bo/w_norm are
  loaded before use and `xn` stays in registers instead of a 40 KB store+re-read; the up GEMM
  preloads a warp's 8 rows (`fused_gr.cu:1489-1500`).
- **Evidence:** `fused_gr.cu:37-42`:
  `#if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__) #define STRATA_GR_FAST_BUILD 1 #else 0`.
  The launches are `#if STRATA_GR_FAST_BUILD` (`:1242-1244`, `:1427-1431`).
- **ON:** the gfx906 compat build and every CUDA build; `STRATA_GR_FAST` default 1.
- **gfx1101:** the fast kernels are **not in the binary**; the older `gr_norm_multi` / `gr_up_wide`
  / `gr_up_q32` paths run. No runtime switch on gfx1101 (`STRATA_GR_FAST` is compiled out).
- **Plausibility:** (RDNA3) latency hiding and register reuse, architecture-neutral; built for gfx906
  and CUDA, never enabled for gfx11. This is the same "redundant read/write" family as A4 but at
  compile time. A port/rebuild is needed. **A/B:** none; rebuild.
- **Strength:** HARD (the sibling path exists only for other targets).

### B. Prompt GDN fusions (gfx12 + gfx1151 defaults; gfx1101 absent)

All five are in the gfx12 table (`arch_defaults.cpp:40-46`) and the gfx1151 table (`:113-119`), and
none is in the gfx1101 table (`:97-106`). The kernels are AMD-only and bitwise/exact per the tables'
own comments. Category: fusion / memory traffic / GDN prompt.

#### B1. STRATA_GDN_HEAD
- **Evidence:** read at `src/prefill/kernels.cu:2816-2823` ("four lanes per column + the grid-stride
  norm, the same bits"); default only via the tables. **ON:** gfx12, gfx1151. **gfx1101:** OFF;
  `STRATA_GDN_HEAD=1`. **Plausibility:** same wave32 recurrence/LDS budget; high.
  **A/B:** `STRATA_GDN_HEAD=1`. **Strength:** HARD.
- **Category:** fusion / GDN prompt. **Plausibility:** four lanes a column, grid-stride norm; bitwise and same LDS budget. **A/B:** `STRATA_GDN_HEAD=1`.

#### B2. STRATA_GDN_PP=2
- **Evidence:** `prefill/kernels.cu:2718-2724` (`pp == 2` → two columns per lane); tables
  `arch_defaults.cpp:42,116`. **ON:** gfx12, gfx1151. **gfx1101:** OFF; `STRATA_GDN_PP=2`.
  **Plausibility:** register/shuffle layout, bitwise. **Strength:** HARD.
- **Category:** fusion / GDN prompt. **Plausibility:** two columns per lane; register/shuffle layout, bitwise. **A/B:** `STRATA_GDN_PP=2`.

#### B3. STRATA_GDN_CONVL2
- **Evidence:** `prefill/kernels.cu:2664-2674` (conv + q/k L2 norm in one kernel,
  `gdn_conv_l2_kernel`); tables `:43,117`. **ON:** gfx12, gfx1151. **gfx1101:** OFF;
  `STRATA_GDN_CONVL2=1`. **Plausibility:** one launch saved per layer. **Strength:** HARD.
- **Category:** fusion / GDN prompt. **Plausibility:** conv + q/k norm in one launch; one launch saved per layer. **A/B:** `STRATA_GDN_CONVL2=1`.

#### B4. STRATA_GDN_NOY
- **Evidence:** `prefill/kernels.cu:2726-2733` (no dead FP32 store of the norm); tables `:44,118`.
  **ON:** gfx12, gfx1151. **gfx1101:** OFF; `STRATA_GDN_NOY=1`. **Plausibility:** removes a dead
  write. **Strength:** HARD.
- **Category:** memory traffic / GDN prompt. **Plausibility:** removes a dead FP32 store of the norm. **A/B:** `STRATA_GDN_NOY=1`.

#### B5. STRATA_CVEC_FUSE
- **Evidence:** `prefill/prefill.cpp:505` (`v && e[0]=='1'`); tables `:45,119` ("a steered layer's
  write, control vector and next norm in one pass"). **ON:** gfx12, gfx1151. **gfx1101:** OFF;
  `STRATA_CVEC_FUSE=1`. **Plausibility:** three launches into one, only for steered layers.
  **Strength:** HARD.

### C. Attention / prompt matrix cores
- **Category:** fusion / GDN prompt. **Plausibility:** write + control vector + next norm in one pass; only for steered layers. **A/B:** `STRATA_CVEC_FUSE=1`.

#### C1. STRATA_HIP_WMMA — HARD
- **What:** QSA prompt attention on matrix cores (INT8-KV kernel; the gfx11 fragment layout is
  implemented and compiled, `qsa_prompt_attn.cu:1892-1900`).
- **Evidence:** `src/kernels/cuda/qsa_prompt_attn.cu:2236-2296`:
  `arch[dev] = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 2 :
  gfx_arch_is_gfx11_wmma(...) ? 1 : 3;` (`:2260-2261`); `return arch == 2 &&
  strata::core::kGfx12PromptDefaultsOn;` (`:2295`). Platform rule
  `include/strata/core/gfx12_platform_defaults.hpp:10-15` (Linux on, Windows opt-in).
- **ON:** gfx12 Linux (unset). **gfx1101:** OFF on every OS; `STRATA_HIP_WMMA=1`; `=auto` is
  gfx12-only (`hip_wmma_auto_pick` returns false for arch 1, `:2282-2287`). Secondary effect: with
  `=1` the prompt expert ring is sized at 96 slots (`prefill.cpp:357-358`).
- **Plausibility:** (RDNA3) the gfx11 WMMA layout is written for this exact instruction; RDNA4 measured
  +17–31% prompts on the same kernel family. Not bitwise (KL 0.0003 on R9700), so score with KL/ids.
  **A/B:** `STRATA_HIP_WMMA=1` (and `STRATA_PA_FAST=1` for single-FP16 q/p). **Strength:** HARD.
- **Category:** attention. **Plausibility:** the gfx11 WMMA fragment layout is implemented and compiled for gfx1101; RDNA4 measured +17-31%. **A/B:** `STRATA_HIP_WMMA=1`.

#### C2. STRATA_PF_FUSED — HARD (native IQ packs) / STRUCTURAL (Q2_0)
- **What:** fused int8 matrix-core prompt experts instead of MMQ.
- **Evidence:** `src/prefill/moe_fused_iq.cu:1929-1961`: unset → `d.w12` only
  (`if (env < 0) return d.w12;` `:1960`); the gfx11 `d.w11` device info and `native_w11_kernel` are
  compiled for gfx11 (`:1758-1770`). Non-native Q2_0 pack: `moe_fused.cu:677-694`
  (`#if defined(__HIPCC__) return v != nullptr && v[0] == '1';`). **Q2_0 coverage** excludes gfx11
  structurally: `moe_fused_iq.cu:1851` `|| (t == T_Q2_0 && dev_info().w12)`.
- **ON:** gfx12 Linux for IQ3_S/IQ3_XXS gate/up (and Q2_0 gate/up on Linux, `:1956`); CUDA sm120 for
  more formats. **gfx1101:** OFF; `STRATA_PF_FUSED=1` enables the generic formats; **Q2_0 gate/up
  cannot be enabled even with `=1`** on gfx1101 (needs a predicate change).
- **Plausibility:** (RDNA3) the same gfx11 WMMA expert kernels; RDNA4 measured +13–20% prompts.
  Not bitwise (int8 rounding), KL/task-gated. **A/B:** `STRATA_PF_FUSED=1`
  (+ `STRATA_PF_FUSED_NATIVE=0` for the MMQ arm; `STRATA_PF_FUSED_KQ=1` for K-quants).
- **Strength:** HARD (IQ3_S/XXS) / STRUCTURAL (Q2_0).
- **Category:** MoE / attention. **Plausibility:** the same gfx11 WMMA expert kernels; RDNA4 +13-20% prompts. **A/B:** `STRATA_PF_FUSED=1`.

#### C3. STRATA_SCORES_THREAD — STRUCTURAL (not offered)
- **What:** the exact long-prompt QSA block scorer as a four-lanes-per-query kernel, bitwise the
  warp scorer.
- **Evidence:** `src/kernels/cuda/qsa_select.cu:1219-1232`:
  `arch = gfx_arch_is_gfx12(properties.gcnArchName) ? 2 : gfx_arch_is(properties.gcnArchName,
  "gfx1100") ? 1 : 0;` and the call at `:2127-2136` takes it only for `scores_thread_arch()==2` or
  (`thread_env==1` and `==1`).
- **ON:** gfx12 (default, ≥64 queries / ≥16,385 live blocks); gfx1100 only with `=1`.
  **gfx1101:** class 0 — **not offered**, and `STRATA_SCORES_THREAD=1` cannot enable it.
- **Plausibility:** (RDNA3) gfx1100 is the same wave32 RDNA3 part; this is a literal `"gfx1100"`
  special case, not a hardware property. The exact scorer was +8% (131K) to +15% (230K) prompt and
  3.6–4.4× in the scorer stage on RDNA4. The smallest useful change in this census is widening
  this line to gfx1101 / the RDNA3 family.
- **A/B:** `STRATA_SCORES_THREAD=1` (a no-op at tip). **Strength:** STRUCTURAL.
- **Category:** attention. **Plausibility:** gfx1100 is the same wave32 part; the exclusion is a literal string match, not hardware. **A/B:** none (`STRATA_SCORES_THREAD=1` is inert; one-line widening needed).

#### C4. STRATA_QL_PA_WMMA_K8V4 — HARD (opt-in everywhere)
- **Evidence:** `qsa_prompt_attn.cu:2299-2313`: `=1` only, "never run on an AMD card; the RX 7000 /
  9000 kits' experimental switch"; `hip_wmma_arch(dev) != 3` (gfx11/gfx12). **ON:** nowhere by
  default. **gfx1101:** `=1` (only for `--kv k8v4` caches). **A/B:** `STRATA_QL_PA_WMMA_K8V4=1`.
  **Strength:** HARD (default off) / NOTE (unmeasured).
- **Category:** attention / quant. **Plausibility:** only for k8v4 caches; unmeasured on AMD. **A/B:** `STRATA_QL_PA_WMMA_K8V4=1`.

#### C5. STRATA_SELECT_WMMA — NOTE / low
- **Evidence:** `qsa_select.cu:2207-2213`: opt-in on AMD including gfx12 ("it selects slightly
  differently ... so the default keeps the warp kernel"). The integrated prompt set turns it on for
  gfx1103/gfx1150/gfx1151 (`arch_defaults.cpp:189`), and `sel_gfx12_device()` accepts gfx11
  (`qsa_select.cu:454-459`). **gfx1101:** opt-in `=1`; not reported as a strong gap.
- **Strength:** NOTE.
- **Category:** attention. **Plausibility:** opt-in on every backend; the integrated prompt set turns it on for gfx1103/1150/1151. **A/B:** `STRATA_SELECT_WMMA=1` (quality check).
- **ON:** opt-in on all HIP; integrated gfx1103/1150/1151 get it by default. **gfx1101:** opt-in only.

#### C6. STRATA_GDN_CHUNKED — HARD (CUDA default; HIP opt-in)
- **Evidence:** `prefill/kernels.cu:1196-1209` (CUDA ≥128 SMs default; `=2` forces); HIP gfx11 path
  `:1268-1300`; `docs/AMD_HIP.md:314-322` (accepts gfx1100–1102, gfx1150/1151; measured only on
  gfx1151; +1.5–2.1% prompts; KL 0.004–0.007). **ON:** CUDA ≥128 SMs. **gfx1101:** opt-in `=1`
  (works). **Plausibility:** rounding changes; the gfx1151 gain was ~2%, so a real but modest A/B.
  **A/B:** `STRATA_GDN_CHUNKED=1`. **Strength:** HARD.
- **Category:** attention / GDN prompt. **Plausibility:** 16-token WMMA chunks; rounding changes, ~2% on gfx1151. **A/B:** `STRATA_GDN_CHUNKED=1`.

#### C7. STRATA_ATTN_DAILY — STRUCTURAL (CUDA-only)
- **Evidence:** `qsa_decode_attn.cu:832-858`: `#if defined(__HIPCC__) return false;` ("CUDA only");
  default on sm120/sm86/sm60 (`nv_defaults.cpp:30`, `sm120_series.hpp:8`). **gfx1101:** compiled
  out, no runtime switch. **Strength:** STRUCTURAL.
- **Category:** attention. **Plausibility:** CUDA-only device code; no gfx1101 path. **A/B:** none (rebuild/port).
- **ON:** CUDA sm120/sm86/sm60. **gfx1101:** `#if __HIPCC__ return false` (no path).

#### C8. STRATA_QSA_ROWS — HARD (sm86 default; HIP opt-in)
- **Evidence:** `qsa_select.cu:2097-2100` (`v[0]=='1'` only); default in `nv_defaults.cpp:32` for
  sm_86; "exactly ... the same bits". **ON:** sm_86. **gfx1101:** opt-in `=1`; the rows kernel is
  compiled on HIP. **Plausibility:** decode batches ≤4 queries (the Sync window is 2–8 rows), fewer
  issue slots, bitwise. **A/B:** `STRATA_QSA_ROWS=1`. **Strength:** HARD.
- **Category:** attention. **Plausibility:** <=4-query batches (the Sync window is 2-8 rows), fewer issue slots, bitwise. **A/B:** `STRATA_QSA_ROWS=1`.

#### C9. DS4_FAST_ATTN — HARD
- **What:** the DeepSeek-V4.1 chunked prompt attention on the matrix cores
  (`sparse_attn_wmma_kernel`), replacing the scalar kernels.
- **Evidence:** `src/dsv41/ds4_kernels.cu:2030-2062`: "ON by default on gfx1200 / gfx1201 ... gfx11
  and gfx1151 (Strix Halo) are untested and keep the scalar kernels" (`:2033-2035`); rule
  `src/dsv41/ds4_experts_rule.hpp:179-183` (`return !v026 && gfx12;`).
- **ON:** gfx12 (DeepSeek engine). **gfx1101:** OFF; `DS4_FAST_ATTN=1`.
- **Plausibility:** (RDNA3) +14.7% prompt on 4×R9700 with KL 0.0003 vs the 0.006 gate; the gfx11 WMMA
  body is compiled (it includes `ds4_wmma.cuh`, whose gfx11 list includes gfx1101) but not selected.
  Decode stays scalar. **A/B:** `DS4_FAST_ATTN=1`. **Strength:** HARD.
- **Category:** attention. **Plausibility:** the gfx11 WMMA body is compiled; RDNA4 +14.7% at the same KL. **A/B:** `DS4_FAST_ATTN=1`.

#### C10. STRATA_ATTN_PRE75 — HARD (gfx103x default; gfx1101 opt-in)
- **What:** PR #540's decode attention chunk kernel: "fewer shuffles and less shared-memory traffic,
  bit for bit the kernel above" (`qsa_decode_attn.cu:455-465`), 8 cells/step with DPP.
- **Evidence:** `qsa_decode_attn.cu:877-889`:
  `cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;` … `return env == 1 ||
  cc[dev] == 2;`. **ON:** gfx103x. **gfx1101:** OFF; `STRATA_ATTN_PRE75=1` (built for all HIP except
  gfx906, `:464-468`).
- **Plausibility:** (RDNA3) bitwise, so low risk; the tuning was on an LDS-bound gfx103x, so the gain
  may be smaller on gfx1101. **A/B:** `STRATA_ATTN_PRE75=1`. **Strength:** HARD.
- **Category:** attention. **Plausibility:** bitwise PR #540 kernel; LDS/DPP tuning from gfx103x, so gain may be smaller. **A/B:** `STRATA_ATTN_PRE75=1`.

#### C11. QSA indexer score kernel — HIP scalar fallback — STRUCTURAL
- **What:** `native_qsa_score`: the CUDA build uses `ldmatrix`/`mma` tensor-core tiles; the HIP
  build is a serial 128-dim F32 dot per indexer head, four heads on four threads
  (`src/kernels/cuda/native_qsa_score.cu:38-151`, dispatch `:205-212`).
- **Evidence:** `#if !defined(__HIPCC__)` at `:38`; else branch `:146-149` and
  `scalar_score_kernel<<<...>>>(...)` at `:207-208`.
- **ON:** CUDA sm_80+. **gfx1101:** scalar fallback. No runtime switch.
- **Plausibility:** (RDNA3) the per-window indexer scorer is on the decode critical path; gfx1101 has
  WMMA/dot hardware and the engine already has a HIP wave32 score kernel elsewhere (C3). A wave32
  port is real work, but this is a genuine "HIP fallback is simpler/slower" item.
- **A/B:** none; rebuild. **Strength:** STRUCTURAL.

### D. MoE / expert kernels
- **Category:** attention. **Plausibility:** the per-window indexer scorer is decode-critical; gfx1101 has the dot/WMMA hardware. **A/B:** none (rebuild/port).

#### D1. STRATA_EXPERT_V2K — HARD
- **What:** V2K decode expert kernels (Q4_K/Q5_K gate-up + Q5_1/Q8_0 down) for UD-Q4_K_XL and the
  Qwen3.6 geometry.
- **Evidence:** `src/kernels/cuda/iq_kernels.cu:8950-8964`: env first; `#if defined(__HIPCC__) ...
  const bool g12 = ... gfx_arch_is_gfx12(p.gcnArchName); ... return g12;` (`:8957-8963`).
- **ON:** gfx12 (unset). **gfx1101:** OFF; `STRATA_EXPERT_V2K=1`. "every output the old kernels'
  bits" (`:8950`), +1.2% story / +0.8% code decode on R9700.
- **Plausibility:** (RDNA3) plain HIP kernels, no gfx12-only instruction in the V2K path; low risk.
  **A/B:** `STRATA_EXPERT_V2K=1`. **Strength:** HARD.
- **Category:** MoE / quant. **Plausibility:** plain HIP kernels, bitwise the old outputs; RDNA4 +0.8-1.2% decode. **A/B:** `STRATA_EXPERT_V2K=1`.

#### D2. STRATA_DS4_HIPK — HARD
- **What:** DeepSeek-V4.1 prompt expert tiles on the matrix cores. Two families: the gfx11
  register-weights tiles (mode 3) and the gfx12-only shared-memory weights kernel (mode 2,
  `ds4_iq_hip.inc:306`).
- **Evidence:** `src/dsv41/ds4_iq_hip.inc:237-268`: `v = gfx12 && !(e && e[0]=='0') ? 1 : 2;`
  (`:261`); for gfx11 `v = (e != nullptr ? e[0]=='1' : halo) ? 3 : 2;` (`:264-267`) (halo =
  gfx1151 only). **ON:** gfx12 (mode 1); gfx1151 (mode 3, "prompts +22..29% at the same KL"); other
  gfx11 opt-in. **gfx1101:** OFF; `STRATA_DS4_HIPK=1` (mode 2 is correctly refused on gfx11).
- **Plausibility:** (RDNA3) the register-weights gfx11 tiles are compiled for gfx1101; the gfx1151 win
  is large and KL-neutral; the 64 MB Infinity Cache favours the reuse. **A/B:** `=1`.
- **Strength:** HARD (mode 3).
- **Category:** MoE / quant. **Plausibility:** the gfx11 register-weight tiles are compiled; gfx1151 +22-29% prompts at the same KL. **A/B:** `STRATA_DS4_HIPK=1`.

#### D3. STRATA_GFX1151_EXP8 / STRATA_EXP_MODE=8 — STRUCTURAL
- **Evidence:** `iq_kernels.cu:8674-8709`: `gfx1151_exp8()` defaults true only on gfx1151;
  `exp_mode()` then returns 8 (`:8707`). `STRATA_EXP_MODE=8` returns 8 before the arch default
  (`:8692-8696`), so gfx1101 can force the same LDS layout (kernels compiled AMD-wide).
- **ON:** gfx1151. **gfx1101:** OFF; `STRATA_EXP_MODE=8`. **Plausibility:** mode 8 measured −6 to
  −25% gate/up on gfx1151, bitwise; same 64 KiB LDS. **A/B:** `STRATA_EXP_MODE=8`.
- **Strength:** STRUCTURAL.
- **Category:** MoE / fusion. **Plausibility:** mode 8 LDS fusion, bitwise; measured on gfx1151. **A/B:** `STRATA_EXP_MODE=8`.

#### D4. STRATA_Q6_PACKED — STRUCTURAL
- **Evidence:** `native_mmvq.cu:2952-2958` (`v[0]=='1'` only); gfx1151 table `arch_defaults.cpp:125`.
  **ON:** gfx1151. **gfx1101:** OFF; `STRATA_Q6_PACKED=1`. **Plausibility:** packed Q6_K head reads;
  the untested sibling of the BRIEF-neutral Q8_PACKED. **A/B:** `=1`. **Strength:** STRUCTURAL.
- **Category:** quant / memory traffic. **Plausibility:** packed Q6_K head reads; untested sibling of the neutral Q8_PACKED. **A/B:** `STRATA_Q6_PACKED=1`.

#### D5. STRATA_HCD_EXACT — STRUCTURAL (table solution mismatch)
- **What:** the HC down GEMM in hipBLASLt solution 1176/1177's k order.
- **Evidence:** `prefill/prefill.cpp:500` (opt-in); `prefill/gemm.cu:908-930` refuses unless
  `id == 1176 || id == 1177`. The gfx1151 table gives 1176 for N=320/K=10240
  (`tools/hip/gfx1151-hipblaslt-100401.txt`), while the committed gfx1101 table gives **2865**
  (`tools/hip/gfx1101-hipblaslt-100500.txt`: `bf16 320 10240 320 4096 2865`).
- **ON:** gfx1151 (with its table). **gfx1101:** OFF and cannot engage (warns "solution 2865, not
  1176/1177"). **Plausibility:** needs a gfx1101 table row calibrated to 1176/1177 or a re-derived
  exact kernel; not a default flip. **A/B:** `STRATA_HCD_EXACT=1` (expected no-op).
- **Strength:** STRUCTURAL.
- **Category:** fusion / memory traffic. **Plausibility:** the exact order is tied to hipBLASLt 1176/1177; gfx1101 table picks 2865. **A/B:** none (no-op at tip; needs a table/kernel re-tune).

#### D6. Q8_0 dense projections, one row per block — HARD
- **What:** the Q8_0 dense GEMV uses one row per block where measured faster.
- **Evidence:** `native_mmvq.cu:1335-1371`: `dev_class()` returns 1 for gfx12 (`:1348-1356`), 0 for
  gfx1101; `q8_0_rows1()` returns class 1/2 shapes (`:1360-1374`). Comment: gfx1201 qkv 73–79% →
  83–84% of 644 GB/s; gate 51–68% → 76–78%.
- **ON:** gfx12 (and sm_86). **gfx1101:** the automatic shape rule is unavailable; the global
  `STRATA_NO_MMVQ_ROWS2=1` **does** force one row for every multi-column launch
  (`native_mmvq.cu:1558-1572`, `rows1` is checked before `q8_0_rows1`), so the layout can be A/B'd
  even though the shape-scaled rule cannot.
- **Plausibility:** (RDNA3) a bandwidth/row-layout win, not an ISA feature; cheap A/B.
  **A/B:** `STRATA_NO_MMVQ_ROWS2=1`. **Strength:** HARD (automatic default differs).
- **Category:** quant / memory traffic. **Plausibility:** a bandwidth/row-layout win, not ISA; one row per block measured higher GB/s on gfx1201. **A/B:** `STRATA_NO_MMVQ_ROWS2=1`.

#### D7. Per-architecture MMVQ IL tables — STRUCTURAL (CUDA-only)
- **Evidence:** `native_mmvq.cu:3631-4045` is `#if !defined(__HIPCC__)`; tables keyed by compute
  capability (`kIlArch`, `:3900-3925`); HIP keeps native_mmvq's kernels (`:1590`). **gfx1101:** no
  HIP path; no runtime switch. **Strength:** STRUCTURAL.
- **Category:** quant. **Plausibility:** CUDA-only interleaved layout; no HIP path. **A/B:** none (rebuild/port).
- **ON:** CUDA (per-cc tables). **gfx1101:** no HIP path (whole block is `#if !defined(__HIPCC__)`).

#### D8. Native-pack Q2_0 gate/up coverage — STRUCTURAL
- See C2's Q2_0 sub-row: `moe_fused_iq.cu:1851` `(t == T_Q2_0 && dev_info().w12)` excludes gfx11
  even with `STRATA_PF_FUSED=1`. **Strength:** STRUCTURAL.
- **Category:** MoE / quant. **Plausibility:** the native Q2_0 kernel exists for gfx11 but coverage excludes it. **A/B:** none (`STRATA_PF_FUSED=1` cannot reach it; predicate change).
- **Evidence:** `moe_fused_iq.cu:1851` `|| (t == T_Q2_0 && dev_info().w12)`; **ON:** gfx12 only. **gfx1101:** Q2_0 gate/up not covered even with `STRATA_PF_FUSED=1`.

#### D9. STRATA_PF_WMMA — STRUCTURAL (CUDA-only)
- **Evidence:** `prefill/prefill.cpp:1388-1390`: `bool pf_wmma() { #if defined(__HIPCC__) return
  false;`. The CUDA tile dequantizes weights once into LDS per expert (`iq_kernels.cu:9326`).
  **ON:** CUDA opt-in `STRATA_PF_WMMA=1`. **gfx1101:** hard false; the nearest live switch is
  `STRATA_PF_FUSED=1` (C2). **Strength:** HARD (literal refusal) / STRUCTURAL (path).
- **Category:** MoE / quant. **Plausibility:** the CUDA tile has the same LDS-resident shape the gfx11 native path uses. **A/B:** nearest live switch `STRATA_PF_FUSED=1`.

#### D10. Trellis staging/sub-8 (`STRATA_TQ_STAGE`, `STRATA_TQ_SUB8`) — STRUCTURAL (CUDA-only)
- **Evidence:** `iq_kernels.cu:4354-4360`: `#if defined(__HIPCC__) return false;` (CUDA only; AMD
  keeps the old kernels). **gfx1101:** old trellis kernels; the env vars are ignored.
  **Plausibility:** only for TQ packs; LDS-resident table/sub-warp rows are portable in principle.
  **Strength:** HARD (literal refusal).
- **Category:** quant. **Plausibility:** LDS-resident codebook/sub-warp rows are portable in principle; TQ packs only. **A/B:** none (rebuild/port).
- **ON:** CUDA (default on; `STRATA_TQ_STAGE`/`STRATA_TQ_SUB8` opt out). **gfx1101:** old trellis kernels; env ignored.

#### D11. dsv41 IQ1_M fast table / persistent grids — STRUCTURAL (CUDA-only)
- **Evidence:** `src/dsv41/ds4_iq.cu:505-523`: `#if !defined(STRATA_USE_HIP)` gives `Fast<kIQ1_M>`
  an 8 KiB table and `kPersist=true`; the HIP side is empty and `kPersist=false`. **gfx1101:** release
  grids + generic decode. **Plausibility:** instruction-bound token kernels; 8 KiB fits 64 KiB LDS.
  **Strength:** STRUCTURAL.
- **Category:** quant. **Plausibility:** instruction-bound token kernels; 8 KiB fits gfx1101 LDS. **A/B:** none (rebuild/port).
- **ON:** CUDA. **gfx1101:** release grids + generic decode (no fast table/persist).

#### D12. STRATA_DS4_DQ_OLD — cross-check (favours gfx11)
- **Evidence:** `ds4_experts_rule.hpp:205-208` (`return v026 || gfx11;`), `ds4_iq.cu:1399-1415`
  (`strncmp(gcnArchName, "gfx11", 5)`). gfx1101 gets the gfx11 dequantizer by default; **not a gap**.

#### D13. DS4 trellis WMMA — STRUCTURAL (compile-time gfx12-only)
- **Evidence:** `ds4_tq.cu:24-26` (`#define DS4_TQ_WMMA 1` only for `__GFX12__`/gfx1200/1201); else
  the portable FMA lane mapping (`:10-17`). **gfx1101:** FMA path; only for TQ packs.
  **Strength:** STRUCTURAL.
- **Category:** quant / MoE. **Plausibility:** gfx11 has the same v_wmma f16 instruction with a different fragment layout; FMA path is slower. **A/B:** none (rebuild/port).
- **ON:** gfx12 (`__GFX12__`). **gfx1101:** portable FMA lane mapping.

#### D14. MoE WMMA occupancy table (3 vs 4 blocks/WGP) — STRUCTURAL
- **Evidence:** `src/prefill/moe_fused_iq.cu:1737-1743`:
  `static int occ_blocks(bool w12, int type, bool gu) { ... return w12 && gu && (type == T_IQ2_S ||
  type == T_IQ2_XS) ? 3 : 4; }`; `w12` is gfx12 only (`:1763`). gfx12 measured 3 better for IQ2_S/IQ2_XS
  (4K 8.80–8.93 ms at 4 vs 8.18–8.33 at 3; 16K −3%); gfx11 keeps 4 "measured on gfx1151".
- **ON:** gfx12 (3 for those types), gfx11 (4). **gfx1101:** 4; `STRATA_PF_OCC_W=3` A/B.
- **Plausibility:** 64 KiB LDS/workgroup and a smaller VGPR/SIMD budget than gfx12; the crossover may
  differ from both gfx1151 and gfx12. **Strength:** STRUCTURAL.

### E. Memory / serve / decode tuning
- **Category:** MoE. **Plausibility:** 64 KiB LDS/workgroup and a smaller VGPR/SIMD budget than gfx12; crossover may differ. **A/B:** `STRATA_PF_OCC_W=3`.

#### E1. STRATA_HC_Q8 — HARD
- **Evidence:** `src/core/native_dense.cpp:96-130`: unset = true on gfx1151 and gfx12, false
  elsewhere; `const bool g12 = ... gfx_arch_is_gfx12(...); return g12;` (`:119-127`).
- **ON:** gfx12 (unset, printed line) and gfx1151. **gfx1101:** OFF; `STRATA_HC_Q8=1`.
- **Plausibility:** +2.5–4% decode on RDNA4, +9.5% on Strix Halo; sizes, not instructions. Changes
  near-tie bits; KL-gate. **A/B:** `STRATA_HC_Q8=1`. **Strength:** HARD.
- **Category:** quant / memory traffic. **Plausibility:** sizes, not instructions; changes near-tie bits, KL-gated. **A/B:** `STRATA_HC_Q8=1`.

#### E2. PCIe share / miss split — HARD
- **Evidence:** `generate.cpp:2631-2637` (`pcie_share_gfx12_default()` = `decode_defaults_arch_ok()`,
  `:2602-2611`), `pcie_start_frac` (`defaults_026.hpp:31-36`: 0.15 on gfx12, 0.55 elsewhere), and
  the refinement fork `generate.cpp:2639-2660, 4759-4793`.
- **ON:** gfx12 native packs start at 0.15 and refine automatically. **gfx1101:** starts at 0.55;
  `STRATA_PCIE_FRAC_DEFAULT=auto` enables **only the refinement**, not the 0.15 start
  (`:2646-2649, :4793`).
- **Plausibility:** the gfx1100 author measured "no regression" at 0.15/64K (decode 65.4 vs 65.4);
  on a 16 GB card that streams more experts this is a real decode lever. **A/B:**
  `--pcie-frac 0.15` and/or `STRATA_PCIE_FRAC_DEFAULT=auto`. **Strength:** HARD.
- **Category:** memory traffic. **Plausibility:** miss-split tuning, not ISA; gfx1100 measured 0.15 as no regression at 64K. **A/B:** `--pcie-frac 0.15` (and/or `STRATA_PCIE_FRAC_DEFAULT=auto`).

#### E3. gfx12 16K `--prefill auto` chunk — HARD (Linux only)
- **Evidence:** `generate.cpp:3916-3928`: inside `#if defined(STRATA_USE_HIP) && !defined(_WIN32)`,
  requires `gfx_arch_is_gfx12(cp.gcnArchName)`; sets 16384. **ON:** gfx12 Linux. **gfx1101:** 8192;
  on Windows the block is compiled out for gfx12 too. **A/B:** `--prefill auto:16384` (or
  `STRATA_PREFILL_AUTO_MAX=16384`). **Strength:** HARD (Linux-only).
- **Category:** memory traffic. **Plausibility:** a bigger chunk streams missing experts fewer times; fit scan still protects VRAM. **A/B:** `--prefill auto:16384` (or `STRATA_PREFILL_AUTO_MAX=16384`).

#### E4. STRATA_MTP_HIP_PRIO — HARD
- **Evidence:** `src/core/mtp.cpp:485-499`: unset = `gfx_arch_is_gfx12(prop.gcnArchName);` the draft
  stream gets the highest-priority hardware queue. **ON:** gfx12. **gfx1101:** OFF;
  `STRATA_MTP_HIP_PRIO=1`. **Plausibility:** a queue-priority effect, not ISA; the R9700 draft wall
  went 5.8 → 3.5 ms. **A/B:** `=1`. **Strength:** HARD.
- **Category:** other / latency. **Plausibility:** a queue-priority effect, not ISA. **A/B:** `STRATA_MTP_HIP_PRIO=1`.

#### E5. STRATA_MTP_STAGE0 / pipeline-windows — HARD (multi-GPU)
- **Evidence:** `generate.cpp:2613-2621` (`mtp_first_default_on()` = gfx12) and `:5520-5531`
  (`on = on && decode_defaults_arch_ok()`). **ON:** gfx12 splits. **gfx1101:**
  `STRATA_MTP_STAGE0=1` / `--pipeline-windows 2`. **Strength:** HARD (multi-GPU only).
- **Category:** other / multi-GPU. **Plausibility:** scheduling across stages, not ISA. **A/B:** `STRATA_MTP_STAGE0=1` / `--pipeline-windows 2`.

#### E6. STRATA_TOPK_REG_MIN_BLOCKS — STRUCTURAL (gfx1151 tuning)
- **Evidence:** `qsa_select.cu:2917-2926`: default 7168 on HIP; gfx1151 table sets 4096
  (`arch_defaults.cpp:122`). **ON:** gfx1151. **gfx1101:** 7168; A/B
  `STRATA_TOPK_REG_MIN_BLOCKS=4096`. **Plausibility:** a pure crossover, CU-count-dependent; cheap
  sweep, not a claimed win. **Strength:** STRUCTURAL.
- **Category:** attention. **Plausibility:** a pure crossover constant that depends on CU/WGP count. **A/B:** `STRATA_TOPK_REG_MIN_BLOCKS=4096`.

#### E7. DS4_COPY_PIN — HARD
- **Evidence:** `ds4_experts_rule.hpp:165-170`: `return (arena_all_huge || (rdna4 && share >= 0.5))
  && have_chunks;`; caller `ds4_model.cu:4620-4626` passes `rdna4()`. **ON:** gfx12 share ≥0.5 (or
  any arch with huge pages). **gfx1101:** only huge pages; `DS4_COPY_PIN=1` forces.
  **Plausibility:** pinning the CPU lane's RAM copy removes a staging copy per prompt; a
  RAM/page-lock property, not ISA. **A/B:** `=1` (+ `DS4_COPY_PIN_RO=1`). **Strength:** HARD.
- **Category:** memory traffic. **Plausibility:** pinning the CPU lane copy removes a staging copy per prompt. **A/B:** `DS4_COPY_PIN=1`.

#### E8. DS4_ATTN_SLAB auto growth — STRUCTURAL
- **Evidence:** `ds4_experts_rule.hpp:135-155`; caller `ds4_model.cu:3071` passes
  `rdna4() ? share : 0.0`. **ON:** gfx12 share ≥0.5 gets min(chunk,1024) rows. **gfx1101:** gets 0
  → base 8 MB (the spare-VRAM 2048 branch still applies). **Plausibility:** on a single 16 GB card
  the share is likely <0.5, so the missing branch may not fire anyway; A/B `DS4_ATTN_SLAB=1024`.
  **Strength:** STRUCTURAL.
- **Category:** memory traffic / attention. **Plausibility:** the missing branch only fires when the card holds >=50% of experts. **A/B:** `DS4_ATTN_SLAB=1024`.

#### E9. DS4 staging ring small-ring branch — STRUCTURAL
- **Evidence:** `ds4_experts_rule.hpp:155-168`; caller `ds4_model.cu:3011` passes `rdna4()` as `hip`.
  **ON:** gfx12 share 0.5–0.82 → 128–512 MB ring. **gfx1101:** generic streamed ring (400–1200 MB).
  **Plausibility:** only when the card holds half the experts; a 16 GB 7800 XT will not for a
  multi-hundred-GB pack. Low. **A/B:** `DS4_RING_MB=128/256/512` (`ds4_model.cu:3126`), not an
  arch default. **Strength:** STRUCTURAL.
- **Category:** memory traffic. **Plausibility:** only matters when the card holds half the experts; a 16 GB card rarely does. **A/B:** `DS4_RING_MB=128/256/512`.

#### E10. STRATA_DS4_DSPARK_CUM — HARD
- **Evidence:** `ds4_experts_rule.hpp:185-188` (0.5 on gfx12, 0 elsewhere); caller
  `ds4_main.cpp:155-163`. **ON:** gfx12 DeepSeek drafter. **gfx1101:** 0.0; A/B
  `STRATA_DS4_DSPARK_CUM=0.5`. **Plausibility:** an acceptance rule, not hardware; +6.5% decode on
  one gfx1151 datapoint. **Strength:** HARD.
- **Category:** other / speculative decode. **Plausibility:** a host-side acceptance rule, not hardware. **A/B:** `STRATA_DS4_DSPARK_CUM=0.5`.

#### E11. STRATA_PREFILL_CPU_SHARE — HARD (CUDA default; HIP off)
- **Evidence:** `prefill/prefill.cpp:236-242`: "ON BY DEFAULT where it was measured (CUDA builds, one
  GPU, no batch slots) ... the layer split, batch slots and HIP stay off"; caller
  `generate.cpp:10541`. **ON:** CUDA. **gfx1101:** off unless `=auto`/a number.
- **Plausibility:** the CPU lane computes non-resident experts while the GPU works; the comment gives
  a path/measurement reason, not a hardware limit. **A/B:** `STRATA_PREFILL_CPU_SHARE=auto`.
  **Strength:** HARD.
- **Category:** memory traffic / prompt. **Plausibility:** the CPU lane computes non-resident experts while the GPU works; not a hardware limit. **A/B:** `STRATA_PREFILL_CPU_SHARE=auto`.

#### E12. STRATA_ROUTE_TAIL_SKIP — known/resolved caveat
- **Evidence:** `generate.cpp:12503-12544` via `decode_defaults_arch_ok()` (`:2602-2611`): default 7
  on CUDA and gfx12, off on gfx1101. The BRIEF lists "tail-skip R" as app/runtime-level resolved; the
  engine does gate the default, so this is recorded only as a cross-check, not a new candidate.
  **A/B:** `STRATA_ROUTE_TAIL_SKIP=7`.
- **Category:** memory traffic. **Plausibility:** recorded as a cross-check only; the engine does gate the default. **A/B:** `STRATA_ROUTE_TAIL_SKIP=7`.

#### E13. STRATA_WMMA_GEMM — HARD (opt-in on RDNA3)
- **Evidence:** `prefill/gemm.cu:1041-1048`, `:1168-1176`; the RDNA3/3.5 WMMA dense GEMM is
  `STRATA_WMMA_GEMM=1` opt-in on every card; `wmma_gemm.cu:45-56` runs it on
  `gfx_arch_is_gfx11_wmma`. **ON:** nowhere by default. **gfx1101:** opt-in.
- **Plausibility:** the kernel measured 20–40 TFLOPS vs hipBLAS 5 on gfx1151; on gfx1101 the new
  hipBLASLt table changes the comparison, but this is a strong prompt A/B. k order differs (KL).
  **A/B:** `STRATA_WMMA_GEMM=1` (+ `STRATA_WMMA_BF16=1`). **Strength:** HARD.
- **Category:** build / memory traffic. **Plausibility:** the RDNA3/3.5 WMMA GEMM; on gfx1151 20-40 vs hipBLAS 5 TFLOPS. **A/B:** `STRATA_WMMA_GEMM=1`.

#### E14. STRATA_HIP_QUEUE_PRIME — HARD (Linux gfx12 only; start-up)
- **Evidence:** `generate.cpp:3206-3236`: unset → Linux only and `gfx_arch_is_gfx12(...)`; `_WIN32`
  returns early (`:3217-3218`), but an explicit spec bypasses that return. **gfx1101:**
  `STRATA_HIP_QUEUE_PRIME=nn` (Linux; explicit spec works on Windows too in principle).
  **Plausibility:** fixes a 13% start-to-start prompt variance from queue placement; not ISA.
  On pen's Windows PC the automatic default is moot. **Strength:** HARD (Linux default).
- **Category:** other / start-up. **Plausibility:** fixes queue-placement variance, not ISA; Linux default only. **A/B:** `STRATA_HIP_QUEUE_PRIME=nn`.
- **ON:** gfx12 Linux (unset default). **gfx1101:** off; explicit `nn` works.

#### E15. STRATA_MTP_SIDE_STREAM — HARD (gfx103x only)
- **Evidence:** `mtp.cpp:513-524`: only `strncmp(gcnArchName, "gfx103", 6) == 0` creates the side
  stream by default; `STRATA_MTP_SIDE_STREAM=1` forces it. **ON:** gfx103x. **gfx1101:** OFF.
  **Plausibility:** gfx103x gained in the prompt's "wait copy" phase; gfx11 queue behaviour differs
  and the comment says no other HIP card does it. Low/negative expected value. **Strength:** HARD.
- **Category:** other / memory traffic. **Plausibility:** gfx103x-specific prompt stream; likely negative on gfx11. **A/B:** `STRATA_MTP_SIDE_STREAM=1`.

#### E16. gfx1101 hipBLASLt table: present, but the `auto` policy and version scope — known/resolved caveat
- **Evidence:** `tools/hip/gfx1101-hipblaslt-100500.txt` exists (30 data rows, header line 1). The
  loaders accept it (`hipblaslt_tuning.hpp:51-66`; `strata_control/hipblaslt_tuning.py:header_ok`).
  But `AUTO_USES_TABLE=False` / `AUTO_ARCHS=("gfx1151",)` (`hipblaslt_tuning.py:33-36`) means the app
  does not pass it to the engine in `auto` mode; `STRATA_HIPBLASLT_TABLE=on` is needed.
  Also, gfx1101 has only the **100500** table; the Linux `rx7900` package bundles hipBLASLt 100200,
  for which no gfx1101 table exists (`tests/terminal/test_hipblaslt_tuning.py:29-31` is stale and
  expects only gfx1100/gfx1151). Two bf16 `n=1,k=2560` shapes present in the gfx1100/gfx1151/1201
  100500 tables are missing from gfx1101's, so those calls fall back to plain hipBLAS.
- **BRIEF status:** app/runtime level, known/resolved — **not counted as a new candidate**. Recorded
  because it changes the expected value of every prompt-GEMM A/B above.
- **A/B:** `STRATA_HIPBLASLT_TABLE=on` (Windows 100500) versus unset; `STRATA_HIPBLASLT_VERBOSE=1`.
- **Category:** build / other. **Plausibility:** recorded as a cross-check; app/runtime policy, not a new engine gate. **A/B:** `STRATA_HIPBLASLT_TABLE=on`.

#### E17. DS4 experts-per-word "Faster mode" on multi-GPU RDNA3 — STRUCTURAL
- **Evidence:** `ds4_experts_rule.hpp:39-44`; caller `ds4_model.cu:2142`:
  `const bool multi_rdna4 = rdna4() && devs.size() >= 2 && gpu_expert_share() >= 0.5;`.
  **ON:** multi-RDNA4 or small/integrated cards get 5 experts; a 2× gfx1101 box (32 GB) does not.
  **gfx1101:** a single 16 GB 7800 XT already qualifies through `vram_bytes <= 16 GiB`.
- **Plausibility:** 4×R9700 measured 5 vs 6 experts +6% prompt / +4% decode; a 2× gfx1101 box holding
  most experts could see the same bandwidth saving. **A/B:** `--experts 5` (`DS4_TOPK=5` for a test).
  **Category:** MoE. **Strength:** STRUCTURAL.

### F. Compile-time / HIP-wide fallbacks (class 2) — gfx1101 affected, mostly no switch

| # | Feature | Evidence (file:line + quote) | ON at | gfx1101 state | Category | RDNA3 plausibility | A/B | Strength |
|---|---|---|---|---|---|---|---|---|
| F1 | Interleaved Q8_1 multi-column decode (`native_mmvq_il`) | `native_mmvq.cu:1590` `#if !defined(__HIPCC__)`; `:4029-4036` HIP stubs `throw ...("native_quantize_q8_1_il is CUDA only")` | CUDA | no interleaved path; per-column kernels | quant | CUDA-only interleaved layout; no HIP path. | none (rebuild) | STRUCTURAL |
| F2 | `copy_from_mapped_multi` fusion | `elementwise.cu:458-487` one CUDA kernel vs `:500-508` `#if defined(__HIPCC__) ... one copy a launch` | CUDA | 2–7 launches per call (`mtp.cpp:1353,1389`) | fusion / memory | the multi-copy kernel body is portable; saves 1-6 launches per window. | none (rebuild) | STRUCTURAL |
| F3 | Sampler / argmax multi-block | `verify_kernels.cu:877-881`: "an AMD card keeps the one-block row_top_prob and sampler_greedy_kernel"; the multi-block family is `#if !defined(__HIPCC__)` (`:880`) | CUDA | one 1024-thread block per row | other / build | HIP sampling fallback; one block per row. | none (rebuild) | STRUCTURAL |
| F4 | `nw_capped` VGPR cap | `moe_fused_iq.cu:1230-1242`: `#elif defined(__gfx1151__) && __clang_major__ == 23 ... #else return false;` | gfx1151/clang 23 | uncapped; `-DSTRATA_W_LB=N` only | build / MoE | a compiler/occupancy flag tuned on gfx1151; portable. | rebuild flag | STRUCTURAL |
| F5 | Persistent expert grid `wgp_blocks` | `moe_fused_iq.cu:1719-1730`, `moe_fused.cu:603-613`: 2 blocks/WGP, measured on gfx1151 (1/2/3/4 = 60.7/44.7/49.9/45.2 ms) | gfx1151 (measured) | same 2×occ formula, unmeasured | MoE / build | gfx1151-tuned occupancy; gfx1101 CU/WGP differs. | `STRATA_PF_OCC=N` | STRUCTURAL |
| F6 | `--vram-elastic` segmented expert cache | `expert_cache.cpp:6-7` `#define STRATA_EC_NO_VMM 1` on HIP; `:410-413` "CUDA-only for now" | CUDA VMM | refused at open | memory | CUDA VMM feature; HIP port is a project, not a switch. | none | STRUCTURAL |
| F7 | Pack trellis codebook (`tq_lut_f16.bin`) | `tq_lut_device.cu:21-26`: `#elif defined(__HIPCC__) ... "a pack's own trellis codebook ... is not supported on HIP yet"` | CUDA | unsupported | quant | TQ packs only; CUDA codebook upload path. | none | STRUCTURAL |
| F8 | `-ffp-contract=off` on HIP for Q8_K quantize / embedding | `CMakeLists.txt:622-626`: `set_source_files_properties(... elementwise.cu quantize_act.cu ... "-ffp-contract=off")` | CUDA keeps contraction | FMA contraction disabled in hot loops | build / quant | tie-safety blocks FMA contraction in hot loops. | rebuild flag | NOTE |
| F9 | `cp.async` LDS staging of the HC up weights | `fused_gr.cu:1005-1012`: `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)` else plain float4 copy | CUDA sm_80+ | synchronous load/store | memory | AMD has no cp.async; direct-to-LDS is possible. | none | STRUCTURAL |
| F10 | `STRATA_ATTN_DAILY` / `STRATA_PDL` / `STRATA_FUSE_DECODE` / `STRATA_PROMPT_ATTN_IMMA` / `STRATA_SELECT_LONG` / `STRATA_TOPK_MULTI` / `STRATA_GRAPH_PRIO` | `qsa_decode_attn.cu:839-840`; `pdl.hpp:31-32`; `fuse_decode.hpp:1-9`; `sm120_series.hpp:71-74`; `qsa_select.cu:190-215,3031-3044`; `verify.cpp:299-305` | CUDA (or CUDA experimental) | compiled out / no path | build / other | CUDA-only features with no HIP equivalent. | none | NOTE/STRUCTURAL |
| F11 | HIP deep-context top-k one-read/sample path | `qsa_select.cu:2945-2953`: the sample+wide one-read path is `#if !defined(__HIPCC__)`; HIP uses the wide kernel (6× score reads) | CUDA | wide/ref path | attention / memory | HIP wide kernel reads scores ~6x; one-read path CUDA. | `STRATA_TOPK_STREAM` only picks wide/reg | STRUCTURAL |
| F12 | `__nanosleep` backoff in device spin loops | `ds4_gguf.cu:646`, `ds4_kernels.cu:1469,1701,1742`: `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700` → `__nanosleep` | CUDA sm_70+ | busy-poll (`__nanosleep` mapped in `intrinsics.hpp:169` but not used) | other | busy-poll vs nanosleep backoff; small power/latency effect. | none | NOTE |
| F13 | `STRATA_HC_PERSIST` one-launch persistent HC read | `fused_gr.cu:3996` `#if defined(__GFX11__) \|\| defined(__GFX12__)` → `bar[48]=1; return false`; `:4303-4306` `if (gfx_arch_is_gfx12(...) \|\| gfx_arch_is_gfx11_wmma(...)) { ... "gfx11 / gfx12 have no s_memrealtime ..." return; }` | gfx103x (and CUDA clock64) | refused on the whole gfx11 family; `STRATA_HC_PERSIST=1` logs and returns | memory / fusion | no `s_memrealtime` on gfx11/12; a bounded spin count would be portable, but the code declines | none on gfx1101 (rebuild/port) | STRUCTURAL |

Also: **Windows soft-pin reserve** is CUDA-Windows-only (`include/strata/core/pin_budget.hpp:92`:
`#if defined(_WIN32) && !defined(STRATA_USE_HIP) ... return 640;`). gfx1101 on Windows gets 0 reserve;
`STRATA_PIN_RESERVE_MIB=640` is the env. This is pinned-memory handling, which the BRIEF lists as
app/runtime-resolved — recorded as a cross-check only.

### G. Explicit notes / docs (class 5)

- **G1. "gfx1101 has none" hipBLASLt table — NOTE (contradicted).** `docs/AMD_HIP.md:475` says so, but
  `tools/hip/gfx1101-hipblaslt-100500.txt` exists at this tip (30 shapes) and
  `hipblaslt_tuning.hpp:58-63` accepts RDNA3 siblings. The doc is stale.
- **G2. "gfx11 and gfx1151 are untested" — NOTE (points at C9).**
  `src/dsv41/ds4_kernels.cu:2033-2037` is a direct statement of the DS4_FAST_ATTN gap.
- **G3. "Other wave32 parts have no measurement" — NOTE (points at C3).**
  `src/kernels/cuda/qsa_select.cu:1220-1221`, combined with `:1232` returning 0 for gfx1101 (a
  structural exclusion, not merely unmeasured).
- **G4. "gfx11 (RDNA3/RDNA3.5): only on request" — NOTE (points at C1).**
  `qsa_prompt_attn.cu:2236-2237`.
- **G5. RX 7000 not run by maintainers — NOTE.** `docs/TEST_REQUESTS.md:18`; `docs/AMD_HIP.md:32-36`
  (gfx1101 "Validated by its owner", gfx1102 "Reported working, not validated");
  `docs/AMD_HIP.md:401-402` (vision reader not run on RDNA3).
- **G6. Docs contradicted by the tip** (cross-check): (a) `AMD_HIP.md:80,475,625-633` says the
  Windows `rdna3` package carries no gfx1101 table, while `tools/hip/gfx1101-hipblaslt-100500.txt`
  exists and `stage_tables()` copies it (`tests/terminal/test_hipblaslt_tuning.py:29` still expects
  only gfx1100/gfx1151 and would fail at this tip);
  (b) `AMD_HIP.md:86` says only gfx1151 uses a table by default, while `prefill/gemm.cu:304-312`
  auto-loads any `<arch>-hipblaslt-<version>.txt`; (c) `docs/EXPERTDEC.md:3` says "CUDA only" while
  the gfx12 table sets `STRATA_EXPDEC=1` (and BRIEF says it was neutral on gfx1101);
  (d) `prefill.cpp:112-113` says fused int8 experts are "CUDA-only", but `CMakeLists.txt:2355-2402`
  builds them for HIP; (e) `generate.cpp:16805` calls `STRATA_REFILL_PARTS` "gfx1151's table" though
  no such arch-default entry exists; (f) `wmma_gemm.cu:1-8` says "gfx1100 only" while the runtime
  gate accepts all six gfx11 parts.

### H. Known / resolved cross-check (do NOT report as new findings)

- **The 8 gfx1101 switches** are exactly `arch_defaults.cpp:97-106`: `MMVF_ROWS`, `ATTN_LANECELL`,
  `ATTN_MERGE_V2`, `TSUM`, `LFUSE`, `PLE_BATCH`, `HEAD_MIX_MULTI`, `EXPERT_V2`. ✔
- **STRATA_GDN_SPLIT**: present in the gfx1151 table (`:131`); the gfx1101 comment (`:94-95`) records
  the drop (400 error with Sync-M's `--lookup-max-t 12`, windows >8). ✔
- **STRATA_QL_TQMIX_SMEM**: dropped on gfx1101; comment (`:95`) records 40.54 vs 42.45 tok/s (−4.5%). ✔
- **STRATA_EXPDEC**: in the gfx12 table (`:52`), absent from gfx1101's; BRIEF says it was measured
  neutral on gfx1101 and not adopted. ✔ (not reported new)
- **STRATA_Q8_PACKED**: gfx1151 table only (`:124`); BRIEF says neutral on gfx1101. ✔ (Q6_PACKED is
  the untested sibling, D4.)
- **gfx1101 hipBLASLt table**: `tools/hip/gfx1101-hipblaslt-100500.txt` exists; the loader accepts
  gfx1100/1101/1102 as one family (`hipblaslt_tuning.hpp:51-66`); the app-level `auto` policy is
  gfx1151-only (`strata_control/hipblaslt_tuning.py:33-36`). App/runtime level. ✔
- **KV cache formats / pinned-memory handling**: app/runtime level; only `pin_budget.hpp` cross-check
  above. ✔
- **Tail-skip R**: BRIEF lists it app/runtime; the engine does gate the default
  (`generate.cpp:2602-2611,12503-12544`) — recorded as E12 caveat, not a new candidate. ✔

## 3. Coverage (what was searched, and where no gap was found)

All work was read-only. Commands were `rg`/`grep -rn` over `src/`, `include/`, `cmake/`,
`CMakeLists.txt`, `docs/`, `packaging/`, `strata_control/`, `setup.py`, `tools/hip/`, with
`git log -1` / `git status --porcelain` before and after (clean).

**Patterns searched.**
- Arch names/prefixes: `gfx1101`, `gfx1100`, `gfx1102`, `gfx1103`, `gfx1150`, `gfx1151`, `gfx1152`,
  `gfx1200`, `gfx1201`, `gfx12`, `gfx11`, `gfx10`, `gfx9`, `RDNA3`, `RDNA4`, `rdna4`, `RDNA 3`.
- Arch predicates: `gfx_arch_is`, `gfx_arch_is_gfx11_wmma`, `gfx_arch_is_gfx12`,
  `gfx_arch_is_gfx12_wmma`, `gfx_arch_is_gfx1151`, `gcnArchName`, `gcn_arch`, `warpSize`,
  `integrated`, `major`, `minor`, `multiProcessorCount`.
- Default tables/functions: `arch_default_env`, `igpu_default_env`, `nv_default_env`,
  `apply_arch_defaults`, `apply_nv_defaults`, `sm120_default`, `sm75_default`, `defaults_026`,
  `_default(`, `_default_on(`, `_default_env(`, `default_on`, `_on()`.
- Compile gates: `#if defined(__gfx`, `#ifdef __HIP`, `#if !defined(__HIPCC__)`,
  `#if defined(__HIPCC__)`, `defined(STRATA_USE_HIP)`, `STRATA_HIP_GFX906`, `_WIN32`,
  `STRATA_EXPERIMENTAL_SM60`, `STRATA_WMMA_GFX11`, `STRATA_NAT_W11/12`, `DS4_TQ_WMMA`.
- Env switches: every `getenv("STRATA_` and `getenv("DS4_` site (1,037 + dsv41) filtered to files that
  also query an arch/device property; the full `STRATA_` token set is 1,088 names.
- Tuning tables: `tuning`, `TuningTable`, `hipblaslt`, `rocblas_tuning`, `solution`, `IlRows`,
  `kIlArch`, `wgp_blocks`, `occ_blocks`, `nw_capped`, `attn_slab`, `staging_ring`, `PF_OCC`,
  `TOPK_REG_MIN`, `MMVQ_IL`, `.txt` tables under `tools/hip`.
- Explicit notes: `not tested`, `untested`, `not measured`, `CUDA only`, `CUDA-only`, `only on
  request`, `opt-in`, `default off`, `no table`, `has none`, `not on RDNA3`, `TODO`, `FIXME`.

**File areas searched (all of `src/`, `include/`, `cmake/`, `CMakeLists.txt`, `docs/`).**
`src/core/arch_defaults.cpp`, `arch_defaults_test.cpp`, `defaults_026.hpp`,
`gfx12_platform_defaults.hpp`, `sm120_series.hpp`, `sm75_series.hpp`, `nv_defaults.cpp/hpp`,
`verify.cpp`, `native_dense.cpp`, `mtp.cpp`, `expert_source.cpp`, `expert_cache.cpp`, `iq_kernels.cu`,
`native_mmvq.cu`, `native_qsa_score.cu`, `fused_gr.cu`, `qsa_select.cu`, `qsa_prompt_attn.cu`,
`qsa_decode_attn.cu`, `verify_kernels.cu`, `elementwise.cu`, `native_moe.cu`, `router_top10.cu`,
`sampler.cu`, `tq_lut_device.cu`, `prefill/kernels.cu`, `prefill/prefill.cpp`, `prefill/gemm.cu`,
`prefill/wmma_gemm.cu/h`, `prefill/moe_fused.cu`, `prefill/moe_fused_iq.cu`, `prefill/moe_f16_common.cuh`,
`prefill/hipblaslt_tuning.hpp`, `prefill/rocblas_tuning.hpp`, `prefill/warm_policy.hpp`,
`program/generate.cpp`, `core/device.cu`, `src/dsv41/*` (`ds4_experts_rule.hpp`, `ds4_kernels.cu`,
`ds4_model.cu`, `ds4_iq*.cu/inc`, `ds4_gguf.cu`, `ds4_tq.cu`, `ds4_wmma.cuh`, `ds4_main.cpp`),
`src/qwen35/q36_engine.cu`, `include/strata/hip_compat/intrinsics.hpp`,
`include/strata/platform/hip_compat/strata_hip.h`, `include/strata/core/pin_budget.hpp`,
`cmake/hip_backend.cmake`, `tools/hip/*.txt`, `strata_control/hipblaslt_tuning.py`, `setup.py`,
`packaging/stage_tuning.py`, `docs/AMD_HIP.md`, `docs/DETAILS.md`, `docs/QUANTS.md`,
`docs/QWEN36.md`, `docs/TEST_REQUESTS.md`, `docs/STRIX_HALO*.md`, `docs/RADEON_780M.md`,
`docs/EXPERTDEC.md`, `docs/VRAM_ELASTIC.md`.

**Areas searched with NO RDNA3 gap found (so completeness is auditable).**
- Every gfx11 WMMA arch-macro list (`wmma_gemm.cu`, `moe_fused*.cu`, `kernels.cu`,
  `qsa_prompt_attn.cu`, `qsa_select.cu`, `dsv41/*`): all include `__gfx1101__`; gfx1152 is the only
  gfx11 exclusion. ✔
- `hip_compat/intrinsics.hpp` `__dp4a`: gfx1101 uses `v_dot4_i32_iu8` via `sudot4`. ✔
- `gfx_arch_is_gfx11_wmma()` includes gfx1101. ✔
- Router fast kernel (`router_top10.cu:422-455`): default on all HIP except gfx906; gfx1101 gets it. ✔
- `STRATA_LFUSE`, `LFUSE_GATE/PAIR`, `MMVQ_IL`, `MMQ_KQ`, `Q8_PACKED` (the 8 gfx1101 defaults):
  already on/neutral; no gap. ✔
- `STRATA_HC_PERSIST` / `PF_PERSIST`: gfx11/gfx12 have no `s_memrealtime`; the code correctly
  refuses on both (not an RDNA3-only gap). ✔
- `STRATA_SH_STREAM`: measured negative on gfx1201/gfx1030 and Windows; only gfx1151 Linux turns it
  on. Not a candidate (would be a regression). ✔
- `STRATA_FUSE_CONVAB`: opt-in everywhere; −0.3% on gfx1201. Not a default gap. ✔
- `STRATA_SELECT_SIMT`, `STRATA_TOPK_STREAM`, `STRATA_TOPK_OLD`: opt-in/default on every backend
  equally; no RDNA3 exclusion. ✔
- `STRATA_GDN_SPLIT`, `STRATA_QL_TQMIX_SMEM`, `STRATA_EXPDEC`, `STRATA_Q8_PACKED`: BRIEF-resolved. ✔
- `qwen35/q36_engine.cu`: no arch-gated default (it sets Q8_PACKED/MMQ_KQ for all platforms). ✔
- `warm_policy.hpp`: only multi-arch warm-up suppression, not arch-specific. ✔
- `ple_residency.hpp`: no arch gate. ✔
- `cmake/hip_backend.cmake`: gfx1101 is a supported "community" target; only the default
  `CMAKE_HIP_ARCHITECTURES=gfx1100` is a build-time footgun (F/C1). ✔
- `strata_control/hipblaslt_tuning.py`: `AUTO_ARCHS=("gfx1151",)` only decides auto mode; explicit
  tables are app-level (BRIEF-resolved). ✔
- `sycl/`, `metal/`, `bench/`, `tests/`, `third_party/`: other backends/test harnesses. ✔

## 4. Limitations

- No build/run: every "plausibility" is an argument from code and the repo's own sibling-card
  measurements. Per `AGENTS.md`, treat as unconfirmed static analysis.
- The gfx1101 table was added hours before this audit (comments dated 2026-12-03); a PC-side A/B may
  already be running. This census is independent of it.
- Windows is pen's platform; several gfx12 defaults are Linux-only (`kGfx12PromptDefaultsOn`,
  `STRATA_HIP_QUEUE_PRIME`, the 16K chunk). Each row says which.
- App/runtime switches excluded by the BRIEF (KV formats, pinned memory, tail-skip R, hipBLASLt
  table) are only cross-checked, not counted.
- The "4 more" fusion family is covered by A1–A4 (the four literal gfx12 decode fusions) and the
  wider family A5–A13/B1–B5; the census is not limited to 4.
- Raw subagent reports: `notes/class1_env_defaults.md`, `notes/class2_compile_gates.md`,
  `notes/class3_runtime_dispatch.md`, `notes/class4_tuning_tables.md`, `notes/class5_notes_docs.md`.
