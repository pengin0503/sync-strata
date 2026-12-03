# SUMMARY — RDNA3 (gfx1101) support-gap audit

Read-only audit of `engine/` at `b864114` (branch `sync-engine-gfx1101`), target RX 7800 XT =
gfx1101 / RDNA3, Windows. No build, no run: all findings are **unconfirmed static analysis** per
`engine/AGENTS.md`. No file under `engine/` was changed (`git status --porcelain` empty before and
after). The census is in `AUDIT.md`; per-class raw reports are in `notes/`.

## Counts

**70 candidate rows**, plus 6 explicit documentation notes (class 5) and 3 cross-check entries
(`STRATA_DS4_DQ_OLD` favours gfx11; tail-skip R; the hipBLASLt table policy) that are not counted as
new findings.

| By evidence strength (70 candidates) | Rows |
| --- | ---: |
| HARD (default literally differs / literal refusal) | 37 |
| STRUCTURAL (no RDNA3 entry/path; env cannot reach it) | 30 |
| NOTE (comment/doc only, or CUDA-only with no path) | 3 |

| By census section | Rows |
| --- | ---: |
| A — fusion / redundant read-write reduction | 13 |
| B — prompt GDN fusions | 5 |
| C — attention / prompt matrix cores | 11 |
| D — MoE / expert kernels | 13 (one cross-check not counted) |
| E — memory / serve / decode tuning | 15 (two cross-checks not counted) |
| F — compile-time gates / HIP fallbacks | 13 |
| G — explicit notes/docs (NOTE) | 6 (not in the 70) |
| **total** | **70 + 6 notes** |

| By the BRIEF's search class (primary fit) | Rows |
| --- | ---: |
| 1 — env switches with arch-gated defaults | 38 |
| 2 — compile-time gates / HIP fallbacks | 23 |
| 3 — runtime dispatch | 5 |
| 4 — per-arch tuning tables | 4 |
| 5 — explicit notes/docs | 6 (NOTE, outside the 70) |
| **total** | **70 + 6 notes** |

Rough primary-category split of the 70: fusion 17, attention 12, MoE/experts 11, memory traffic 11,
quant 8, build 5, other (serve/latency/start-up) 6.

## Top candidates by expected value on pen's PC

Ordered by (measured sibling-card gain) × (likelihood the mechanism transfers to RDNA3) × (ease of
A/B). Every A/B below is an env switch unless marked "needs source change".

1. **`STRATA_HIP_WMMA=1`** — matrix-core QSA prompt attention. gfx12-Linux default, gfx11 "only on
   request"; the gfx11 WMMA fragment layout is already compiled for gfx1101. On RDNA4 the same kernel
   family measured +17–31% prompt (the gfx12 WMMA default itself +33–54% on Q2_0 4K/20K). Not bitwise
   (KL 0.0003), so score with KL/ids. **A/B:** `STRATA_HIP_WMMA=1` (optionally `STRATA_PA_FAST=1`).
2. **`STRATA_PF_FUSED=1`** — fused int8 matrix-core prompt experts. gfx12 default, gfx1101 opt-in;
   the gfx11 `native_w11_kernel` is compiled for gfx1101. RDNA4: +13–20% prompt. Q2_0 gate/up needs
   a predicate change (STRUCTURAL), the IQ3_S/IQ3_XXS path is live. **A/B:** `STRATA_PF_FUSED=1`
   (+ `STRATA_PF_FUSED_NATIVE=0` for the MMQ arm).
3. **`DS4_FAST_ATTN=1`** — DeepSeek-V4.1 chunked prompt attention on matrix cores. gfx12 default,
   "gfx11 and gfx1151 are untested and keep the scalar kernels". RDNA4: +14.7% prompt at the same
   ids/KL. **A/B:** `DS4_FAST_ATTN=1`.
4. **`STRATA_DS4_HIPK=1`** — DeepSeek-V4.1 register-weights expert tiles. gfx12 default; **gfx1151
   default** (RDNA3.5) at +22–29% prompt, same KL; other gfx11 opt-in. The clearest "RDNA3.5 gets it,
   RDNA3 does not" default. **A/B:** `STRATA_DS4_HIPK=1` (mode 3; mode 2 is gfx12-only).
5. **The four gfx12 decode fusions** — A/B each, all bitwise/same-order:
   `STRATA_FUSE_WAIT=1`, `STRATA_FUSE_HITS=1`, `STRATA_QFUSE_HC=1`, `STRATA_GR_NORM_FAST=1`.
   These are almost certainly the PC-side audit's "4 more switches of the fusion / redundant
   read-write reduction family"; all four are literal `gfx_arch_is_gfx12() ? 2 : 1` defaults.
6. **`STRATA_EXPERT_V2K=1`** — V2K Q4_K/Q5_K decode expert kernels. gfx12 default; "every output the
   old kernels' bits"; RDNA4 +0.8–1.2% decode. Low risk. **A/B:** `STRATA_EXPERT_V2K=1`.
7. **`STRATA_GDN_HEAD=1 STRATA_GDN_PP=2 STRATA_GDN_CONVL2=1 STRATA_GDN_NOY=1 STRATA_CVEC_FUSE=1`** —
   the gfx12 and gfx1151 prompt-GDN fusion set; none is in gfx1101's table, all are AMD-only and
   bitwise/exact per the tables. **A/B:** each switch individually (P1–P5 in `AUDIT.md`).
8. **`STRATA_HC_Q8=1`** — Q8 hyper-connection reads. gfx12 and gfx1151 default; +2.5–4% RDNA4 decode,
   +9.5% Strix Halo; changes near-tie bits, KL-gate. **A/B:** `STRATA_HC_Q8=1`.
9. **`STRATA_SCORES_THREAD`** — exact long-prompt QSA scorer, 3.6–4.4× the scorer stage and +8–15%
   prompt on RDNA4; gfx1100 can opt in but **gfx1101 returns arch 0 and cannot even opt in**. A
   one-line widening of `qsa_select.cu:1232` to gfx1101 is the highest-value source change.
   **A/B:** `STRATA_SCORES_THREAD=1` only after that widening.
10. **`STRATA_ONE_TOKEN_COMMIT=1`** — one graph launch fewer per decode token; CUDA default on, HIP
    opt-in. Cheap, live switch. **A/B:** `STRATA_ONE_TOKEN_COMMIT=1`.
11. **`STRATA_ATTN_PRE75=1`** — PR #540's bitwise decode attention chunk kernel; gfx103x default,
    gfx1101 opt-in. **A/B:** `STRATA_ATTN_PRE75=1`.
12. **`STRATA_PCIE_FRAC_DEFAULT=auto` + `--pcie-frac 0.15`** — gfx12 starts native packs at 0.15 and
    refines from the CPU pool's speed; gfx1101 starts at 0.55. The gfx1100 author measured 0.15 as
    "no regression" at 64K. **A/B:** `STRATA_PCIE_FRAC_DEFAULT=auto`, `--pcie-frac 0.15`.

Also cheap and worth folding into the same session: `STRATA_EXP_MODE=8`, `STRATA_Q6_PACKED=1`,
`STRATA_QFUSE=1`, `STRATA_NO_MMVQ_ROWS2=1`, `STRATA_WMMA_GEMM=1`, `STRATA_PF_GEMM=1
STRATA_PF_PAD=1`, `STRATA_GU_SWIGLU=1`, `STRATA_SIDE_MIXER=2`, `STRATA_GR_V3=1`,
`STRATA_MTP_HIP_PRIO=1`, `STRATA_PREFILL_CPU_SHARE=auto`, `STRATA_HIP_QUEUE_PRIME=nn` (Linux only
for the default), `--prefill auto:16384` (Linux only for the gfx12 default).

## The "4 more" fusion / redundant read-write reduction family — cross-check

The PC-side audit reportedly found 4 more gfx12-default-ON / gfx1101-unverified switches in this
family. The census confirms **exactly four literal gfx12 decode fusions** and additionally finds the
wider family, so the count is a floor, not a ceiling:

| Switch | Evidence | gfx12 default | gfx1101 | What it removes |
|---|---|---|---|---|
| `STRATA_QFUSE_HC` | `verify.cpp:220-232` | ON | off | a separate q8_1 write/quantize launch around the HC read |
| `STRATA_FUSE_WAIT` | `verify.cpp:492-508` | ON | off | one dependent kernel node per host-flag wait |
| `STRATA_FUSE_HITS` | `verify.cpp:536-554` | ON | off | `moe_hit_add` folded into the combine |
| `STRATA_GR_NORM_FAST` | `fused_gr.cu:1258-1271` | ON | off | a shared-memory split-norm reduction (registers instead) |

Wider family found by the census: `STRATA_QFUSE` (gfx1151), `STRATA_GU_SWIGLU` (CUDA sm120),
`STRATA_SIDE_MIXER` (CUDA), `STRATA_GR_V3` (CUDA), `STRATA_GR_FAST` (the latency-hidden HC norm/up,
**not compiled** on gfx11 at all), `STRATA_ONE_TOKEN_COMMIT` (CUDA default), and the gfx12/gfx1151
prompt fusions `GDN_HEAD/PP/CONVL2/NOY` + `CVEC_FUSE`. `STRATA_LFUSE` is the reverse: it is in
gfx1101's table and not gfx12's, so it is not a gap. `STRATA_HC_Q8` is adjacent but a quant change,
not a read-write fusion.

## Known / resolved cross-check (the 12 items in the BRIEF)

Confirmed in the state the BRIEF claims; **not** reported as new findings:

1. `STRATA_MMVF_ROWS` — in `arch_defaults.cpp:98` gfx1101 table. ✔
2. `STRATA_ATTN_LANECELL` — `:99`. ✔
3. `STRATA_ATTN_MERGE_V2` — `:100`. ✔
4. `STRATA_TSUM` — `:102`. ✔
5. `STRATA_LFUSE` — `:103`. ✔
6. `STRATA_PLE_BATCH` — `:104`. ✔
7. `STRATA_HEAD_MIX_MULTI` — `:105`. ✔
8. `STRATA_EXPERT_V2` — `:101` (+3.7% on RX 7800 XT per the comment). ✔
9. `STRATA_GDN_SPLIT` — in the gfx1151 table only (`:131`); the gfx1101 comment (`:94-95`) records
   the drop: "400 error with Sync-M's --lookup-max-t 12: windows > 8 need batched GDN commit". ✔
10. `STRATA_QL_TQMIX_SMEM` — not in the gfx1101 table; comment (`:95`) records "40.54 tok/s vs 42.45
    A10 median, −4.5%". ✔
11. `STRATA_EXPDEC` — in the gfx12 table (`:52`), absent from gfx1101's; the gfx12 note says it was
    measured but the gfx1101 table does not adopt it (BRIEF: neutral). ✔
12. `STRATA_Q8_PACKED` — in the gfx1151 table only (`:124`); BRIEF says neutral on gfx1101. ✔

Also confirmed:
- **gfx1101 hipBLASLt table** is committed at this tip (`tools/hip/gfx1101-hipblaslt-100500.txt`,
  30 data rows) and both loaders accept it (`hipblaslt_tuning.hpp:51-66`). App/runtime level; the
  Windows `rdna3` package can carry it, but the app's `auto` policy is gfx1151-only
  (`strata_control/hipblaslt_tuning.py:33-36`) so `STRATA_HIPBLASLT_TABLE=on` is needed. Linux
  `rx7900` bundles hipBLASLt 100200 and has no gfx1101 table. Not counted as a new engine finding.
- **KV cache formats / pinned-memory handling** — app/runtime level; only `pin_budget.hpp:92`
  (Windows soft-pin reserve is CUDA-only; `STRATA_PIN_RESERVE_MIB=640` is the env) was cross-checked.
- **Tail-skip R** — BRIEF lists it app/runtime. Note for the record: the engine *does* gate the
  default (`generate.cpp:2602-2611, 12503-12544`: 7 on CUDA and gfx12, off on gfx1101). Recorded as a
  caveat only.
- **gfx1100 / gfx1102** are worse off than gfx1101 in one respect: they get **no** arch-default
  table at all (`arch_defaults.cpp:109`), so the 8 exact switches are gfx1101-only in the family.

## Coverage (auditable completeness)

The full grep/file list is in `AUDIT.md` §3. Summary:

- **Patterns:** all arch names/prefixes (`gfx110x`, `gfx115x`, `gfx120x`, `gfx103x`, `gfx9xx`,
  RDNA3/4), all arch predicates (`gfx_arch_is*`, `gcnArchName`, `warpSize`, `integrated`, `major`,
  `minor`, `multiProcessorCount`), all defaults helpers (`arch_default_env`, `igpu_default_env`,
  `nv_default_env`, `sm120_default`, `sm75_default`, `_default_on`, `default_on`), all compile gates
  (`__gfx*`, `__HIPCC__`, `STRATA_USE_HIP`, `STRATA_HIP_GFX906`, `_WIN32`, `STRATA_EXPERIMENTAL_SM60`,
  `STRATA_WMMA_GFX11`, `STRATA_NAT_W11/12`, `DS4_TQ_WMMA`), every `STRATA_*`/`DS4_*` `getenv` site
  (1,037 + dsv41; 1,088 distinct `STRATA_` names), and all tuning-table lookups
  (`TuningTable`, `hipblaslt`, `rocblas`, `IlRows`, `kIlArch`, `wgp_blocks`, `occ_blocks`,
  `nw_capped`, `attn_slab`, `staging_ring`, `PF_OCC`, `TOPK_REG_MIN`, `MMVQ_IL`, `tools/hip/*.txt`).
- **Files/areas:** all of `src/`, `include/`, `cmake/`, `CMakeLists.txt`, `docs/`, plus `packaging/`,
  `strata_control/`, `setup.py`, `tools/hip/`, `tests/terminal` for the stale-release checks. The
  detailed file list is in `AUDIT.md` §3.
- **No gap found** (and therefore not padded into the census): gfx11 WMMA arch-macro lists (all
  include gfx1101; gfx1152 is the only gfx11 exclusion), `__dp4a`/`sudot4`, `gfx_arch_is_gfx11_wmma`,
  the fast HIP router (default on), the 8 gfx1101 defaults, `STRATA_HC_PERSIST`/`PF_PERSIST` (no
  `s_memrealtime` on gfx11/gfx12 — correctly refused), `STRATA_SH_STREAM` (measured negative on
  RDNA3/RDNA4; not a candidate), `STRATA_FUSE_CONVAB` (opt-in, −0.3% on gfx1201),
  `STRATA_SELECT_SIMT`/`TOPK_STREAM`/`TOPK_OLD` (equal defaults), qwen35/q36 (no arch gate),
  `warm_policy.hpp`/`ple_residency.hpp` (no arch gate), the CMake gfx1101 support tier (builds;
  only the default `CMAKE_HIP_ARCHITECTURES=gfx1100` is a footgun), and `sycl/`/`metal/`/`bench/`/
  `tests/`/`third_party/` (other backends/harnesses).

## Caveats / assumptions recorded

- "RDNA3" = gfx1100/1101/1102; gfx1103 is an integrated RDNA3 and is treated by the engine's iGPU
  path, not as gfx1101. The audit target is gfx1101.
- Windows is pen's platform. Several gfx12 defaults are Linux-only: `kGfx12PromptDefaultsOn`
  (gfx12 prompt half), the 16K `--prefill auto` chunk, and the automatic `STRATA_HIP_QUEUE_PRIME`
  (explicit spec works). Rows say so where it matters.
- The gfx1101 arch table was added hours before this audit (comments dated 2026-12-03, tip
  `b864114`); the census is independent of the reported PC-side audit and does not assume its 4
  switches are the whole family.
- The 4-subagent class reports were integrated by the lead; line numbers are valid at `b864114`.
  Anything needing a source change is marked "needs source change"/"rebuild" and was **not**
  applied (read-only audit).
