> Source: DSH VM run `sync-opt-ds-20261203` (2026-12-03), code-only (no GPU/build on the VM). PC verification pending; speed figures are estimates.

# Decode deep-dive — where the window goes, and the safest bitwise-safe change

Scope: `app/engine` (Sync engine, upstream base Strata 0.2.7, `824dc0a7`),
PC evidence from `app/PROGRESS.md` / `app/SUMMARY.md` at `d98a3e4`. All runtime
claims below are **static analysis + the PC record**; nothing was built or run on
this VM (no GPU, no HIP toolchain).

Implemented change: **`STRATA_MMVF_ROWS=1` by default for gfx1101** (the
bit-identical 4-row BF16 GEMV), in `src/core/arch_defaults.cpp`, with a
regression check in `src/core/arch_defaults_test.cpp`. Details in §5.

---

## 1. What the measured window actually contains

PC warmup, Sync-M, 64K, q4_0, R7 (`app/PROGRESS.md`, 32.67 ms window):

```
1 window 32.67 ms = GPU wait 14.82
                  + CPU side 9.471 (plan 0.362, quantize 0.573, SSD wait 0.066, experts 8.44)
                  + draft 2.891 + other 5.49
```

The brief's 33–34 ms figure is the same shape (GPU wait ~15.1, CPU experts ~8.5,
draft ~2.9). The engine's finer line (`generate.cpp:19455-19470`) says:

```
strata ql lag (ms/window): ... the GPU from the rows' release to the next router
12.0 (… per window: combine + dense); host GPU-reach wait 14.82 ->
the CPU waited for the GPU's experts about …
```

So the 14.82 ms "GPU wait" is the **host's** wait for the GPU to reach the next
point where it needs CPU expert rows. It is not all idle:

- **~12.0 ms is GPU busy time** between the CPU rows' release and the next router
  publish. That interval covers the combine, the attention/GDN/QSA block, the
  dense projections, the shared expert and the router (`verify.cpp` `post()` at
  `2473-2640`, `pre()` at `1400-2470`). The counter is defined in
  `include/strata/kernels/ql_lag.hpp:29` as
  `post_ns = CPU-rows wait released -> the next router published (GPU clock)`.
- **~2.8 ms** of the 14.82 is actual GPU idle waiting for the CPU's expert rows
  (the `reach - post` term in `generate.cpp:19464-19469`).
- The CPU's 9.47 ms (8.44 of it experts) overlaps that GPU busy time; it is only
  on the critical path for the ~2.8 ms tail.
- `draft` 2.89 ms and `other` 5.49 ms are outside the verify window (MTP draft and
  request/emit overhead).

**Consequence for ranking:** the largest addressable block is the ~12 ms of
per-layer GPU work, dominated by dense/attention/combine. A change that only
touches CPU expert scheduling can at best recover the ~2.8 ms tail; a change that
makes GPU dense/attention faster attacks the 12 ms directly. A change that only
affects the prompt path (prefill GEMM) does nothing for this window.

`STRATA_PROFILE=1` would split the 12 ms further (`profile_report()`,
`verify.cpp:2860-2885`, names `qkv gemv`, `attention`, `out-proj`,
`router+plan+bell`, `shared+quant`, `copy+combine`, `head`, `hc0/hc1 …`). The PC
record did not collect that line; the PC checklist in §6 asks for it.

---

## 2. Code map for the 12 ms

| Part | Where | Notes for gfx1101 |
|---|---|---|
| Combine | `verify.cpp:2607-2640`; kernels in `src/kernels/cuda/native_moe.cu:181-226` | `STRATA_FUSE_HITS` folds the hit add into the combine. Already on in the app template (`STRATA_QL_FUSE_HITS=1`). |
| Attention | `qsa_decode_attn.cu`, `qsa_select.cu`, `native_gdn*.cu`, `fused_gdn.cu` | `STRATA_ATTN_LANECELL` / `_MERGE_V2` are opt-in (bit-identical); no gfx1101 table turns them on. |
| bf16 dense / HC / router / PLE / indexer | `native_bf16.cu`; callers `gr.cu:479-492`, `shared_expert.cu:245-250`, `verify.cpp:1534-1554, 1664-1700, 1957-2013, 2318-2346` | `bf16_gemv_fp32_mmvf_multi` is the function; `STRATA_MMVF_ROWS` selects the bit-identical 4-row kernel. Currently off unless set. |
| Quantized dense (Q4/Q5/Q6/Q8/K-quants) | `native_mmvq.cu:3607-3628` | HIP has no MMVQ-IL path (`native_mmvq.cu:4040-4046` returns false), so these run the generic kernels. |
| Q8_0 dense | `native_mmvq.cu:2541-2830` | `STRATA_Q8_PACKED` is a lossless repack (bitwise) but allocates a **second VRAM copy**; on a 16 GB card with ~570 MiB free at start that is a real risk, not a free win. |
| Sync resident experts (bih3/R1Q2) | `iq_kernels.cu:2757-2905` (`native_gu/down_tqmix_kernel`), `:8851-8855` | `STRATA_QL_TQMIX_SMEM` stages the codebook in LDS and is documented "bitwise the same sums"; `_TQMIX_ROWCH` is also bitwise. Both opt-in. |
| gfx1101 arch defaults | `arch_defaults.cpp:27-100` | Before this change: **none**. gfx12 and gfx1151 tables only. The upstream 0.2.24 discrete-RDNA3 table (`gfx11_extra.hpp`, local reference `strata-fork-work4`) lists 18 exact + 12 WMMA switches; this engine already contains most of the exact ones. |

---

## 3. Ranked candidates

"Bitwise-safe" means: same kernels' arithmetic / same reduction order, or an
already-tested bit-identical kernel variant. "Numerics-changing" means the answer
can differ in the last bits and must be gated by an output/KL comparison.

### 3.1 Bitwise-safe

| Rank | Change | Expected gain (inferred) | Risk | PC verification |
|---|---|---|---|---|
| **1** | **`STRATA_MMVF_ROWS=1` (implemented)** — 4-row bf16 GEMV for 2–8-row windows | **~1–3% window (ESTIMATE)**. Targets the HC/router/shared-expert/PLE/indexer bf16 GEMVs inside the 12 ms; activation traffic per output falls ~2–4x at T=2–4. Weight traffic is unchanged, so it is not a 2x on the whole dense block. Upstream's discrete-RDNA3 exact table carries it; upstream measured it as part of a table, not alone. | Low: same FP32 products and the same `mmvf_warp_sum`/block reduction order, proven by `mmvf_rows_parity`; memory-neutral; graph-captured in the parity test; off switches exist. | `ctest -R mmvf_rows_parity` (already set with `STRATA_MMVF_ROWS=1`); then A/B `STRATA_MMVF_ROWS=0` vs unset with the 3-prompt set, compare token ids, warmup and total. |
| 2 | `STRATA_ATTN_LANECELL=1` — decode attention score phase, one cell per thread | ~0.5–2% window (ESTIMATE); removes 12 shuffle reductions per cell in every layer's attention. Upstream R9700 measured LANECELL+MERGE_V2 together +1.9%, TSUM another +1.9%. | Low: scores documented bit-identical (`qsa_decode_attn.cu:173-190, 914-919`). | A/B with `STRATA_ATTN_LANECELL=0`; compare token ids and profile `attention`. |
| 3 | `STRATA_QL_TQMIX_SMEM=1` (+ `ROWCH=2..4`) — stage the 4 KB bih3/R1Q2 codebook in LDS | ~1–3% window if the VRAM-resident expert share is large (ESTIMATE); the PC has ~7.7 GiB of ~24 GiB experts resident, so only those launches benefit. | Low: same LUT entries and sums; 4 KB LDS/block is not an occupancy limit on RDNA3. | A/B `STRATA_QL_TQMIX_SMEM=0`; compare token ids and profile `VRAM hits` / window. |
| 4 | `STRATA_Q8_PACKED=1` — packed Q8_0 decode layout | Potentially 1–3% (upstream gfx1151 measured +2.3% as part of S26), but only for Q8_0 dense matrices. | Low numerically (lossless, bitwise documented at `native_mmvq.cu:2541-2549`), **but** it allocates a second copy in VRAM (the eligible Q8_0 dense bytes; `dense.bin` is ~1.47 GiB, so up to that order). The 7800 XT has ~570 MiB free with everything loaded; even a few hundred MiB can evict expert slots, which would cost more than it gains. | VRAM free / slots before and after; A/B token ids and 3-prompt total. |
| 5 | `STRATA_TSUM=1` — transposed butterfly sums in the rows kernel / fused GR | <1% (ESTIMATE); only meaningful once `MMVF_ROWS` is on. | Low, documented bitwise. | A/B with rows on. |

### 3.2 Numerics-changing (not implemented)

| Rank | Change | Expected gain | Why not chosen |
|---|---|---|---|
| A | gfx1101 hipBLASLt table (Step 3) | Mostly **prompt**; the decode window's dense projections are GEMV (`native_mmvq`), not GEMM, so the decode gain is likely near zero. | Table lookup is `src/prefill/gemm.cu:305-309`; a different GEMM solution can change summation order. Needs the PC tuner. |
| B | gfx11 WMMA / `STRATA_PF_GEMM`, `PF_FUSED` prompt set (upstream `gfx11_extra.hpp` "wmma" half) | Prompt only. | Rounding-changing; the engine's kernels are 0.2.7-era and the full upstream WMMA set is not in this tree. |
| C | `STRATA_HC_Q8=1` (Q8_0 hyper-connection weights) | Decode +2.5–4% on gfx12 (upstream); plausible on gfx1101 | Changes weights and answers in near-tie tokens; `hc_q8_env()` (`native_dense.cpp:96-133`) currently enables only gfx12/gfx1151. Needs KL/token gating. |
| D | `STRATA_QL_TQMIX_GUT/GDN=1` | Already ON in the app template; not a new gain | Explicitly **not bitwise** (`iq_kernels.cu:2898-2902, 3104-3106`). Leaving them on is the app's existing choice. |
| E | bih3 MMA for K=8 multi-column (`tq_mma_cc_ok`) | Prompt/multi-row expert throughput | Returns false under HIP on purpose (`iq_kernels.cu:5775-5787`): the MMA kernels have empty bodies on AMD and would write zeros. Not a candidate; enabling it would be a correctness bug. |
| F | `STRATA_VERIFY_ASYNC_LAUNCH=1` | WDDM first-window launch stalls | In 0.2.7 the code is behind `#if !defined(STRATA_USE_HIP)` (`verify.cpp:3449-3460`), so it is a **no-op on HIP**. Upstream's gfx11 table carries it, but this tree's implementation is CUDA-only. |

---

## 4. Why `STRATA_MMVF_ROWS` is the single safest choice

1. **The parity proof already exists and is a CTest.** `mmvf_rows_parity`
   (`src/kernels/mmvf_rows_parity.cpp`, CMake `1301-1305`) compares the rows path
   with independent single-row calls over 9 shapes x `nt=1..8` x padding/scale
   ranges, including graph capture, and reports 0 mismatches. The PC can run it as
   built; it is not a new test that needs a pre-fix failure demonstration.
2. **It is a kernel-variant switch, not an arithmetic change.**
   `bf16_f32_mmvf_rows_kernel` (`native_bf16.cu:136-215`) gives each output the
   same pair-ordered FMAs and the same warp/block reduction as
   `bf16_f32_mmvf_multi_kernel`; only the block-to-output mapping changes.
3. **It is memory-neutral.** No second weight copy, no extra VRAM/RAM; important
   on a 16 GB / 32 GB machine where the expert cache is already at the edge.
4. **It sits on the measured 12 ms path.** `gr_read_multi` (HC dense, 6
   projections/layer), the shared-expert gate, the router, PLE and the QSA
   indexer all call `bf16_gemv_fp32_mmvf_multi` (`gr.cu:479-492`,
   `shared_expert.cu:245-250`, `verify.cpp` call sites listed in §2). The window
   is 2–8 rows, exactly the path's range.
5. **It is already an upstream discrete-RDNA3 exact default.** The 0.2.24
   `gfx11_extra.hpp` `gfx11_discrete_exact_env` contains `STRATA_MMVF_ROWS=1` for
   gfx1100/1101/1102. That is the strongest available evidence that it is a gain
   on RDNA3 rather than a regression.
6. **Blast radius is one architecture and one switch.** gfx1100/gfx1102 and every
   other card are unchanged; `STRATA_MMVF_ROWS=0` or `STRATA_GFX11_DEFAULTS=0`
   restores the old path, and `STRATA_DEFAULTS=026` restores v0.2.6 behaviour.

Counter-evidence recorded: `docs/A770_SPEED_SPEC.md:509-512` says the same rows
path is 1.4–6x **slower** on an Intel Arc A770. That is a SYCL device and is not
this target; it is exactly why the default is gfx1101-only and why the PC A/B in
§6 must confirm the gain. If the PC measures a regression, the rollback is the
env switch (and, if desired, removing the one table entry).

---

## 5. Implemented change

`src/core/arch_defaults.cpp`, in `arch_default_env()` after the gfx12 branch:

```cpp
if (strata::kernels::gfx_arch_is(gcn_arch, "gfx1101")) {
    const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
    if (!defaults026 && (off11 == nullptr || off11[0] != '0'))
        t.push_back({"STRATA_MMVF_ROWS", "1"});
    return t;
}
```

- Default: **ON for gfx1101** (`gcnArchName` may carry a `:sramecc-:xnack-` suffix;
  `gfx_arch_is` accepts it).
- OFF: `STRATA_MMVF_ROWS=0` (single switch; a user-set value always wins because
  `apply_arch_defaults` skips anything already in the environment),
  `STRATA_GFX11_DEFAULTS=0` (the whole discrete-RDNA3 set), or
  `STRATA_DEFAULTS=026` (v0.2.6 defaults).
- The startup line in `apply_arch_defaults()` now labels this set
  `gfx1101 (RDNA3)` / `STRATA_GFX11_DEFAULTS=0` instead of the old gfx1151 label.

`src/core/arch_defaults_test.cpp` adds CPU-only checks: gfx1101 gets exactly
`STRATA_MMVF_ROWS=1`; the suffix form gets it; gfx1100/gfx1102 do not; `026` and
`STRATA_GFX11_DEFAULTS=0` yield an empty table; an explicit `STRATA_MMVF_ROWS=0`
wins and `apply_arch_defaults("gfx1101")` sets it when unset.

Not implemented (deliberately): the other switches in §3.1. They are independent
A/B candidates; combining them without measurements would violate the "single
safest candidate" rule and make a regression impossible to attribute.

---

## 6. PC verification checklist (not run on this VM)

1. Build the engine on the PC (this VM cannot build).
2. **Parity:** run `ctest -R mmvf_rows_parity` (or the built
   `mmvf_rows_parity.exe` with `STRATA_MMVF_ROWS=1`). Expect
   `mmvf_rows_parity: ... 0 mismatches`.
3. **Default table:** run `arch_defaults_test`; on gfx1101 it must print
   `arch_defaults_test: OK`, and the engine startup must show the
   `gfx1101 (RDNA3): 1 exact speed switches ...` line.
4. **A/B, one variable:** Sync-M, 64K, q4_0, R7, 3-prompt set
   (`JP_explain`, `EN_code`, `JP_math`), temperature 0.
   - ON: no `--env` (the new default).
   - OFF: `--env STRATA_MMVF_ROWS=0` (same launcher line otherwise).
   - Record warmup tok/s, 3-prompt total, per-prompt tok/s, and the **token
     ids / answers**. Token ids must be identical (greedy); if they are not, the
     parity claim failed and the switch must be turned off.
5. **Attribution:** repeat with `STRATA_PROFILE=1` and keep the `copy+combine`,
   `hc0/hc1`, `out-proj`, `attention`, `router+plan+bell` lines, plus
   `STRATA_QL_LAG=1` for `post` (combine + dense). A gain should appear in the
   HC/dense phases and in `post`, not in CPU experts or draft.
6. **Rollback check:** with `--env STRATA_MMVF_ROWS=0`, the engine must behave
   exactly like the pre-change build (same warmup profile within noise, same
   answers).
7. If ON is slower or answers differ: leave the switch off (`STRATA_MMVF_ROWS=0`)
   or revert the one table entry; no other default depends on it.

The new `arch_defaults_test` check was **not** run against the pre-change code
(no engine build on this VM). It would fail pre-change (`gfx1101` returned an
empty table), so it is a genuine regression check for the default, but that
failure demonstration was not performed here.
