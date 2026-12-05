# AGY Brief — Sync PC Session 5 (Final v2–v4 Consolidated): RX 7800 XT Deep Opt

Target: Windows 11 / Ryzen 7 9700X (8C/16T Zen 5 AVX-512) / 32 GB DDR5-5600 / Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM).
Design references:
- `docs/research/rx7800xt-deep-opt-design-v2.md`
- `docs/research/rx7800xt-broad-audit-v3.md`
- `docs/research/rx7800xt-audit-v4-native-spec-zero-ssd.md`

Baseline: Sync-M / 64K / KV `k8v4` / `STRATA_DEFAULTS=027` / 9-switch `sync-engine-gfx1101` (`d1c309c`) = **45.58 tok/s (R7)** / **33.26 tok/s (R0)**, 0% SSD spill.

## Hard Invariants (Never Violate)

1. **Zero Extra SSD Burden**: `STRATA_SSD_KEEPALIVE=0`, `MIN_SAVE_TOKENS=1000000000` / `ROOT_RESTORE=0`, **NEVER** enable `--prefill-head-alias` or `STRATA_PLE_RAM_NOPIN=1` on 32 GB Sync-M.
2. **Code / Build / Launcher / ROCm Only**: Do NOT touch OS/BIOS/Adrenalin/Defender settings.
3. **Inference Speed > Startup Time** (as long as SSD wear does not increase).
4. **All new engine switches default OFF**; Windows HIP pinned cap **14.50 GiB** (`STRATA_PARTIAL_PIN_GIB=13.42`); `GPU_MAX_HW_QUEUES=1`.
5. **Quality Gate**: Exact items must be **bit-identical (ΔKLD = 0)**; non-exact items must pass **`ΔKLD ≤ 0.004`** (hard cap `0.006`).
6. **Do NOT retest dead items** (`SUMMARY.md` §8) or confirmed traps (`STRATA_HCD_EXACT=1`, `STRATA_MTP_CATCHUP_ALL=1`, `STRATA_PF_FUSED=1` on Sync-M, `STRATA_FUSE_WAIT=1`, `STRATA_QFUSE_HC=1`).

---

## Step 0 — Apply Verified Zero-SSD App Patch & Engine Batch 1 Patch

1. In `K:\sync-strata` (`rx7800xt-opt`):
   ```powershell
   git pull
   git apply patches/sync_strata_zero_ssd_app.patch
   ```
   Verify `session-proxy.mjs` (Zero-SSD default + `keepAlive` + `setNoDelay`), `view-chat.js` (incremental thinking append), and `sync_launch.py` (`GPU_MAX_HW_QUEUES=1`, `STRATA_SSD_KEEPALIVE=0`, `STRATA_CKPT_POOL=1`, `STRATA_HIPBLASLT_TABLE=on`).
2. In `K:\sync-strata\engine` (`pengin0503/Strata`):
   ```powershell
   git fetch
   git checkout sync-opt/gfx1101-v2
   git apply patches/gfx1101_v2_batch1.patch
   ```
   Build with Ninja + `gfx1101` single-arch + Zen 5 native (`-DSTRATA_PORTABLE=OFF`) + `-DSTRATA_HIP_RESOURCE_REPORT=ON` (capture VGPR/LDS remarks to a log file for Batch 2!).
   Run parity checks: `tq_cpu_parity`, `kv_q8_parity`, `qsa_scores_gfx1100_parity` (with `STRATA_SCORES_THREAD=1`), and greedy token-ID check with `STRATA_ATTN_LANECELL_LOWREG=1 STRATA_ATTN_LDS_PAD=1`.

---

## Phase 0 — Diagnostic Breakdown (1 Short + 1 64K Run on R0 & R7)

Run with:
`STRATA_DRAFT_TIMING=1 STRATA_COMMIT_TIMING=1 STRATA_QL_HOSTSPLIT=1 STRATA_PREFILL_TIMING=1`
- Record exact split of `下書き` (~2.9 ms), `ほか` (~5.5 ms), and 64K Prefill phases.
- Optional 1-run check: `STRATA_MTP_FULL_HEAD=1` to see if 54.1% draft acceptance is capped by `draft_vocab.bin`.

---

## Phase 1 — Zero-Code Env & Batch 1 A/B (3 Interleaved Pairs Each)

### 1A. Decode + R0 Lossless (ΔKLD = 0)
- **Batch 1 kernel toggles**: `STRATA_ATTN_LANECELL_LOWREG=1`, `STRATA_ATTN_LDS_PAD=1`, `STRATA_DEQUANT_WIDE=1`
- **Existing untried switches**: `STRATA_SCORES_HALVE=1`, `STRATA_QSA_ROWS=1`, `STRATA_QL_FETCH2=1`, `STRATA_QL_ACTQ_CPU_ROWS=1`, `STRATA_PCIE_MIN1=1`, `STRATA_DF_PLE=1`, `STRATA_DOORBELL_STORE=1`, `STRATA_ONE_TOKEN_COMMIT=1`, `STRATA_SPEC_COST=1`, `HIP_FORCE_DEV_KERNARG=1` vs `0`
- **Lossless Speculative Decoding & Multi-Turn**: `--lookup-sizes 5,6,8,10,12`, `--mtp-q4`, `--prompt-cache 6 --prompt-cache-spread --prompt-cache-tail`, and `draft_vocab.bin` JP+EN trim (~50–60K tokens via `tools/draft_vocab.py` → +45–55 VRAM slots + faster drafting)
- **Host ThinLTO**: rebuild with `-DSTRATA_HOST_THINLTO=ON` and A/B against non-LTO build.

### 1B. 64K Prefill — Tier 1 Bit-Identical (ΔKLD = 0)
- `STRATA_SCORES_THREAD=1` (now enabled for `gfx1101` by Batch 1!)
- `STRATA_GDN_HEAD=1 STRATA_GDN_PP=2 STRATA_GDN_CONVL2=1 STRATA_GDN_NOY=1 STRATA_TOPK_REG_MIN_BLOCKS=4096 STRATA_CVEC_FUSE=1`
- `STRATA_PREFILL_COPY_EVENT_EVERY=4 STRATA_PREFILL_COPY_WAIT_DEDUPE=1`

### 1C. 64K Prefill — Tier 2 KL-Gated (`ΔKLD ≤ 0.004`, short-prompt protected)
Test **individually** with `STRATA_DUMP_FIRST_LOGITS`:
1. `STRATA_QL_PA_WMMA_K8V4=1`
2. `STRATA_PF_GEMM=1 STRATA_PF_PAD=1 STRATA_PF_SWITCH_MIN_T=4096`
3. `STRATA_HC_UPMIX=1` (first run `STRATA_HC_UPMIX_CHECK=4`) + `STRATA_PF_HCDOWN=1`
4. `STRATA_GDN_CHUNKED=1` (compare vs Tier 1 `GDN_HEAD+PP=2`)

---

## Phase 2 — Batch 2 Deep Kernel & Backport Implementation (Same Consolidated Branch `sync-opt/gfx1101-v2`)

After Phase 0–1 numbers are recorded, stack the highest-ROI Batch 2 items onto `sync-opt/gfx1101-v2`:
1. **GPU Decode (ΔKLD = 0)**:
   - `[N2][N3]` `native_moe.cu`: skip hit-row `parts4` read + `copy_rows_from_mapped` zero-fill (-20 KB/hit row), LDS-free `__shfl_xor` hit_mask, `combine_k10_vec4_hits_gated` + `blockDim.x=64`
   - `[N4]` `native_rope.cu`: AMDGPU `#pragma clang fp contract(off)` to unlock `NORM_ROPE` fusion + 32-thread `apply`
   - `[G2][G3]` `iq_kernels.cu`: `<STAGED, R1Q2, BIH3>` template split + `__launch_bounds__(256, 2)` + 32/128-bit loads
   - `[G6][G7]` `fused_gr.cu` (`gr_up_fast` width=32 / `down_tg`) + `native_mmvq.cu` (`load_int_b2` 32-bit) + `native_bf16.cu` (`__launch_bounds__` / `uint4`)
2. **GPU 64K Prefill**:
   - `[G5]` `qsa_prompt_attn.cu`: `k8v4` WMMA `ah/al` reuse (-32 VGPRs) + 4-bit transposed `S.v` (+50% occupancy) + `STRATA_PA_FAST=1` unlock (KL-gated)
   - `hipblaslt_tuning.hpp`: add `default` sentinel + small `T=64..2048` buckets via `tune_hipblaslt_safe.ps1`
3. **High-Value Backports (ΔKLD = 0)**:
   - `STRATA_L2_PF=2` (`21200578`: 128B coalesced Infinity Cache prefetch during CPU wait)
   - `main` `6e45f7fbd` (WDDM precise sizing + late-alloc log → +110–180 VRAM slots)
   - `STRATA_QSA_SEL_BATCH=64` (`50bf1ef3`), `STRATA_ZEN5_6WORKERS=1` (`ae76b559`), `STRATA_GGUF_HEADER_CACHE=1` (`50bf1ef3`)
   - `[S1][S3]` `generate.cpp`: relax `sbuf[0] == drafts[0]` for `sfx_match >= 6` + independent `policy.set_robust(true)` + `[C1]` `ckpt_gather_on()` HIP unlock.

## Reporting

Record all Phase 0–2 wins and losses in `PROGRESS.md` and `SUMMARY.md` (§8 for losses), promote adopted switches to `arch_defaults.cpp` + `arch_defaults_test.cpp`. No release, no tag.
