# SUMMARY — Sync-Strata on RX 7800 XT (gfx1101)

Machine: Ryzen 7 9700X (8C/16T, AVX-512), 32 GB DDR5 (31.19 GiB visible), AMD Radeon RX 7800 XT (gfx1101, 16 GB), Windows 11.
Kit tested: `SyncStrata v0.1.4` (`engine-hip-rdna3 0.2.7-win1120`, engine `0.1.52`, commit `762a3b05`, ROCm `10.2.0a20260930`).
Models dir: `K:\sync-strata\model`.

---

## 1. What Passed

- **Step 1 — Kit check (PASS)**
  - `app\engine-hip-rdna3\bin\BUILD.json` contains `"archs": ["gfx1100", "gfx1101", "gfx1102", "gfx1151"]`.
  - `strata-device.exe` verbatim:
    - `strata: Windows budgets 15408 of this card's 16368 MiB for this process; free VRAM is counted within that (STRATA_WDDM_BUDGET=0: off)`
    - `device 0: AMD Radeon RX 7800 XT`
    - `HIP arch            gfx1101 wave32 (compiled for gfx1100,gfx1101,gfx1102,gfx1151)`
    - `VRAM total / free   15.984 GiB (17163091968 B) / 14.906 GiB (16004890624 B)`
- **Step 2 — Sync-XS smoke (PASS, first run with shipped defaults)**
  - 64K context (`--context 65536`), R7 tail skip (`STRATA_ROUTE_TAIL_SKIP=7`), Windows Radeon defaults untouched.
  - Verbatim startup numbers:
    - `strata generate: expert cache 9086 slots, 8.34 GiB of VRAM`
    - `strata serve: 570 MiB of VRAM free with everything loaded`
    - `FileExpertSource: available RAM 25.74 GiB, 25.86 GiB after the mapped experts left the process working set (#467)`
    - `FileExpertSource: RAM budget 12.75 GiB: 15490 of the 12.13 GiB of experts the GPU cache does not hold, by profile rank`
    - `FileExpertSource: mapped pinned cache complement ready: resident 12.75 GiB, pinned 12.75 GiB in 6 s; page-locked and mapped (coherent)`
    - `strata serve: Windows commit: 19.0 GiB left of a 61.2 GiB limit (RAM + page file)` (no commit-cap warning)
    - `strata generate: HIP runtime C:\Users\pengin0053\AppData\Local\Programs\SyncStrata\app\engine-hip-rdna3\bin\amdhip64_7.dll`
    - All 6 graph captures (12, 6, 1, 4, 3, 2 tokens): `upload no error, sync no error`.
    - Warmup: `59.6 tok/s` (run 1), `55.7 tok/s` (run 2), `57.6 tok/s` (run 3).
  - Smoke answers (`temperature=0.0`, `max_tokens=512`):
    - JP: `東京` (171 tokens, 2.70 s)
    - EN: `391 — 17 multiplied by 23 equals 391.` (153 tokens, 3.05 s)
- **Step 3 — Sync-S smoke + real numbers (PASS via launcher fallback)**
  - Survived on attempt 4 (`--vram-reserve-mib 1792 --resident-budget-gib 13.0`):
    - `strata generate: expert cache 6762 slots, 7.20 GiB of VRAM`
    - `FileExpertSource: mapped pinned cache complement ready: resident 13.00 GiB, pinned 13.00 GiB in 6 s; page-locked and mapped (coherent)`
    - `strata serve: 1559 MiB of VRAM free with everything loaded`
    - `strata serve: Windows commit: 19.8 GiB left of a 61.2 GiB limit (RAM + page file)`
    - `strata: prefill plan inputs: 24.1 GiB experts, 7.2 GiB in the GPU caches, 13.0 GiB RAM copy (0 lend slots kept), file tier 3.9 GiB`
    - Warmup: `50.0 tok/s`.
  - Smoke answers:
    - JP: `東京` (73 tokens, 1.81 s)
    - EN: `391. 17 multiplied by 23 equals 391.` (139 tokens, 3.97 s)
- **Step 4 — Sync-M fit test (PASS — settings only, 0% SSD spill!)**
  - Unlocked by discovering the 14.50 GiB Windows HIP pinned-memory cap and applying `STRATA_PARTIAL_PIN=1` + `STRATA_PARTIAL_PIN_GIB=13.5` (first verified on Sync-S: 16.25 GiB resident / 13.50 GiB pinned, SSD wait `3.624 ms -> 0.065 ms`, warmup `50.0 -> 54.8 tok/s`).
  - Settings: `kv_format=q4_0`, `--model sync-m --context 65536 --vram-reserve-mib 768 --env STRATA_PARTIAL_PIN=1 --env STRATA_PARTIAL_PIN_GIB=13.5` (ramsqueeze automatic; no manual app closing required).
  - Verbatim startup numbers:
    - `空き RAM 27.4 GiB（エンジンに 2.7，余白 2.25 を除くと専門家に 22.4 GiB），VRAM の席 約 7.7 GiB，画面はこの GPU（予約 768 MiB）`
    - `RAM の枠 22.25 GiB，輪なし`
    - `読み込み 32 秒，RAM の写し 22.25 GiB（GPU から読める固定 13.50 GiB）`
    - Warmup: `1 窓 32.67 ms = GPU の待ち 14.82 + CPU 側 9.471（計画 0.362・量子化 0.573・SSD の待ち 0.066・専門家 8.44）+ 下書き 2.891 + ほか 5.49．1 窓で 1.689 トークン（下書きの当たり 54.1%）→ 51.6 tok/s．`
  - Smoke answers (`temperature=0.0`, `max_tokens=512`):
    - JP: `東京` (`71 tok / 1.76s = 40.5 tok/s`) — PASS
    - EN: `391 — 17 × 23 equals 391.` (`144 tok / 3.76s = 38.3 tok/s`) — PASS
- **Step 5 — A/B (`STRATA_HIP_ARENA=auto`) (PASS)**
  - `baseline` (Sync-S, 64K, `--ram-max-gib 13 --vram-reserve-mib 1280`): warmup `50.1 tok/s`, JP `33.7 tok/s` (160 tok / 4.74 s), EN `38.8 tok/s` (221 tok / 5.70 s).
  - `STRATA_HIP_ARENA=auto`: warmup `49.0 tok/s`, JP `34.1 tok/s` (155 tok / 4.55 s), EN `39.0 tok/s` (213 tok / 5.46 s), answers sane.

---

## 2. What Failed (Critical Findings)

1. **Windows 11 + AMD HIP page-locked (pinned) memory ceiling = 14.50 GiB**
   - In Step 3 (Sync-S), the launcher computed `空き RAM 27.4 GiB`, `RAM の枠 16.25 GiB` (very close to the research estimate of `16.42 GiB`).
   - At `768 MiB` VRAM reserve, actual VRAM expert cache was **`8.20 GiB` (7703 slots)** — **+0.55 GiB higher** than the research estimate (`7.65 GiB`).
   - However, allocating `16.25 GiB` pinned host memory failed:
     - `FileExpertSource: QuantLab: pin bisect 14.25 -> 14.50 GiB (refused at 16.25; 3 tries, 4.5 s, converged; STRATA_QL_PIN_BISECT=1)`
     - `strata serve: verify: mapped staging allocation failed [pinned-memory-exhausted] the OS gave no more page-locked memory`
   - Because `pin bisect` consumed the entire 14.50 GiB OS pinned limit, verify staging allocation failed on attempts 1–3, forcing fallback to `13.00 GiB` (leaving `3.9 GiB` ≈ 16% on-file spill).
2. **Step 5 A/B failures (shipped Windows Radeon defaults are required)**
   - `AMD_SERIALIZE_KERNEL=2`: **FAIL** (`HTTP Error 503: Service Unavailable` after warmup).
   - `STRATA_HIP_VMM=1`: **FAIL** (`UP rc=5`, 4/4 startup failures).
   - `STRATA_QL_DMA_GPUFLAG=1`: **FAIL** (`HTTP Error 503: Service Unavailable` after warmup).

---

## 3. What Is Still Untested

- **Step 5 — `--pcie-frac 0.7`**: Not tested directly (`sync.py` has no `--pcie-frac` CLI flag; `STRATA_QL_PCIE_AUTO=1` is active by default and dynamically tuned the share `0.398 -> 0.609 -> 0.566` on Sync-S).
- **Engine submodule repoint** (`pengin0503/Strata`, branch `sync-engine-gfx1101`): Out of scope for this brief per `AGY_BRIEF.md`.

---

## 4. Applied Optimization & Sync-M A/B Results

- **Launcher fix (`app/launcher/sync_launch.py`)**: Added automatic Windows + AMD HIP partial-pin cap (`43%` of visible RAM = `13.42 GiB` on this PC, `STRATA_PARTIAL_PIN=1`).
- **Verified auto-launch (0 retries, 0% SSD spill, no manual `--env`)**:
  - `Sync-S` (64K, `k8v4`, R7): warmup **55.3 tok/s**, SSD wait **0.065 ms** (was 50.0 tok/s / 3.624 ms after 3 failures).
  - `Sync-M` (64K, `q4_0`, R7): warmup **53.0 tok/s**, SSD wait **0.074 ms** (was impossible with shipped settings).
- **Sync-M A/B tuning**:
  - `STRATA_PARTIAL_PIN_GIB=14.0`: **FAIL** (`rc=5`, 3 retries) — confirms ~1 GiB headroom below 14.50 GiB is required.
  - `STRATA_HIP_ARENA=noncoherent`: **PASS** (warmup **53.0 tok/s**, JP 42.4 / EN 36.2).
  - `STRATA_HIP_ARENA=register`: **PASS** (warmup **56.8 tok/s**, +7.2% vs `coherent`, JP 34.0 / EN 43.6).
  - `--preset speed` (R4): **PASS** (warmup **60.5 tok/s**, +14.2% vs R7, JP 43.1 / EN 46.7).
- **Engine native build (`STRATA_PORTABLE=OFF`, `-march=native` on Ryzen 7 9700X + `gfx1101`-only)**:
  - Portable baseline (`STRATA_PORTABLE=ON`): Sync-M 3-prompt overall **51.7 tok/s** (warmup 54.6 tok/s).
  - Zen 5 native (`STRATA_PORTABLE=OFF`): Sync-M 3-prompt overall **55.0 tok/s** (**+6.4%**, warmup 54.9 tok/s, `EN_code` 49.5 -> 58.6 tok/s).
- **`STRATA_HIP_ARENA` 3-prompt A/B (Sync-M)**: `coherent` **53.5 tok/s** vs `register` **51.4 tok/s** -> `coherent` remains the optimal default.
- **Engine PR #1 (`gfx1101` exact speed switches, merged as `05d171c4d`)**:
  - Parity & unit tests PASS (`mmvf_rows_parity` 0 mismatches, `tq_mix_parity --r1q2 --bih3 --kmix` 0 failures, `arch_defaults_test: OK`).
  - **Dropped 2 of 9 switches** based on Sync-M (64K, `q4_0`, R7) PC A/B:
    - `STRATA_GDN_SPLIT`: HTTP 400 hard failure with Sync-M's `--lookup-max-t 12` (windows > 8 tokens require batched GDN commit).
    - `STRATA_QL_TQMIX_SMEM`: **-4.5%** speed regression (`40.54 tok/s` vs A10 median `42.45 tok/s`).
  - **Adopted 7 switches** (`MMVF_ROWS`, `ATTN_LANECELL`, `ATTN_MERGE_V2`, `TSUM`, `LFUSE`, `PLE_BATCH`, `HEAD_MIX_MULTI`):
    - 3-prompt overall: **44.30 tok/s** median (`45.13` / `43.47`) vs A10 all-OFF **42.45 tok/s** median (`41.63` / `43.27`) -> **+4.4% (+1.85 tok/s)**, memory-neutral (`502–535 MiB` free VRAM / `6571–6591` slots).
    - `STRATA_QL_LAG=1` `post` (combine + dense): **13.40 ms/window** vs A10 **14.34 ms/window** (**-0.94 ms/window**); host GPU-reach wait **15.84 ms** vs **18.84 ms**.
  - Normal launch without `STRATA_DEFAULTS=027` (template `026`) verified PASS (`読み込み 34 秒`, warmup `47.1 tok/s`).

---

## 5. Session 2 — Build Audit (Part A) & Quality-First Optimization (Part B)

- **Part A (Build)**: `build-gfx1101-zen5` already runs the optimal configuration (**Ninja + `STRATA_BUILD_TESTS=OFF` + `lld-link.exe` + `gfx1101` single-arch**, incremental rebuild **3.66 s**). `sccache` not installed; Defender exclusion check requires admin (recommend pen excludes `K:\sync-strata\engine`).
- **Part B (Quality-First Runtime, merged 7-switch engine, `STRATA_DEFAULTS=027`, 64K)**:
  - **B0 Baseline (`Sync-M`, R0 / `q4_0`)**: **29.66 tok/s** median (self-agreement 44.9%).
  - **B1 (`hipBLASLt` tuner)**: `BUILD.json` = `100500`, `tune_hipblaslt.exe` built, but failed 2x on Windows (rc=1, no output) -> stopped per Rule 1.
  - **B2 (`k8v4` KV upgrade)**: **33.26 tok/s** (**+12.1%** over `q4_0` R0!) with **higher K precision (INT8)**, only `-0.22 GiB` expert cache cost (`6325 slots`), 84.9% agreement with B0.
  - **B3 (VRAM audit)**: Expert cache already fills to **8.55 GiB (6500 slots)** with ~500 MiB free VRAM (physical ceiling before WDDM paging).
  - **B6 (HIP Graph)**: All decode verify windows (1–12 tokens) are already HIP-graph captured; remaining headroom **ESTIMATE <1–2%**.
  - **B7 (R curve, Sync-M `q4_0`)**: R0 **29.66** -> R7 **43.35** (+46.2%) -> R5 **45.69** (+54.0%) -> R4 **48.47** (+63.4%) tok/s; all passed `JP_math` (`391`) & `JP_explain` (`東京`).
  - **B8 (Sync-S R0)**: **39.28 tok/s** (+32.4% vs Sync-M R0, 8048 slots / 8.57 GiB).

---

## 6. §C — Decisions for pen (Gate Items)

1. **Template `STRATA_DEFAULTS=026` -> `027`**: **Recommended YES** — merged 7-switch gfx1101 set gives **+4.4%** on Sync-M (44.30 vs 42.45 tok/s) with zero VRAM cost.
2. **KV format (`q4_0` vs `k8v4`)**: **Recommended `k8v4`** — higher precision (K=INT8) AND **+12.1% faster** on R0 (33.26 vs 29.66 tok/s) for only 0.22 GiB VRAM.
3. **Tail skip (`R`)**: **Recommended `R5` or `R7`** — `R7` gives +46.2% (43.35 tok/s) and `R5` gives +54.0% (45.69 tok/s) while staying well within baseline self-agreement; `R4` reaches 48.47 tok/s (+63.4%) with slightly lower agreement (41.0%).
4. **Daily pack (`Sync-S` vs `Sync-M`)**: **Recommended `Sync-M` + `k8v4` + `R5/R7`** — Sync-M runs 100% RAM-resident (0% SSD spill) and lets you toggle back to R0 anytime, whereas Sync-S's quantization loss is permanent (Sync-S R0 = 39.28 tok/s vs Sync-M R7 = 43.35 tok/s).
5. **GPU power/clock & Defender**: Adding `K:\sync-strata\engine` to Windows Defender exclusions and optional Radeon undervolt/power-limit tuning are pen-side OS/driver actions.

---

## 7. RX 7800 XT Specialized Follow-up (Applied)

- **Template (`app/launcher/engine-template.json`)**: Enabled `STRATA_DEFAULTS=027` (`k8v4` already default) so all `gfx1101` defaults activate on normal launch.
- **`STRATA_EXPERT_V2=1` (Adopted into `gfx1101` defaults, engine `b86411410`)**: Improved Sync-M (`k8v4`, R7) from **43.67 tok/s** to **45.28 tok/s** (**+3.7%**, `EN_code` **49.51 tok/s**) with **zero VRAM cost** (`531 MiB / 6297 slots`). `gfx1101` now defaults to **8 exact speed switches** (`arch_defaults_test: OK`).
- **`STRATA_FUSE_HITS=1` (Adopted into `gfx1101` defaults, engine `d1c309c7f`)**: Folds `moe_hit_add` into `combine` (eliminating redundant MoE output read/write), reaching **45.58 tok/s** on Sync-M (`k8v4`, R7) with zero VRAM cost. `gfx1101` now defaults to **9 exact speed switches** (`arch_defaults_test: OK`).
- **`gfx1101-hipblaslt-100500.txt` (Generated & committed)**: Repaired `tune_hipblaslt.exe` execution (ROCm DLL `PATH` + per-shape isolation around `N=1` crash) and generated 30/32 tuned shapes for RX 7800 XT (**3.67x–15.07x** vs hipBLAS).
- **`STRATA_EXPDEC=1` (43.51 tok/s) & `STRATA_Q8_PACKED=1` (43.54 tok/s)**: Neutral on decode -> not added.
- **Extended 10-knob sweep (QuantLab PCIe/CPU pool + `QFUSE`/`Q6_PACKED`)**: `BASE_8SW` reproduced at **45.20 tok/s** (`EN_code` **49.99 tok/s**); all 10 additional knobs (`PCIE_LAYER`, `ASYNC_COMMIT`, `PERSIST_READERS`, `QFUSE`, `Q6_PACKED`, `ONEPHASE`, `FUSED_QUANT`, `SPIN_2000/5000`) were neutral or slower (40.92–44.99 tok/s) -> none added. Current 8-switch + Zen 5 native + `k8v4` + `027` stack is the verified optimum for this PC.

---

## 8. Negative Results & Regressions Reference (RX 7800 XT / 9700X / Windows 11)

All tested items that failed, stalled, or regressed vs the adopted optimum (**45.58 tok/s**, 9-switch `d1c309c7f` + `027` + `k8v4` + R7):

| Category | Item | Result | Reason / Finding |
|---|---|---|---|
| **Hard Failure** | `STRATA_GDN_SPLIT=1` | HTTP 400 error | Incompatible with Sync-M's `--lookup-max-t 12` (windows > 8 require batched GDN commit). |
| **Hard Failure** | `STRATA_WDDM_BUDGET=0` | **7.23 tok/s** (-84%) | Expanded slots to 7498 (9.86 GiB) but triggered WDDM system-RAM paging collapse. |
| **Hard Failure** | `STRATA_SH_STREAM=1` (CUDA default) | **10.01 tok/s** (-78%) | Windows HIP multi-stream graph fork caused severe stall (warmup 1.3 tok/s). |
| **Hard Failure** | `AMD_SERIALIZE_KERNEL=2`, `STRATA_HIP_VMM=1`, `STRATA_QL_DMA_GPUFLAG=1`, `PARTIAL_PIN_GIB=14.0` | Crash / HTTP 503 / `rc=5` | Violates Windows AMD HIP stability or 14.50 GiB OS pinned-memory ceiling. |
| **CUDA/gfx12/1151 Ports** | `STRATA_SIDE_MIXER=1 / 2` (CUDA `sm_120` default) | **37.73 / 37.15 tok/s** (-17〜18%) | Multi-stream graph branches add driver sync overhead on Windows HIP. |
| **CUDA/gfx12/1151 Ports** | `STRATA_GR_NORM_FAST=1` (gfx12 default) | **41.78 tok/s** (-8.3%) | Slower on gfx1101 than default split norm. |
| **CUDA/gfx12/1151 Ports** | `STRATA_EXP_MODE=8` (gfx1151 default) | **42.80 tok/s** (-6.1%) | LDS-staged gate/up fusion slower on discrete gfx1101. |
| **CUDA/gfx12/1151 Ports** | `STRATA_NO_MMVQ_ROWS2=1` (gfx12/sm_86 default) | **44.26 tok/s** (-2.9%) | Forcing 1-row-per-block across all shapes hurts `6144->2560`. |
| **Kernel / Fusion Knobs** | `STRATA_QL_TQMIX_SMEM=1` | **40.54 tok/s** (-4.5% vs A10) | LDS occupancy loss outweighs global-read savings on gfx1101 wave32. |
| **Kernel / Fusion Knobs** | `STRATA_FUSE_WAIT=1`, `STRATA_QFUSE_HC=1`, `STRATA_FUSE_CONVAB=1`, `STRATA_QFUSE=1`, `STRATA_Q6_PACKED=1` | **41.77–43.41 tok/s** (-5〜8%) | Neutral or slower on gfx1101. |
| **Kernel / Fusion Knobs** | `STRATA_EXPDEC=1`, `STRATA_Q8_PACKED=1`, `STRATA_QL_PCIE_LAYER=1` | **43.51–44.99 tok/s** | Neutral on decode. |
| **CPU / Compiler / PGO** | `strata_kernels_cpu` + `-march=native -mprefer-vector-width=512` | **43.14 tok/s** (-4.6%) | Over-vectorizes small loops; hand-written AVX-512 in `expert.cpp` is already optimal. |
| **CPU / Compiler / PGO** | Host C++ PGO (`strata_kernels_cpu` + `strata_engine`, 84.9M counts) | **43.01 tok/s** (-4.9%) | CLI profile diverges from `--serve` 64K + async-adapt branch distribution. |
| **CPU / Compiler / PGO** | `STRATA_HOST_CORE=last / sibling`, `STRATA_POOL_SPIN_US=2000 / 5000` | **41.84–42.99 tok/s** (-5〜7%) | Default `first` core + default spin is faster on 9700X. |
| **Template / Spec Decode** | `PERSIST_READERS=0`, `ONEPHASE=0`, `ASYNC_COMMIT=0`, `DMA_BATCH=4`, `QL_FUSED_QUANT=1` | **40.92–44.27 tok/s** | Shipped template defaults are already optimal. |
| **Template / Spec Decode** | `--spec-min-p 0.35 / 0.65`, `--mtp-max-t 6` | **41.93–42.13 tok/s** (-7〜8%) | Default `--spec-min-p 0.5 --mtp-max-t 4` is the sweet spot. |
