# PROGRESS — Sync-Strata RX 7800 XT (gfx1101) Optimization

Machine: Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101, 16 GB), Windows 11.
Models dir: `K:\sync-strata\model`

## Setup & Step 1 — Kit check
- Checked default install locations (`%LOCALAPPDATA%\Programs\SyncStrata`, `%LOCALAPPDATA%\SyncStrata`): not installed.
- Downloading `SyncStrata-0.1.4.zip` from `hiruhiru2005/sync-strata` release `v0.1.4` and running `setup.cmd -ModelsDir K:\sync-strata\model`.

### Step 1 Results (PASS)
- Installed `SyncStrata v0.1.4` (`engine-hip-rdna3 0.2.7-win1120`, commit `762a3b05`, ROCm `10.2.0a20260930`).
- `app\engine-hip-rdna3\bin\BUILD.json` confirms `"archs": ["gfx1100", "gfx1101", "gfx1102", "gfx1151"]`.
- `strata-device.exe` output (verbatim):
```
strata: Windows budgets 15408 of this card's 16368 MiB for this process; free VRAM is counted within that (STRATA_WDDM_BUDGET=0: off)
device 0: AMD Radeon RX 7800 XT
  HIP arch            gfx1101 wave32 (compiled for gfx1100,gfx1101,gfx1102,gfx1151)
  multiprocessors     30
  VRAM total / free   15.984 GiB (17163091968 B) / 14.906 GiB (16004890624 B)
  driver / runtime    71726391 / 71726391
  HIP runtime         C:\Users\pengin0053\AppData\Local\Programs\SyncStrata\app\engine-hip-rdna3\bin\amdhip64_7.dll
```

## Step 2 — Sync-XS smoke (PASS)
- Settings: 64K context (`--context 65536`), R7 tail skip (`STRATA_ROUTE_TAIL_SKIP=7`), Windows Radeon defaults untouched.
- Launcher output:
  - `空き RAM 27.4 GiB（エンジンに 2.7，余白 2.25 を除くと専門家に 22.5 GiB），VRAM の席 約 7.7 GiB，画面はこの GPU（予約 768 MiB）`
  - `ほかのアプリから 6.2 GiB を追い出しました（アプリは閉じていません．空き RAM 21.7 → 27.9 GiB）`
  - `RAM の枠 12.75 GiB，輪なし`
  - Warmup: `1 窓 31.509 ms = GPU の待ち 14.436 + CPU 側 8.617（計画 0.361・量子化 0.623・SSD の待ち 0.065・専門家 7.531）+ 下書き 2.941 + ほか 5.51．1 窓で 1.878 トークン（下書きの当たり 64.6%）→ 59.6 tok/s．`
- Engine startup log (`strata-auto.log`, verbatim):
  - `free VRAM` / `slots`:
    - `strata: Windows budgets 15408 of this card's 16368 MiB for this process; free VRAM is counted within that (STRATA_WDDM_BUDGET=0: off)`
    - `strata generate: expert cache auto: 10.00 GiB free, 768 MiB reserved (+153 MiB for the draft head) -> 6084 slots`
    - `strata generate: only 54 MiB free once the slots are written (reserve 768 MiB); shrinking the expert cache`
    - `strata generate: expert cache 9086 slots, 8.34 GiB of VRAM; policy is`
    - `strata serve: 570 MiB of VRAM free with everything loaded`
    - `strata serve: WARNING: only 570 MiB of VRAM free at the start of this request (below 1024 MiB)...`
  - Granted RAM budget:
    - `FileExpertSource: available RAM 25.74 GiB, 25.86 GiB after the mapped experts left the process working set (#467)`
    - `FileExpertSource: RAM budget 12.75 GiB: 15490 of the 12.13 GiB of experts the GPU cache does not hold, by profile rank; the rest are read from the files`
    - `FileExpertSource: mapped pinned cache complement ready: resident 12.75 GiB, pinned 12.75 GiB in 6 s; page-locked and mapped (coherent)`
  - Commit / commit-cap warnings:
    - `FileExpertSource: before complement allocation: requested 12.75 GiB, available RAM 25.86 GiB, available commit 32.16 GiB (limit 61.19 GiB), available virtual address space 130781.84 GiB`
    - `strata serve: Windows commit: 19.0 GiB left of a 61.2 GiB limit (RAM + page file)`
    - (No commit-cap warning.)
  - HIP runtime:
    - `strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)`
    - `strata generate: HIP runtime C:\Users\pengin0053\AppData\Local\Programs\SyncStrata\app\engine-hip-rdna3\bin\amdhip64_7.dll`
  - Graph capture lines:
    - `strata verify: capturing the 12-token window (570 MiB of VRAM free)` -> `captured the 12-token window (upload no error, sync no error)`
    - `strata verify: capturing the 6-token window (561 MiB of VRAM free)` -> `captured the 6-token window (upload no error, sync no error)`
    - `strata verify: capturing the 1-token window (561 MiB of VRAM free)` -> `captured the 1-token window (upload no error, sync no error)`
    - `strata verify: capturing the 4-token window (561 MiB of VRAM free)` -> `captured the 4-token window (upload no error, sync no error)`
    - `strata verify: capturing the 3-token window (561 MiB of VRAM free)` -> `captured the 3-token window (upload no error, sync no error)`
    - `strata verify: capturing the 2-token window (561 MiB of VRAM free)` -> `captured the 2-token window (upload no error, sync no error)`
- Smoke tests (temperature=0.0, max_tokens=512):
  - JP (`日本の首都はどこですか？一言で答えてください。`): `東京` (171 tokens, 2.70 s) — PASS
  - EN (`What is 17 * 23? Answer with just the number and a one-sentence explanation.`): `391 — 17 multiplied by 23 equals 391.` (153 tokens, 3.05 s) — PASS

## Step 3 — Sync-S smoke + real numbers (PASS with fallback; critical pinned-memory ceiling found)
- Settings: 64K context (`--context 65536`), R7 tail skip, Windows Radeon defaults untouched.
- Launcher initial calculation:
  - `空き RAM 27.4 GiB（エンジンに 2.7，余白 2.25 を除くと専門家に 22.4 GiB），VRAM の席 約 7.7 GiB，画面はこの GPU（予約 768 MiB）`
  - `RAM の枠 16.25 GiB，輪なし`
- **Critical finding — Windows HIP pinned memory ceiling (14.50 GiB)**:
  - Attempt 1 (`--vram-reserve-mib 768 --resident-budget-gib 16.25`):
    - `strata generate: expert cache 7703 slots, 8.20 GiB of VRAM`
    - `FileExpertSource: QuantLab: pin bisect 14.25 -> 14.50 GiB (refused at 16.25; 3 tries, 4.5 s, converged; STRATA_QL_PIN_BISECT=1)`
    - `FileExpertSource: mapped pinned cache complement ready: resident 16.25 GiB, pinned 14.50 GiB in 18 s; page-locking refused (out of memory); 14.50 GiB of it registered for the GPU (the hottest); locked 1794 MiB via working-set minimum + VirtualLock`
    - FAILED: `strata serve: verify: mapped staging allocation failed [pinned-memory-exhausted] the OS gave no more page-locked memory`
  - Attempt 2 (same args): same failure (`pinned-memory-exhausted`).
  - Attempt 3 (`--vram-reserve-mib 1280 --resident-budget-gib 16.25`):
    - `strata generate: expert cache 7260 slots, 7.73 GiB of VRAM`
    - FAILED: same `pinned-memory-exhausted`.
  - Attempt 4 (launcher fallback: `--vram-reserve-mib 1792 --resident-budget-gib 13.0`):
    - `strata generate: expert cache 6762 slots, 7.20 GiB of VRAM`
    - `FileExpertSource: mapped pinned cache complement ready: resident 13.00 GiB, pinned 13.00 GiB in 6 s; page-locked and mapped (coherent)`
    - `strata serve: Windows commit: 19.8 GiB left of a 61.2 GiB limit (RAM + page file)`
    - `strata serve: 1559 MiB of VRAM free with everything loaded`
    - `strata: prefill plan inputs: 24.1 GiB experts, 7.2 GiB in the GPU caches, 13.0 GiB RAM copy (0 lend slots kept), file tier 3.9 GiB`
    - Graph capture: all 6 windows (12, 6, 1, 2, 3, 4) captured with `upload no error, sync no error`.
    - Warmup: `1 窓 36.417 ms = GPU の待ち 16.456 + CPU 側 11.681（計画 0.464・量子化 0.611・SSD の待ち 3.624・専門家 6.941）+ 下書き 3.034 + ほか 5.25．1 窓で 1.824 トークン（下書きの当たり 58.1%）→ 50.0 tok/s．`
- Comparison vs research estimates (`sync-ram-to-m.md` §1.2):
  - Research estimate: `seats 7.65 GiB`, `budget 16.42 GiB` (at ~25 GiB free RAM), `on_file 0.00 GiB`.
  - Measured (at 768 MiB reserve): `seats 8.20 GiB` (**+0.55 GiB** vs estimate), launcher `budget 16.25 GiB` (**-0.17 GiB** vs estimate).
  - Measured (after fallback to survive pinned-memory ceiling): `seats 7.20 GiB` (**-0.45 GiB**), `budget 13.00 GiB` (**-3.42 GiB**), `file tier 3.9 GiB` (**+3.9 GiB** on-file spill ≈ 16%).
- Smoke tests (on Attempt 4, temperature=0.0, max_tokens=512):
  - JP (`日本の首都はどこですか？一言で答えてください。`): `東京` (73 tokens, 1.81 s) — PASS
  - EN (`What is 17 * 23? Answer with just the number and a one-sentence explanation.`): `391. 17 multiplied by 23 equals 391.` (139 tokens, 3.97 s) — PASS

## Step 4 — Sync-M fit test (SKIPPED — M download withheld per brief)
- Brief rule: "NO M download yet if Step 3 numbers contradict the research".
- Contradiction: On Windows 11 + RX 7800 XT HIP, OS/driver page-locked memory caps at **14.50 GiB** (`pin bisect` converged at 14.50 GiB, leaving 0 pinned memory for verify staging). Even Sync-S's 16.25 GiB budget failed with `pinned-memory-exhausted` and fell back to 13.00 GiB. Therefore Sync-M (needing ~22 GiB RAM budget) cannot fit with shipped settings without first addressing the pinned-memory cap (e.g. `STRATA_PARTIAL_PIN_GIB` cap below 14 GiB). Sync-M (~32 GiB) was NOT downloaded.

## Step 5 — A/B the Windows Radeon defaults (Sync-S, 64K, `--ram-max-gib 13 --vram-reserve-mib 1280`)
Fixed prompt set (`temperature=0.0`, `max_tokens=256`):
- JP: `日本の首都はどこですか？また、その都市の特徴を3つ簡潔に挙げてください。`
- EN: `What is 17 * 23? Show the calculation briefly and give a one-sentence summary of why prime numbers matter in cryptography.`

Results (one variable at a time):
| Case | Status | Warmup tok/s | JP tok/s (tok / s) | EN tok/s (tok / s) | Sane |
|---|---|---:|---:|---:|---|
| `baseline` (shipped defaults) | PASS | 50.1 | 33.7 (160 / 4.74s) | 38.8 (221 / 5.70s) | Yes |
| `AMD_SERIALIZE_KERNEL=2` | FAIL (`HTTP 503` after warmup) | — | — | — | No |
| `STRATA_HIP_VMM=1` | FAIL (`UP rc=5`, 4/4 startup failures) | — | — | — | No |
| `STRATA_QL_DMA_GPUFLAG=1` | FAIL (`HTTP 503` after warmup) | — | — | — | No |
| `STRATA_HIP_ARENA=auto` | PASS | 49.0 | 34.1 (155 / 4.55s) | 39.0 (213 / 5.46s) | Yes |
| `--pcie-frac 0.7` | UNTESTED (no `--pcie-frac` flag in `sync.py`; `STRATA_QL_PCIE_AUTO=1` dynamically tuned share `0.398 -> 0.609 -> 0.566`) | — | — | — | — |

## Follow-up — Sync-S 16.25 GiB with `STRATA_PARTIAL_PIN_GIB=13.5` (PASS — breakthrough)
- Settings: `--model sync-s --context 65536 --ram-max-gib 16.25 --vram-reserve-mib 768 --env STRATA_PARTIAL_PIN=1 --env STRATA_PARTIAL_PIN_GIB=13.5`.
- Result: **First-try startup PASS** (0 fallback retries, no `pinned-memory-exhausted`).
  - `読み込み 27 秒，RAM の写し 16.25 GiB（GPU から読める固定 13.50 GiB）`
  - Warmup: `1 窓 32.34 ms = GPU の待ち 15.415 + CPU 側 8.43（計画 0.385・量子化 0.635・SSD の待ち 0.065・専門家 7.32）+ 下書き 3.01 + ほか 5.49．1 窓で 1.77 トークン（下書きの当たり 54.1%）→ 54.8 tok/s．`
  - SSD wait dropped from `3.624 ms` (13.0 GiB fallback) to `0.065 ms` (0% on-file spill), improving warmup speed from `50.0 tok/s` to `54.8 tok/s` (+9.6%).
- This unblocks Step 4 (Sync-M fit test) with settings only: `avail_RAM 27.4 GiB` -> `room 22.4 GiB`, `seats ~8.2-8.4 GiB` -> `on-file spill 0% (<=3%)`. Proceeding to download `sync-m`.

## Step 4 — Sync-M fit test (PASS — settings only, 0% SSD spill!)
- Settings: `kv_format=q4_0`, `--model sync-m --context 65536 --vram-reserve-mib 768 --env STRATA_PARTIAL_PIN=1 --env STRATA_PARTIAL_PIN_GIB=13.5` (no apps closed manually; ramsqueeze ran automatically).
- Launcher & startup output (verbatim):
  - `空き RAM 27.4 GiB（エンジンに 2.7，余白 2.25 を除くと専門家に 22.4 GiB），VRAM の席 約 7.7 GiB，画面はこの GPU（予約 768 MiB）`
  - `ほかのアプリから 1.4 GiB を追い出しました（アプリは閉じていません．空き RAM 26.7 → 28.1 GiB）`
  - `RAM の枠 22.25 GiB，輪なし`
  - `読み込み 32 秒，RAM の写し 22.25 GiB（GPU から読める固定 13.50 GiB）`
  - Warmup: `1 窓 32.67 ms = GPU の待ち 14.82 + CPU 側 9.471（計画 0.362・量子化 0.573・SSD の待ち 0.066・専門家 8.44）+ 下書き 2.891 + ほか 5.49．1 窓で 1.689 トークン（下書きの当たり 54.1%）→ 51.6 tok/s．`
- Smoke tests (`temperature=0.0`, `max_tokens=512`):
  - JP (`日本の首都はどこですか？一言で答えてください。`): `東京` (`71 tok / 1.76s = 40.5 tok/s`) — PASS
  - EN (`What is 17 * 23? Answer with just the number and a one-sentence explanation.`): `391 — 17 × 23 equals 391.` (`144 tok / 3.76s = 38.3 tok/s`) — PASS

## Optimization 1 — Windows HIP automatic partial-pin cap (`sync_launch.py`) + Sync-M A/B tuning
- Change in `app/launcher/sync_launch.py`: on Windows + AMD HIP, automatically cap `STRATA_PARTIAL_PIN_GIB` to `43%` of visible RAM (`13.42 GiB` on 31.19 GiB) with `STRATA_PARTIAL_PIN=1` whenever the computed pin size exceeds the cap, leaving ~1 GiB headroom below the 14.50 GiB OS/HIP pinned ceiling for verify staging.
- Verification & Sync-M A/B benchmark (`temperature=0.0`, `max_tokens=256`, 64K context):

| Case | Status | Retries | Warmup tok/s | SSD wait | JP tok/s | EN tok/s | Sane |
|---|---|---:|---:|---:|---:|---:|---|
| `sync-s_auto` (no manual env, k8v4) | PASS | 0 | 55.3 | 0.065 ms | 34.9 | 43.0 | Yes |
| `sync-m_auto_R7_baseline` (no manual env, q4_0) | PASS | 0 | 53.0 | 0.074 ms | 38.3 | 37.3 | Yes |
| `sync-m_pin14.0` (`STRATA_PARTIAL_PIN_GIB=14.0`) | FAIL (`rc=5`) | 3 | — | — | — | — | No |
| `sync-m_arena_noncoherent` | PASS | 0 | 53.0 | 0.055 ms | 42.4 | 36.2 | Yes |
| `sync-m_arena_register` | PASS | 0 | **56.8** | **0.048 ms** | 34.0 | **43.6** | Yes |
| `sync-m_R4_speed` (`--preset speed`, R4) | PASS | 0 | **60.5** | 0.070 ms | **43.1** | **46.7** | Yes |

- Key takeaways:
  - Both Sync-S and Sync-M now start cleanly on the first try (`retries=0`, 0% SSD spill) with zero manual `--env` flags.
  - `14.0 GiB` pin cap fails (`pinned-memory-exhausted`), confirming that the `43%` (`13.42 GiB`) cap is right in the safe sweet spot.
  - `STRATA_HIP_ARENA=register` improved Sync-M warmup speed from `53.0` to `56.8 tok/s` (+7.2%) with sane outputs.
  - `--preset speed` (R4) reached `60.5 tok/s` warmup (`43.1` JP / `46.7` EN) on Sync-M.

## Optimization 2 — Engine submodule repoint & Zen 5 native (`STRATA_PORTABLE=OFF`) A/B on Sync-M
- Repointed `engine` submodule to `https://github.com/pengin0503/Strata.git` (`sync-engine-gfx1101`, `824dc0a7`), committed in `303c856`.
- Built `gfx1101`-only `strata.exe` with ROCm `10.2.0a20260930` (`K:\Strata\.rocm-win`):
  - **Portable baseline** (`STRATA_PORTABLE=ON`, AVX2): Sync-M (64K, `q4_0`, R7) warmup **54.6 tok/s**, 3-prompt overall **51.7 tok/s** (`JP_explain` 56.3, `EN_code` 49.5, `JP_math` 47.4).
  - **Zen 5 native** (`STRATA_PORTABLE=OFF`, `-march=native` / AVX-512): Sync-M (64K, `q4_0`, R7) warmup **54.9 tok/s**, 3-prompt overall **55.0 tok/s** (**+3.3 tok/s, +6.4%**; `JP_explain` 55.9, `EN_code` 58.6, `JP_math` 48.4).
- Also verified `STRATA_HIP_ARENA` 3-prompt A/B on Sync-M: `coherent` **53.5 tok/s** vs `register` **51.4 tok/s** -> kept `coherent` as default.

## Session 1 — Engine PR #1 (`sync-opt/mmvf-rows-gfx1101`, 9 -> 7 switches) Verification & A/B
- **Build (Zen 5 native, `build-gfx1101-zen5`, incremental, no CMake reconfigure)**:
  - Checked out `sync-opt/mmvf-rows-gfx1101` (`5ca50d945`, 9-switch gfx1101 defaults).
  - Incremental build of `strata`, `mmvf_rows_parity`, `tq_mix_parity` completed in **3.66 s** (2 files changed: `src/core/arch_defaults.cpp`, `src/core/arch_defaults_test.cpp`).
- **Parity / Unit Tests (PASS)**:
  - `ctest -R mmvf_rows_parity`: PASS (`432 cases, 1660200 values, 0 mismatches`, verified with both `STRATA_MMVF_ROWS=1` and `STRATA_MMVF_ROWS=1 STRATA_TSUM=1`).
  - `tq_mix_parity --r1q2 --bih3 --kmix`: PASS (`0 failures`).
  - `arch_defaults_test`: `arch_defaults_test: OK` (initially 9 switches, then updated to 7 switches after PC A/B).
  - Startup log with `STRATA_DEFAULTS=027`: confirmed `strata: gfx1101 (RDNA3): 9 exact speed switches on by default ...` (and `7 exact speed switches on by default` after dropping the 2 failing/regressing switches).
- **Sync-M A/B (`--model sync-m --context 65536 --kv q4_0 --preset quality --vram-reserve-mib 768`, `--env STRATA_DEFAULTS=027 --env STRATA_PLE_AUTO_RAM=0`, fixed 3 prompts SHA-256 `1c3d0b75bb8b13bc6656fa802169fd388a39ed89af6c6b00bdfc562d2259af1d`, `temperature=0`, `max_tokens=256`)**:
  - **Critical finding 1 — `STRATA_GDN_SPLIT=1` hard failure**: A0 (all 9 switches ON) failed with HTTP 400: `verify commit: windows past 8 tokens (--lookup-max-t) need the batched GDN commit (unset STRATA_COMMIT_BATCH=0, STRATA_GDN_SPLIT, STRATA_GDN_COMMIT_SPLIT=0)`. Incompatible with Sync-M's standard `--lookup-max-t 12`.
  - **Critical finding 2 — `STRATA_QL_TQMIX_SMEM=1` speed regression**: Single-switch isolation showed `40.54 tok/s` vs A10 median `42.45 tok/s` (**-4.5%**), dragging down the 8-switch (`GDN_SPLIT=0`: `39.04 tok/s`) and 7-switch (`GDN_SPLIT=0, HEAD_MIX_MULTI=0`: `39.98 tok/s`) runs.
  - **Note on determinism under R7 + `--adapt-async 1`**: Even identical A10 (all-OFF) runs produced different output hashes (`5dc9ba98f2694d87` vs `1eed3abba132eaf7`) due to asynchronous adaptive tiering + R7 tail skip.

| Arm | JP_explain tok/s (tok) | EN_code tok/s (tok) | JP_math tok/s (tok) | 3-prompt overall | free VRAM / slots | Verdict |
|---|---:|---:|---:|---:|---|---|
| **A0** (all 9 ON) | — | — | — | **FAIL (HTTP 400)** | 536 MiB / 6569 | **FAIL** (`GDN_SPLIT` incompatible with `--lookup-max-t 12`) |
| **A10** (all OFF, run 1) | 39.89 (186) | 44.26 (240) | 39.84 (136) | **41.63 tok/s** | 535 MiB / 6569 | Baseline |
| **A10** (all OFF, run 2) | 42.93 (256) | 44.44 (256) | 41.95 (149) | **43.27 tok/s** | 535 MiB / 6569 | Baseline (median **42.45 tok/s**) |
| **A7** (`GDN_SPLIT=0`, 8 ON) | 32.56 (106) | 42.15 (243) | 39.83 (161) | 39.04 tok/s | 537 MiB / 6567 | Slower (`TQMIX_SMEM` drag) |
| **A7+A9** (`GDN_SPLIT=0, HEAD_MIX=0`, 7 ON) | 39.60 (239) | 41.62 (256) | 37.88 (140) | 39.98 tok/s | 537 MiB / 6567 | Slower (`TQMIX_SMEM` drag) |
| **S1** (`MMVF_ROWS=1` only) | 41.66 (231) | 45.20 (256) | 40.51 (134) | 42.78 tok/s | 537 MiB / 6567 | KEEP (+0.8%) |
| **S2** (`ATTN_LANECELL=1` only) | 43.75 (256) | 47.01 (256) | 39.57 (126) | **44.06 tok/s** | 535 MiB / 6569 | KEEP (+3.8%) |
| **S3** (`ATTN_MERGE_V2=1` only) | 38.81 (183) | 48.01 (256) | 40.56 (141) | 42.89 tok/s | 503 MiB / 6590 | KEEP (+1.0%) |
| **S4** (`QL_TQMIX_SMEM=1` only) | 38.58 (228) | 44.06 (256) | 38.05 (134) | **40.54 tok/s** | 503 MiB / 6590 | **DROP (-4.5%)** |
| **S5** (`TSUM=1` only) | 39.47 (172) | 44.24 (231) | 43.46 (164) | 42.46 tok/s | 503 MiB / 6590 | KEEP (neutral) |
| **S6** (`LFUSE=1` only) | 43.80 (256) | 43.92 (256) | 45.16 (171) | **44.18 tok/s** | 503 MiB / 6590 | KEEP (+4.1%) |
| **S8** (`PLE_BATCH=1` only) | 38.63 (176) | 45.29 (256) | 40.26 (135) | 41.81 tok/s | 504 MiB / 6592 | KEEP (within noise) |
| **S9** (`HEAD_MIX_MULTI=1` only) | 41.69 (249) | 44.29 (242) | 40.15 (134) | 42.30 tok/s | 504 MiB / 6592 | KEEP (neutral) |
| **BEST7** (7 switches, run 1) | 45.23 (253) | **48.26 (245)** | 40.20 (134) | **45.13 tok/s** | 502 MiB / 6591 | **PASS** |
| **BEST7** (7 switches, run 2) | 40.95 (191) | 45.93 (256) | 42.93 (160) | **43.47 tok/s** | 535 MiB / 6571 | **PASS (median 44.30 tok/s, +4.4% vs A10)** |

- **Profile (`STRATA_VERIFY_PROFILE=1 STRATA_QL_LAG=1`)**:
  - `BEST7`: overall **41.06 tok/s**, `post` (combine + dense) **12.67 / 13.19 / 14.33 ms** (avg **13.40 ms**), host GPU-reach wait avg **15.84 ms** (CPU waited for GPU experts **2.44 ms**).
  - `A10`: overall **33.53 tok/s**, `post` (combine + dense) **13.71 / 14.27 / 15.04 ms** (avg **14.34 ms**), host GPU-reach wait avg **18.84 ms** (CPU waited for GPU experts **4.49 ms**).
- **Spec change & Merge (Step 5)**:
  - Dropped `STRATA_GDN_SPLIT` and `STRATA_QL_TQMIX_SMEM` from `gfx1101` defaults in `src/core/arch_defaults.cpp` and updated `src/core/arch_defaults_test.cpp` (OLD: 9 switches; NEW: 7 switches + explicit negative check for the 2 dropped switches; `arch_defaults_test: OK`).
  - Committed `e5b527c7c` on `sync-opt/mmvf-rows-gfx1101`, merged into `sync-engine-gfx1101` (`05d171c4d`), and pushed.
  - Template `STRATA_DEFAULTS=026` left untouched per brief.
- **Normal launch check (Step 6, PASS)**:
  - Launched merged `strata.exe` on Sync-M without `STRATA_DEFAULTS=027` (026 default): started cleanly on first try (`読み込み 34 秒`, warmup `47.1 tok/s`).

## Session 2 — Build Audit (Part A) & Quality-First Runtime Optimization (Part B)
### Part A — Build Speed Audit (`build-gfx1101-zen5`)
- **A0/A1/A2/A4 (Already applied in `build-gfx1101-zen5`)**:
  - `CMakeCache.txt` confirms the active Zen 5 native build tree already uses **Ninja** (`CMAKE_GENERATOR=Ninja`), **`STRATA_BUILD_TESTS=OFF`** (A1), **`lld-link.exe`** (A4), and single-arch **`CMAKE_HIP_ARCHITECTURES=gfx1101`**.
  - Incremental rebuild (2 files changed in Session 1): **3.66 s** (`strata`, `mmvf_rows_parity`, `tq_mix_parity`); `tune_hipblaslt` target build: **~5 s**.
- **A3 (`sccache`)**: Not installed on this PC (skipped; incremental Ninja builds are already <5 s).
- **A4 (Windows Defender exclusions)**: Non-admin shell returned `N/A: Must be an administrator to view exclusions` -> flagged for pen to add `K:\sync-strata\engine` to Defender exclusions if not already excluded.

### Part B — Quality-First Runtime Optimization (all runs with merged 7-switch `strata.exe`, `STRATA_DEFAULTS=027`, `STRATA_PLE_AUTO_RAM=0`, 64K context, `--vram-reserve-mib 768`)
- **B0 (Zero-degradation baseline, `STRATA_ROUTE_TAIL_SKIP=0`, KV `q4_0`)**:
  - `B0_SyncM_R0_r1`: **29.55 tok/s** (warmup 28.4, `JP_explain` 26.33 / `EN_code` 32.52 / `JP_math` 28.65, free VRAM 524 MiB, 6500 slots / 8.55 GiB).
  - `B0_SyncM_R0_r2`: **29.77 tok/s** (warmup 31.8, `JP_explain` 23.14 / `EN_code` 32.96 / `JP_math` 31.35, free VRAM 494 MiB, 6481 slots / 8.53 GiB).
  - **Baseline median**: **29.66 tok/s**; baseline self-agreement (`r1` vs `r2` text similarity): **44.9%** (due to `--adapt-async 1` non-determinism and `max_tokens=256` reasoning truncation on `EN_code`).
- **B1 (hipBLASLt gfx1101 table) — STOPPED (2 failures)**:
  - `BUILD.json` confirmed `"hipblaslt_version": 100500`.
  - Built `tune_hipblaslt.exe` in ~5 s, but running it failed twice with exit code 1 and no output (both from `build-gfx1101-zen5` with ROCm PATH and from `dist-gfx1101\strata-windows-x64-hip`). Stopped per Rule 1.
- **B2 (KV precision upgrade, Sync-M R0)**:
  - `k8v4` (K=INT8 / V=Q4_0): **33.26 tok/s** (warmup **42.0**, **+12.1%** vs `q4_0` R0!), `6325 slots (8.32 GiB)` (-0.22 GiB vs `q4_0`), free VRAM `521 MiB`, B0 agreement **84.9%**, all answers correct (`391`, `東京`).
  - `q8_0` / `f16`: rejected by `sync_launch.py --kv` (`rc=2`).
- **B3 (Expert cache VRAM audit)**:
  - Actual VRAM usage is already **8.55 GiB (6500 slots)** on Sync-M (higher than the 7.7 GiB research estimate), leaving **494–524 MiB** free VRAM (below the engine's 1024 MiB WDDM paging warning threshold). Current `--vram-reserve-mib 768` is already at the safe physical ceiling; expanding further risks WDDM system-RAM paging collapse.
- **B4 / B5 / B6 (Pipeline / PGO / HIP Graph audit)**:
  - **B4**: `STRATA_QL_LAG=1` from Session 1 already showed `post` (combine+dense) 13.40 ms, host GPU-reach wait 15.84 ms (CPU waited for GPU experts 2.44 ms), PCIe auto active.
  - **B5 (PGO)**: Deferred — CPU side is already Zen 5 native (`-march=native` AVX-512, +6.4% verified in Opt 2); full instrumented+PGO rebuild x2 deferred until pen decides if worth maintenance cost.
  - **B6 (HIP Graph scope — investigation only)**: Verified in `strata-auto.log` and `verify.cpp` that all decode verify windows (1, 2, 3, 4, 5, 6, 12 tokens) are already HIP-graph captured (`upload no error, sync no error`). Uncaptured remainder is only inter-window host sync (`commit/emit` 0.06 ms, `draft` 3.3 ms, `adapt wait` 0.1 ms). **ESTIMATE** remaining graph headroom: **<1–2%**.
- **B7 (Tail skip `R` degradation curve, Sync-M, KV `q4_0`) & B8 (Sync-S vs Sync-M)**:

| Case | Overall tok/s | vs B0 M R0 | Warmup tok/s | Agreement vs B0 (`r1` self=44.9%) | Free VRAM / slots | JP_math `391` / `東京` |
|---|---:|---:|---:|---:|---|---|
| **B0 Sync-M R0** (`q4_0`, median) | **29.66** | 0.0% | 28.4–31.8 | 44.9% (self) | 494–524 MiB / 6481–6500 | PASS / PASS |
| **B2 Sync-M R0 (`k8v4`)** | **33.26** | **+12.1%** | **42.0** | **84.9%** | 521 MiB / 6325 (8.32 GiB) | PASS / PASS |
| **B7 Sync-M R7** (`q4_0`) | **43.35** | **+46.2%** | 51.7 | 54.8% | 531 MiB / 6484 (8.53 GiB) | PASS / PASS |
| **B7 Sync-M R5** (`q4_0`) | **45.69** | **+54.0%** | 49.0 | **74.9%** | 498 MiB / 6508 (8.56 GiB) | PASS / PASS |
| **B7 Sync-M R4** (`q4_0`) | **48.47** | **+63.4%** | 47.7 | 41.0% | 531 MiB / 6484 (8.53 GiB) | PASS / PASS |
| **B8 Sync-S R0** (`q4_0`) | **39.28** | **+32.4%** | 45.4 | 38.8% | 508 MiB / 8048 (8.57 GiB) | PASS / PASS |

## Session 2 Follow-up — RX 7800 XT Specialized Optimization (`027` + `k8v4` + `EXPERT_V2` + `hipBLASLt` table)
- **Template update**: Switched `app/launcher/engine-template.json` from `STRATA_DEFAULTS=026` to **`027`** (`k8v4` already default) and synced to `%LOCALAPPDATA%\Programs\SyncStrata\app\launcher\engine-template.json`.
- **Repaired `tune_hipblaslt.exe` (B1 recovery)**:
  - Root cause of earlier `rc=1`: missing `libhipblaslt.dll` / `amdhip64_7.dll` on `PATH` (`0xC0000135`), plus `N=1` shapes causing an access violation (`0xC0000005`) in hipBLASLt.
  - Running each of the 32 shapes individually with ROCm DLLs on `PATH` succeeded on **30/32 shapes** with **3.67x–15.07x speedup vs hipBLAS** (e.g. `bf16 N=4 K=10240 T=8192`: `15.07x`, `bf16 N=2560 K=2560 T=4096`: `7.08x`, `f16 N=2560 K=6144 T=8192`: `8.51x`).
  - Saved `tools/hip/gfx1101-hipblaslt-100500.txt` (and copied to `dist-gfx1101\strata-windows-x64-hip\tuning\`).
- **RX 7800 XT Specialized A/B (Sync-M, 64K, `k8v4`, `STRATA_DEFAULTS=027`, R7)**:

| Case | JP_explain tok/s | EN_code tok/s | JP_math tok/s | Overall tok/s | Warmup tok/s | Free VRAM / slots | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| **NEW_BASE_R7** (`k8v4`, 7 switches) | 39.51 | 46.63 | 45.59 | **43.67** | 52.1 | 531 MiB / 6297 (8.29 GiB) | Baseline |
| **NEW_BASE_R5** (`k8v4`, R5) | 38.46 | 43.78 | 46.52 | 42.61 | **54.8** | 531 MiB / 6297 (8.29 GiB) | Reference |
| **HIPBLASLT_R7** (`gfx1101-hipblaslt-100500.txt`) | 33.74 | 48.91 | 42.61 | 42.47 | 53.7 | 499 MiB / 6323 (8.32 GiB) | Prefill table committed (decode neutral) |
| **EXPDEC_R7** (`STRATA_EXPDEC=1`) | 42.07 | 47.27 | 40.14 | 43.51 | 53.2 | 531 MiB / 6296 (8.29 GiB) | Neutral (not added) |
| **EXPERT_V2_R7** (`STRATA_EXPERT_V2=1`) | **43.03** | **49.51** | 42.45 | **45.28** | 50.1 | 531 MiB / 6297 (8.29 GiB) | **ADOPTED (+3.7%, 0 VRAM cost)** |
| **Q8_PACKED_R7** (`STRATA_Q8_PACKED=1`) | 38.63 | 49.04 | 41.59 | 43.54 | 46.3 | 531 MiB / 6297 (8.29 GiB) | Neutral (not added) |

- **Adopted into engine (`b86411410` on `sync-engine-gfx1101`)**:
  - Added `STRATA_EXPERT_V2=1` to `gfx1101` defaults (now **8 exact speed switches**), updated `arch_defaults_test.cpp` (`arch_defaults_test: OK`), and committed `tools/hip/gfx1101-hipblaslt-100500.txt`.

## Session 2 Extended — Autonomous Sweep of Remaining QuantLab / Kernel / CPU Pool Knobs (Sync-M, 64K, `k8v4`, R7, 8-switch baseline)
- Baseline `BASE_8SW` reproduced at **45.20 tok/s** (`EN_code` **49.99 tok/s**, matching earlier `45.28 tok/s`).
- All 10 additional experimental knobs tested below were neutral or slower than `BASE_8SW` -> **none added** (confirming the current 8-switch + Zen 5 native + `k8v4` + `027` configuration is a strong optimum):

| Case | Overall tok/s | vs `BASE_8SW` | Warmup tok/s | Free VRAM / slots | Verdict |
|---|---:|---:|---:|---|---|
| **BASE_8SW** (8 switches) | **45.20** | 0.0% | 52.4 | 529 MiB / 6299 | **KEEP (best)** |
| `STRATA_QL_PCIE_LAYER=1` | 44.99 | -0.5% | 52.1 | 497 MiB / 6323 | Drop (neutral) |
| `STRATA_QL_POOL_ONEPHASE=1 + FUSED_QUANT=1` | 44.27 | -2.1% | 53.7 | 531 MiB / 6296 | Drop |
| `STRATA_QL_FUSED_QUANT=1` | 43.19 | -4.4% | 50.1 | 531 MiB / 6297 | Drop |
| `STRATA_POOL_SPIN_US=2000` | 42.99 | -4.9% | 49.3 | 499 MiB / 6323 | Drop |
| `STRATA_Q6_PACKED=1` | 42.59 | -5.8% | 55.3 | 531 MiB / 6297 | Drop |
| `STRATA_QFUSE=1` | 42.58 | -5.8% | 52.3 | 531 MiB / 6297 | Drop |
| `STRATA_POOL_SPIN_US=5000` | 42.30 | -6.4% | 52.8 | 534 MiB / 6297 | Drop |
| `STRATA_QL_ASYNC_COMMIT=1` | 41.86 | -7.4% | 50.0 | 497 MiB / 6324 | Drop |
| `STRATA_QL_POOL_ONEPHASE=1` | 41.57 | -8.0% | 56.2 | 499 MiB / 6323 | Drop |
| `STRATA_QL_PERSIST_READERS=1` | 40.92 | -9.5% | 54.9 | 499 MiB / 6323 | Drop |
- **CPU compiler flag experiment (`strata_kernels_cpu` + `-march=native -mtune=native -mprefer-vector-width=512`)**:
  - Measured **43.68 / 42.60 tok/s** (median **43.14 tok/s**, **-4.6%** vs `BASE_8SW` 45.20–45.28 tok/s).
  - Hand-written AVX-512 kernels in `expert.cpp` were already optimal; forcing `-mprefer-vector-width=512` across `strata_kernels_cpu` regressed performance -> **reverted** `CMakeLists.txt` and restored optimal `strata.exe`.
- **Host C++ PGO (`strata_kernels_cpu` + `strata_engine`, 2236 funcs / 84.9M counts) & `STRATA_HOST_CORE` A/B**:
  - `PGO_r1` / `PGO_r2`: **43.14 / 42.87 tok/s** (median **43.01 tok/s**, **-4.9%** vs non-PGO `BASE_8SW` 45.20–45.28 tok/s).
  - `PGO_HOST_LAST` (`STRATA_HOST_CORE=last`): **41.84 tok/s**; `PGO_HOST_SIBLING` (`STRATA_HOST_CORE=sibling`): **42.99 tok/s**.
  - Verdict: **Not adopted** -> reverted `CMakeLists.txt` and restored non-PGO optimal `strata.exe`.
- **Challenging template defaults & speculative decoding A/B (Sync-M, 64K, `k8v4`, R7, 8-switch baseline `45.20–45.28 tok/s`)**:
  - `STRATA_WDDM_BUDGET=0`: slots expanded to `7498 (9.86 GiB)`, but triggered WDDM system-RAM paging -> collapsed to **7.23 tok/s** (proves WDDM budget is mandatory on Windows 11).
  - `STRATA_QL_PERSIST_READERS=0` (**42.99**), `STRATA_QL_POOL_ONEPHASE=0` (**41.38**), `STRATA_QL_ASYNC_COMMIT=0` (**42.41**), `STRATA_DMA_BATCH=4` (**43.66**) -> all slower than template defaults.
  - Speculative decoding: `--spec-min-p 0.35 --mtp-max-t 4` (**42.02**), `--spec-min-p 0.35 --mtp-max-t 6` (**41.93**), `--spec-min-p 0.65 --mtp-max-t 4` (**42.13**) -> template default (`0.5 / T4`) is already the sweet spot.
- **Redundant-read fusion A/B (`verify.cpp` gfx12-defaulted fusions on gfx1101)**:
  - **`STRATA_FUSE_HITS=1`** (folds `moe_hit_add` into `combine`, eliminating redundant MoE output read/write): **45.58 tok/s** (`JP_explain` 44.67 / `EN_code` 47.43 / `JP_math` 44.31, zero VRAM cost) -> **ADOPTED** into `gfx1101` defaults (now **9 exact switches**, `d1c309c7f`, `arch_defaults_test: OK`).
  - `STRATA_QFUSE_HC=1` (**42.89**), `STRATA_FUSE_WAIT=1` (**41.77**), `STRATA_FUSE_CONVAB=1` (**43.41**), `ALL3` (**42.67**) -> slower on gfx1101, not adopted.
- **gfx12 / gfx1151-gated kernels ported/tested on gfx1101 (vs 9-switch baseline `45.58 tok/s`)**:
  - `STRATA_GR_NORM_FAST=1` (`fused_gr.cu` gfx12 default): **41.78 tok/s** (-8.3%) -> not adopted.
  - `STRATA_NO_MMVQ_ROWS2=1` (`native_mmvq.cu` gfx12/sm_86 default): **44.26 tok/s** (-2.9%) -> not adopted.
  - `STRATA_EXP_MODE=8` (`iq_kernels.cu` gfx1151 default): **42.80 tok/s** (-6.1%) -> not adopted.
  - `ALL3_PORT` (all three combined): **44.88 tok/s** (-1.5%) -> not adopted.
- **CUDA-defaulted multi-stream graph forks tested on Windows HIP (gfx1101, vs 9-switch baseline `45.58 tok/s`)**:
  - `STRATA_SIDE_MIXER=1`: **37.73 tok/s** (-17.2%); `STRATA_SIDE_MIXER=2`: **37.15 tok/s** (-18.5%) -> not adopted.
  - `STRATA_SH_STREAM=1`: **10.01 tok/s** (Windows HIP multi-stream fork stall, warmup 1.3 tok/s) -> not adopted.
  - Conclusion: Windows AMD HIP (WDDM) strongly favors single-stream in-line graph execution (`SIDE_MIXER=0`, `SH_STREAM=0`).
