> Filed from the DSH VM run 3 deliverable (2026-12-03). Canonical A/B protocol for the nine-switch gfx1101 set in pengin0503/Strata PR #1.

# PC_AB_PROTOCOL2 — the nine-switch gfx1101 exact set (run 3)

Target: pen's PC only — Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101, 16 GB), Windows 11.
Engine: sync engine 0.1.52 (Strata 0.2.7 base) + run 1 + run 2 + `implementation3.patch`.
Nothing in this file was run on the DSH VM (no GPU, no HIP toolchain). Every speed
figure below is an **ESTIMATE**; the PC run is what turns them into measurements.

This file is self-contained: it repeats the fixed inputs and the precondition from
`PC_AB_PROTOCOL.md`, and it covers **all nine** switches now defaulted for gfx1101:

`STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL`, `STRATA_ATTN_MERGE_V2`,
`STRATA_QL_TQMIX_SMEM`, `STRATA_TSUM`, `STRATA_LFUSE`, `STRATA_GDN_SPLIT`,
`STRATA_PLE_BATCH`, `STRATA_HEAD_MIX_MULTI`.

---

## 1. What each arm is testing

| # | Switch | Path it changes | In-tree exactness evidence (re-opened in this tree for run 3) | OFF toggle | Expected direction (**ESTIMATE**) |
|---|---|---|---|---|---|
| 1 | `STRATA_MMVF_ROWS=1` | bf16 dense / HC / router / shared-expert / PLE GEMVs, 2–8 rows | `native_bf16.cu:136-140` "bit-identical to bf16_f32_mmvf_multi_kernel"; parity CTest `mmvf_rows_parity` | `STRATA_MMVF_ROWS=0` | small gain (run 1) |
| 2 | `STRATA_ATTN_LANECELL=1` | decode attention score phase, one cell per thread | `qsa_decode_attn.cu:173,914-916` "bit-identical scores, no shuffle reductions" | `STRATA_ATTN_LANECELL=0` | small gain (run 2) |
| 3 | `STRATA_ATTN_MERGE_V2=1` | merge of the attention partials (`attn_merge_v2_kernel`) | `qsa_decode_attn.cu:935` "bitwise the same output" (read at `:929`); harness `src/kernels/qsa_merge_daily_parity.cpp` (CUDA-only build, see §3) | `STRATA_ATTN_MERGE_V2=0` | small gain; already on in the gfx12 table here |
| 4 | `STRATA_QL_TQMIX_SMEM=1` | bih3/R1Q2 resident-expert gate/up + down, codebook staged in LDS | `iq_kernels.cu:2757-2762,8851-8852` "bitwise the same sums"; `tq_mix_parity --r1q2 --bih3 --kmix` | `STRATA_QL_TQMIX_SMEM=0` | small gain where experts are VRAM-resident |
| 5 | `STRATA_TSUM=1` | rows-kernel and fused-GR warp sums as one transposed butterfly | `native_bf16.cu:185` "bitwise the same", `fused_gr.cu:2033`, `iq_kernels.cu:8938` | `STRATA_TSUM=0` | <1%; needs `MMVF_ROWS=1` for the rows path |
| 6 | `STRATA_LFUSE=1` | fewer launches around the shared expert and the KV append | `shared_expert.cu:228` "bitwise the two calls"; `kv_q8.cu:30-32` "every token's code is the single launch's"; `native_moe.cu:34-38` same expression/order | `STRATA_LFUSE=0` | small gain: launch-boundary cost only |
| 7 | `STRATA_GDN_SPLIT=1` | the GDN step over 4 blocks per head | `verify_kernels.cu:393-401` "Every column's arithmetic is the original's … bitwise equal"; `:1255` repeats it | `STRATA_GDN_SPLIT=0` | ~neutral: 0.0% on an R9700 in the gfx12 note here (`arch_defaults.cpp:30-31`); the A/B decides |
| 8 | `STRATA_PLE_BATCH=1` | the verify window's PLE key / value projections at once | `verify.cpp:1525-1527` "every row's arithmetic is the single-row call's" (read at `:1528`); the buffers are carved unconditionally (`verify.cpp:1130`) | `STRATA_PLE_BATCH=0` | small gain: weights read once per window |
| 9 | `STRATA_HEAD_MIX_MULTI=1` | the head's hyper-connection read for the window's rows in one launch | `verify.cpp:412` and `mtp.cpp:1223` "bitwise the same sums" (read at `verify.cpp:416`, `mtp.cpp:1120`) | `STRATA_HEAD_MIX_MULTI=0` | unknown; HIP had it opt-in only, so this is its first default — the A/B is the proof |

All nine are documented as bit-identical in-tree; the token-id check below is the proof on
this machine. **A switch that fails the token-id check is a correctness failure, not a
speed result** (see §8). `STRATA_HEAD_MIX_MULTI` is the highest-risk arm: it is the only
one of the nine that no HIP default has ever enabled.

## 2. Precondition that must not be skipped: `STRATA_DEFAULTS=026`

The app template sets `STRATA_DEFAULTS: "026"` (`app/app/launcher/engine-template.json:44`) and
`serve/server.py:3776-3777` passes that `env` to the engine. Under `026`, `arch_default_env`
returns an empty table, so **all nine gfx1101 defaults do nothing on the app's normal start**.
`--preset speed|quality` does not change it; only an explicit `--env` does
(`sync_launch.py:515-517`).

Therefore **every arm** below passes:

```
--env STRATA_DEFAULTS=027
```

`027` is "anything that is not 026" to `is_026_token()`; it re-enables the 0.2.7 defaults.
On this machine (HIP, gfx1101) the only other 0.2.7 default that `026` was holding back is
`STRATA_PLE_AUTO_RAM` (`include/strata/core/ple_residency.hpp:30-32`; every other 026-gated
rule in this tree is CUDA-only or gfx12-only). To keep the A/B to one variable, every arm
also passes:

```
--env STRATA_PLE_AUTO_RAM=0
```

`STRATA_ROUTE_PRIOR=0` already comes from the template, so it is not a second variable.
If `STRATA_PLE_AUTO_RAM=0` turns out to change answers (it should not; it is a residency
policy), stop and record it — do not fold it into the result.

## 3. Build and sanity checks (PC only)

1. Get the tree with run 1 + run 2 (the branch that carries them, currently
   `sync-opt/mmvf-rows-gfx1101` at `9c0b7570`), then apply this run's incremental patch:

   ```
   cd app/engine && git apply -p2 ../../implementation3.patch
   ```

   If starting from bare `824dc0a7`, apply in order:
   `implementation.patch`, `implementation2.patch`, `implementation3.patch`
   (each is incremental on the one before it).
2. Build the engine and the tests the usual way (the PC's existing gfx1101 build tree is fine).
3. Run the CPU-only default-table test:

   ```
   arch_defaults_test
   ```

   Expect `arch_defaults_test: OK`. The engine startup must print
   `strata: gfx1101 (RDNA3): 9 exact speed switches on by default (STRATA_GFX11_DEFAULTS=0 ...):
   MMVF_ROWS ATTN_LANECELL ATTN_MERGE_V2 QL_TQMIX_SMEM TSUM LFUSE GDN_SPLIT PLE_BATCH HEAD_MIX_MULTI`.
   If the count is not 9 or a name is missing, one of the nine is already set in the launch
   environment (a user value wins) — record which, and clear it before A0.
4. GPU parity routes that exist on this HIP PC:

   | Command | Expect |
   |---|---|
   | `ctest -R mmvf_rows_parity` | `... 0 mismatches` (covers `MMVF_ROWS`, and `TSUM` with `STRATA_TSUM=1`) |
   | `tq_mix_parity --r1q2 --bih3 --kmix` | pass (CPU rows vs the GPU bih3/R1Q2 kernels; covers `QL_TQMIX_SMEM`) |

   **Correction to run 2's protocol (verified in CMakeLists):** `qsa_slots_parity_lanecell` and
   `qsa_merge_daily_parity` are registered only under `STRATA_ENABLE_CUDA` and link
   `CUDA::cudart` (`CMakeLists.txt:543-561`). They are **not built on a HIP PC**, so they
   cannot be the parity proof here. For `ATTN_LANECELL` / `ATTN_MERGE_V2` / `LFUSE` /
   `GDN_SPLIT` / `PLE_BATCH` / `HEAD_MIX_MULTI` the proof on this machine is the identical
   greedy token ids across all arms (§6), plus each switch's own one-off arm.
5. Do not change any gate/CI configuration to make these pass. A skip is not a pass; record it.

## 4. Fixed inputs

- Pack/settings: **Sync-M**, context **65536** (64K), KV **q4_0** (the pack's `kv_format`;
  do not override `--kv`), **R7** (`--preset quality`), no other manual tuning.
- Engine start: the PC's normal app/launcher start for those settings, plus the `--env` entries
  of the arm. The direct equivalent is
  `py -3 app/launcher/sync_launch.py --model sync-m --context 65536 --preset quality --env ...`.
  Use the same engine binary and the same launcher line for every arm; only the `--env` list
  changes.
- Prompts: the fixed 3-prompt set. Put these exact strings in `ab3/prompts.txt` (one block per
  prompt, labels kept), hash the file (`certutil -hashfile ab3\prompts.txt SHA256`), and use
  that same file for every arm. Do not retype the prompts between arms.

  | Label | Prompt |
  |---|---|
  | `JP_explain` | `日本の首都はどこですか？また、その都市の特徴を3つ簡潔に挙げてください。` |
  | `EN_code` | `Write a short Python function that returns the nth Fibonacci number. Explain what it does in one sentence.` |
  | `JP_math` | `17 × 23 を計算し、計算の過程を簡単に示してください。` |

- Sampling: `temperature = 0`, `max_tokens = 256`. Send the same request body to every arm.
  The server's own repetition-penalty default (1.05 / last 256) is applied identically to all
  arms; leave it alone. Request `logprobs` (or the server's `top_logprobs`) and keep the engine
  log so the `T <id>` token-id lines can be extracted.
- Order: warm up with one short request (or the engine's own warmup) and **discard** it; then run
  `JP_explain`, `EN_code`, `JP_math` in that order. Same order every arm. If the engine's
  startup warmup tok/s is printed, record it.
- Leave ~1 GiB VRAM free (the Sync-M baseline already does: `--vram-reserve-mib 768`).
  Record `free VRAM` / `slots` from startup in every arm; a change there is a finding, not noise.

## 5. Arms

Run A0 first, then A1–A9 (one switch off each), then A10 (all off). One variable per arm.
Every arm carries the common `--env STRATA_DEFAULTS=027 STRATA_PLE_AUTO_RAM=0`.

| Arm | `--env` beyond the common two | Meaning |
|---|---|---|
| **A0 all-on** | *(none)* | the new default set (nine switches on) |
| **A1 MMVF off** | `STRATA_MMVF_ROWS=0` | isolates the 4-row bf16 GEMV |
| **A2 LANECELL off** | `STRATA_ATTN_LANECELL=0` | isolates the lane-cell attention scoring |
| **A3 MERGE_V2 off** | `STRATA_ATTN_MERGE_V2=0` | isolates the attention partial merge |
| **A4 TQMIX_SMEM off** | `STRATA_QL_TQMIX_SMEM=0` | isolates the LDS codebook |
| **A5 TSUM off** | `STRATA_TSUM=0` | isolates the transposed-butterfly sums |
| **A6 LFUSE off** | `STRATA_LFUSE=0` | isolates the shared-expert / KV-append fusions |
| **A7 GDN_SPLIT off** | `STRATA_GDN_SPLIT=0` | isolates the split GDN step |
| **A8 PLE_BATCH off** | `STRATA_PLE_BATCH=0` | isolates the window PLE batch |
| **A9 HEAD_MIX off** | `STRATA_HEAD_MIX_MULTI=0` | isolates the head hyper-connection multi read |
| **A10 all-off** | `STRATA_GFX11_DEFAULTS=0` | pre-change behaviour: no gfx1101 table |
| **A11 (optional)** | A10 on the **pre-change binary** | confirms A10 == the old build |

A11 is the rollback proof: if the pre-change binary is not available, say so and treat A10 as
the functional pre-change arm. A10 and A11 must agree within noise and produce the same token
ids.

Do not add `STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_QFUSE`, `STRATA_HC_Q8`, the
WMMA/PF prompt set, `STRATA_QL_TQMIX_ROWCH` or `STRATA_VERIFY_ASYNC_LAUNCH` to any arm.
`ROWCH` is a tuning value, not an on/off default, and stays A/B-only; `Q8_PACKED` / `Q6_PACKED`
/ `QFUSE` are not memory-neutral; `VERIFY_ASYNC_LAUNCH` is CUDA-only.

## 6. What to record for every arm

1. **Token ids:** the full `T <id>` sequence for each prompt. Compute SHA-256 of the three
   sequences (one hash per prompt, or one combined). **All arms A0–A11 must have identical
   token ids**; if any differs, the bit-identical claim for that switch failed -> that switch
   stays off (see §8) and the difference is recorded with the first divergent token index.
2. **Speed:** startup warmup tok/s; per-prompt tok/s and token count; 3-prompt total tok/s.
3. **Attribution:** after the speed run, restart the **same** arm with
   `STRATA_VERIFY_PROFILE=1` and `STRATA_QL_LAG=1` added (both are read-only instrumentation
   and are added to every arm equally) and keep the profile line(s) (`qkv gemv`, `attention`,
   `out-proj`, `router+plan+bell`, `shared+quant`, `copy+combine`, `head`, `hc0/hc1 …`) and the
   `ql lag` `post` value (combine + dense) plus the host GPU-reach wait. The brief calls the
   profile variable `STRATA_PROFILE=1`; **this tree reads `STRATA_VERIFY_PROFILE`**
   (`src/core/verify.cpp:1163`); `STRATA_PROFILE` has zero read sites. Set both if a wrapper
   expects the brief's name, but the engine only honours `STRATA_VERIFY_PROFILE`.
   A gain must show in the path the switch changes, not only in the total.
4. **Memory:** free VRAM and expert slots at startup (a switch that costs VRAM or slots is a
   regression on this 16 GB card even if it is bitwise).
5. **Status:** PASS / FAIL / retries / SSD-spill %, and the engine log path.

Record on the sheet below (a CSV or a Markdown table is fine).

| Arm | Warmup tok/s | JP_explain tok/s (tok) | EN_code tok/s (tok) | JP_math tok/s (tok) | 3-prompt total | ids SHA | profile `post` ms | free VRAM / slots | Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| A0 all-on | | | | | | | | | |
| A1 MMVF=0 | | | | | | | | | |
| A2 LANECELL=0 | | | | | | | | | |
| A3 MERGE_V2=0 | | | | | | | | | |
| A4 TQMIX_SMEM=0 | | | | | | | | | |
| A5 TSUM=0 | | | | | | | | | |
| A6 LFUSE=0 | | | | | | | | | |
| A7 GDN_SPLIT=0 | | | | | | | | | |
| A8 PLE_BATCH=0 | | | | | | | | | |
| A9 HEAD_MIX=0 | | | | | | | | | |
| A10 GFX11=0 | | | | | | | | | |
| A11 pre-change (opt.) | | | | | | | | | |

## 7. How to compare (so noise is not read as a gain)

- Use **A10 as the comparison point for the set** and A1–A9 for the individual switches.
  A one-off arm is compared with A0 (that switch's own effect inside the set).
- Run each arm at least twice (two launches, same prompt order) and take the median of the two.
  A single launch on this PC varies by ~1–2 tok/s at Sync-M; do not call a <1.5% difference a win
  from one pair. For a switch expected to be ~neutral (A7 `GDN_SPLIT`, A5 `TSUM`, A3
  `MERGE_V2`), treat "not slower beyond noise" as neutral, not as a gain.
- The token-id hash must be equal **before** any speed number is compared. A speed win with a
  different hash is a correctness failure, not a result.
- Warmup tok/s is the startup window; per-prompt and total are the steady measurements. Report
  all three; do not average them together.
- The profile lines are per-phase: attribute the change to `attention` for A2/A3, to the expert
  phases (`VRAM hits` / expert time) for A4, to `hc0/hc1`, `out-proj`, `copy+combine` and the
  `post` lag for A1/A5/A9, to `copy+combine` / KV append for A6, and to the GDN phase / `post`
  for A7/A8. If the total moves but no matching phase moves, suspect noise.
- Interaction: several of the nine share a path (A1 `MMVF_ROWS` + A5 `TSUM`; A4 `TQMIX_SMEM` +
  A6 `LFUSE` in the expert / shared-expert work; A2 `LANECELL` + A3 `MERGE_V2` in attention).
  If A0 is slower than A10 while every one-off arm is neutral or faster, bisect with two-switch
  off arms (`NAME=0 NAME2=0`) — never by adding a new switch.

## 8. Rollback rule (hard)

**Any switch that is slower in its one-off arm, or changes the greedy token ids, stays off.**
Roll it back by keeping its `NAME=0` in the launch environment (or by removing its line from
`src/core/arch_defaults.cpp` and rebuilding). Do not "keep it for the set"; each switch is
independent. If A9 (`HEAD_MIX_MULTI`) changes ids or is slower, it stays off — it is the one
switch whose HIP path no default has exercised before, so its arm is the one most likely to
fail.

Turn everything off at once with `STRATA_GFX11_DEFAULTS=0` (the A10 arm); a single switch is
`NAME=0`. `STRATA_DEFAULTS=026` is **not** a rollback for this set in the app (it is already the
template default and it disables more than these nine).

## 9. Known limits of this protocol

- No VM measurement exists behind any number here. The expected directions (attention merge,
  shared-expert / KV launch count, the GDN split, the PLE window batch, the head multi read)
  are ESTIMATES from the code, not results.
- The 16 GB card has ~570 MiB free fully loaded. None of the five run-3 switches allocates VRAM
  or RAM by reading: the LFUSE / KV multi path reuses the same buffers, the GDN split is 4x
  blocks over the same state, `PLE_BATCH` writes into `ple_key_` / `ple_val_` which are carved
  unconditionally (`verify.cpp:1130`), and `HEAD_MIX_MULTI` writes into the pre-carved
  `head_mixed_` (`verify.cpp:1122`). `ATTN_MERGE_V2` reuses the partials and scratch. That is a
  code reading, not a measurement; the startup `free VRAM / slots` line is still recorded.
- `STRATA_GDN_SPLIT` measured 0.0% on an R9700 (the gfx12 table's note, `arch_defaults.cpp:30-31`);
  that is a different card and pack. It is defaulted here because it is exact and
  memory-neutral, not because a gain is expected.
- `STRATA_HEAD_MIX_MULTI` was opt-in on HIP and never defaulted; its bit-identical comment is
  in-tree, but this A/B is the first HIP measurement of it as a default.
- The HIP build has no merge / PLE / GDN / head-mix parity executable (the CUDA-only CTests
  named in run 2's protocol are not built on HIP). The token-id equality is the parity proof
  available on this machine; do not claim a harness pass that was not run.
- The app template's `026` remains a real limitation: **for pen's normal app start the nine
  defaults are still off** until the template stops sending `STRATA_DEFAULTS=026` (or the app
  passes `027`). Changing the template is outside run 3's engine-only scope; record it as the
  next decision after the A/B.
