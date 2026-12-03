> Filed from the DSH VM run 2 deliverable (2026-12-03). This is the canonical A/B protocol for the gfx1101 exact-switch set in pengin0503/Strata PR #1.

# PC_AB_PROTOCOL — the gfx1101 exact-switch set (run 2)

Target: pen's PC only — Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101, 16 GB), Windows 11.
Engine: sync engine 0.1.52 (Strata 0.2.7 base) + `implementation2.patch`.
Nothing in this file was run on the DSH VM (no GPU, no HIP toolchain). Every speed
figure below is an **ESTIMATE**; the PC run is what turns them into measurements.

The protocol covers the four switches now defaulted for gfx1101:
`STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL`, `STRATA_QL_TQMIX_SMEM`, `STRATA_TSUM`.

---

## 1. What each arm is testing

| # | Switch | Path it changes | In-tree exactness evidence | OFF toggle |
|---|---|---|---|---|
| 1 | `STRATA_MMVF_ROWS=1` | bf16 dense / HC / router / shared-expert / PLE GEMVs, 2–8 rows | `native_bf16.cu:136-140`; CTest `mmvf_rows_parity` | `STRATA_MMVF_ROWS=0` |
| 2 | `STRATA_ATTN_LANECELL=1` | decode attention score phase, one cell per thread | `qsa_decode_attn.cu:173,914-916`; CTest `qsa_slots_parity_lanecell` | `STRATA_ATTN_LANECELL=0` |
| 3 | `STRATA_QL_TQMIX_SMEM=1` | bih3/R1Q2 resident-expert gate/up + down, codebook staged in LDS | `iq_kernels.cu:2757-2762,8851-8852`; `tq_mix_parity --r1q2 --bih3 --kmix` | `STRATA_QL_TQMIX_SMEM=0` |
| 4 | `STRATA_TSUM=1` | rows-kernel and fused-GR warp sums as one transposed butterfly | `native_bf16.cu:185`, `fused_gr.cu:2033`, `iq_kernels.cu:8938`; run with `mmvf_rows_parity` | `STRATA_TSUM=0` |

All four are bit-identical in-tree; the token-id check below is the proof on this machine.

## 2. Precondition that must not be skipped: `STRATA_DEFAULTS=026`

The app template sets `STRATA_DEFAULTS: "026"` (`app/app/launcher/engine-template.json:44`) and
`serve/server.py:3776-3777` passes that `env` to the engine. Under `026`, `arch_default_env`
returns an empty table, so the new gfx1101 defaults do **nothing** on the app's normal start.
`--preset speed|quality` does not change it; only an explicit `--env` does
(`sync_launch.py:515-517`).

Therefore **every arm** below passes:

```
--env STRATA_DEFAULTS=027
```

`027` is "anything that is not 026" to `is_026_token()`; it re-enables the 0.2.7 defaults.
On this machine (HIP, gfx1101) the only other 0.2.7 default that `026` was holding back is
`STRATA_PLE_AUTO_RAM` (`qwen_defaults_026()` is read in `src/core/ple_residency.hpp:32`; every
other 026-gated rule in this tree is CUDA-only or gfx12-only). To keep the A/B to one
variable, every arm also passes:

```
--env STRATA_PLE_AUTO_RAM=0
```

`STRATA_ROUTE_PRIOR=0` already comes from the template, so it is not a second variable.
If `STRATA_PLE_AUTO_RAM=0` turns out to change answers (it should not; it is a residency
policy), stop and record it — do not fold it into the result.

## 3. Build and sanity checks (PC only)

1. Apply the patch: `cd app/engine && git apply -p2 ../../implementation2.patch`
   (it is incremental on top of the locally committed run-1 checkpoint).
2. Build the engine and the tests the usual way (the PC's existing gfx1101 build tree is fine).
3. Run the CPU-only default-table test:
   `arch_defaults_test` -> expect `arch_defaults_test: OK`. The engine startup must print
   `strata: gfx1101 (RDNA3): 4 exact speed switches on by default (STRATA_GFX11_DEFAULTS=0 ...):
   MMVF_ROWS ATTN_LANECELL QL_TQMIX_SMEM TSUM`.
4. Parity, each with the switch it covers:

   | Command | Expect |
   |---|---|
   | `ctest -R mmvf_rows_parity` | `... 0 mismatches` |
   | `ctest -R qsa_slots_parity_lanecell` | pass (skip 77 only if the kernel is not on this card) |
   | `tq_mix_parity --r1q2 --bih3 --kmix` | pass (CPU rows vs the GPU bih3/R1Q2 kernels) |
   | `mmvf_rows_parity` again with `STRATA_TSUM=1` | `... 0 mismatches` |

   If `tq_mix_parity` is not built in the engine target set, build it (`tq_mix_parity` target,
   `CMakeLists.txt:2456`) — it is the parity route for switch 3. A skip is not a pass; record it.
5. Do not change any gate/CI configuration to make these pass.

## 4. Fixed inputs

- Pack/settings: **Sync-M**, context **65536** (64K), KV **q4_0** (the pack's `kv_format`;
  do not override `--kv`), **R7** (`--preset quality`), no other manual tuning.
- Engine start: the PC's normal app/launcher start for those settings, plus the `--env` entries
  of the arm. The direct equivalent is
  `py -3 app/launcher/sync_launch.py --model sync-m --context 65536 --preset quality --env ...`.
  Use the same engine binary and the same launcher line for every arm; only the `--env` list
  changes.
- Prompts: the fixed 3-prompt set already used for the PC measurements —
  **`JP_explain` / `EN_code` / `JP_math`**. Paste the exact texts into
  `ab2/prompts.txt` (one per block or a small JSON), hash the file
  (`certutil -hashfile ab2\prompts.txt SHA256`), and use that same file for every arm.
  Do not retype the prompts between arms.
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

Run A0 first, then A1–A4 (one switch off each), then A5 (all off). One variable per arm.

| Arm | `--env` (beyond the common `STRATA_DEFAULTS=027 STRATA_PLE_AUTO_RAM=0`) | Meaning |
|---|---|---|
| **A0 all-on** | *(none)* | the new default set (four switches on) |
| **A1 MMVF off** | `STRATA_MMVF_ROWS=0` | isolates the 4-row bf16 GEMV |
| **A2 LANECELL off** | `STRATA_ATTN_LANECELL=0` | isolates the lane-cell attention scoring |
| **A3 TQMIX_SMEM off** | `STRATA_QL_TQMIX_SMEM=0` | isolates the LDS codebook |
| **A4 TSUM off** | `STRATA_TSUM=0` | isolates the transposed-butterfly sums |
| **A5 all-off** | `STRATA_GFX11_DEFAULTS=0` | pre-change behaviour: no gfx1101 table |
| **A6 (optional)** | A5 on the **pre-change binary** | confirms A5 == the old build |

A6 is the rollback proof: if the pre-change binary is not available, say so and treat A5 as the
functional pre-change arm. A5 and A6 must agree within noise and produce the same token ids.

Do not add `STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_HC_Q8`, the WMMA/PF prompt set, or
`STRATA_QL_TQMIX_ROWCH` to any arm. `ROWCH` is deliberately left for a later A/B.

## 6. What to record for every arm

1. **Token ids:** the full `T <id>` sequence for each prompt. Compute SHA-256 of the three
   sequences (one hash per prompt, or one combined). **All arms A0–A6 must have identical token
   ids**; if any differs, the bit-identical claim for that switch failed -> that switch stays off
   (see §8) and the difference is recorded with the first divergent token index.
2. **Speed:** startup warmup tok/s; per-prompt tok/s and token count; 3-prompt total tok/s.
3. **Attribution:** restart the arm with `STRATA_VERIFY_PROFILE=1` and keep the profile line(s)
   (`qkv gemv`, `attention`, `out-proj`, `router+plan+bell`, `shared+quant`, `copy+combine`,
   `head`, `hc0/hc1 …`). (The brief calls this `STRATA_PROFILE=1`; **this tree reads
   `STRATA_VERIFY_PROFILE`** — `verify.cpp:1163`; `STRATA_PROFILE` has zero read sites. Set both
   if a wrapper expects the brief's name, but the engine only honours `STRATA_VERIFY_PROFILE`.)
   Also run with `STRATA_QL_LAG=1` and record the `post` value
   (combine + dense) and the host GPU-reach wait. A gain must show in the path the switch
   changes, not only in the total.
4. **Memory:** free VRAM and expert slots at startup (a switch that costs VRAM or slots is a
   regression on this 16 GB card even if it is bitwise).
5. **Status:** PASS / FAIL / retries / SSD-spill %, and the engine log path.

Record on the sheet below (a CSV or a Markdown table is fine).

| Arm | Warmup tok/s | JP_explain tok/s (tok) | EN_code tok/s (tok) | JP_math tok/s (tok) | 3-prompt total | ids SHA | profile `post` ms | free VRAM / slots | Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| A0 all-on | | | | | | | | | |
| A1 MMVF=0 | | | | | | | | | |
| A2 LANECELL=0 | | | | | | | | | |
| A3 TQMIX_SMEM=0 | | | | | | | | | |
| A4 TSUM=0 | | | | | | | | | |
| A5 GFX11=0 | | | | | | | | | |
| A6 pre-change | | | | | | | | | |

## 7. How to compare (so noise is not read as a gain)

- Use **A5 as the comparison point for the set** and A1–A4 for the individual switches.
- Run each arm at least twice (two launches, same prompt order) and take the median of the two.
  A single launch on this PC varies by ~1–2 tok/s at Sync-M; do not call a <1.5% difference a win
  from one pair.
- The token-id hash must be equal **before** any speed number is compared. A speed win with a
  different hash is a correctness failure, not a result.
- Warmup tok/s is the startup window; per-prompt and total are the steady measurements. Report
  all three; do not average them together.
- The profile lines are per-phase: attribute the change to `attention` for A2, to the expert
  phases (`VRAM hits` / expert time) for A3, and to `hc0/hc1`, `out-proj`, `copy+combine` and the
  `post` lag for A1/A4. If the total moves but no matching phase moves, suspect noise.

## 8. Rollback rule (hard)

**Any switch that is slower in its one-off arm, or changes the greedy token ids, stays off.**
Roll it back by keeping its `NAME=0` in the launch environment (or by removing its line from
`src/core/arch_defaults.cpp` and rebuilding). Do not "keep it for the set"; each switch is
independent. If A0 (all-on) is slower than A5 (all-off) while every one-off arm is neutral or
faster, the interaction is the problem — fall back to A5 and bisect with two-switch-off arms
(`NAME=0 NAME2=0`), never by adding a new switch.

Turn everything off at once with `STRATA_GFX11_DEFAULTS=0` (the A5 arm); a single switch is
`NAME=0`. `STRATA_DEFAULTS=026` is **not** a rollback for this set in the app (it is already the
template default and it disables more than these four).

## 9. Known limits of this protocol

- No VM measurement exists behind any number here. The expected directions (attention score
  phase, expert codebook reads, dense warp sums) are ESTIMATES from the code, not results.
- The 16 GB card has ~570 MiB free fully loaded. None of the four switches allocates VRAM or RAM
  (MMVF is a kernel mapping, LANECELL/LDS are shared memory, TSUM is shared memory), so the
  expectation is memory-neutral, but the startup `free VRAM / slots` line is still recorded.
- `STRATA_TSUM` only has the rows-kernel path to act on when `STRATA_MMVF_ROWS=1`; A4 (TSUM=0)
  with A0 is the meaningful comparison. `TSUM=1` with MMVF off is legal but mostly inert.
- The app template's `026` remains a real limitation: **for pen's normal app start the new
  defaults are still off** until the template stops sending `STRATA_DEFAULTS=026` (or the app
  passes `027`). Changing the template is outside run 2's engine-only scope; record it as the
  next decision after the A/B.
