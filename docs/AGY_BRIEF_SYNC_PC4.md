# AGY Brief — Sync PC Session 4: build + parity + A/B for the RDNA3 implementation branch

Target machine: pen's PC (Ryzen 7 9700X / 32 GB / RX 7800 XT gfx1101 / Windows 11).
Repos: app `K:\sync-strata` (branch `rx7800xt-opt`); engine `K:\sync-strata\engine`
(pengin0503/Strata). This session tests the implementation branch
**`sync-opt/rdna3-impl`** (tip `91c67bd`) against the verified configuration.

## Verified baseline (do not regress this)

Sync-M / 64K / KV `k8v4` / R7 / template `STRATA_DEFAULTS=027`, 9-switch gfx1101
defaults table (engine `d1c309c`) = **45.58 tok/s**. Every candidate below is an
env switch that is **default OFF**; with the switch unset the engine must behave
exactly as the baseline. A candidate is adopted only if its parity gate passes
AND its A/B is positive; adoption = add it to the gfx1101 table in
`src/core/arch_defaults.cpp` (with the matching `arch_defaults_test.cpp` update,
documenting the spec change: old expectation, new expectation, why), commit to
`sync-engine-gfx1101`, and bump the app submodule. Record every result — wins
and losses — in the app repo's `PROGRESS.md` / `SUMMARY.md` (losses go to the
§8 negative-results table). **No release, no tag.**

## Rules

- Two-failure stop: if a step fails twice the same way, record it and move on.
- One variable at a time. A/B = at least 3 interleaved pairs (A B A B A B),
  same build, same prompts; compare paired deltas, not averages.
- The standard config is nondeterministic run-to-run (R7 tail skip +
  `--adapt-async 1`): for bitwise gates use the deterministic measurement
  config (greedy `--temperature 0`, `--prompt-cache 0 --adapt-swaps 0
  --pcie-frac 0`); for speed A/B report ids/agreement against the baseline's
  own self-agreement, as in PC1/PC2.
- Budget: if a single candidate's gate + A/B exceeds ~60 minutes, record the
  partial state and move to the next candidate.

## Step 0 — checkout and build

1. In the engine repo: `git fetch && git checkout sync-opt/rdna3-impl`
   (tip must be `91c67bd`).
2. Build a tests-ON tree (the parity tools need it; the existing
   `build-gfx1101-zen5` has tests OFF):
   `cmake -S . -B build-gfx1101-impl -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_BUILD_TESTS=ON`
   then `cmake --build build-gfx1101-impl -j`. Use the Zen 5 native flags of
   the existing build for the model A/B runs.
3. Baseline check: run the verified configuration on this build; expect
   ~45.58 tok/s class numbers. If the baseline itself is off, stop and record
   that before testing any candidate.

## Step 1 — Stage 1 unlocks (4 items)

1. **SCORES_THREAD**: `ctest -R qsa_scores_gfx1100_parity` (the test sets
   `STRATA_SCORES_THREAD=1`; on gfx1101 it must now run, not skip). Expect
   `QUALIFIED ... bitwise_scores=true bitwise_ids=true`, 35 cases. Then the
   long-prompt A/B: `STRATA_SCORES_THREAD=1` vs unset (≥64 queries / ≥16,385
   live blocks), KL/ids + prompt tok/s.
2. **PF_FUSED (Q2_0)**: `ctest -R hip_prefill_fused_iq` (the `Q2_0 / Q2_0`
   pair must now run on gfx1101). Then the model A/B on a Q2_0 pack:
   `STRATA_PF_FUSED=1` vs unset (and vs `STRATA_PF_FUSED_NATIVE=0`), KL/ids +
   prompt tok/s. Note: Sync-M's own formats may not exercise Q2_0 gate/up —
   if no available pack does, record "no local pack exercises it" and skip
   the model A/B.
3. **GR_FAST**: run `fused_gr_bench` — every case must print `bitwise equal`.
   Then the model A/B `STRATA_GR_FAST=1` vs unset (ids must be identical;
   decode tok/s).
4. **hipBLASLt auto**: `python -m pytest tests/terminal/test_hipblaslt_tuning.py`
   must pass. Start the app with the switch unset: the log must say the
   gfx1101 table is used; with `STRATA_HIPBLASLT_TABLE=off` it must not be.
   A/B prompts on/off (rounding differs; KL/ids).

## Step 2 — Stage 2: TQMIX_SMEM wave32 variant (`STRATA_QL_TQMIX_SMEM=1`)

Parity (both runs, `--dump` pairs must be byte-identical via `cmp`):
- RUN 1 (skip path): `tq_mix_parity --r1q2 --bih3 --kmix --dump` with the
  switch on vs off.
- RUN 2 (split read): `tq_mix_parity --r1q2 --kmix --dump` with the switch
  on vs off.
A/B on Sync-M vs the historical staged reference (40.54 tok/s, −4.5%):
pass = not slower than unset AND better than 40.54. If still slower, record
"retune did not pay at this geometry" and leave it off.

## Step 3 — Stage 3: CPU expert buffer fusion (`STRATA_QL_POOL_FUSE_INTER=1`)

1. `ctest -R tq_cpu_parity` plain and with the switch on (plus the
   `STRATA_FORCE_AVX2=1` variant): every line "bitwise equal".
2. `ctest -R pool_tasks_test` must pass with no "mismatch" / "did not run"
   line (this is the gate that actually executes mode 8, including the Q2_0
   and Hadamard stand-aside cases).
3. A/B on Sync-M, 3+ interleaved pairs, switch on vs unset: ids identical;
   report tok/s and the pool counters (`ms_multi_gu`, `ms_multi_down`,
   `ms_multi_q` = 0 under fusion, `fused_batches` must advance) against the
   ~14 ms/window CPU-expert baseline. Optional second arm:
   `STRATA_QL_POOL_ONEPHASE=1` (scheduling only) to separate the effects.
   Honest expectation: the byte saving alone is 1.5–2.5% of the expert
   stream; the barrier/serial-pass removal is the rest.

## Step 4 — Stage 4: Zen 5 microkernel (`STRATA_CPU_ZEN5_KERNEL=1`)

1. Bitwise, switch off then on:
   `ctest -R '^(tq_cpu_parity|tq_cpu_parity_avx2|tqp_cpu_test|tqp_cpu_test_avx2)$'`
   — the on-run's "bitwise equal" lines must match the off-run's exactly.
2. Strongest check: `ntfolder_parity` off → file A, on → file B, `cmp` must
   be identical. (Run its own NTFOLD protocol with the Zen 5 switch unset.)
3. Kernel A/B: `tqp_cpu_test --bench` off vs on (and
   `STRATA_CPU_ZEN5_PREFETCH=1024` on) — pick the prefetch distance here
   before the model A/B.
4. Model A/B on Sync-M, 3 interleaved pairs: ids + tok/s + the CPU-expert
   ms/window split, against the ~14 ms/window baseline.

## Step 5 — Stage 5: GPU post fusion (`STRATA_GPU_POST_FUSE=1`)

1. `tq_mix_parity --r1q2 --bih3 --kmix --nt N --post-fuse-check` for
   `--nt 1..8`: must print "switch off vs on bitwise identical" for both
   grids, no `*** DIFFERS ***`; repeat once with `--hadamard` and once
   without `--r1q2`.
2. `native_multi_parity` must print the "combine k=10 + hits (post fuse)
   bitwise" line and no `*** NO ***`; `native_grouped_parity` stays green.
3. Model-level bitwise for every window size 1–12: two runs differing only
   in the switch, `--dump-logits`, deterministic config; `cmp` must be
   byte-identical. Use `STRATA_VERIFY_PROFILE=1` once to confirm each T was
   exercised (profiled runs are not the speed measurement).
4. A/B on Sync-M, 3 interleaved pairs: ids + tok/s + the `post` line
   (~13.4 ms/window baseline) from a profiled run. If `STRATA_FUSE_HITS`
   is not in the run's defaults, set it explicitly (the fold respects it).

## Part B — untested env-only candidates from the RDNA3 audit

After the implementation toggles, single-switch arms on Sync-M (same
protocol; prompt-side items measured on prompt tok/s):

- `STRATA_HIP_WMMA=1` (prompt attention; KL/ids gate — not bitwise)
- GDN fusion set, one at a time: `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`,
  `STRATA_GDN_CONVL2=1`, `STRATA_GDN_NOY=1`, `STRATA_CVEC_FUSE=1`
- `STRATA_HC_Q8=1` (KL gate)
- `STRATA_EXPERT_V2K=1`
- `STRATA_ONE_TOKEN_COMMIT=1`
- `STRATA_ATTN_PRE75=1`
- `--pcie-frac 0.15` (with `STRATA_PCIE_FRAC_DEFAULT=auto`)

Reference: `docs/research/rdna3-support-gap-audit.md` in this repo.
Already tested and dead (do not retest): FUSE_WAIT, QFUSE_HC, GR_NORM_FAST,
EXP_MODE=8, NO_MMVQ_ROWS2, SIDE_MIXER, SH_STREAM, QFUSE, Q6_PACKED,
QL_TQMIX_SMEM (the OLD staged variant — Step 2 above tests the NEW one).

## Part C — cheap env arms from the 2026-12-04 next-optimisation survey

Added 2026-12-04 (survey: `docs/research/` next-optimisation survey,
candidates #1–#4 and #11–#14). Same protocol as Part B: single-switch
arms on Sync-M, one variable at a time, ≥3 interleaved pairs; prompt-side
items are measured on prompt tok/s. Record wins AND losses (losses go to
the §8 negative-results table). None of these is adopted on a speed-only
result — each item's gate below must pass.

- **C1 `STRATA_QL_PA_WMMA_K8V4=1`** (survey #1) — WMMA prompt attention
  for the **k8v4** KV format (the format this session actually runs;
  Part B's `STRATA_HIP_WMMA` is the other prompt-attention path — do not
  confuse them). Never before run on an AMD card. Gate: KL/ids — NOT
  bitwise (rounding changes). Survey estimate: prompt +5–20%.
- **C2 Prompt-GEMM A/B** (survey #2) — two arms, each vs the current
  tuned hipBLASLt table baseline: (a) `STRATA_PF_GEMM=1` +
  `STRATA_PF_PAD=1` together, (b) `STRATA_WMMA_GEMM=1`. The audit calls
  PF_GEMM "the biggest prompt-GEMM A/B"; it is only meaningful now that
  the gfx1101 hipBLASLt table exists. Gate: KL/ids (GEMM k-order
  differs). Survey estimate: prompt +0–30% — ~0 is a plausible honest
  result if the tuned table already wins; record it either way.
- **C3 `STRATA_GDN_CHUNKED=1`** (survey #3) — chunked GDN prompt path.
  **KL caution:** engine docs put this path's KL at 0.004–0.007, i.e. at
  or above the usual 0.004 floor. Gate: measure KL explicitly; adopt
  only if KL ≤ 0.004 on the session's KL set, otherwise record as
  quality-rejected regardless of speed. Survey estimate: prompt
  +1.5–2% (gfx1151 measurement).
- **C4 `STRATA_QSA_ROWS=1`** (survey #4) — rows form of the QSA scorer
  for ≤4-query decode batches; source states "exactly the same bits".
  Gate: token ids identical (bitwise class). Survey estimate: decode
  +0–2%.
- **C5 `STRATA_PREFILL_CPU_SHARE=auto`** (survey #11) — CPU lane
  computes non-resident experts during prefill. Gate: KL/ids (output
  changes in last bits). Survey estimate: prompt +5–20% on weak
  evidence (a different 2-GPU configuration) — treat a null result as
  expected, not as a failure of the session.
- **C6 Crossover sweeps** (survey #12) — three independent arms, each
  ±0–3% class: `STRATA_PF_OCC_W=3` (prompt occupancy),
  `STRATA_TOPK_REG_MIN_BLOCKS=4096`, `STRATA_MTP_HIP_PRIO=1`
  (scheduling only). Gates: ids for all three; the first two are
  bitwise per source, the third is scheduling-only.
- **C7 `STRATA_GU_SWIGLU=1`** (survey #13) — gate/up+SwiGLU fusion in
  `iq_kernels.cu`, bitwise per source comment. **Stage-5 overlap
  caution:** Step 5's `STRATA_GPU_POST_FUSE` fuses SwiGLU+q8_1 at a
  different call site; whether the two overlap on Sync-M's actual path
  is unconfirmed. Run C7 with `STRATA_GPU_POST_FUSE` UNSET (baseline
  config) so the arm measures GU_SWIGLU alone; if Step 5 adopted
  POST_FUSE, also record whether the GU_SWIGLU arm was run against the
  old or new defaults table. Gate: ids identical. Survey estimate:
  decode +0–2%.
- **C8 `STRATA_GR_V3=1`** (survey #14) — **low plausibility** (measured
  mixed/negative on sm_86; included for completeness so the audit list
  is closed). Gate: ids (summation order differs). Survey estimate:
  −3%…+1%, likely ~0. Run it last; if the session runs out of budget,
  this is the one item that may be recorded as "not run — lowest
  priority" without failing the session.

Reference for C1–C8: audit rows C4 / A11+E13 / C6 / C8 / E11 / D14+E6+E4
/ A6 / A7 in `docs/research/rdna3-support-gap-audit.md`.

## Completion report

End with a summary in the app repo's `SUMMARY.md`: per candidate —
parity verdict, A/B numbers, adopted (into the defaults table) or not,
and the new verified tok/s if the table changed. Commit and push both
repos. No release, no tag.
