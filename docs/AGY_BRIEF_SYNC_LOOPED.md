# AGY Brief — Sync PC Session: build + fixed-T A/B for the Looped-adapter intake

Target machine: pen's PC (Ryzen 7 9700X / 32 GB / RX 7800 XT gfx1101 / Windows 11).
Repos: app `K:\sync-strata` (branch `rx7800xt-opt`); engine `K:\sync-strata\engine`
(pengin0503/Strata). This session tests the implementation branch
**`sync-opt/looped-intake`** (tip `d6353e0`; PR #2 into `sync-engine-gfx1101`,
NOT merged) against the verified configuration.

## Verified baseline (do not regress this)

Sync-M / 64K / KV `k8v4` / R7 / template `STRATA_DEFAULTS=027`, 9-switch gfx1101
defaults table (engine `d1c309c`) = **45.58 tok/s**. The Looped adapter is
**default OFF**: with `--loop-adapter` unset the engine must behave exactly as
the baseline. **No release, no tag.**

## Adapter weights — provenance and placement (read first)

- Publisher: **alesha-pro**, HF repo `alesha-pro/Looped-Qwen3.8-Flash-Next`.
- Files: `ckpt_final.safetensors` (268 MB, FP32, 70.2M params) +
  `ckpt_final.json` (<1 KB). Published SHA-256 (model card, "Files & Credits"):
  - `ckpt_final.safetensors`: `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602`
  - `ckpt_final.json`: `18abd13b055cfa771783d9141380b9f27cd800b1da2613f620a1fd86eacaf8b7`
- The `.json` hash was independently verified from the VM; the safetensors
  header parses to 863 tensors (core [16,32), LoRA rank 16/alpha 32, coda
  LoRAs on layers 32..39, `max_passes` 8).
- **License: weights license is UNCONFIRMED** — no license tag on the model
  card as fetched. Treat the weights as **local use only; do not
  redistribute, do not commit to any repo**.
- Placement: download the two files yourself into
  `K:\sync-strata\looped\` (outside any repo). Verify both SHA-256 hashes
  BEFORE first use (`Get-FileHash`). If a hash does not match, stop and
  record it — do not run the adapter.

## Rules

- Two-failure stop: if a step fails twice the same way, record it and move on.
- One variable at a time. A/B = at least 3 interleaved pairs (A B A B A B),
  same build, same prompts; compare paired deltas, not averages.
- The standard config is nondeterministic run-to-run (R7 tail skip +
  `--adapt-async 1`): for bitwise gates use the deterministic measurement
  config (greedy `--temperature 0`, `--prompt-cache 0 --adapt-swaps 0
  --pcie-frac 0`); for speed A/B report ids/agreement against the baseline's
  own self-agreement, as in PC1/PC2.
- Budget: if the whole session exceeds ~3 hours, record the partial state
  and stop; do not start the task-scoring subset without the decode A/B done.

## Step 0 — checkout and build (the compile gate)

1. In the engine repo: `git fetch && git checkout sync-opt/looped-intake`
   (tip must be `d6353e0`).
2. Build a tests-ON tree (the parity tools need it; the existing
   `build-gfx1101-zen5` has tests OFF):
   `cmake -S . -B build-gfx1101-looped -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_BUILD_TESTS=ON`
   then `cmake --build build-gfx1101-looped -j`. Use the Zen 5 native flags of
   the existing build for the model A/B runs.
3. **This step is the compile gate for `loop_adapter.cu` on gfx1101** — it
   has never been compiled on this architecture (the VM has no HIP
   toolchain; a Level1Techs report has it compiling unpatched on gfx1151
   only). If the build fails, record the first error verbatim with the
   failing file/line, try at most one obvious fix (missing include / HIP
   shim mismatch), and if that fails, stop the session and report the
   failure — do not invent workarounds.
4. Baseline check: run the verified configuration on this build with the
   adapter unset; expect ~45.58 tok/s class numbers. If the baseline itself
   is off, stop and record that before testing the adapter. Also verify:
   `--loop-passes 2` WITHOUT `--loop-adapter` is a startup error, and
   `--layer-split` with `--loop-adapter` is a startup error (both are
   specified behaviour).

## Step 1 — adapter-on smoke + parity gates

1. Short generation sanity at T=2 with the adapter file from
   `K:\sync-strata\looped\ckpt_final.safetensors`:
   `--loop-adapter K:\sync-strata\looped\ckpt_final.safetensors --loop-passes 2`
   on the verified config (same prompts as the baseline check). The run must
   complete and produce coherent output. If it crashes or produces garbage,
   record the failure and stop — do not proceed to the A/B.
2. Adapter-off parity: same build, adapter unset, deterministic config,
   greedy 64 tokens on 2 short prompts — outputs must match the
   `sync-engine-gfx1101` baseline exactly (the feature is default-OFF;
   `--loop-adapter` unset must be bit-identical). Record pass/fail.

## Step 2 — fixed-T A/B (the adoption gate)

Run all three arms on the SAME build, interleaved (off, T=2, T=3, off, T=2,
T=3, ...), same prompts, same verified 9-switch stack otherwise unchanged:

1. **Decode tok/s** (64K context, Sync-M): adapter-off vs T=2 vs T=3.
2. **Time-to-answer**: wall-clock seconds for a fixed task set (use the
   same 5 coding/reasoning prompts for all arms; record each arm's time).
3. **Thinking-token count**: output tokens per task per arm (the author's
   headline effect is thinking tokens −34% at T=2/T=3 on full-precision and
   4-bit bases — on Sync-M's ~2-bit-class experts this is UNPROVEN and is
   exactly what this A/B decides).
4. **Task quality** — model-bench-short Sync subset
   (`tools/model-bench-short/` in the engine repo; tasks.jsonl): score all
   three arms. **The gate is task-score parity-or-better, NOT KLD≈0** —
   the adapter changes the model (trained LoRA steering), so a KLD vs
   adapter-off is informational only; record it if cheap, but do not fail
   the arm on it.

Adoption criteria (recommendation only — adoption itself is pen's call):
adopt (merge PR #2 into `sync-engine-gfx1101` and bump the app submodule)
only if task scores are parity-or-better AND time-to-answer improves at
T=2 or T=3. If either fails, the feature stays default-OFF and nothing in
the verified config changes. Record every result — wins and losses — in
`docs/research/looped-ab-results.md` (new file in the app repo) and in the
app repo's `PROGRESS.md` / `SUMMARY.md` (losses go to the §8
negative-results table).

## Notes for the session

- `--loop-passes` supports 2..8; only T=2 and T=3 are in scope here. Do not
  test T≥4 unless T=3 already passes and time remains.
- `--loop-cd-omega` defaults to 0 (off); leave it at 0 for the whole A/B.
- The 9 `dflash_bridges` tensors in the checkpoint are accepted and ignored
  by the engine (no application site in the reference engine path); if any
  log line complains about them, record it verbatim.
- Dynamic/adaptive pass-count switching is OUT OF SCOPE — do not attempt it.
- `STRATA_SIDE_MIXER` is forced off while the adapter is loaded (reference
  behaviour); do not re-enable it in this session.
