# AGY BRIEF — Sync-Strata on pen's PC (RX 7800 XT)

Read this whole file first, then work through the steps in order.
Full research behind it: `docs/research/sync-ram-to-m.md` (in this repo)
and `docs/research/sync-investigation.md` (in this repo).
Machine: Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101, 16 GB), Windows 11.

## Goal

1. Prove Sync-XS, then Sync-S, run correctly end-to-end on gfx1101.
2. Record the real startup numbers (they replace constants measured on
   the author's RTX 3080).
3. Show Sync-M fits with settings only: ramsqueeze + closable apps
   closed, KV at 64K with q4_0. The measured shortfall is only
   2.38 GiB (see research §1.5, §3). Do NOT start engine code changes.

## Rules (non-negotiable)

- Two-failure stop: the same error twice on one step -> stop that step,
  record it in PROGRESS.md, report it in SUMMARY.md. No third retry.
- Keep a running PROGRESS.md (append per step) and finish with
  SUMMARY.md containing: every measured number verbatim, what passed,
  what failed, what is still untested.
- One variable at a time for every A/B. Record the baseline first.
- No releases, no tags, no publishing. Commits to this fork's branches
  only, and only when a step is verified.
- Correctness before speed: a faster setting that changes answers is a
  failure, not a result. Keep the bitwise reference settings available
  (STRATA_QL_TQMIX_GUT=0 / GDN=0, STRATA_QL_MMQ_MIXED=0).

## Steps

### Step 1 — Kit check
- In the installed kit, open BUILD.json and confirm the arch list
  contains gfx1101. If it does not, STOP and report (the engine will
  refuse to start; do not work around it).
- Run the device list command and confirm it prints `arch gfx1101`.

### Step 2 — Sync-XS smoke (first run, app defaults untouched)
- 64K context, R7 tail skip, Windows Radeon defaults exactly as shipped.
- One short Japanese conversation, one English conversation.
- From the engine startup log, record verbatim: `free VRAM`, `slots`,
  the granted RAM budget, any commit-cap warnings, `HIP enabled`,
  graph capture lines.
- If it hangs or answers garbage: the first suspects, in order, are
  STRATA_DMA_BATCH=2 (never run on AMD by its author's own comment),
  AMD_SERIALIZE_KERNEL=0, STRATA_HIP_VMM=0, STRATA_QL_DMA_GPUFLAG=0,
  --pcie-frac 0.4. Change ONE, retest, record. Two-failure stop applies.

### Step 3 — Sync-S smoke + real numbers
- Same as Step 2 with Sync-S. Record the same startup lines.
- Compare against the research estimates (budget 16.42 GiB, seats
  7.65 GiB at ~25 GiB free RAM) and report the deltas. These measured
  numbers decide whether Step 4 is safe.

### Step 4 — Sync-M fit test (settings only, NO M download yet if
Step 3 numbers contradict the research)
- Apply: ramsqueeze, close closable apps, KV 64K + q4_0.
- Confirm from the launcher's own arithmetic that on-file spill is
  <=3% before downloading the M pack (~64 GiB disk; the increment
  over S is ~6 GiB of pack files, shared files are common).
- Then smoke M the same way as Step 3 and record the same lines.

### Step 5 — A/B the Windows Radeon defaults (only after S works)
One at a time, with a fixed prompt set, recording tok/s and checking
answers stay sane: AMD_SERIALIZE_KERNEL=2, STRATA_HIP_VMM=1,
STRATA_QL_DMA_GPUFLAG=1, --pcie-frac 0.7, STRATA_HIP_ARENA=auto.

## Traps already known (do not rediscover these)

- Packaged kits are prebuilt artifacts from the author's local paths.
  A kit you did not build yourself contains the AUTHOR's engine
  binaries, not this fork's. Any engine change requires building the
  hip-rdna3 kit yourself and re-checking BUILD.json for gfx1101.
- The app updater and packaging/sources.example.json point at the
  author's account (hiruhiru2005). Leave them alone for now.
- The seats formula never subtracts KV: at 256K the app overcommits
  expert seats by up to ~2.65 GiB. 64K/128K is the safe zone.
- Submodule repoint to pen's engine branch (pengin0503/Strata,
  branch sync-engine-gfx1101) is a separate, later step with its own
  checklist in the research report §4. Do NOT do it in this brief.
