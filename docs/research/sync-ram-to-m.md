# Sync-Strata RAM reduction: closing the Sync-M gap on pen's PC

Desk research only. No code changed, no build, no live test. Sources: the read-only
investigation at `~/workspace/sync-strata-investigation/INVESTIGATION.md` (cited as INV),
and the local clone `~/workspace/sync-strata-investigation/sync-strata` (app) with its
`engine/` submodule at `824dc0a7`. File/line evidence below is from that clone.
Every number is tagged **MEASURED** (read from a file or a measurement recorded in one),
**ESTIMATE** (arithmetic on measured inputs), or **HYPOTHESIS** (unproven, needs a test).

Target machine (given): Ryzen 7 9700X, 32 GB RAM, RX 7800 XT 16 GB (gfx1101), Windows 11.

---

## 1. RAM accounting: where the 32 GB goes for Sync-S

### 1.1 The app's own arithmetic (the budget is computed, not discovered)

The launcher computes three quantities before the engine starts
(`app/launcher/sync_launch.py:187-205`, constants in `app/launcher/wintune.py:19-30`):

- `seats = vram_free − VRAM_ENGINE_GIB (6.1) − reserve/1024` — the VRAM expert slots.
- `room = avail_RAM − ENGINE_RAM_GIB_WIN (2.7) − SAFETY_GIB (2.25)` — what experts may take.
- `budget = min(experts_gib − seats, room)`, additionally capped by a **commit** room:
  `commit_free − ENGINE_COMMIT_GIB (2.0) − COMMIT_HEADROOM_GIB (2.25)`
  (`sync_launch.py:193,199-201`). The smaller of the physical and commit caps wins.
- `on_file = experts_gib − seats − budget` — the remainder stays on SSD.

Pack sizes (**MEASURED**, `app/chat/models/models.dist.json`, summed from its file list):

| Pack | experts.v2.bin | dense+dense_nq | pack total | experts_gib |
|---|---:|---:|---:|---:|
| Sync-XS | 20.47 GiB | 1.99 GiB | 22.46 GiB | 20.47 |
| Sync-S | 24.07 GiB | 2.14 GiB | 26.21 GiB | 24.07 |
| Sync-M | 30.08 GiB | 2.14 GiB | 32.21 GiB | 30.08 |

Plus shared files on disk (**MEASURED**, same file): common GGUF 30.45 GiB, MTP 0.77 GiB,
tokenizer 0.01 GiB, mmproj 0.85 GiB (optional). Disk is not RAM: the common GGUF is
memory-mapped and only its dense/head part is staged to VRAM (inside the 6.1 GiB VRAM
constant); it is not a 30 GiB RAM resident. Any accounting that charges it to RAM is wrong.

### 1.2 The Sync-S budget on pen's PC (ESTIMATE, INV §6.2 arithmetic)

Assumed free RAM at launch ≈ 25 GiB (INV §6.2 assumption; pen's real number is a
PC measurement, see §1.4). VRAM free is assumed `16 − 1.5 = 14.5 GiB`
(`sync_launch.py:980-987`, INV §6.2), display reserve 768 MiB (`wintune.py:21`).

| Consumer | GiB | Tag / evidence |
|---|---:|---|
| Physical RAM | 31.6 visible | MEASURED convention: `sync_launch.py:89` (a "32 GB" PC shows ≈31.6 GiB) |
| OS + other apps (implied) | ≈6.6 | ESTIMATE: 31.6 − 25.0 assumed free |
| Engine fixed RAM (non-expert) | 2.7 | MEASURED on the author's PC (`wintune.py:19`: free 25.5 → 3.3 GiB after start with a 19 GiB copy); **not** measured on gfx1101/pen's PC |
| Safety headroom left free by design | 2.25 | MEASURED constant (`wintune.py:20` = `STRATA_RESIDENT_HEADROOM_GIB` 2 + 0.25) |
| Expert RAM budget (pinned copy) | 16.42 | ESTIMATE: min(24.07 − 7.65 seats, 25 − 2.7 − 2.25) |
| VRAM seats (not RAM) | 7.65 | ESTIMATE: 14.5 − 6.1 − 0.75 |
| On-file remainder, Sync-S | 0.00 | ESTIMATE: 24.07 − 7.65 − 16.42 |
| Conversation cache headroom (only when commit-capped/buffered) | +1.0 headroom | MEASURED constant `CONV_CACHE_EXTRA_GIB` (`sync_launch.py:145,446-451`) |

So Sync-S exactly consumes the assumed free RAM: budget 16.42 + fixed 2.7 + headroom
2.25 = 21.37 of the 25 GiB free, and the expert set is fully resident (0% on file).
There is no slack: 5 GiB less free RAM at launch puts ~5 GiB of Sync-S experts on SSD.

### 1.3 Where the expert bytes physically live (the three tiers)

From `engine/src/core/expert_source.cpp` (FileExpertSource):

1. **VRAM slots** — the ExpertCache on the GPU (`expert_cache.cpp`), sized by the seats.
2. **The RAM "cache complement"** — a *copy* of the hottest experts, in profile order,
   hottest first (`expert_source.cpp:4834-4837` comment: "its bytes are in profile order,
   hottest first"). It is allocated page-locked and filled by copying from the files:
   `copy_from_files(...)` into `complement_host_` (`expert_source.cpp:5561`), and on HIP
   the block is taken by `hip_arena::alloc` (`expert_source.cpp:4760-4770` region; the
   `pin && !paced` branch). Its size is the launcher's `--resident-budget-gib`.
3. **The file tier** — `experts.v2.bin` itself, memory-mapped read-only
   (`MapViewOfFile` on Windows, `expert_source.cpp:1649-1659`; `mmap MAP_SHARED` on
   Linux, `:1682`). Experts in neither tier 1 nor 2 are read from this mapping
   (page-cache / direct), or skipped entirely under tail skip (INV §2.6).

### 1.4 Double-holding: what is actually duplicated

**(a) Complement copy vs the file mapping — real duplication, but of a specific kind.**
Every resident expert exists twice logically: once in `experts.v2.bin` (disk, plus any
of its pages the OS is caching) and once in the pinned complement copy. The pinned copy
is the expensive one: page-locked RAM is non-pageable and charges fully against commit.
The file side is mostly *not* a second RAM charge on the app's default path, because the
app sets `STRATA_UNBUFFERED_LOAD=1` (`app/launcher/engine-template.json:81`;
`sync_launch.py:440`), so file-tier reads bypass the page cache instead of accumulating
in it. Verdict: the duplication is **1 pinned copy + disk**, not 2× RAM — except
transiently during startup, when the copy is read in and source pages can sit in the
standby cache (reclaimable; Windows counts standby as available, `ramsqueeze.py:41-44`).
The Linux engine explicitly drops its own mapped-file cache before page-locking
(`expert_source.cpp` `drop_file_cache`, ~:4660, with a comment recording ~2.2 GiB of
extra-file cache measured on an RTX 3090 box); the Windows path relies on
UNBUFFERED_LOAD instead. **No evidence of a second full in-RAM copy of the experts.**

**(b) `STRATA_HIP_ARENA` modes — the copy is one block, taken three possible ways**
(`engine/include/strata/core/hip_arena.hpp:14-20`, `src/core/hip_arena.cu:1-21`):
`coherent` = `cudaHostAlloc(Mapped|Portable)` (the app's forced default on Radeon,
`sync_launch.py:478-481`), `noncoherent` = `hipHostMalloc(NonCoherent)`,
`register` = ordinary malloc + `hipHostRegister`. All three allocate **one** complement
block of `bytes`; none allocates a second arena. The mode changes GPU cacheability and
speed, not the GiB total. The one exception is the probe: `auto` measures a small region
(default 64 MiB, `hip_arena.cu:20`) — negligible, and the app disables `auto` anyway.

**(c) Partial pin — the copy stays, the lock shrinks.** With `STRATA_PARTIAL_PIN=1`,
only a prefix (≤ `STRATA_PARTIAL_PIN_GIB`; the app sets it to budget+1 GiB on Windows,
`sync_launch.py:340-350,441`) is driver-registered; the rest of the complement is
ordinary resident memory locked only in the working set (`expert_source.cpp:4834-4844,
4925-4938`). This relieves **commit/lock pressure and WDDM driver pressure**, not the
physical GiB. Same for `STRATA_QL_RAM_ELASTIC` plan B (`STRATA_QL_RAM_ELASTIC_UNPIN=1`,
`expert_source.cpp:5454-5494`): the registration shrinks, the bytes stay.

**(d) Small real duplicates.** Dense weights: `dense.bin`+`dense_nq.bin` (2.14 GiB on
disk) are staged to VRAM (inside the 6.1 GiB constant) and read through the mapping at
load; any cached source pages are reclaimable. MTP (0.77 GiB) likewise. Budget impact
≤ ~1 GiB transient, 0 GiB steady-state (**ESTIMATE**).

**(e) The commit cap is an accounting wall, not RAM.** If Windows commit free
(pagefile-backed) is low, `budget` is cut below what physical RAM allows
(`sync_launch.py:199-201`), and experts spill to SSD despite free RAM existing.
`ENGINE_COMMIT_GIB=2.0` is itself tagged "推測" (inferred) in `wintune.py:25`.
On pen's PC this gap is **HYPOTHESIS** until the engine log's "exceeds available commit"
line (parsed at `sync_launch.py:786-788`) is seen.

### 1.5 The Sync-M gap, precisely (ESTIMATE on MEASURED inputs)

Sync-M experts 30.08 GiB, same seats 7.65 → required RAM budget **22.43 GiB**.
Room at 25 GiB free = 20.05 GiB. **Shortfall = 2.38 GiB**, which the app leaves on SSD
(7.9% of experts) and warns about — it does not refuse or downgrade the pack
(`sync_launch.py:248-252`). The app's own quality criterion for picking a pack is
≤3% on file (`sync_launch.py:10`), so "M fits with margin" means:
budget ≥ 30.08 − 7.65 − 0.90 (3%) = **21.53 GiB**, i.e. **+1.48 GiB** over today's room,
and budget = 22.43 GiB (0% on file) means **+2.38 GiB**. At only 20 GiB free at launch
the shortfall grows to 7.38 GiB (24.5% on file) — launch-time free RAM is the swing factor.

---

## 2. Reduction levers, quantified

### L1. Arena zero-copy / mmap-direct (GPU reads resident experts from the file mapping)
- **Saving:** up to the whole complement (16.4 GiB for S; 22.4 GiB for M) — **HYPOTHESIS**.
- **Reality check:** no such path exists in the source. The complement is always a copy
  (`copy_from_files`, `expert_source.cpp:5561`); the file mapping is the *fallback* tier,
  read by the host/kernels through page faults, not through a device alias. Making a
  `MapViewOfFile` view GPU-readable on Windows HIP would need registering mapped file
  pages with the driver — unproven, and WDDM page-locking of file-backed pages is exactly
  the class of thing that fails on Radeon (INV §3.8). A weaker variant — pageable
  (unpinned) complement — already exists (`pin=false` "pageable resident",
  `expert_source.cpp:4683`) and saves **0 GiB physical**; it only lets the OS page the
  copy out under pressure (then it is effectively the file tier with extra steps).
- **Cost if it worked:** resident experts would fault from SSD on first touch per boot
  and lose the pinned PCIe/DMA fast path; decode speed cost unmeasurable from source.
- **Risk:** high (new engine path, WDDM/HIP registration semantics). **Needs pen's PC:** yes, entirely.

### L2. Partial pin / RAM_ELASTIC unpin (commit relief, not GiB relief)
- **Saving:** 0 GiB physical; up to (budget − pin cap) GiB of *locked/commit* pressure.
  With the app's Windows rule (pin = budget+1) there is currently nothing to relieve;
  deliberately setting `STRATA_PARTIAL_PIN_GIB` ~4 GiB below budget would un-register
  that much. **ESTIMATE** from `expert_source.cpp:4841-4844` and `sync_launch.py:345-350`.
- **Cost:** unregistered experts' GPU copies go through the CPU (#1250 comment,
  `expert_source.cpp:4905-4913`); the author's own 5070 measurement recorded PCIe reads
  of unpinned misses as no slower than CPU compute (7.05–7.74 vs 7.30/7.44 tok/s,
  `:4834-4837`) — on a different card, so treat as indicative only.
- **Value for M:** only if pen's PC turns out commit-capped (§1.4e). Otherwise zero.
- **Risk:** low (existing, opt-in paths). **Needs pen's PC:** yes, to know if commit is the binding cap.

### L3. Shift seats to VRAM — KV context/quant choice
- **Saving:** up to **≈2.2 GiB** of RAM budget — **ESTIMATE**.
  The app auto-picks 256K·k8v4 on a 16 GiB card (INV §6.3): KV = 2.65 GiB
  (`app/launcher/sync_ctx.py:60`). Choosing 64K·q4_0 gives 0.68 × 0.65 = 0.44 GiB
  (`sync_ctx.py:60-61`), freeing ≈2.21 GiB of VRAM. The engine is launched with
  `--kv-grow` (`engine-template.json:24`), so freed VRAM can be taken by expert slots;
  each GiB of seats is a GiB off the RAM budget (`budget = experts − seats`, capped by room).
- **Caveat (the accounting fix cuts the other way):** the app's seats formula does **not**
  subtract KV at all (INV §6.3), so today's 7.65 GiB seats already overcommit the card
  by the KV amount and the engine loans/shrinks slots at runtime. Fixing the formula
  honestly *reduces* nominal seats; the real gain from L3 is that a smaller KV makes the
  nominal seats actually sustainable instead of eviction-prone. Net real gain is
  therefore **2.2 GiB minus whatever eviction the 256K setting was already causing** —
  only a PC measurement can split that.
- **Cost:** context 256K → 64K (pen's stated first-run target is 64K anyway, INV §6.5)
  and q4_0 KV quality (K stays 8-bit in k8v4's design; q4_0 quantizes both — a small
  quality risk on long contexts, none at 64K typical use). Speed: positive (less eviction).
- **Risk:** low. **Needs pen's PC:** yes for the net figure; the settings themselves are app-supported.

### L4. Shift seats to VRAM — display reserve and the 6.1 GiB constant
- **Saving:** **0.25–1.0 GiB** — **ESTIMATE**. Display reserve is 768 MiB for a
  display-attached ≥10 GiB card vs 512 MiB headless (`wintune.py:21-23`); the app's own
  advice notes moving the display to the iGPU frees ~0.5–1 GiB of VRAM
  (`wintune.py:315`). The 9700X has an iGPU, so this is available to pen.
  `VRAM_ENGINE_GIB=6.1` is a constant "calculated to match the Linux auto value"
  (`wintune.py:29`), never measured on gfx1101; the true fixed VRAM could be lower
  (each 0.1 GiB = 0.1 GiB more seats) or higher. **HYPOTHESIS** until the engine's
  startup `free VRAM / slots` lines are read on pen's PC (INV §6.5 item 6).
- **Cost:** none to the model; display-on-iGPU changes desktop GPU use.
- **Risk:** low. **Needs pen's PC:** yes.

### L5. `--pcie-frac` 0.4 → 0.7 (an enabler, not a saving)
- **Saving:** **0 GiB.** `pcie-frac` splits missed experts between PCIe reads and CPU
  compute; it does not change any tier size. The app forces the Windows Radeon start
  value from the template's 0.7 down to 0.4 (`sync_launch.py:473-474`,
  `engine-template.json:26-27`), based on RX 9070 XT evidence (INV §3.8); the engine's
  auto-tuner (`STRATA_QL_PCIE_AUTO`, state in `pcie-share.json`, `sync_launch.py:444-445`)
  then adapts in 0.199–1.0. On gfx1101 (624 GB/s, PCIe-attached), a higher start value
  makes the *file tier cheaper*, which is what makes a deliberately smaller RAM budget
  (L7) tolerable. Treat L5 as a speed-cost reducer for L3/L7, never as GiB.
- **Risk:** low-medium (auto-tuner bounds it; the 0.4 was a freeze-avoidance choice on
  RDNA4, not RDNA3). **Needs pen's PC:** yes.

### L6. Cold-expert lower-K requantization (shrink the pack itself)
- **Saving:** **≈2–4 GiB on Sync-M** — **ESTIMATE/HYPOTHESIS** (see below).
  Format facts (INV §2.3–2.4): each expert has its own `(gu_type, d_type)` in
  `experts_k.txt`, K = 2..14, and an R1Q2 expert's bytes are ~`4K` bytes per 128 weights
  plus a small scale section (rowbase + colscale + 2-bit q), so an expert's size is
  ~linear in its K. The only distribution evidence in the repo is a test-harness comment:
  "gate/up K 4..12 weighted like `experts_k.txt`, down K + 1"
  (`engine/src/kernels/tq_mix_parity.cpp:50-51`) — the real `experts_k.txt` ships inside
  the HF pack, not in either repo, so the true mean K is **unmeasured here**.
  Arithmetic: if mean K ≈ 8 and the coldest 40% of experts are re-encoded at K−2,
  saving ≈ 0.40 × (2/8) × 30.08 ≈ **3.0 GiB** of experts — which reduces
  `experts − seats − budget` pressure GiB-for-GiB. K−3 on the coldest 50% ≈ 5.6 GiB
  (same arithmetic, more quality risk).
- **Feasibility:** an encoder exists in-tree (`engine/tools/trellis/tqenc.hpp/.cpp`,
  `gyro_reencode.py`), and the format is per-expert by design, so a mixed-K pack is
  legal (the loader only forbids mixing bih3 with codebook types inside one layer,
  INV §2.3). But re-encoding needs the *original* weights (or a dequantize→requantize
  round trip, which compounds error), and producing a trustworthy Sync-M variant is a
  pack-authoring project, not a launcher tweak. Dequantize→requantize of cold experts
  only, with the hot set untouched, bounds the damage.
- **Cost:** quality loss concentrated in rarely-routed experts (by construction the
  ones the router seldom picks; when one *is* picked, its output is noisier). No speed
  cost; slightly faster file-tier reads (fewer bytes).
- **Risk:** medium-high (silent quality change; needs a parity/quality harness, and the
  pack's `MANIFEST`/hashes must be regenerated consistently). **Needs pen's PC:** no for
  the encoding itself (CPU work), yes for quality spot-checks.

### L7. Hot-set residency + SSD streaming + tail-skip interplay (run M with a smaller budget on purpose)
- **Saving:** as much as you choose to cut — the gap itself is only **2.38 GiB**
  (**ESTIMATE**, §1.5). This is not a new mechanism: set the budget to the room you have
  and the coldest experts (profile order, hottest first — `expert_source.cpp:4834-4837`)
  stay on the mapped file. Tail skip compounds it: an expert every token in the verify
  window routes below rank R is not read at all (INV §2.6; R7 is the app quality
  default, R4 the speed one, `app/launcher/sync_home.py:321-323`), so the file tier's
  *effective* traffic is much smaller than its GiB size. `STRATA_QL_TAIL_SKIP_COLD=1`
  extends skipping to SSD-read experts specifically (INV §2.6; off by default).
- **Cost:** decode slowdown proportional to file-tier hit rate × SSD latency; with an
  NVMe and 7.9% on file, INV's framing is "slowdown/eviction risk, not failure".
  Unbuffered direct reads (`STRATA_UNBUFFERED_LOAD=1`) keep this from also eating page cache.
- **Risk:** low (it is the app's designed degraded mode). **Needs pen's PC:** yes, for the tok/s delta.

### L8. ramsqueeze / OS trim (raise `avail` itself)
- **Saving:** **+2–4 GiB of room** — **ESTIMATE**. `ramsqueeze` runs once at launch
  (default `auto`): it EmptyWorkingSets other apps and pressure-pages the rest to the
  pagefile, target default **3.0 GiB** (`app/launcher/ramsqueeze.py:1-13`;
  `sync_launch.py:302-312`). The launcher separately credits closable apps
  (`wintune.py:272-275`: budget can grow by `closable_gib` in the commit case).
  On pen's PC, going from 25 GiB free to 27–28 GiB free raises `room` GiB-for-GiB.
- **Cost:** other apps page back in slowly afterwards; nothing is closed.
- **Risk:** low (built-in, default-on). **Needs pen's PC:** yes (the 25 GiB assumption is unverified).

### Lever summary

| Lever | GiB toward the M gap | Tag | Speed/quality cost | PC needed |
|---|---:|---|---|---|
| L1 zero-copy arena | up to 22.4 (theoretical) | HYPOTHESIS | unknown, likely negative | yes |
| L2 partial pin / elastic unpin | 0 physical (commit only) | ESTIMATE | ~0 (author's 5070 data) | yes |
| L3 KV 256K·k8v4 → 64K·q4_0 | ≈2.2 seats | ESTIMATE | context ↓, KV quality slight ↓ | yes |
| L4 display→iGPU + true fixed-VRAM | 0.25–1.0 seats | ESTIMATE/HYPOTHESIS | none | yes |
| L5 pcie-frac 0.7 start | 0 (enabler for L7) | MEASURED mechanism | may ↑ file-tier speed | yes |
| L6 cold-expert K−2 requant | ≈3.0 (M experts) | ESTIMATE/HYPOTHESIS | quality ↓ on cold experts | partly |
| L7 deliberate budget cut + tail skip | covers any remainder | ESTIMATE | decode ↓ on file-tier hits | yes |
| L8 ramsqueeze + close closables | +2–4 room | ESTIMATE | other apps page back in | yes |

---

## 3. A concrete combination that closes the Sync-M gap with margin

Gap to close: **+1.48 GiB** for the app's ≤3%-on-file quality bar, **+2.38 GiB** for
0% on file, at the assumed 25 GiB free (all **ESTIMATE**, §1.5).

**Combination (no engine code changes, no pack changes):**
1. **L8** — let ramsqueeze do its default 3.0 GiB target and close the closable apps
   wintune lists: room 20.05 → **≈22.5 GiB** (+2.5, ESTIMATE).
2. **L3** — run 64K·q4_0 instead of auto 256K·k8v4: seats 7.65 → **≈9.8 GiB** (+2.2, ESTIMATE),
   so required budget falls 22.43 → **≈20.2 GiB**.
3. Result: budget = min(20.2 needed, 22.5 room) = full residency, **0% on file, with
   ≈2.3 GiB of room to spare** — the gap is closed twice over by either lever alone
   at its mid estimate, so the combination survives one lever underdelivering by half.
4. Keep **L5** (pcie-frac start 0.7) and R7 in reserve: if a session still spills
   (long context grown back to 128K, say), the file tier is as cheap as this engine makes it.

**What it costs:** context capped at 64K (pen's planned first-run setting anyway);
q4_0 KV instead of k8v4 (small long-context quality risk); other apps paged out at
launch (ramsqueeze's normal behaviour); display still on the 7800 XT. No quality change
to the weights, no fork code, everything reversible in settings.

**Optional headroom (only if the above underdelivers on the real machine):**
L4 (+0.25–1.0 GiB seats, needs the display on the iGPU) and, as the heavy option,
L6 (≈3 GiB, needs a requantized cold set and quality checks). L1/L2 are not in the
plan: L1 is an unproven engine project, L2 only matters if the commit cap binds.

**Verification order on pen's PC (when that day comes):** read the engine startup lines
(`free VRAM`, `slots`, granted budget, "exceeds available commit") at Sync-S/64K first —
they replace the three ESTIMATE inputs (free RAM, fixed VRAM 6.1, commit room) with
measured ones and re-size every lever above before Sync-M is even downloaded
(M also costs ≈60 GiB of disk for its own pack + shared files, INV §6.1 scaled:
M pack 32.21 + shared 32.08 ≈ 64 GiB, MEASURED from the file lists).

---

## 4. Fork setup checklist: repointing the engine submodule (checklist only — not performed)

Current state (**MEASURED** from the clone): `pengin0503/sync-strata` (app fork) has
`.gitmodules` → `https://github.com/hiruhiru2005/sync-strata-engine.git`, branch
`sync/windows`, gitlink `824dc0a7`. Pen's engine work lives in `pengin0503/Strata`
(same GitHub fork network as `Niko1221/Strata`, which is why a separate engine fork
was impossible) on branch `sync-engine-gfx1101`, currently at the same `824dc0a7`.

Do these in order:

1. **Confirm the target branch tip.** Verify `pengin0503/Strata` branch
   `sync-engine-gfx1101` tip is exactly `824dc0a7` (or a descendant whose diff from
   `824dc0a7` is intentional). The gitlink must name a commit that exists in *that*
   repository; a commit only in `sync-strata-engine` will fail to fetch.
2. **Edit `.gitmodules`** (app repo root): `url` →
   `https://github.com/pengin0503/Strata.git`; `branch` → `sync-engine-gfx1101`
   (replacing `sync/windows` — leaving the old branch name is the most likely silent
   failure, since `pengin0503/Strata` has many branches and no `sync/windows` guarantee).
3. **Re-sync the submodule config**: `git submodule sync` (copies `.gitmodules` into
   `.git/config`), then `git submodule update --init engine` and confirm
   `git submodule status` shows the expected commit with the new URL (`git -C engine remote -v`).
4. **Commit both parts together**: the `.gitmodules` change and the gitlink (even if
   the gitlink SHA is unchanged, the URL change must land in the same commit so a fresh
   `--recursive` clone never sees a mismatched pair).
5. **Fresh-clone test**: clone `pengin0503/sync-strata --recursive` into a scratch dir
   and confirm the engine checks out and `engine/CMakeLists.txt` reports version 0.1.52
   (the sync engine's version, INV §1.1) — this distinguishes pen's branch from upstream
   Strata 0.2.x, whose engine is 0.1.70+ and is **not** a drop-in (different model paths).
6. **Update the human-facing pointers**: `README.md:9` and `CREDITS.md:12,30` name
   `hiruhiru2005/sync-strata-engine` as the engine source; `tools/make_cards.py` also
   references it. These are docs/metadata only — changing them is optional for function,
   required for honesty. Do **not** touch attribution of authorship in CREDITS beyond the URL.
7. **Leave the update mechanism alone — deliberately.** The app's updater
   (`app/launcher/sync_update.py`) and the packaging source of truth
   (`packaging/sources.example.json:573`, `"github_account": "hiruhiru2005"`) point at
   the *author's* releases. Repointing the submodule does not change them, and changing
   them would either (a) silently stop pen receiving upstream app updates, or
   (b) make pen's fork self-update from pen's own releases before pen publishes any.
   Decide this as its own step later; the safe default is: engine from pen's fork,
   app updates from upstream, until pen intentionally cuts a fork release.
8. **Engine kits are a separate pipeline — the submodule does not build the app.**
   The installer kits (`engine-hip-rdna3` etc.) are prebuilt artifacts referenced from
   the author's local `QuantLab/release/kit-*-hip-rdna3` paths
   (`packaging/sources.example.json:352-365`), not built from the submodule at install
   time. So after repointing, a *packaged* fork release still ships the author's kit
   binaries unless pen builds the `hip-rdna3` kit from `pengin0503/Strata`
   (`engine/tools/hip/build_windows.bat`, archs `gfx1100;gfx1101;gfx1102;gfx1151`,
   INV §3.3) and swaps the kit source. Running from a source checkout is unaffected.
9. **BUILD.json gate**: any kit pen builds must have `gfx1101` in its `BUILD.json`
   `archs`; if a distribution build omits it the engine refuses at startup with
   "no code for this card" rather than falling back (INV §3.3). Check this file before
   the first run, not after a failed one.
10. **What can break, summary**: wrong branch name in `.gitmodules` (fetch failure or
    silently tracking an upstream branch); gitlink SHA absent from pen's repo (clone
    failure); engine version confusion with upstream 0.2.x (wrong engine, Sync packs
    unsupported); updater surprises if `github_account` is changed casually; packaged
    releases silently shipping the author's engine binaries (item 8) — the fork would
    look repointed while running unmodified engine code.

---

## Appendix: Sync-M disk (for completeness)

Sync-M pack 32.21 GiB + shared 32.08 GiB (common GGUF 30.45 + MTP 0.77 + mmproj 0.85 +
tokenizer 0.01) ≈ **64 GiB** unpacked (**MEASURED** sums from `models.dist.json`),
before the app itself (~2 GiB, INV §6.1). If Sync-S is also installed, the shared
files are common; the incremental cost of M over S is ≈6 GiB of pack files.

TASK_DONE
