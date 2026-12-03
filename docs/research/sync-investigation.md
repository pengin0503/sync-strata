# Brief 5 — Sync-Strata RDNA3 / gfx1101 foundation investigation

**Target:** `./sync-strata` (app) + `./sync-strata/engine` (submodule `hiruhiru2005/sync-strata-engine`),
which runs Qwen3.8-Flash-Next with the Sync-XS / Sync-S / Sync-M packs.
**Reference checkout (read-only):** `~/workspace/strata-fork-work4` — Strata 0.2.24 (`2a7fa48ba`,
`v0.2.23-28`), engine 0.1.70.
**Owner's PC:** Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (`gfx1101`, 60 CU, 16 GB), Windows 11.
**Run:** 2026-12-02, read-only, no GPU / no HIP toolchain on this VM.

All paths below are relative to `sync-strata/` unless prefixed `engine/` or `ref:`. Line numbers are
from the files read in this run. Runtime behaviour on gfx1101 is **unconfirmed** throughout; numbers
not read directly from a file are marked **ESTIMATE**.

---

## 0. Headline

**The RDNA3 foundation is not missing. It is present, inherited from upstream 0.2.7, expressed in
`.cu` sources that the HIP build compiles for every Sync-specific kernel, and already contains 18
HIP-specific commits by the Sync author. What is missing is gfx1101 *validation and tuning* for the
Sync packs, not a HIP port of the Sync kernels.**

Four facts drive that conclusion:

1. The sync engine forked upstream Strata **0.2.7** (`5e8a4cca`, 2026-10-27), not 0.2.13.1/0.2.24
   (`engine/SYNC-STRATA.md:21`). Its engine version is 0.1.52 (`engine/CMakeLists.txt:11`).
   Upstream 0.2.7 already supported gfx1101: `engine/cmake/hip_backend.cmake:14` lists it as
   community-validated, and `engine/docs/AMD_HIP.md:35` says “RX 7800 XT / 7700 XT | gfx1101 |
   Validated by its owner”, with a real measurement at `:481` (engine 0.1.29, 64K context,
   decode 38–44 tok/s on an RX 7800 XT 16 GB).
2. Every Sync-specific GPU kernel lives in an ordinary `.cu` source, and the HIP build compiles
   **all** `engine/src/*.cu` as HIP (`engine/cmake/hip_backend.cmake:127-133`). The mixed-layer
   trellis kernels are in `engine/src/kernels/cuda/iq_kernels.cu`, which is in the `strata_kernels`
   target (`engine/CMakeLists.txt:430-480`) and therefore in the HIP build.
3. The Sync author did not leave HIP to chance: 18 of the 175 post-fork commits mention
   HIP/Radeon/gfx, including the 624-line `STRATA_HIP_ARENA` allocator
   (`engine/src/core/hip_arena.cu`), the `__vsub4` fix for the prompt trellis weights
   (`engine/cmake/strata_ggml_tq_overlay.cmake`), `hipMemcpyBatchAsync`
   (`engine/include/strata/core/dma_batch.hpp:145-176`), and the bih3 MMA-to-dp4a device gate
   (`engine/src/kernels/cuda/iq_kernels.cu:5775`).
4. The gaps that remain are narrow and nameable: no gfx1101 hipBLASLt table
   (`engine/docs/AMD_HIP.md:475`), no gfx1101 default-switch table (`engine/src/core/arch_defaults.cpp:27,60`),
   one optional codebook upload that is CUDA-only (`engine/src/kernels/cuda/tq_lut_device.cu:21-25`),
   and the whole Sync path is **unmeasured** on gfx1101.

The large upstream divergence (4,528 commits, 323 HIP/AMD-subject commits) is real and is
quantified in §1, but most of it is other models (Inkling, DeepSeek, hy4flash), other vendors
(RDNA4, Blackwell, Metal, SYCL) and later performance waves. The Qwen/Sync execution path did not
need those commits to exist on gfx1101.

---

## 1. Step 1 — Fork point and divergence

### 1.1 Fork point

| Item | Value | Evidence |
|---|---|---|
| Upstream base | Strata **0.2.7**, commit `5e8a4cca` (2026-10-27) | `engine/SYNC-STRATA.md:21`; `ref:git log -1 5e8a4cca` |
| Sync engine version | **0.1.52** | `engine/CMakeLists.txt:11` |
| Sync engine HEAD | `824dc0a7` (`sync-0.1.3-windows-1-g824dc0a7`) | `engine` git describe |
| App submodule pin | `824dc0a7811456465bb9864c676381c2d7c72b5f` | `sync-strata` `git submodule status` |
| Commits after fork | **185** (10 upstream-authored, 175 Sync-authored) | `engine` `git rev-list --count 5e8a4cca..HEAD`; author tally |
| Files changed after fork | **111**, +22,703 / −777 | `engine` `git diff --stat 5e8a4cca..HEAD` |
| Reference checkout | Strata 0.2.24, `2a7fa48ba`, engine **0.1.70** | `ref:engine/CMakeLists.txt:13`; `git describe --tags` |
| Upstream commits after fork point | **4,528** | `ref:git rev-list --count 5e8a4cca..HEAD` |
| Upstream commits after 0.2.13.1 | **2,932** | `ref:git rev-list --count v0.2.13.1..HEAD` |
| Upstream non-merge commits with HIP/AMD in subject | **323** after 0.2.7; **212** after 0.2.13.1 | `ref:git log --oneline --no-merges` + `grep -icE` |

The ten upstream-authored commits are all DFlash2 work by Niko1221 (2026-11-01/02); none is a HIP
or AMD fix. So the sync engine inherited upstream 0.2.7's HIP support and **none** of upstream's
0.2.8–0.2.24 HIP work.

> **Do not confuse the app README's provenance line.** `README.md:130` says the 0.1.0 benchmark ran
> “Gyro-S and Gyro-M on upstream Strata 0.2.13.1”. That describes the earlier Sync-Strata 0.1.0
> Gyro baseline, not the current engine. The current engine's own `SYNC-STRATA.md:21` is explicit
> that both current branches start at 0.2.7. The brief's “0.2.13.1 → 0.2.24” range is therefore
> **above** the sync fork point, not the fork point itself; it is the range whose HIP work is
> entirely absent.

### 1.2 What the Sync fork changed (the 111 files)

The diff is not one feature. It has three layers:

**(a) The Sync quantization itself — the reason the fork exists.** The v6 pack format, per-expert
K, the bih3 trellis types, R1Q2 blocks, the mixed-layer kernels and the trellis MMQ overlay:

| Area | Files | Lines (touched) | What it does |
|---|---|---:|---|
| Pack layout / per-expert formats | `engine/src/kernels/cpu/expert_layout.cpp`, `native_expert.{hpp,cpp}`, `include/strata/kernels/cpu/expert_layout.hpp` | ~250 | `native_experts.txt` v6 + `experts_k.txt`; per-expert `gu_type`/`d_type`; R1Q2 sizes/scales |
| Decode mixed kernels | `engine/src/kernels/cuda/iq_kernels.cu` (+2,713), `include/strata/kernels/tq_mix.hpp`, `include/strata/kernels/iq_kernels.hpp` | ~2,750 | `kTqMixedType`, per-group K tag, `native_gu/down/gut/gdn_tqmix_kernel`, bih3/R1Q2 rows, single-column `tq_bih3_mmvq_kernel` |
| Prompt mixed kernels | `engine/src/prefill/moe_mmq.cu` (+238), `prefill.cpp` (+1,059), `mmq_resident_sort.hpp`, `cmake/strata_ggml_tq_overlay.cmake` (+56) | ~1,350 | QLK2–QLK14 MMQ instances, class-grouped mixed layers, overlay patches (including `__vsub4`) |
| CPU trellis rows | `engine/src/kernels/cpu/tq_avx2.cpp` (+117), `tq_avx512.cpp` (+364), `tq_cpu.cpp` (+295), `tq_states.hpp`, `tq_avx2_rows.inl` (+266), `tq_computed.hpp` | ~1,100 | AVX2/AVX-512 bih3 and R1Q2 rows; computed codebook |
| Expert source / cache | `engine/src/core/expert_source.cpp` (+2,927), `expert_cache.cpp` (+50), `include/strata/core/expert_source.hpp` (+324) | ~3,300 | per-expert blob sizes, per-expert slots, tail-skip integration |
| Dense / head / MTP | `engine/src/core/native_dense.cpp` (+322), `native_head.cpp` (+41), `mtp.cpp` (+28) | ~400 | dense weights from the pack; MTP draft |
| Verify / graph | `engine/src/core/verify.cpp` (+714) | ~714 | native-pack window path, HIP graph workarounds |

**(b) Transport / memory / tuning features added around the same time.** `engine/src/core/hip_arena.cu`
(+624), `dma_batch.hpp` (+74), PCIe auto/lag (`ql_lag.hpp`), conversation streaming, MTP. These are
not required by the format, but the release enables them (see `engine-template.json`).

**(c) 10 upstream DFlash2 cherry-picks.** `dflash2.cu` (+376), `core/dflash2.cpp`, `tools/dflash2_pack.py`,
`tests`, etc. These are upstream, not Sync quantization.

So “which engine areas were changed for Sync quantizations” = **the pack/layout layer, the mixed
trellis decode and prompt kernels, the CPU trellis rows, and the per-expert expert source/cache**.
The rest is release engineering.

### 1.3 Upstream HIP/AMD work that is absent

The reference tree has 323 HIP/AMD-subject non-merge commits after 0.2.7. The following files
exist in the reference but **not** in the sync engine (checked by path):

| Absent upstream file / area | What it is | Relevance to gfx1101 + Qwen/Sync |
|---|---|---|
| `engine/include/strata/core/gfx11_extra.hpp` | Discrete RDNA3 default-switch table (gfx1100/1101/1102), exact + WMMA + parallel sets | **High** — the sync engine has no gfx1101 default table at all |
| `engine/include/strata/core/amd_community.hpp` | Community gfx1010/gfx1030 switches | None for gfx1101 |
| `engine/include/strata/core/win_hip_risky.hpp`, `hip_uma_guard.hpp` | Windows HIP risk / UMA guards | Medium — may matter if Windows HIP misbehaves |
| `engine/include/strata/kernels/hip_unsloth_dp4a.hpp`, `hip_unsloth_wmma.hpp`, `engine/src/kernels/hip/hip_unsloth_*.cu` | Unsloth quant WMMA/DP4A dispatch for RDNA2–4 | Low for Sync (bih3/R1Q2 are not Unsloth types) |
| `engine/src/kernels/cuda/rdna_gr.cu`, `rdna_mmvq.cu` | RDNA3-specific GDN/MMVQ kernels | Medium — Qwen GDN decode/prompt speed |
| `engine/src/prefill/wmma_gemm.cu`, updated `moe_fused_iq.cu`, `qsa_prompt_attn.cu` | RDNA3 WMMA prompt/MoE waves | Medium — prompt speed |
| `engine/src/inkling2/hip/*`, `src/hy4flash/run/*.hip.*` | Other models' HIP paths | None for Qwen/Sync |
| `engine/include/strata/core/gfx12_*`, `hip_uma_guard` | RDNA4 / Strix Halo | None for gfx1101 |
| `engine/src/quant/*`, `split/*`, `tp/*` | Later architecture/refactors | Low |

The most relevant absent commits visible in the reference log:

- `34b82b540` “rdna3: Phase 1 WDDM coherent alloc, gfx1100-1151 defaults, and AVX512BW+VNNI ZMM dots”
- `bbb22af24` / `d31256b79` “rdna3: Phase 2/3 … WMMA, rdna_gr, rdna_mmvq, GDN megakernel”
- `7c3f971e1` “rdna3: Wave-2 NVFP4 WMMA prefill, IQ2_XS/NVFP4 LDS decode, staged h11p, gfx1151 Win defaults”
- `d6e238978` “fix(hip): STRATA_GR_FUSED no longer ends the engine at the 1-token window capture”
- `5ea521afe` “Wire RDNA2-4 HIP Unsloth WMMA/DP4A dispatch, v_perm LUT16”
- `3a772dad1` “Windows HIP: the engine executables are long-path aware, so hipBLASLt's Tensile files load from a long folder”
- `b9b9e6a96` “HIP: native_qsa_rms_norm_rope writes the second rotated half in the order of native_rope_apply”
- `34045f563` “HIP: the state-only GDN recurrence does not take the chunked WMMA scan”
- `a34979fc9` “fix(hip): use hipblaslt_ext::getKernelNameFromAlgo in gemm.cu on ROCm 10.2+”

**But the sync fork wrote its own HIP fixes for the path it actually uses.** The 18 Sync commits
with HIP/Radeon/gfx in the subject include:

- `508caf23` — `STRATA_HIP_ARENA` coarse-grained RAM expert arena (624 lines).
- `09fc68a3` — wraps `__vsub4` in the MMQ overlay; the pinned `vendors/hip.h` saturates per byte
  and corrupted every byte ≥ 128 in the bih3 prompt weights
  (`engine/cmake/strata_ggml_tq_overlay.cmake`, comment around the `_tq_sat` / `_tq_wrap` block).
- `1ad5617f` — `STRATA_DMA_BATCH` on HIP via ROCm 7 `hipMemcpyBatchAsync`.
- `3ffd13d3` — `hipMemcpyToSymbol` for the bih3 switch in the overlay's ggml TU.
- `4028f51a` — bih3 MMQ tiles built for HIP.
- `2357b95c` — bih3 K=8 multi-column and trellis MMA are not used below sm_80 / HIP (they wrote
  nothing and returned zeros on AMD); route to dp4a.
- `a3a2cc6b` — K8V4 prompt attention on matrix cores (gfx11/gfx12), opt-in.
- `15e5dc5f`, `183ef67c`, `0407a872`, `e4666ee1`, `81f32568`, `d79e1dab`, `b9328507`,
  `c9601be6`, `10f0d35f`.

That is why the verdict is “foundation present, validation missing” rather than “port the Sync
kernels”.

### 1.4 Consequence for the reference strategy

The correct reference for a port is **not** “the whole upstream 0.2.24 tree”. It is:

- **For Sync kernel correctness:** the same CUDA sources in the sync engine, run on the reference
  RTX 3080 or compared with the CPU rows. The CUDA implementation is the bit-for-bit reference.
- **For gfx1101 defaults / later HIP performance:** the upstream 0.2.24 HIP files listed in §1.3
  (especially `gfx11_extra.hpp`, `rdna_*`, `qsa_prompt_attn.cu`, `moe_fused_iq.cu`,
  `win_hip_risky.hpp`), which are a better RDNA3 reference than 0.2.7.
- **For the app/launcher:** the sync app already contains Radeon detection, a `hip-rdna3` kit id,
  and Radeon-specific defaults, so no app port is needed — only measurement.

---

## 2. Step 2 — The Sync quantization format

### 2.1 How it is stored

A Sync pack is a directory, not a GGUF. The catalog (`app/chat/models/models.dist.json`) lists these
files for Sync-S:

| File | Size (MiB) | Role |
|---|---:|---|
| `experts.v2.bin` | 24,648.8 | the routed experts, one blob per expert (per-expert sizes) |
| `dense.bin` | 1,466.8 | dense weights |
| `dense_nq.bin` | 720.5 | dense no-quant / auxiliary dense weights |
| `experts_k.txt` | 0.3 | per-expert `layer expert gu_type d_type` |
| `native_experts.txt` | 0.0 | layer geometry, blob offsets/sizes, version 6 |
| `r1q2.txt` | 0.0 | `p2` per layer / matrix (R1Q2 scale bases) |
| `hadamard.txt` | 0.0 | Hadamard block size and sign vectors |
| `index.txt`, `conversions.json`, `compat-bf16.json`, `MANIFEST.json` | small | layout/conversion metadata |

Source: `app/chat/models/models.dist.json:84-160` (Sync-S block) and the shared parts at `:241-355`.
The shared parts are a 30.45 GiB native GGUF, 0.77 GiB MTP, 0.85 GiB mmproj and a tokenizer
(`models.dist.json:241-355`). The pack itself is 26.21 GiB; the full disk need is about 60 GiB
unpacked (**ESTIMATE**, summing those files; the README's “about 65 GB” at `README.md:22` is
consistent).

### 2.2 Geometry and family — verified from code, not from the claim

The third-party description “trellis / Gyro / QTIP-family” is **substantially correct, with one
important nuance**.

- **Trellis:** yes. `engine/tools/trellis/tqenc.hpp:14-28` defines the format: a block is 128
  weights = `{fp16 d; qs[4*K]}`, 32 steps of 4 weights; the state of a step is 15 bits; the K bits
  per step form a shift trellis; encoding is a tail-biting Viterbi (QTIP's rotation trick).
- **Gyro:** yes, same family. `engine/docs/GYRO.md:3-6` describes Gyro as “trellis-coded blocks
  (ggml types TQ2_T, TQK6, TQK7) in a Hadamard-rotated basis”; the Sync pack uses the same
  128-weight block and Hadamard basis, and the model card itself says “a trellis format of the
  Gyro / QTIP family” (`tools/make_cards.py:124`).
- **QTIP:** partly. The Sync engine contains QTIP's **3INST** computed-code idea in
  `engine/src/kernels/cpu/tq_computed.hpp:1-18` (“QTIP's 3INST word … the variant `3single`”),
  used by the experimental computed types. The production Sync rate format is **`bih3`**, a
  different computed-code variant: a step's four weights are three byte planes of four LCG words
  minus 384, divided by 128, times `d`
  (`engine/src/kernels/cuda/iq_kernels.cu:624-656`; `engine/include/strata/kernels/cpu/tq_cpu.hpp:48-54`).
  It is **not** QTIP's exact codebook and **not** a table lookup.
- **What is definitely not true:** it is not a GGUF, does not load in llama.cpp or upstream Strata,
  and the production `bih3` types carry **no codebook file**. The pack carries `experts_k.txt`,
  `r1q2.txt` and `hadamard.txt`, not `tq_lut_f16.bin`.

### 2.3 Per-expert bit width

`native_experts.txt` is version 6 (`engine/include/strata/kernels/cpu/expert_layout.hpp:131-136`).
A v6 pack must carry `experts_k.txt`; a listed layer must list **all** its experts; every expert
gets its own `(gu_type, d_type)` and its own blob size
(`engine/src/kernels/cpu/expert_layout.cpp:567-649`). The loader rejects a mix of bih3 and
codebook types within one layer, and rejects a bih3 layer whose experts are not R1Q2
(`:636-646`).

The bih3 type ids are **182 + K**, for K = 2..14:

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| type | 182 | 183 | 184 | 185 | 186 | 187 | 188 | 189 | 190 | 191 | 192 | 193 | 194 |

Evidence: `engine/src/kernels/cuda/iq_kernels.cu:646-658` (`TqInfo<182>` … `TqInfo<194>`), and the
block shape `uint16_t d; uint8_t qs[4*K]` = `2 + 4K` bytes (`:630`). K = 8 is byte-aligned like
TQ2_T; the others use the bitstream window.

`engine/include/strata/kernels/tq_mix.hpp:1-25` explains how a mixed layer is launched: the
grouped launch takes `gu_type = d_type = kTqMixedType` (159), and each group's blob pointer carries
its expert's `(K gate/up, K down)` in the top byte (`tq_mix_tag`, shift 56). The kernels switch per
group. K 2..14 are supported (`tq_mix_supported`, line 23).

The per-layer scale table `r1q2.txt` gives, per layer, a `p2[3][4]` table: matrices 0/1/2
(gate/up/down), four scale values per matrix (`p2[m][q] = 2^(lo + q*step)`); the per-block 2-bit
`q` selects one. The Sync-M test harness documents the distribution as
“gate/up K 4..12 weighted like `experts_k.txt`, down K + 1”
(`engine/src/kernels/tq_mix_parity.cpp:50-51`; the fixed 18-expert mix is at `:52`). That is a
harness comment, not a format rule; the actual pack's `experts_k.txt` decides.

### 2.4 How R1Q2 stores the scales

`R1Q2` is not a second quantization of the weights; it is a scale encoding that removes the per-block
fp16 `d`:

- Each matrix row is `n_in/128` blocks of **4K code bytes** (`4*K` bytes per 128 values).
- After the three code matrices (gate, up, down), 16-byte aligned, comes the scale section:
  - `rowbase` fp16[rows],
  - `colscale` fp16[n_in/128],
  - `q` 2-bit[rows][ceil(n_in/512)], block `b` at bits `2*(b%4)` of byte `b/4`.
- A block's scale is `colscale[b] * p2[m][q]`; a row's dot product is multiplied by `rowbase[r]` at
  the end.

Evidence: `engine/include/strata/kernels/cpu/native_expert.hpp:54-72`;
`engine/src/kernels/cpu/native_expert.cpp:232-270` (`ql_r1q2_fmt`, `ql_r1q2_matrix_off`,
`ql_r1q2_scale_bytes`); the device reader is
`engine/src/kernels/cuda/iq_kernels.cu:2750-2755` and the R1Q2 row code at `:2602-2670`.

### 2.5 Which kernels decode them

**Decode (one token, one expert):**

- `native_expert_grouped` takes the `kTqMixedType` branch at
  `engine/src/kernels/cuda/iq_kernels.cu:8849`.
- gate/up: `native_gu_tqmix_kernel` (`:2762`) by default, or `native_gut_tqmix_kernel` (`:3020`)
  when `STRATA_QL_TQMIX_GUT=1` (the app sets it, `app/launcher/engine-template.json`).
- down: `native_down_tqmix_kernel` (`:2828`), or `native_gdn_tqmix_kernel` (`:3163`) when
  `STRATA_QL_TQMIX_GDN=1` (the app sets it).
- single-column bih3 (`iq_mmvq`'s `ncols=1` case, which is generic even on CUDA):
  `tq_bih3_mmvq_kernel` (`:5705`), launched by `launch_tq_bih3` (`:5788`). The grouped mixed-layer
  decode above does not use this kernel; it calls `tq_bih3p` directly.
- the GUT/GDN kernels are **not bitwise** against the one-row kernels (different summation order;
  the same integer dot products) — see the comments at `:2898-2902` and `:3104-3106`. The
  non-GUT/non-GDN path is the bitwise reference.

**Prompt (many tokens per expert):**

- `STRATA_QL_MMQ_MIXED=1` groups a mixed layer by `(gu_type, d_type)` class and runs each class
  through MMQ (`engine/src/prefill/prefill.cpp:1332-1355`, `:7100`; `mmq_resident_sort.hpp:81`).
  The bih3 tiles are the overlay's QLK types (`engine/src/prefill/moe_mmq.cu:362-372`;
  `engine/CMakeLists.txt:2371-2377` adds `qlk2..qlk14` instances to the HIP `strata_mmq` target).
- if MMQ is off or refuses the type, the FP16 path dequantizes the expert by its own format with
  `iq_dequant_expert_r1q2_f16` (`engine/include/strata/kernels/iq_kernels.hpp:33-38`).

**Dense / head / KV:** `NativeDense` reads `dense.bin`/`dense_nq.bin`
(`engine/src/core/native_dense.cpp`); `NativeHead` reads the head; KV is k8v4 or the chosen
`--kv`. These are not Sync-specific.

### 2.6 Tail skip R4 / R7 / R10 — where it actually lives

Tail skip is **host scheduling**, not a GPU kernel. It decides that a *missed* expert which every
token of the verify window routes below rank R is skipped (contributes zero) instead of being read
from RAM/SSD.

- `engine/src/core/expert_source.cpp:6895-6905` — `tail_skip_rank()` reads
  `STRATA_ROUTE_TAIL_SKIP`; `set_tail_skip_rank` clamps to 1..9, 0 = off.
- `:7511-7515` — the plan marks the rank; `:7600` skips the copy; `:7853-7855` counts
  `tail_skipped`.
- The app maps the user's R to the engine value: `app/launcher/sync_home.py:321-323` — R10 → 0
  (“do not skip”), R4/R7 → 4/7. It is passed at
  `app/launcher/sync_launch.py:440` and per request at `:589`.
- R4/R7/R10 are therefore the same code path with different ranks; there is no separate
  “R4 kernel”. `STRATA_QL_TAIL_SKIP_COLD` is an additional opt-in for SSD-read experts
  (`expert_source.cpp:6726-6734`), off by default.

### 2.7 Format verdict

| Claim | Verdict | Evidence |
|---|---|---|
| “Sync-XS/S/M are trellis quants” | **True** | `tqenc.hpp:14-28`; `iq_kernels.cu:624-658` |
| “Gyro-family” | **True (same block/Hadamard family)** | `docs/GYRO.md:3-6`; `tools/make_cards.py:124` |
| “QTIP-family” | **Partly**: QTIP 3INST is used for the computed codebook; production bih3 is a different computed variant | `tq_computed.hpp:1-18`; `iq_kernels.cu:646-656` |
| “Table lookup / codebook pack” | **False for production bih3**: the points are computed from the state; no `tq_lut_f16.bin` in the catalog | `iq_kernels.cu:646-652`; `models.dist.json` file list |
| “GGUF / llama.cpp compatible” | **False** | `ENGINE` reads `native_experts.txt`/`experts.v2.bin`; `expert_layout.cpp:567-649` |

---

## 3. Step 3 — HIP / AMD path audit

### 3.1 Method and status legend

The sync engine builds HIP by marking **every** `engine/src/*.cu` as HIP
(`engine/cmake/hip_backend.cmake:127-133`), so “CUDA-only” is not the default. A kernel is
CUDA-only only where the source has `#if !defined(__HIPCC__)` (or the equivalent) or a
device-capability gate. The status letters below are the brief's:

- **(a)** shared CUDA/HIP source that compiles for HIP.
- **(b)** CUDA-only with a HIP fallback (which fallback, and its likely cost).
- **(c)** CUDA-only with no HIP path (would fail / be skipped / CPU).
- **(d)** HIP path exists but is untested/generic.

No HIP toolchain exists in this VM, so “compiles” is a **source/CMake inference**, not a build
result. Marked **unconfirmed** where it matters.

### 3.2 The Sync-specific paths

| # | Sync path | HIP status | Evidence / notes |
|---|---|---|---|
| 1 | Pack load, `native_experts.txt` v6, `experts_k.txt`, `r1q2.txt`, `hadamard.txt` | **(a)** host C++, platform-neutral | `engine/src/kernels/cpu/expert_layout.cpp:567-649`; no CUDA calls |
| 2 | Mixed-layer decode: `native_gu/down_tqmix_kernel` | **(a)**, runtime unconfirmed | `engine/src/kernels/cuda/iq_kernels.cu:2762,2828`; uses `__byte_perm`, `__dp4a`, `__shfl_sync` mapped by `engine/include/strata/hip_compat/intrinsics.hpp:154-162`; `.cu` in HIP glob |
| 3 | Mixed-layer GUT/GDN variants | **(a)**, **(d)** numerically different from the bitwise rows | `iq_kernels.cu:3020,3163`; comments at `:2898-2902`, `:3104-3106` say “not bitwise” |
| 4 | Single-column bih3 `iq_mmvq` (`tq_bih3_mmvq_kernel`) | **(a)** | `iq_kernels.cu:5705,5788`; all K 2..14 via `launch_tq_bih3_ty` |
| 5 | Multi-column bih3 (2..8 columns) K=8 MMA | **(b)** — MMA is disabled under HIP (`tq_mma_cc_ok()` returns false), the generic dp4a kernel runs | `iq_kernels.cu:5775-5787`; the comment says AMD takes the dp4a kernels; cost = prompt/multi-token expert throughput, not decode |
| 6 | Prompt MMQ for QLK/bih3 | **(a)/(d)** when the overlay is on; QLK2..QLK14 instances are added to the HIP `strata_mmq` target | `engine/CMakeLists.txt:2371-2377`; `engine/src/prefill/moe_mmq.cu:362-372,425-431`; overlay patches `vendors/hip.h` `__vsub4` (`cmake/strata_ggml_tq_overlay.cmake`, the `_tq_sat`/`_tq_wrap` block). If the overlay is off, `set_bih3` says so (`moe_mmq.cu:425`) and the FP16 path runs |
| 7 | Prompt FP16 dequant path for a bih3/R1Q2 expert | **(a)** | `engine/include/strata/kernels/iq_kernels.hpp:33-38`; `iq_dequant_expert_r1q2_f16` is a shared `.cu` kernel; falls back to hipBLAS |
| 8 | Dense projections `NativeDense` | **(a)**, gfx1101 gets the generic hipBLAS path | `engine/src/core/native_dense.cpp:103-124` has HIP/gfx1151/gfx12 branches; no gfx1101-specific branch |
| 9 | QSA / GDN / KV attention on the Qwen path | **(a)/(d)** | `engine/src/kernels/cuda/qsa_*.cu`, `native_gdn*.cu`, `native_flash_attn.cu`, `fused_gdn.cu`; gfx11 WMMA branches exist (e.g. `qsa_prompt_attn.cu:1898`, `qsa_select.cu:306`) but were measured on gfx1151/1201, not gfx1101 |
| 10 | HIP graph capture for the Qwen native pack | **(a)/(d)** — the verify window graph is captured on HIP; the per-layer and per-token graphs are skipped for native packs | `engine/src/core/verify.cpp:2915,3067,3353` (begin/end/launch); `engine/src/program/generate.cpp:8515` (`!native_pack` skips `session_capture`), `:9033` (`!native_pack` skips `session_capture_token`); HIP-specific workarounds at `verify.cpp:399-407` (`EARLY_PLE_FLAG=2` on HIP), `:410-413` and `:565-584` (one-token commit CUDA-only), `:556-563` (`FUSE_HITS` HIP branch) |
| 11 | Windows DXGI/WDDM VRAM budget | **(a)** | `engine/src/core/device.cu:114-220`: `#if defined(STRATA_USE_HIP) && defined(_WIN32)`, `hipMemGetInfo` lowered by the DXGI budget; `STRATA_WDDM_BUDGET=0` turns it off |
| 12 | gfx1101 arch detection and package selection | **(a)** — correct by code | app: `app/launcher/sync_env.py:64` maps device IDs `0x7470-0x747f` to `hip-rdna3`; installer `packaging/src/installer/setup.sh:42` names `RX-7800・7700系-Navi32-gfx1101`; kit build `engine/tools/hip/build_windows.bat:16,26` (`rdna3 = gfx1100;gfx1101;gfx1102;gfx1151`), `engine/packaging/build_hip_linux.sh:34` (`rx7900 = gfx1100;gfx1101;gfx1102`); CMake accepts gfx1101 (`engine/cmake/hip_backend.cmake:14`) |
| 13 | hipBLASLt tuning table for gfx1101 | **(b)** — no table, plain hipBLAS | `engine/src/prefill/gemm.cu:305-309` looks for `tuning/<arch>-hipblaslt-<version>.txt`; the tree has `gfx1100`, `gfx1103`, `gfx115x`, `gfx120x` tables but **no `gfx1101-*`** (`engine/tools/hip/`); `engine/docs/AMD_HIP.md:475` says “gfx1101 has none”; `engine/strata_control/hipblaslt_tuning.py:36-39` has `AUTO_ARCHS=("gfx1151",)` and `AUTO_USES_TABLE=False`, so even a table would be opt-in |
| 14 | Pack-provided trellis codebook `tq_lut_f16.bin` upload | **(c)** — explicitly refused on HIP | `engine/src/kernels/cuda/tq_lut_device.cu:21-25`: “a pack's own trellis codebook (tq_lut_f16.bin) is not supported on HIP yet”. **Not blocking:** the Sync catalog's packs have no such file and the production bih3 is table-free (`models.dist.json`; `iq_kernels.cu:646-652`) |
| 15 | Tail skip R4/R7/R10 | **(a)** — host-side | `engine/src/core/expert_source.cpp:6895-6905,7511-7515,7853-7855`; app mapping `app/launcher/sync_home.py:321-323` |
| 16 | `STRATA_HIP_ARENA` (coarse-grained RAM expert copy) | **(d)** — HIP-only code, self-test, but the app defaults to `coherent`, not `auto` | `engine/src/core/hip_arena.cu:1-21`; header `engine/include/strata/core/hip_arena.hpp:1-20`; app default `app/launcher/sync_launch.py:478` |
| 17 | `STRATA_DMA_BATCH` on HIP | **(d)** — `hipMemcpyBatchAsync` (ROCm 7+), fallback to one-by-one | `engine/include/strata/core/dma_batch.hpp:145-176`; the comment at `:149` says “Never run on an AMD card” (i.e. the author had not run it), yet the app template sets `STRATA_DMA_BATCH=2` (`app/launcher/engine-template.json`) |
| 18 | App RAM/VRAM sizing constants | **(b)** — NVIDIA-measured constants used for Radeon | `app/launcher/wintune.py:19-30` (`ENGINE_RAM_GIB_WIN=2.7`, `SAFETY_GIB=2.25`, `SLOT_MIB=1.54`, `VRAM_ENGINE_GIB=6.1`, `MIN_SLOTS=461`); `app/launcher/sync_ctx.py:60-63` (KV sizes, `ROOM_MINUS_GIB=7.0`) |

### 3.3 gfx1101 arch detection and package selection — audited

**Detection is correct for the RX 7800 XT.** Navi 32 device IDs are `0x7470-0x747f`; the RX 7800 XT
is `0x747e`. The app table at `app/launcher/sync_env.py:64` maps that range to `hip-rdna3`; the
installer table at `packaging/src/installer/setup.sh:42` does the same and labels it `gfx1101`.
The name fallback `RX 7xxx` → `hip-rdna3` is at `sync_env.py:57`. The integrated-GPU exclusion
(`AMD_IGPU_IDS`, `IGPU_NAME_RE`) does not catch the discrete RX 7800 XT; it has an `RX` model
number (`sync_env.py:68-77`).

**Package selection is correct by design.** The `hip-rdna3` Windows kit is built with
`gfx1100;gfx1101;gfx1102;gfx1151` (`engine/tools/hip/build_windows.bat:14-16,26`), and the Linux
`rx7900` kit with `gfx1100;gfx1101;gfx1102` (`engine/packaging/build_hip_linux.sh:34`). The
installer's `RADEON_IDS` maps the RX 7800 family to that kit (`packaging/src/installer/setup.sh:42`).
The reference `docs/AMD_HIP.md:58,61` confirms the same kit contents.

**What cannot be checked here:** the actual shipped `hip-rdna3` kit's `BUILD.json` and its
`archs` list are not in the repo (`packaging/sources.example.json:352-365` is a template pointing
at the author's `QuantLab/release/...` path). If a distribution build accidentally omitted
gfx1101, the engine would stop at startup with “no code for this card” rather than silently fall
back. Verify `BUILD.json` on pen's install (Phase 1).

### 3.4 hipBLASLt tuning tables for gfx1101 — audited

- The engine looks for `tuning/<gcnArchName>-hipblaslt-<version>.txt` beside the executable
  (`engine/src/prefill/gemm.cu:305-309`). The header check accepts a sibling RDNA3 table
  (`hipblaslt_tuning.hpp:52-62` allows `gfx1100`/`gfx1101`/`gfx1102` to match), but **the file
  must exist under the card's own name first**; there is no `gfx1101-*` file in `engine/tools/hip/`.
- `engine/docs/AMD_HIP.md:475` says explicitly: “A hipBLASLt table ships for gfx1200; gfx1101 has
  none (make one with Tuning table and compare the prompt speed)”.
- The table is also **off by default** even when present: `AUTO_USES_TABLE=False` and
  `AUTO_ARCHS=("gfx1151",)` (`engine/strata_control/hipblaslt_tuning.py:36-39`). So on gfx1101 the
  prompt's dense GEMMs use plain hipBLAS, not hipBLASLt. This is a **performance** gap, not a
  correctness gap. `STRATA_HCD_EXACT` (which needs a gfx1151 table) says it has nothing to match
  and does nothing on gfx1101 (`engine/src/prefill/gemm.cu:905-925`).
- An RDNA3 table can be generated on pen's PC with `engine/tools/hip/tune_hipblaslt.cpp`; the
  packaged table must match the bundled hipBLASLt version exactly (`hipblaslt_tuning.py:3-9`).
  This absolutely needs the card.

### 3.5 HIP graph capture on the Qwen path — audited

The reference investigation's headline (pen's Inkling path already captures the whole B=1 step)
does **not** directly apply to the Sync/Qwen native pack, but the mechanism is there:

- A native pack does not use `session_capture`/`session_capture_token`: `generate.cpp:8515` and
  `:9033` both require `!native_pack`. The comment at `:8515` says “a native pack runs verify
  windows only”.
- The verify-window path **is** captured on HIP: `verify.cpp:2915` (`cudaStreamBeginCapture`),
  `:3067` (commit graph), `:3353` (`cudaGraphLaunch`). There are HIP-specific workarounds:
  `verify.cpp:399-407` raises the PLE flag before the first graph launch on HIP to avoid a
  `hipGraphLaunch` deadlock seen on gfx1151; `:410-413` and `:565-584` keep the commit graph after
  every window on HIP; `:414-429` keeps `gr_read` per token on HIP. `graph_prio_on()` and `side_mixer` are
  CUDA-only (`:238-245`, `:274+`), so gfx1101 gets the default priority/streams.
- `STRATA_ONE_TOKEN_COMMIT=1` is opt-in on HIP; `STRATA_HEAD_MIX_MULTI=1` is opt-in on HIP.
- `engine/src/core/mtp.cpp:869-890` has explicit HIP graph node listing, and `:1119-1130`,
  `:1341`, `:1383`, `:1435` have HIP-specific graph paths for the MTP draft. So HIP graph capture
  is not missing; it is used by the window path and the MTP path.

**Consequence:** the Qwen/Sync path does capture graphs on HIP, but the *whole native decode* is
not one graph (the per-layer/token graphs are deliberately skipped for native packs). That is a
performance opportunity, not a missing foundation. The correctness hazards from the reference
investigation (fixed addresses, kernel arguments vs data, WDDM batching, no node patching) apply
unchanged if pen later captures the native pack's per-layer path.

### 3.6 DXGI/WDDM monitoring on the Qwen path — audited

`engine/src/core/device.cu:114-220` implements the Windows HIP VRAM accounting:
`hipMemGetInfo` is lowered by the difference between the card's total and the DXGI
`QueryVideoMemoryInfo` budget (`:195-219`). It is compiled only for
`STRATA_USE_HIP && _WIN32` (`:114`), so it is on the Qwen path and on gfx1101. It is exactly the
kind of WDDM issue pen already knows from the NVIDIA side, but here it is implemented in the HIP
shim. `STRATA_WDDM_BUDGET=0` disables it. No action needed for the foundation; measure it on the
7800 XT because the “budget withholds 0.8–1.8 GiB” comment was measured on an RX 6800.

### 3.7 Arch-default switch tables for gfx1101 — audited

`engine/src/core/arch_defaults.cpp:27-55` applies a table only for **gfx12**; `:60-110` applies one
only for **gfx1151**. There is no gfx1100/1101/1102 branch. `apply_arch_defaults` (`:157-220`)
therefore returns no RDNA3 switches. The reference tree has exactly that missing piece:
`ref:engine/include/strata/core/gfx11_extra.hpp` (discrete RDNA3 exact + WMMA + parallel tables)
and `ref:engine/src/core/arch_defaults.cpp:312-350` (the hook).

**But the absence is not a correctness gap for Sync**, because the app template supplies a long
list of `STRATA_QL_*` flags itself (`app/launcher/engine-template.json`), and the Sync kernels do
not depend on the RDNA3 table's switches. It is a **performance** gap, mainly for the prompt and
GDN parts. Porting the table is Phase 3; porting only the switches whose kernels exist in 0.2.7 is
essential (otherwise the switch is a no-op or, worse, changes a path).

### 3.8 Windows Radeon defaults on the Qwen path — audited

The app deliberately changes five HIP/Radeon settings on Windows Radeon
(`app/launcher/sync_launch.py:480-496`; documented at `README.md:160-162`):

| Setting | App default on Windows Radeon | Why | Risk on gfx1101 |
|---|---|---|---|
| `AMD_SERIALIZE_KERNEL` | `0` | RX 9070 XT / 9060 XT froze at the first message with `2`; `0` fixed it | The out-of-order/corruption report was on a Linux iGPU; `0` may be unsafe on a discrete card. Test `2` as an A/B |
| `STRATA_HIP_VMM` | `0` | RX 9000 VMM (`hipMemAddressReserve`/`hipMemMap`) failed | gfx1101 may support VMM; forcing `0` uses `hipMalloc` and could fragment a 16 GB card. Test `1` |
| `STRATA_QL_DMA_GPUFLAG` | `0` | flag B raised by a GPU kernel deadlocked WDDM on RX 9070 XT/RTX 4070 | safe fallback, but costs a host raise. Test `1` |
| `--pcie-frac` | `0.4` (Windows only) | RX 9070 XT spent 42–64 ms of a 63–86 ms window on PCIe; auto tuned down to 0.45 | gfx1101 has 624 GB/s and 16 GB; `0.4` may be unnecessarily low. Auto recovers, but starts low. Test `0.7` |
| `STRATA_HIP_ARENA` | `coherent` | `auto` was unproven and slowed iGPU starts | coarse-grained may be faster on gfx1101; the engine's own stale-read test can decide. Test `auto` |

These are exactly the “hard-coded NVIDIA / other-Radeon assumptions” that Step 6 asks about: they
are real code defaults, and they were chosen from RX 9000 / iGPU evidence, not from gfx1101.

### 3.9 What would fail, what would degrade

- **Compile:** no known Sync-specific compile blocker. The mixed kernels use only shimmed
  intrinsics (`__byte_perm`, `__dp4a`, `__shfl_sync`, `__vsub4`, `__ldcg`) covered by
  `engine/include/strata/hip_compat/intrinsics.hpp:154-170`; the shim was extended by the Sync
  author for exactly these kernels. **Unconfirmed** until built.
- **Prompt MMQ:** if the kit is configured with `STRATA_MMQ_TQ_OVERLAY=OFF`, bih3 prompt products
  fall back to the FP16 dequant path (`moe_mmq.cu:425`), slower but correct. The default is ON,
  and the HIP target adds the QLK instances, so this is a build-configuration check, not a port.
- **gfx1101 tuning:** no hipBLASLt table, no gfx11 default table, no gfx1101 row in
  `arch_defaults`; prompt speed will be below what upstream 0.2.24 achieves on the same card.
- **Codebook upload:** only a pack with `tq_lut_f16.bin` fails; the Sync catalog has none.
- **DMA batch / Windows defaults:** runtime risk, not compile risk. The fallback on a refused
  batch is per-copy (`dma_batch.hpp:160-170`), but a *wrong* batch that succeeds silently would be
  a correctness bug. This is a top unknown.

---

## 4. Step 4 — Foundation build plan

The plan is ordered by “make it run correctly” → “prove the Sync kernels on gfx1101” → “make it
fast / port upstream RDNA3 work”. Sizes are engineering effort, not schedule promises.

### Phase 1 — Smoke, configuration, and measurement (days)

| # | Gap / task | CUDA reference | Porting approach (2–5 lines) | Size | Main correctness risk | Validation without AMD hardware | Needs pen's PC |
|---|---|---|---|---|---|---|---|
| 1.1 | Verify the shipped `hip-rdna3` kit contains gfx1101 and starts | n/a (packaging) | Inspect `BUILD.json` `archs` and run `strata-device --list-devices`; the engine prints `arch gfx1101` (`engine/src/core/device.cu:54,102`). | **S** | A distribution build that omitted gfx1101; the engine refuses at startup, not silently | Static: `BUILD.json`; `hip_backend.cmake` accepts gfx1101 | Yes (run `--list-devices`) |
| 1.2 | First end-to-end Sync-XS / Sync-S run on gfx1101 with app defaults | n/a (runtime) | Use `sync up` / `sync_launch.py`; capture the engine log lines (`HIP enabled`, `arch gfx1101`, `native experts`, graph capture, `tq_mix`). | **S** | Windows HIP/WDDM hang or corrupted replies; the app's `AMD_SERIALIZE_KERNEL=0`, `STRATA_HIP_VMM=0`, `STRATA_QL_DMA_GPUFLAG=0`, `STRATA_DMA_BATCH=2` are the first suspects | None | **Yes — the decisive test** |
| 1.3 | A/B the Windows Radeon defaults from §3.8 | n/a (config) | One variable at a time: `AMD_SERIALIZE_KERNEL=2`, `STRATA_HIP_VMM=1`, `STRATA_QL_DMA_GPUFLAG=1`, `--pcie-frac 0.7`, `STRATA_HIP_ARENA=auto`. | **S** | Corruption/race if `0` is wrong; slowdown if `2` is forced | None | Yes |
| 1.4 | A/B `STRATA_QL_MMQ_MIXED`, `STRATA_QL_TQMIX_GUT`, `STRATA_QL_TQMIX_GDN` | Same `.cu` sources; CPU rows are the reference | Run the pack with each flag `1` and `0`; compare the first logits/answer (GUT/GDN are not bitwise) and tok/s. | **S** | GUT/GDN change summation order; `MMQ_MIXED` changes the prompt path | CPU rows via `tq_mix_parity --bih3 --kmix` (format/CPU only) | Yes (GPU A/B) |
| 1.5 | Measure the real fixed VRAM / slot sizes and update the app constants | n/a (data) | Read the engine's `free VRAM`, `slots`, `needed` lines at startup; replace `VRAM_ENGINE_GIB=6.1`, `SLOT_MIB=1.54`, `MIN_SLOTS=461`, `ENGINE_RAM_GIB_WIN=2.7` with measured values. | **S** | A wrong constant mis-picks the pack or the context; it does not corrupt the model | None | Yes |

### Phase 2 — Prove the Sync kernels on gfx1101 (1–2 weeks)

| # | Gap / task | CUDA reference | Porting approach | Size | Main correctness risk | Validation without AMD hardware | Needs pen's PC |
|---|---|---|---|---|---|---|---|
| 2.1 | bih3 decode parity: `native_gu/down_tqmix_kernel` vs CPU rows | `engine/src/kernels/cuda/iq_kernels.cu:2762,2828`; CPU rows `engine/src/kernels/cpu/tq_cpu.cpp`, `tq_avx512.cpp` | Run `tq_mix_parity --bih3 --kmix` on the GPU; it already compares the mixed kernels with the CPU rows (`engine/src/kernels/tq_mix_parity.cpp:1-30`). Add K=2..14 cases if the harness is K-limited. | **S** | `__byte_perm` selector, R1Q2 scale arithmetic, per-expert K tag | The CPU side runs in this VM (`tq_cpu_parity`, `tqp_cpu_test`); the GPU side does not | Yes (GPU) |
| 2.2 | bih3 single-column / multi-column decode parity | `launch_tq_bih3` (`iq_kernels.cu:5788`), `tq_bih3_mmvq_kernel` (`:5705`) | Compare `STRATA_QL_BIH3_FAST=0` (generic) vs default; compare `ncols=1` vs multi-column on the same rows. | **S** | The MMA gate (`tq_mma_cc_ok`) must stay false on HIP; a wrong gate writes zeros | Static: `tq_mma_cc_ok` returns false under HIP (`:5775-5780`) | Yes |
| 2.3 | Prompt MMQ bih3 / R1Q2 parity | `tests/cuda/prefill_mmq_bih3_test.cpp`, `prefill_r1q2_batch_test.cpp`; core `moe_mmq.cu`, `prefill.cpp` | Build with `STRATA_MMQ_TQ_OVERLAY=ON`, run the two tests on gfx1101; compare with the FP16 path (`STRATA_QL_MMQ_MIXED=0`). | **M** | The `__vsub4` saturation bug (already fixed in the overlay); tile loader; class grouping | The CMake overlay self-test (`ggml_tq_overlay`) only checks anchors; the numerical tests need a GPU | Yes |
| 2.4 | `STRATA_HIP_ARENA=auto` on gfx1101 | `engine/src/core/hip_arena.cu` (HIP-only) | Run the engine with `STRATA_HIP_ARENA=auto`; the built-in stale-read test decides. If it passes and `noncoherent`/`register` is faster, make `auto` the Radeon default. | **S/M** | Coarse-grained host memory stale reads → corrupted experts | The test is in the engine and runs on the card; no CPU equivalent | Yes |
| 2.5 | KV / VRAM overcommit at 256K | `engine/src/core/verify.cpp` KV loan/grow; app `sync_ctx.py:60-63` | Measure free VRAM and slots at 32K/64K/128K/256K; update `KV_GIB_K8V4` and `ROOM_MINUS_GIB` if the Radeon numbers differ. | **S** | The app's `seats` formula does not subtract K/V; at 256K it can overcommit expert seats | None | Yes |
| 2.6 | Windows HIP stability / DMA batch | `engine/include/strata/core/dma_batch.hpp:145-176`; `verify.cpp` flag B | Run `STRATA_DMA_BATCH=0/1/2` with checksummed expert uploads; if `2` is wrong, default Radeon to `0` or `1`. | **S** | Silent wrong copies from `hipMemcpyBatchAsync` (the code says it was never run on AMD) | None | Yes |

### Phase 3 — Performance and upstream RDNA3 parity (weeks)

| # | Gap / task | CUDA reference | Porting approach | Size | Main correctness risk | Validation without AMD hardware | Needs pen's PC |
|---|---|---|---|---|---|---|---|
| 3.1 | gfx1101 default-switch table | `ref:engine/include/strata/core/gfx11_extra.hpp`; `ref:engine/src/core/arch_defaults.cpp:312-350` | Copy the header, add a `gfx11_discrete_*` hook to `apply_arch_defaults`, gate with `STRATA_GFX11_DEFAULTS`; start with the bitwise-exact subset only. | **M** | Enabling a switch whose kernel does not exist in 0.2.7 (no-op or wrong path); WMMA switches change rounding | `arch_defaults_test` is CPU-only; its current gfx1101 rows cover the iGPU/UMA sets (`engine/src/core/arch_defaults_test.cpp:162,272,279`), so add rows for the new discrete table | Yes (A/B) |
| 3.2 | RDNA3 WMMA prompt / MoE kernels | `ref:engine/src/prefill/wmma_gemm.cu`, `moe_fused_iq.cu`, `qsa_prompt_attn.cu`, `rdna_gr.cu`, `rdna_mmvq.cu` | Port the gfx11-gated kernels and their dispatch; keep the 0.2.7 fallbacks. This is a large diff and must be done file by file with parity tests. | **L** | Rounding differences; missing dependencies (`gfx11_extra`, `wmma` helpers); register/LDS pressure | `prefill_mmq_bih3_test`, `prefill_r1q2_batch_test`, `qsa_pattn_parity`; CPU parity for the quant formats | Yes |
| 3.3 | gfx1101 hipBLASLt table | `ref:engine/tools/hip/tune_hipblaslt.cpp`; `engine/strata_control/hipblaslt_tuning.py` | Run the tuner on the 7800 XT, add `engine/tools/hip/gfx1101-hipblaslt-<version>.txt`, package it; enable for gfx1101 only if faster. | **S/M** | Solution IDs are version/arch-specific; a wrong table falls back per solution | `tests/terminal/test_hipblaslt_tuning.py` (parser); `engine/tests/hip/prefill_hipblaslt_gemm.cpp` (GPU) | Yes (tuning) |
| 3.4 | HIP codebook upload for future packs | `engine/src/kernels/cuda/tq_lut_device.cu`; the CUDA registry `third_party/ggml/tq_lut_registry.h` | Replace the `#elif HIP` refusal with a HIP upload path (per-TU `hipMemcpyToSymbol`, as the overlay already does for the bih3 switch) or a device-pointer registry. | **S** | Uploading to only some copies; the built-in table must remain byte-identical when no file is present | `tq_lut.cpp` host SHA/self-test; a CPU test can check the file parsing | Yes (GPU upload), but not needed for Sync-XS/S/M |
| 3.5 | WDDM coherent alloc / Windows HIP guards | `ref:engine/include/strata/core/win_hip_risky.hpp`, `hip_uma_guard.hpp` | Port only if Phase 1 shows Windows HIP instability; these are guards, not a feature. | **L** | Broad behavioural change on Windows | None | Yes |

### Phase ordering rationale

- **Phase 1 is the gate.** If the pack does not run end-to-end on gfx1101, no amount of upstream
  WMMA tuning matters. The author's own README says Radeon is “not checked on real hardware”
  (`README.md:34,148,156`), so this is genuinely unknown, not a formality.
- **Phase 2 protects correctness.** The bih3/R1Q2 kernels are the Sync-specific part; they were
  written and measured on an RTX 3080. The author's HIP fixes (notably `__vsub4`) show that
  wave32/AMD semantics did bite once. Parity must be established before optimizing.
- **Phase 3 is where most of the missing upstream 0.2.24 work lives.** It is large, but it is
  performance, and it can be staged.

---

## 5. Step 5 — Transferability from pen's current fork

### 5.1 What is actually pen's own work

The reference checkout's tip has 28 `pengin0503` commits out of the last 40; the rest are upstream
Niko1221. The `pengin0503` commits are all on the **Inkling-2-Mini / IQ-type / DFlash2 / SWA**
path:

| Pen commit (reference) | What it does | Transfers to Sync/Qwen? |
|---|---|---|
| `85b1bacb6` half2 IQ3_S LDS LUT + branchless XOR `fdot2` across 8 MoE kernels | IQ3_S-specific decode | **No as code** (Sync's experts are bih3/R1Q2, not IQ3_S). The LDS-LUT *technique* applies to the Gyro table path, not to bih3 (no table) |
| `b32b37e6f` cache X_q8/X_d in LDS for B=1 QKVRG split | Inkling attention | **No** (Qwen uses QSA/GDN, not QKVRG) |
| `d02c27300` vectorize F_Q8ROW unembed & DFlash2 head with LDS + uint4 | Inkling head / DFlash2 | **No as code** (the Sync app uses MTP, not DFlash2); the vectorization technique is generic |
| `2f3de354d` 64 MB Infinity Cache (MALL) NT bypass for IQ3_S MoE W13 | gfx1101 memory-path technique | **Technique yes**, code no: the R1Q2 expert reads stream weights with no reuse; an NT/MALL bypass is a plausible Phase 3 experiment |
| `216382c8a` hoist SWA ring modulo out of HIP split-KV attention | Inkling SWA attention | **No** (Qwen has no SWA ring of that form) |
| `fc7f72f3b` IQ4_NL w2 fast decode + IQ3_XXS/IQ2_XXS w13 loops | Inkling IQ types | **No as code** (Sync does not use those types); the v_perm / dp4a patterns are already in the HIP shim |
| `ac67ef47b`, `2a7fa48ba`, `589c9b83d`, `8b22b1666`, `611a34632` | docs / scope / proofs | Methodology only |

**Conclusion:** pen's *Inkling-specific* kernel work does **not** transfer as code. What transfers
is the **method and the measured knowledge**:

- HIP graph capture discipline: fixed addresses, kernel arguments vs data, poll the driver rather
  than memory, WDDM flushes, no `hipGraphExecKernelNodeSetParams` (reference `INVESTIGATION.md`
  §1.3-§1.5). The sync engine's verify path already obeys most of this; pen's checks are a ready
  validation checklist.
- DXGI/WDDM VRAM accounting: pen has already debugged WDDM budgeting on the NVIDIA side; the sync
  engine has the HIP equivalent (`engine/src/core/device.cu:114-220`) and it needs the same
  measurement discipline on the 7800 XT.
- LDS / NT / `v_perm_b32` techniques: applicable to the Gyro table types and to the R1Q2 streaming
  reads, not to bih3's computed points.
- gfx1101 default-switch methodology: pen's roadmap already lists the RDNA3 switch families; the
  upstream 0.2.24 `gfx11_extra.hpp` is the concrete table to port.

### 5.2 What the reference checkout gives that is *not* pen's own but is directly useful

The inherited upstream 0.2.24 tree is the best available RDNA3 reference:

- `ref:engine/include/strata/core/gfx11_extra.hpp` — the complete discrete RDNA3 default table
  (exact + WMMA + parallel), including gfx1101. This is the missing piece in §3.7.
- `ref:engine/src/prefill/wmma_gemm.cu`, `moe_fused_iq.cu`, `qsa_prompt_attn.cu`, `rdna_gr.cu`,
  `rdna_mmvq.cu` — RDNA3 prompt/MoE kernels that the sync engine lacks.
- `ref:engine/include/strata/core/win_hip_risky.hpp`, `hip_uma_guard.hpp` — Windows HIP guards.
- `ref:engine/docs/AMD_HIP.md` — the measured gfx1101 anchor (`:481`) and the kit matrix (`:58,61`).

### 5.3 What does not transfer

- Inkling's 48-visit loop, `res_ctrl` fusion, loop KV sharing, early exit: the model is different.
- IQ3_S/IQ4_NL/IQ2_XXS kernel work: the Sync packs do not use those types.
- DFlash2: the Sync app uses MTP (`--mtp` in `engine-template.json`), not DFlash2.
- `STRATA_INK_*` environment switches: Inkling-only.

---

## 6. Step 6 — Practical fit for pen's PC

### 6.1 Disk

| Item | Size | Evidence |
|---|---:|---|
| App (plus one previous version during update) | ~2 GB (×2) | `README.md:22`; `docs/INSTALL.md:17` |
| Sync-S pack (`experts.v2.bin` + dense + tables) | 26.21 GiB | `models.dist.json:84-160` (sum of listed files) |
| Shared native GGUF | 30.45 GiB | `models.dist.json:241-262` |
| Shared MTP | 0.77 GiB | `models.dist.json:263-300` |
| Shared tokenizer | 0.01 GiB | `models.dist.json:301-337` |
| mmproj (optional, images) | 0.85 GiB | `models.dist.json:338-355` |
| **Total unpacked** | **≈ 60 GiB** (**ESTIMATE**) | sum; the README's “about 65 GB” is consistent |

Pen needs roughly **65 GB free** for Sync-S, or **60 GB** if images are skipped. NVMe strongly
recommended (`README.md:22`).

### 6.2 RAM / VRAM on 32 GB + 16 GB

The app's own arithmetic (`app/launcher/sync_launch.py:189-203`,
`app/launcher/wintune.py:19-30,267-277`):

- Radeon VRAM free is assumed `total - 1.5 GiB` = **14.5 GiB** (`sync_launch.py:980-987`).
- Reservation for a display card ≥ 10 GiB = **768 MiB** (`wintune.py:DISPLAY_RESERVE_MIB`).
- Seats = `14.5 - 6.1 - 0.75` = **7.65 GiB** (**ESTIMATE**).
- RAM room = `avail - 2.7 - 2.25`; budget = `min(24.07 - 7.65, room)`.
- With ~25 GiB available after boot/ramsqueeze: room = 20.05, budget = **16.42 GiB**, and the
  experts fit with **0 GiB on SSD** (16.42 + 7.65 = 24.07).
- With ~20 GiB available: room = 15.05, budget = 15.05, **1.37 GiB (5.7%) on SSD**. The app warns
  and does not switch down (`sync_launch.py:248-252`).
- Sync-XS needs 20.47 - 7.65 = **12.82 GiB** of RAM budget; it fits with ~17.8 GiB available.
- Sync-M needs 30.08 - 7.65 = **22.43 GiB** of RAM budget (about **27.4 GiB available**); the app
  does not recommend it on 32 GB (`fits_ram_gib: 48`, `models.dist.json:229`), and in practice it
  will spill.

**Verdict:** Sync-S on 32 GB / 16 GB is **feasible but at the edge**; Sync-XS is comfortable.
This is better than the author's 12 GB RTX 3080, where the same formula leaves about
3.6 GiB of seats (**ESTIMATE**), so the 16 GB card is not the constraint — 32 GB of RAM is.
The app's ramsqueeze (`README.md:113`) is important here.

### 6.3 Context / KV defaults

The app's auto rule (`app/launcher/sync_ctx.py:60-66,100-125`):

- 16 GiB VRAM → `room = 16 - 7 = 9 GiB`; k8v4 256K = **2.65 GiB** ≤ 0.6×9 = 5.4 → **ok**; auto
  therefore picks **262144 / k8v4**.
- K/V at 128K = 1.32 GiB; 64K = 0.68 GiB.

**But the seats formula does not subtract K/V.** At 256K, the engine must find 2.65 GiB for K/V
from the same free VRAM that the app already counted as 7.65 GiB of expert seats:
`6.1 (fixed) + 2.65 (KV) + 0.75 (reserve) = 9.5 GiB`, leaving **~6.5 GiB** for experts, not 7.65.
The engine can loan/shrink expert slots (`--kv-grow`), so this is a slowdown/eviction risk, not a
hard failure. For a first run, **64K or 128K** is the safer default; 256K should be measured.

### 6.4 Hard-coded NVIDIA assumptions that can misbehave on gfx1101

| Assumption | Where | Effect on gfx1101 |
|---|---|---|
| `ENGINE_RAM_GIB_WIN=2.7`, `SAFETY_GIB=2.25` | `app/launcher/wintune.py:19-20` | Measured on a 3080 12 GB; if the HIP engine's non-expert RAM is larger, the RAM budget is over-estimated and experts spill |
| `VRAM_ENGINE_GIB=6.1` | `wintune.py:29` | Does not include K/V; at 256K the real fixed VRAM is higher (see §6.3) |
| `SLOT_MIB=1.54`, `MIN_SLOTS=461` | `wintune.py:28-30` | From a 3080 record; Sync packs have per-expert slot sizes, so the “minimum slots” check may be wrong. The engine computes actual slots; the app only uses this to refuse too-small VRAM |
| `ROOM_MINUS_GIB=7.0` | `app/launcher/sync_ctx.py:63` | Calibrated on 8/12 GB NVIDIA; on 16 GB gfx1101 the fixed VRAM may differ |
| `--pcie-frac 0.4` on Windows Radeon | `sync_launch.py:473-474` | From RX 9070 XT; gfx1101 may prefer 0.7 (auto tunes, but starts low) |
| `STRATA_HIP_VMM=0` | `sync_launch.py:486` | Workaround for RX 9000 VMM failure; gfx1101 may support VMM |
| `STRATA_HIP_ARENA=coherent` | `sync_launch.py:478` | Coarse-grained (`auto`) may be faster; engine self-test decides |
| `STRATA_QL_DMA_GPUFLAG=0` | `sync_launch.py:490-496` | Safe but slower; test `1` |
| `STRATA_DMA_BATCH=2` | `engine-template.json` | `hipMemcpyBatchAsync` path is marked “Never run on an AMD card” (`dma_batch.hpp:149`); a wrong batch would be a silent corruption |
| `STRATA_QL_MMQ_MIXED=1`, `TQMIX_GUT/GDN=1` | `engine-template.json` | Measured on the author's 3080; GUT/GDN are not bitwise; A/B on gfx1101 |

### 6.5 Recommended first configuration for pen

1. Start with **Sync-XS** to prove the stack, then **Sync-S**. Do not start with Sync-M.
2. **64K context** initially (k8v4), then 128K; measure 256K separately.
3. **R7** tail skip (the app's quality default); R4 for speed once correctness is proven.
4. Keep the app's Windows Radeon defaults for the first run, then A/B one at a time
   (`AMD_SERIALIZE_KERNEL=2`, `STRATA_HIP_VMM=1`, `STRATA_QL_DMA_GPUFLAG=1`,
   `--pcie-frac 0.7`, `STRATA_HIP_ARENA=auto`, `STRATA_DMA_BATCH=0`).
5. Use `STRATA_QL_MMQ_MIXED=0` as the reference prompt path if the MMQ path misbehaves;
   `STRATA_QL_TQMIX_GUT=0` / `GDN=0` as the bitwise decode reference.
6. Watch the engine's startup lines for `arch gfx1101`, `needs at least N slots`, `free VRAM`,
   `STRATA_HIP_ARENA=...`, `hipBLASLt tuning` (or its absence), and graph capture. Those pin the
   real numbers for the app constants.

---

## 7. Verdict

### 7.1 Can the RDNA3 foundation be built by porting from the CUDA reference?

**Yes — with three caveats.**

1. **The Sync kernels do not need a CUDA→HIP port.** They are already in shared `.cu` sources that
   the HIP build compiles, and the Sync author already fixed the HIP-specific build/runtime issues
   he hit (18 commits, notably `__vsub4`, bih3 MMA→dp4a, `STRATA_HIP_ARENA`, `hipMemcpyBatchAsync`).
   The CUDA implementation is the correctness reference, not a code base to transliterate.
2. **The missing pieces are gfx1101-specific tuning and validation, not the foundation.**
   No gfx1101 hipBLASLt table, no gfx1101 `arch_defaults` table, no measurement of the Sync packs
   on gfx1101. Add to that one CUDA-only acceleration with a HIP fallback (multi-column bih3 MMA → dp4a),
   the generic (untuned) prompt paths, and one unsupported optional feature (pack-provided codebook upload).
3. **The risk is runtime, not compile-time.** The decisive unknown is Windows 11 + HIP + WDDM on
   a 16 GB RX 7800 XT with the app's Radeon defaults. The app itself says it has no Radeon on
   Windows (`README.md:161`), and the `hipMemcpyBatchAsync` author note says “never run on an AMD
   card” (`dma_batch.hpp:149`). These are smoke-test risks, not architectural gaps.

If “foundation” means “the HIP kernels and format support exist”, it is present. If it means
“validated on gfx1101 for the Sync packs”, it is not, and that is the work.

### 7.2 Ordered foundation roadmap

| Phase | Items | Size | Why this order |
|---|---|---|---|
| **1** | Kit/arch check; first end-to-end Sync-XS/S run; A/B Windows Radeon defaults; A/B MMQ/GUT/GDN; measure real fixed VRAM/slots | **S** | Proves the stack and replaces the NVIDIA-measured constants; everything else depends on it |
| **2** | bih3 decode parity; single/multi-column parity; prompt MMQ bih3/R1Q2 parity; `STRATA_HIP_ARENA=auto`; KV/VRAM overcommit at 256K; DMA batch correctness | **S/M** | The Sync-specific kernels are the only part that is genuinely new; prove them before tuning |
| **3** | gfx1101 default table; RDNA3 WMMA prompt/MoE kernels; gfx1101 hipBLASLt table; HIP codebook upload; WDDM guards if needed | **M/L** | Performance and upstream parity; can be staged and mostly validated with existing parity tests |

### 7.3 Top 3 unknowns that only a real-machine smoke test on pen's 7800 XT can settle

1. **Does the Sync-S pack run end-to-end on gfx1101 with the app's Windows Radeon defaults
   (`AMD_SERIALIZE_KERNEL=0`, `STRATA_HIP_VMM=0`, `STRATA_QL_DMA_GPUFLAG=0`,
   `STRATA_DMA_BATCH=2`, `--pcie-frac 0.4`), or does it hang/corrupt, and which of those five is
   responsible?** This is the gate; no static analysis can answer it.
2. **Are the bih3/R1Q2 decode and prompt-MMQ kernels numerically correct on wave32 gfx1101
   (vs the CPU rows and the FP16 path), and what is the speed?** The author's `__vsub4` fix proves
   the AMD path can differ; only the parity harnesses on the card can confirm the rest.
3. **Does Sync-S actually fit in 32 GB RAM + 16 GB VRAM at 256K context without SSD spill or
   expert-slot eviction, and what are the real fixed-VRAM / slot / `hipBLASLt` numbers?** The app's
   constants are from a 3080 12 GB; the 16 GB card should be better, but the 32 GB RAM is the
   binding constraint and the K/V is not in the app's seat formula.

---

## Appendix A — Primary evidence read in this run

**Sync app:** `README.md`, `README.ja.md`, `docs/INSTALL.md`, `app/launcher/{sync_env,sync_launch,sync_home,sync_ctx,sync_mem,wintune}.py`,
`app/launcher/engine-template.json`, `app/chat/models/{models.dist.json,model_dl.py}`, `packaging/src/installer/setup.sh`,
`packaging/sources.example.json`, `tools/make_cards.py`.

**Sync engine:** `CMakeLists.txt`, `cmake/{hip_backend,strata_ggml_tq_overlay}.cmake`, `SYNC-STRATA.md`,
`docs/{GYRO,AMD_HIP,MODELS}.md`, `include/strata/hip_compat/{intrinsics.hpp,cuda_runtime.h}`,
`include/strata/kernels/{tq_mix,tq_lut,iq_kernels}.hpp`, `include/strata/kernels/cpu/{expert_layout,native_expert,tq_cpu}.hpp`,
`include/strata/core/{hip_arena,dma_batch}.hpp`, `src/kernels/cuda/{iq_kernels,fused_gr,native_mmvq,qsa_pattn,qsa_prompt_attn,tq_lut_device}.cu`,
`src/kernels/cpu/{expert_layout,native_expert,tq_cpu,tq_computed,tq_avx2,tq_avx512}.cpp`, `src/kernels/{tq_mix_parity,tq_lut}.cpp`,
`src/prefill/{moe_mmq,prefill,gemm}.{cu,cpp}`, `src/core/{device,verify,expert_source,native_dense,native_head,arch_defaults,hip_arena,mtp}.{cpp,cu}`,
`src/program/generate.cpp`, `tests/cuda/{prefill_mmq_bih3_test,prefill_r1q2_batch_test}.cpp`, `tests/core/expert_layout_test.cpp`,
`tools/hip/{build_windows.bat,package_windows.py}`, `packaging/build_hip_linux.sh`, `strata_control/hipblaslt_tuning.py`.

**Reference checkout:** `PROGRESS.md`, `SUMMARY.md`, `INVESTIGATION.md`, `engine/CMakeLists.txt`,
`engine/include/strata/core/gfx11_extra.hpp`, `engine/src/core/arch_defaults.cpp`, `engine/docs/{AMD_HIP,RX7800XT_NEXT_ROADMAP,RX7800XT_SCOPE}.md`,
git history/tags/diffs as cited.

## Appendix B — Explicitly unconfirmed / estimate

- Whether the Sync engine compiles for gfx1101 in this tree: **unconfirmed** (no HIP toolchain).
- Whether the shipped `hip-rdna3` kit contains gfx1101 code: **unconfirmed** (BUILD.json not in repo).
- All gfx1101 runtime behaviour: **unconfirmed**.
- All RAM/VRAM/disk totals and seats/slots: **ESTIMATE** unless a file size was read directly.
- Speed numbers: none were measured. The reference's 38–44 tok/s gfx1101 decode figure is for
  upstream engine 0.1.29, Coder IQ1_M, 64K context, 121 GiB RAM (`engine/docs/AMD_HIP.md:481`),
  **not** Sync-S; use it only as a sanity bound.
