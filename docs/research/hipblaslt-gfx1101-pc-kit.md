> Source: DSH VM run `sync-opt-ds-20261203` (2026-12-03), code-only (no GPU/build on the VM). PC verification pending; speed figures are estimates.

# PC kit — gfx1101 hipBLASLt tuning table (RX 7800 XT, Windows 11)

This VM has no GPU and no HIP toolchain, so **nothing here was run**. Every
path/name below is checked against the repo source; the one value that must be
read on the PC is the bundled hipBLASLt version (§2).

Goal: generate `gfx1101-hipblaslt-<version>.txt` on pen's RX 7800 XT, make the
engine use it, A/B it with the 3-prompt set, and keep or roll it back.

---

## 1. What the code actually requires (verified)

| Question | Answer | Evidence |
|---|---|---|
| Table filename | `<gcnArchName>-hipblaslt-<hipblasLtGetVersion()>.txt` | `src/prefill/gemm.cu:313-322`; `strata_control/hipblaslt_tuning.py:41-42` |
| Is `gfx1101-hipblaslt-100500.txt` right? | **Only if the bundled hipBLASLt reports `100500`** (= 1.5.0). The name is built from the card and the **runtime** version, not from a constant. | `TuningTable::load` checks the header arch/version (`src/prefill/hipblaslt_tuning.hpp:26-70`); `hipblasLtGetVersion` is called at `gemm.cu:282-286` |
| Header line | `STRATA_HIPBLASLT_TUNING_V1 <arch> <version>`, then one row per shape: `f16|bf16 N K ldy T solution_id` | `src/prefill/hipblaslt_tuning.hpp:36-88`; `tools/hip/tune_hipblaslt.cpp:392-400` |
| Architecture check | Exact, **or** an RDNA3 sibling (`gfx1100`/`gfx1101`/`gfx1102`) is accepted; RDNA4 siblings likewise | `src/prefill/hipblaslt_tuning.hpp:55-65` |
| Version check | Exact integer; a mismatch refuses the whole table and falls back to plain hipBLAS | `hipblaslt_tuning.hpp:66-70` |
| How the engine finds it | If `STRATA_HIPBLASLT_TUNING` is set → that file. Else if `STRATA_HIPBLASLT_TABLE` is not `off/0/false` → `<exe dir>/tuning/<arch>-hipblaslt-<version>.txt`. | `src/prefill/gemm.cu:264-322` |
| Start-side switch | `STRATA_HIPBLASLT_TABLE=on|auto|off` (or run-config `hipblaslt_table`). `auto` uses a table only when `AUTO_USES_TABLE` is true or the arch is in `AUTO_ARCHS`. Today: `AUTO_USES_TABLE=False`, `AUTO_ARCHS=("gfx1151",)` → **gfx1101 auto = not used**; `on` forces it. | `strata_control/hipblaslt_tuning.py:28-39, 205-232`; `serve/server.py:8825` |
| "Nobody sets `STRATA_HIPBLASLT_TUNING` by hand" | That is the *app* policy. A hand-set value is explicitly kept (`user_choice`, `hipblaslt_tuning.py:174-180`), and the engine reads it directly. For this kit that is the deterministic route. | `gemm.cu:264-270`; `hipblaslt_tuning.py:174-180` |
| Tuner build target | `tune_hipblaslt`, added when `STRATA_ENABLE_HIP AND STRATA_HIPBLASLT_AVAILABLE` | `CMakeLists.txt:814-818` |
| Tuner CLI | `tune_hipblaslt [--workspace-mib N] [--shape T,N,K]… [--case dtype,T,N,K,ldy]… [--shapes-file PATH [--tokens …]] [--tuning-out PATH]` | `tools/hip/tune_hipblaslt.cpp:207-230` |
| Tuner prints the version | `meta device_arch=gfx1101 hipblaslt_version=<N> hipblaslt_header_version=<a.b.c> hip_runtime_version=<N>` | `tune_hipblaslt.cpp:402-413` |
| Package route | Windows: `tools/hip/package_windows.py` copies `tools/hip/<arch>-hipblaslt-<BUILD.json hipblaslt_version>.txt` into `tuning/` | `tools/hip/package_windows.py:174-188`; `packaging/ENGINE-COMPONENT.md` |
| Existing sibling table | `tools/hip/gfx1100-hipblaslt-100500.txt` (32 rows, RX 7900 XTX, ROCm 10.2.0a20261003) can supply the **shape list**; its solution ids are not a gfx1101 calibration | `docs/AMD_HIP.md:625-630` |

**Expected `100500`?** The PC kit is `engine-hip-rdna3 0.2.7-win1120`, ROCm
`10.2.0a20260930`. 1.5.0 is `100500`, and the sibling 100500 tables are for the
same 10.2 nightly family. That makes `gfx1101-hipblaslt-100500.txt` the likely
name, but **it is not guaranteed**: confirm `"hipblaslt_version"` in
`<install>\app\engine-hip-rdna3\BUILD.json` (the same file the PC record used for
`"archs"`). If it says anything else, use that number everywhere below.

**Version-mismatch risk (important).** The engine checks only the integer version,
not the exact ROCm build date. Two different 1.5.0 nightlies can have different
solution ids, and the docs say to recalibrate for a different 1.5.0 build
(`docs/AMD_HIP.md:629`). Calibrating with the **same** ROCm the engine loads is
therefore the safe route. If you cannot rebuild the tuner with that ROCm, treat
the result as a smoke test, not a shipped table.

**Do not** copy `gfx1100-hipblaslt-100500.txt` to the gfx1101 name and call it
done: the loader would accept the sibling header, but the ids were chosen on a
60-CU RX 7900 XTX; some will be missing or slower on the 30-CU RX 7800 XT. It is
acceptable only as a 2-minute availability check (`STRATA_HIPBLASLT_VERBOSE=1`,
look for `fallbacks=0`), not as the final table.

---

## 2. Step 0 — Read the version and locate the install

PowerShell:

```powershell
$ENG = "$env:LOCALAPPDATA\Programs\SyncStrata\app\engine-hip-rdna3"
Get-Content "$ENG\BUILD.json" | Select-String 'hipblaslt_version','archs','rocm'
```

Let `<VER>` be that integer (`100500` in the expected case). The engine
executable is `$ENG\strata.exe`; the package table folder is `$ENG\tuning\`
(create it if absent). If the install is elsewhere, use its `engine-hip-rdna3`
folder; the PC record's install was `%LOCALAPPDATA%\Programs\SyncStrata`.

---

## 3. Step 1 — Build the tuner on the PC

Use the same build tree and the same ROCm venv the engine was built with (the PC
record used `K:\Strata\.rocm-win`, engine build 0.1.52 / gfx1101-only). In a
"x64 Native Tools" shell where that ROCm's `bin` is on `PATH`:

```bat
cmake --build K:\Strata\build-hip-win --target tune_hipblaslt
```

(PowerShell equivalent: `cmake --build K:\Strata\build-hip-win --target tune_hipblaslt`.)
Expected output: `tune_hipblaslt.exe` in the build tree root. If CMake says the
target does not exist, configure with `-DSTRATA_ENABLE_HIP=ON` and
`-DSTRATA_HIPBLASLT_AVAILABLE` resolving to true (the same configure that built
`strata.exe`), then retry.

Run it once with `--help`; it prints the defaults. Do **not** use the default
6-shape set for the real table — it does not cover the prompt GEMM shapes the
engine actually calls. Use the 32-shape list from the shipped gfx1100 100500
table (the same recipe as `docs/AMD_HIP.md:609-612`).

---

## 4. Step 2 — Run the tuner (32 shapes, T = 4096 / 8192)

Git Bash / WSL-style (as in the docs):

```sh
cd /k/Strata            # repo root that holds tools/hip/
CASES=$(awk 'NR>2 {printf " --case %s,%s,%s,%s,%s", $1, $5, $2, $3, $4}' \
        tools/hip/gfx1100-hipblaslt-100500.txt)
./build-hip-win/tune_hipblaslt.exe $CASES \
  --tuning-out gfx1101-hipblaslt-<VER>.txt
```

PowerShell (same cases, no shell word-splitting surprises):

```powershell
Set-Location K:\Strata
$a = @()
Get-Content .\tools\hip\gfx1100-hipblaslt-100500.txt |
  Where-Object { $_.Trim() -ne '' -and -not $_.TrimStart().StartsWith('#') } |
  Select-Object -Skip 1 |
  ForEach-Object {
    $f = -split $_
    $a += @('--case', "$($f[0]),$($f[4]),$($f[1]),$($f[2]),$($f[3])")
  }
& .\build-hip-win\tune_hipblaslt.exe @a --tuning-out gfx1101-hipblaslt-<VER>.txt
```

Notes:

- The mapping is `--case dtype,T,N,K,ldy` = `$1,$5,$2,$3,$4` (the file's columns
  are `dtype N K ldy T solution`). The solution id is **not** reused; the tuner
  times candidates again for gfx1101.
- It can take several minutes (32 shapes × 2 warmups × 3 reps × up to 16 algos).
  Start with a heavy shape if you want the clocks ramped (docs/AMD_HIP.md:651).
- The first line of stdout must say `meta device_arch=gfx1101
  hipblaslt_version=<VER> ...`. If `device_arch` is not `gfx1101`, the GPU is not
  the one you think it is.
- Check the second line of the output file:
  `STRATA_HIPBLASLT_TUNING_V1 gfx1101 <VER>`.
- Do not edit solution ids by hand. Rows that had no acceptable candidate are
  omitted by the tuner; that is expected (the engine falls back to plain hipBLAS
  for those shapes).

If `<VER>` from Step 0 is not `100500`, the output file name and the header must
both use that number. Renaming the file without regenerating would work only if
the header also matches; the engine refuses a mismatch.

---

## 5. Step 3 — Place and enable the table

Two equivalent routes; pick one and keep the A/B arms symmetric.

**Route A (recommended for the A/B): keep the table outside the package and
point the engine at it.**

```powershell
$TBL = "K:\sync-strata\hipblaslt\gfx1101-hipblaslt-<VER>.txt"
New-Item -ItemType Directory -Force (Split-Path $TBL) | Out-Null
Copy-Item .\gfx1101-hipblaslt-<VER>.txt $TBL
```

ON arm: add to the launch line

```
--env STRATA_HIPBLASLT_TUNING=K:\sync-strata\hipblaslt\gfx1101-hipblaslt-<VER>.txt
```

OFF arm: omit that `--env` (or add `--env STRATA_HIPBLASLT_TABLE=off` for an
explicit off). Because the table is not in `$ENG\tuning\`, omitting the pointer is
a clean off.

**Route B (packaged route):** copy the file to
`$ENG\tuning\gfx1101-hipblaslt-<VER>.txt`. The engine's `own_tuning_dir()` lookup
will find it. In this route the OFF arm **must** set
`--env STRATA_HIPBLASLT_TABLE=off`, for two reasons: the engine falls back to the
package table whenever `STRATA_HIPBLASLT_TUNING` is unset, and the start-side
resolver's `auto` policy does not cover gfx1101 (`AUTO_ARCHS=("gfx1151",)`), so
"auto" would log "not used by default" while the engine still finds the file.
`STRATA_HIPBLASLT_TABLE=on` makes the resolver set the pointer explicitly and is
the clean ON switch for this route.

Confirm in the engine log:

```
prefill gemm: hipBLASLt tuning enabled (<N> rows, gfx1101, version <VER>)
```

and, with `STRATA_HIPBLASLT_VERBOSE=1`, that there is no
`prefill gemm: Lt fallback; ...` for the shapes you care about. A wrong arch or
version prints one error line and continues on plain hipBLAS — it never changes
answers, it only loses the speed.

---

## 6. Step 4 — A/B protocol

Keep everything else at the PC's current best: Sync-M, 64K, `q4_0`, R7,
`STRATA_HIP_ARENA=coherent`, `--preset speed` (R4) **only if that is the current
baseline**, same engine build, fresh engine per run. One variable only: the
table pointer.

Why the table can matter: it selects hipBLASLt solutions for the **prompt**
dense GEMMs. In the Sync decode window the dense projections are GEMV, so expect
little or no decode change; the target is **prompt tok/s / TTFT**. Measure both
so a decode regression is visible.

### 6.1 Fixed 3-prompt set (the PC record's labels)

Run these three greedy (`temperature=0`, `max_tokens=256`) in both arms. If the
exact text previously used for `JP_explain` / `EN_code` / `JP_math` is still at
hand, reuse it; otherwise use these fixed strings and keep them identical across
all runs:

| Label | Prompt |
|---|---|
| `JP_explain` | `日本の首都はどこですか？また、その都市の特徴を3つ簡潔に挙げてください。` |
| `EN_code` | `Write a short Python function that returns the nth Fibonacci number. Explain what it does in one sentence.` |
| `JP_math` | `17 × 23 を計算し、計算の過程を簡単に示してください。` |

Record per arm: warmup tok/s, per-prompt tok/s, 3-prompt total, token counts, and
the **greedy answers/token ids**. Numerically the table changes GEMM rounding, so
answers can differ in the last digits; a changed answer is the signal to treat the
table as not acceptable for this machine, regardless of speed.

### 6.2 Prompt-speed probe (the real target)

Use a long prompt (≈4K tokens; repeat a paragraph of the model card or a local
text to 4K) with `max_tokens=16`, and measure prompt tok/s / time-to-first-token.
Repeat 3 times per arm, interleaved (ON/OFF/ON/OFF/ON/OFF), fresh engine per
arm. A table that helps prompts will show it here; the 3-prompt decode set should
stay within noise.

### 6.3 Keep / drop rule

- Keep the table iff the prompt probe is faster in at least 2 of 3 interleaved
  pairs and the 3-prompt answers/token ids are acceptable (ideally identical;
  if not, record the difference and decide explicitly — this is a personal-use
  fork, but "answers changed on this machine" is the failure condition).
- If decode drops, or prompts do not improve, drop it. This is a prompt-only
  optimisation; do not trade decode for a prompt gain unless the prompt win is
  clearly larger.

---

## 7. Rollback

- Route A: remove the `--env STRATA_HIPBLASLT_TUNING=...` line. Nothing else
  changes; the engine prints no tuning line and uses plain hipBLAS.
- Route B: delete `$ENG\tuning\gfx1101-hipblaslt-<VER>.txt` and/or launch with
  `--env STRATA_HIPBLASLT_TABLE=off`.
- A version/arch mismatch is already a safe fallback: the engine logs the error
  and uses plain hipBLAS. It never applies a wrong table's solution ids without
  the per-solution availability check (`gemm.cu:330-360`).
- No model, pack, or launcher default is changed by this kit. The only persistent
  change is the file under `K:\sync-strata\hipblaslt\` (Route A) or
  `$ENG\tuning\` (Route B).

---

## 8. What to expect (honest bounds)

- **Prompt:** the reason to do this. Measured elsewhere: gfx1100 100500 table
  took a 131K prompt from 926 to 1,687 tok/s; gfx1201 100500 +3.9% on 4.2K
  prompts; gfx1151 much larger. gfx1101 is not measured anywhere; expect
  something between "noise" and the gfx1100 result, not a guarantee.
- **Decode:** near zero or slightly negative. On the R9700 a table cost ~2%
  decode with ~1% prompt (`docs/AMD_HIP.md:630` and `hipblaslt_tuning.py:34-36`).
  The Sync decode window's dense work is GEMV, so the table should not touch it.
- **Answers:** the table changes GEMM rounding. On the R9700 a 1.2.0 table had
  first-token KL 0.0157 mean over 24 prompts, top-1 the same 24/24
  (`docs/AMD_HIP.md:652-654`). Treat any answer change as a decision point.
- **Memory:** a table is a few KiB. No VRAM/RAM cost.

---

## 9. Checklist

- [ ] `BUILD.json` `hipblaslt_version` read; `<VER>` fixed.
- [ ] `tune_hipblaslt` built with the same ROCm the engine loads.
- [ ] Tuner meta says `device_arch=gfx1101`.
- [ ] File's second line says `STRATA_HIPBLASLT_TUNING_V1 gfx1101 <VER>`.
- [ ] Engine log says `hipBLASLt tuning enabled (... gfx1101, version <VER>)`.
- [ ] 3-prompt A/B: answers acceptable, decode not worse than noise.
- [ ] 4K prompt probe: faster in ≥2/3 interleaved pairs.
- [ ] Rollback tried once (`STRATA_HIPBLASLT_TABLE=off` / pointer removed).
- [ ] Numbers and exact ROCm/engine build written into the PC record
  (`app/PROGRESS.md` / `app/SUMMARY.md` — this VM must not edit those files).
