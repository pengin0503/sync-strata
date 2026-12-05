# RX 7800 XT (`gfx1101`) 広範囲追加監査＆設計書 v3（未監査GPUカーネル・VRAM/起動・上流逆移植・コンパイラ/ランチャー）

- **作成日**: 2026-12-05
- **関連設計書**: `docs/research/rx7800xt-deep-opt-design-v2.md`（v2の補完・拡張版）
- **監査対象**: `pengin0503/Strata`（`sync-engine-gfx1101`, `rx7800xt-opt`, `main`）および `pengin0503/sync-strata`（`rx7800xt-opt`）
- **対象環境**: Windows 11 / Ryzen 7 9700X (8C/16T Zen 5 AVX-512) / 32 GB DDR5-5600 / Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM, WDDM予算 15408 MiB, ROCm `10.2.0a20260930`, Ninja + Clang HIP + `lld-link`) / Sync-M 64K `k8v4`

---

## 1. 未監査GPUカーネル群の発見（すべて `sync-engine-gfx1101`）

### 1-A. バグ級・極小パッチで即効性が高いもの（ビット同一・ΔKLD = 0）

| ID | 対象 (`file:line`) | 根本原因 | 改善策 | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **U1** | `src/kernels/cuda/kv_q8.cu:186, 198` (`kv_append_q8_step/_steps`) | `k8v4` は K のみ書くため `v_q=k_q, vcur=kcur` を渡すが、`kv_q4.cu:200` のような `planes` 判定がなく常に `grid.z=2` で起動し、**全QSA層でKの量子化とVRAM/Host書込を2倍実行＋同一アドレス同時書込**している | `kv_q4.cu:200` 同等の 1-plane 判定を追加 | Decode/R0: KV append・Host mirror 書込半減 | 極低 |
| **U2** | `src/kernels/cuda/quantize_act.cu:78-118, 357-361` | 全48層/窓（`verify.cpp:2468`, `mtp.cpp:1177`）で呼ばれるが、`#if defined(__HIPCC__)` で 1-thread/block 固定（`n_tok=4..8` で **3〜5ブロック＝60 CU中5〜8%稼働**＋stride-32非コアレッシング）。`#else` の warp-per-block（89-116行）は純Wave32互換 | `#if defined(STRATA_HIP_GFX906)` のみ旧実装に残し、`gfx1101` で warp-per-block（80〜160ブロック＋完全コアレッシング）を解放 | Decode/R0: 48層/窓の累積で小〜中改善 | 極低 |
| **U3** | `src/kernels/cuda/qsa_select.cu:1223-1237, 2133-2152` | 1232行が `gfx12` と `"gfx1100"` のみ許可しており、`"gfx1101"` が `arch=0` で弾かれるため `STRATA_SCORES_THREAD=1` が一切動かない | 1232行へ `"gfx1101"` を追加 | 64K Prefill: QSAスコアラー **3.6〜4.4x 短縮** | 極低 |
| **U4** | `src/kernels/cuda/qsa_select.cu:2073-2118` / `verify_kernels.cu:794-803` | 64K Decode QSAスコアラーのビット同一高速版 `STRATA_SCORES_HALVE=1` / `STRATA_QSA_ROWS=1`、およびPCIeオフロードの除算排除＋4-outstanding `uint4` 版 `STRATA_QL_FETCH2=1` が opt-in のまま | 環境変数 A/B テスト→勝ったものを `arch_defaults.cpp` へ昇格 | Decode/R0: 小〜中改善（コード変更ゼロ） | 極低 |

### 1-B. 中規模GPUカーネル改修（ビット同一、一部WDDM実測要）

| ID | 対象 (`file:line`) | 根本原因 | 改善策 | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **U5** | `src/kernels/cuda/verify_kernels.cu:880-1081` (`argmax_rows_kernel`, `row_top_prob_split_kernel`) | `#if !defined(__HIPCC__)` で Wave32 の `gfx1101` も除外され、248,320語彙の greedy argmax と `row_top_prob` が **1 CU/token** で実行されている | `!defined(STRATA_HIP_GFX906)` 化＋HIP上での `__threadfence()` + `volatile` 完了同期の検証 | Decode/R0: verify末尾＋MTP各ステップ短縮 | 低〜中 |
| **U6** | `src/kernels/cuda/verify_kernels.cu:47-83, 240-274, 295-391` (GDN 36層/窓) | ① `gdn_conv_l2_multi`（66行）の `w[c*4+0..3]` がスカラー4回ロード ② `gdn_step_commit_body`（256-271行）が1 tokenごとに `__syncthreads()` 3回 ③ `gdn_step_norm_multi`（295行）が `grid=48`・`launch_bounds(512)` 第2引数なし | ① `float4` ロード化 ② `sk[2][S]` ダブルバッファで `__syncthreads()` を2回/tokenへ削減 ③ `launch_bounds` 調整（※375行の `rg!=0` 空シャッフルは丸め差防止のため維持） | Decode/R0: 36層/窓の累積で小改善 | 低〜中 |
| **U7** | `src/kernels/cuda/qsa_select.cu:2409-2662` / `kv_stream.cu:168-178` | 64K Decode で `block_topk_reg_kernel` が1〜8 CUのみ稼働（マルチCTA版 `qsa_block_topk_split` が HIP除外）。`kv_stream.cu` のホスト読込が 1-outstanding `uint4` | `qsa_block_topk_split` の HIP 解放（6 launchのWDDMコストとの損益分岐を64Kで実測）、`kv_stream.cu` の4-wayプリフェッチ | 64K Decode: 小〜中改善 | 中 |

---

## 2. VRAM回収（Zero-Spillでスロット増）＆ 起動時間（32〜34秒）短縮

Sync-M エキスパート1スロット ≒ 約1.35 MiB 換算。

### 2-A. VRAM回収候補
1. **死蔵バッファ回収（ビット同一・極低リスク、計 ~24–25 MiB ≒ +18スロット）**:
   - `src/core/session.cpp:60, 95, 181-187`: `gdn_buffers_bytes()` の1層分 `state`/`conv_state` が `session_init` の全36層確保で常に上書き死蔵（**3.12 MiB**）。
   - `src/core/layer.cpp:1015-1028, 1264-1267`: `g_fast_attn=true && dump==nullptr` で死蔵している `k_scratch`/`v_scratch`/`attn16` 未確保化（**4.5〜6 MiB**）。
   - `src/core/layer.cpp:787, 889-891, 942-951`: `native_rope_enabled()` 時の 64K RoPE `cos_tab`/`sin_tab` スキップ（**16 MiB**）。
2. **HIPグラフ遅延キャプチャ化（`verify.cpp:5405-5410`, `graph.cpp:47-73`）**:
   - 起動時一括常駐を `T=1, max_t_, commit` に絞り、中間 `T` / `sl=1` は遅延キャプチャ＋LRU破棄 → **+30〜80 MiB（+20〜60スロット）＋起動 -5〜12秒**。
3. **WDDM精密サイジング逆移植（`main` `6e45f7fbd` + `53f59c064`）**:
   - `kWddmLateAllocMib: 384→192`・実測ログ出力により、空き320〜350 MiBの安全下限を維持しつつ **+150〜250 MiB（+110〜180スロット）** 回収。
4. **`--prefill-head-alias` グラフ再生成対応逆移植（`main` `#5188`: `d4c732f6a` + `ab3e8add7` + `a2ab3965e`）**:
   - プロンプト作業領域とヘッドVRAMを共有可能にし **+150〜300 MiB（+110〜220スロット）**（serve+MTP+native_head条件）。
5. **`mtp-rt/draft_vocab.bin` 日英特化トリミング（最大級の無劣化VRAM＋速度同時改善）**:
   - 現行 `draft_vocab.bin` は **106,299語（ハングル・全漢字55,328語含む）** で **VRAM 153 MiB消費**＋毎窓全行GEMV（`下書き 2.9〜3.3 ms`）。`Strata/tools/draft_vocab.py` で日英特化 ~50K〜60K語へ削減すれば **VRAM 65〜80 MiB回収（+45〜55スロット）＋Decode +2〜5%（ΔKLD = 0）**。

### 2-B. 起動時間（32〜34秒 → 目標 15〜22秒）短縮候補
- **`verify.cpp:5392-5425`, `session.cpp:232-265`**: 遅延グラフキャプチャ＋`session_capture` の96回ストリーム作成/破棄を1本再利用（**-5〜12秒**）。
- **`pinned.cu:333-340, 896-925`**: 全エキスパートへのスカラ1B単位 `fnv1a64` チェックサムをオプトイン化＋`pad==nullptr` 時の直接 `fread`（**-2〜5秒**）。
- **`weights.cpp:257-509`**: 密ウェイト読込のダブルバッファ＋`cudaMemcpyAsync`（32〜64 MiBチャンク）（**-1.5〜3.5秒**）。
- **`hip_arena.cu:474-586`**: `STRATA_HIP_ARENA` 強制指定時にも全3モードをフル計測して捨てる非対称バグ（`529, 543`行）を修正しプローブをスキップ（**-0.5〜2.5秒**）。
- **`pinned.cu:639, 727, 882`**: パイプライン登録の off-by-one 待機バグ（`ready <= L + 1` → `< L + 1`）修正（**-0.3〜1.0秒**）。

---

## 3. クロスブランチ・上流からの逆移植優先リスト

| 出典・コミット | 内容 | 想定効果 | 優先度 |
| :--- | :--- | :--- | :--- |
| `rx7800xt-opt` **`611b09175`** | **`STRATA_L2_PF=1` HIP 移植**（CPUエキスパート待機中に次層密ウェイトを RX 7800 XT の **64 MB Infinity Cache** へ非同期プリフェッチ） | **+1〜4% tok/s（ビット同一・既定OFF）** | **最優先** |
| `main` / `rx7800xt-opt` **`6e45f7fbd`** + **`53f59c064`** | Windows WDDM エキスパートキャッシュ精密サイジング＋後続確保実測ログ | **+110〜180スロット**（Zero-Spill安定化） | **最優先** |
| `rx7800xt-opt` **`b6ae8a883`** | ① Windows HIP `need_ranges.size() > 512` ガード（WDDMハンドル枯渇防止）② `STRATA_QSA_PREFILL_FUSE_GFX11=1` ③ GDN Prefill split/fuse & WMMA v2 | ①クラッシュ根絶 ②③ **64K Prefill +15〜30%** | **高** |
| `main` / `rx7800xt-opt` **`5bafbe3bc`** (`#7075/#6552`) | CPU 4-row dot kernels を `T >= 2` で既定ON | Decode `T>=2` **+2〜5% tok/s** | **高** |
| `main` / `rx7800xt-opt` **`#5188`** (`d4c732f6a` 等) | `--prefill-head-alias` 復帰時グラフ再生成対応 | **+110〜220スロット** | 中 |
| `main` / `rx7800xt-opt` **`737729c1c`** (`#5560`) & **`d6e238978`** | `STRATA_HC_REQ8`＋`STRATA_HC_PERSIST` 競合修正 & HIP `GR_FUSED` 1-token修正 | `STRATA_HC_REQ8=1` 安全利用の前提 | 中 |

---

## 4. コンパイラ・ROCm 10.2 ランタイム・`hipBLASLt`・ランチャー

### 4-A. ビルド／コンパイラフラグ（`CMakeLists.txt` / `cmake/hip_backend.cmake`）
- **Host C++ `-flto=thin`（`lld-link` 連携、`COMPILE_LANGUAGE:CXX` 限定）**: HIPデバイス側はLTO非対応のためホストC++（`strata_engine`, `strata_kernels_cpu`, `strata`）のみ付与 → **ビット同一、CPU側 +1〜3%**。
- **HIP `native_*.cu` への選択的 FP フラグ**: `CMakeLists.txt:622-627` で `elementwise.cu` / `quantize_act.cu`（`-ffp-contract=off` 必須）を除外したまま、CUDA側で `--use_fast_math` が付いている `native_*.cu` へ `-fno-math-errno -fno-trapping-math`（**ビット同一**）を付与。`-freciprocal-math` / `-fdenormal-fp-math-f32=preserve-sign` は **KLゲート付き**で実験。
- **AMDGPU ループ展開 `-mllvm -amdgpu-unroll-threshold=400..600`**: ホットカーネル単体で検証（**ビット同一**、VGPR増によるOccupancy逆行に注意）。
- **不採用確認済み**: `-mllvm -amdgpu-early-inline-all=true`（Clang 18+ でビルド時メモリ8倍増の既知問題・廃止方向）、`-fno-gpu-rdc`（既に既定）。
- **`tools/hip/build_windows.bat:75`**: `-DSTRATA_PORTABLE=ON` 固定を環境変数オーバーライド可能にして Zen 5 native（+6.4%）を再現可能に。

### 4-B. `hipBLASLt` テーブル・ランチャー接続
- **`STRATA_HIPBLASLT_TABLE=on` の自動接続漏れ修正**: `strata_control/hipblaslt_tuning.py:36` が `AUTO_ARCHS = ("gfx1151",)` 固定で `sync_launch.py` も未設定のため、Windows HIP起動時に `STRATA_HIPBLASLT_TABLE=on` を `setdefault` する。
- **`hipblaslt_tuning.hpp` へ `default` 番兵＋小 `T` バケット（`T=64..2048`）追加**: 現状 `T=4096, 8192` のみで短〜中プロンプトに大タイル解が誤適用されている → **短〜中プロンプト Prefill/TTFT +5〜20%**（KLゲート）。
- **未チューニング2シェイプ（`bf16 N=1 K=2560`）**: `tune_hipblaslt.cpp:329-338` へ `matmulIsAlgoSupported` 事前チェック＋Windows SEH保護を追加しクラッシュ根絶。

### 4-C. ランチャー・Windows ROCm ランタイム環境変数（即時A/B可能・すべてビット同一）
- **`GPU_MAX_HW_QUEUES=1`**: `sync_launch.py` / `engine-template.json` に未設定。単一ストリーム最適と実証済みのWindows HIP環境で余剰HWキュー削減（0〜+1.5%・ジッタ低減）。
- **`HIP_FORCE_DEV_KERNARG=1`**: カーネル引数デバイスメモリ配置（2–3 µs/launch短縮、ROCm 10.2での既定値確認を兼ねて `=0` vs `=1` A/B）。
- **`--mtp-q4`**: `mtp.cpp:232, 241-259` のQ4_0 draft head（**ΔKLD = 0**, Decode +1〜3%）。
- **`sync_launch.py:473-474`**: Windows HIPの初回 `--pcie-frac` を `0.4` → `0.55` 付近へ見直し＋`engine-template.json:57, 82` の残留誤値（`STRATA_QL_DMA_GPUFLAG=1`, `STRATA_PARTIAL_PIN_GIB=23`）整理。
- **Windows対象外（設定不要）**: `AMD_DIRECT_DISPATCH=1`（Linux専用）, `HSA_ENABLE_SDMA`（Linux ROCr向け）, `HIP_HIDDEN_FREE_MEM`。
