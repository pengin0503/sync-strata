# RX 7800 XT (`gfx1101`) + Ryzen 7 9700X 深掘り最適化調査＆設計書 v2

- **作成日**: 2026-12-05
- **監査対象**: `pengin0503/Strata`（ブランチ `sync-engine-gfx1101`、tip `d1c309c`）および `pengin0503/sync-strata`（`rx7800xt-opt`）
- **対象環境**: Windows 11 / AMD Ryzen 7 9700X (8C/16T, Zen 5 AVX-512) / 32 GB DDR5-5600 / AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, Wave32, 60 CU / 30 WGP, 64 KiB LDS/WGP, 1024 VGPR/SIMD32, 64 MB Infinity Cache, 16 GB VRAM)
- **ベースライン**: Sync-M / 64K / KV `k8v4` / `STRATA_DEFAULTS=027`（9スイッチ既定・Zen 5ネイティブ・13.42 GiB partial-pin・0% SSD spill）
  - R7: **45.58 tok/s** / R0: **33.26 tok/s**
  - 1窓内訳目安: CPU側 ~14 ms / GPU `post` ~13.4 ms / PCIe・host待ち ~4 ms / 下書き ~2.9 ms / ほか ~5.5 ms（採択率 54.1%, 1.69 tok/窓）
- **不変条件**:
  - すべての新規実装スイッチは **既定 OFF**
  - Windows HIP pinned上限 **14.50 GiB** 厳守・**Zero-Spill（0 B SSD I/O）** 厳守・`GPU_MAX_HW_QUEUES=1` 維持
  - 品質ゲート: Exact系は **ビット同一（ΔKLD = 0）**、非Exact系は **`ΔKLD ≤ 0.004`**（上限 `0.006`）

---

## 0. 既知の除外項目・新たに確認された罠（再検証不要）

- **実測除外済み（`SUMMARY.md` §8）**: `SH_STREAM`, `SIDE_MIXER`, `WDDM_BUDGET=0`, `GR_NORM_FAST`, `EXP_MODE=8`, `NO_MMVQ_ROWS2`, `FUSE_WAIT`, `QFUSE_HC`, `FUSE_CONVAB`, `QFUSE`, `Q6_PACKED`, `EXPDEC`, `Q8_PACKED`, 旧`QL_TQMIX_SMEM`, `-mprefer-vector-width=512`, Host PGO, `STRATA_HOST_CORE=last/sibling`, `POOL_SPIN_US=2000/5000`, `QL_PCIE_LAYER=1`, `QL_POOL_ONEPHASE=1/0`, `QL_FUSED_QUANT=1`, `QL_ASYNC_COMMIT=1/0`, `QL_PERSIST_READERS=1/0`, `DMA_BATCH=4`, `--spec-min-p 0.35/0.65`, `--mtp-max-t 6`。
- **今回のコード監査で判明した罠（採用不可・不発）**:
  - **既存 `.cu` への単純な `-mwavefrontsize64` 適用**: `iq_kernels.cu` (991箇所), `fused_gr.cu` (259), `native_mmvq.cu` (158), `qsa_decode_attn.cu` (48) が `lane = t & 31` / `0xffffffff` のWave32前提のため破綻する。Wave64 Dual-Issue を試す場合は独立カーネル化が必要。
  - **`STRATA_HCD_EXACT=1`**: `src/prefill/gemm.cu:918` が hipBLASLt 解 `1176`/`1177`（`gfx1151` 用）を要求するが、`tools/hip/gfx1101-hipblaslt-100500.txt:8-9` は **`2865`** を返すため `gfx1101` では必ずフォールバック不発となり、`hc_pad()` の無駄なパディングだけが走る。HC down は `STRATA_PF_HCDOWN=1` を使うこと。
  - **`STRATA_MTP_CATCHUP_ALL=1`** (`src/core/mtp.cpp:71-77`): 棄却行のK/Vまで追従するため逆効果。既定 `0` 維持。
  - **`STRATA_PF_FUSED=1` (`moe_fused_iq.cu`)**: Sync-M の `R1Q2`/`bih3` 層には非発火（標準 IQ/K-quant モデル専用）。
  - **`STRATA_PREFILL_CPU_SHARE=auto`**: `T < 3072` のみ対象のため、64K Prefill の主チャンク（4096〜8192）にはほぼ効かない（短文 `<3K` 専用）。
  - **`STRATA_QL_DYN_TIER_GIB`**: `VirtualAlloc` で pinned 登録されないため PCIe オフロード不可。32 GB RAM に全量収まる現状では OFF 維持が最適。

---

## 1. 柱A：GPUカーネル最適化（Decode + 64K Prefill）

| ID | 対象 (`file:line`) | 根本原因 | 設計・改善策 | 数値整合 | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G1** | `src/kernels/cuda/qsa_decode_attn.cu:138-139, 178-202, 354-355, 558-559` | `LANE_CELL` が `float a[HPT][32]`（**96 VGPR**）を確保し総計135〜150+ VGPRでRDNA3占有率半減。`sq[G][HD]` (`HD=256`)・`sp[G][CHUNK]` (`CHUNK=64`) が32バンク衝突 | ループ順を5bit反転 `l = __brev(idx) >> 27` にし、深さ5のキャリースタック `float tree[HPT][5]`（15 VGPR）で **-81 VGPR**。`sq[G][HD+4]`, `sp[G][CHUNK+1]` でバンク衝突ゼロ化（`STRATA_ATTN_LANECELL_LOWREG=1`, `STRATA_ATTN_LDS_PAD=1`） | **ビット同一 (ΔKLD=0)** | Decode Attention占有率倍増 | 低 |
| **G2** | `src/kernels/cuda/iq_kernels.cu:2762-2886, 8855-8880` | `native_gu/down_tqmix_kernel` が39分岐の巨大 `switch` をインライン展開し、L0 I$ (32 KiB) 圧迫＋最大VGPR腕に引きずられてOccupancy低下。`__launch_bounds__(256)` に第2引数なし。`bih3` で `rch=1` 固定 | `<bool STAGED, bool R1Q2, bool BIH3>` へテンプレート分離＋`__launch_bounds__(256, 2)` 指定。`rch` を `tq_smem` から分離して `bih3` でも償却可能に | **ビット同一 (ΔKLD=0)** | Decode MoE +3〜8% | 低 |
| **G3** | `src/kernels/cuda/iq_kernels.cu:696-735, 2620-2631, 5733-5743` | `tq_states4` が16bit/8bitスカラーロード乱発。`row_dot_multi_r1` / `tq_bih3_mmvq_kernel` が `q8[0..3]` を4本の32bitロードで取得 | `CB = 4*K`（4B倍数）を活かした32bitロード統合＋HIP向け `aligned(4)` 128bit (`global_load_b128`) ロード化 | **ビット同一 (ΔKLD=0)** | Decode MoE/Dense +2〜5% | 低 |
| **G4** | `src/kernels/cuda/iq_kernels.cu:3016-3028, 3078-3095, 3159-3171` | `native_gut/gdn_tqmix_kernel` の `red[256][8]` / `red[256][4]` で8-way/4-way LDSバンク衝突。`n=3..4` Verify時に重みロード・`tq_bih3p` が2回重複実行 | `red[256][9]` / `red[256][5]` パディング＋`n<=4` の重み1パス化 | GUT/GDNに対しビット同一（有効化時はKL確認） | Verify `T=3..4` MoE +10〜20% | 低〜中 |
| **G5** | `src/kernels/cuda/qsa_prompt_attn.cu:1918-1934, 2049-2073, 2171-2199, 2323-2326` | `k8v4` WMMA (`PA_KL=16`) が170〜190+ VGPR到達。`SmemW4` 22.2 KiB（2 block/WGP上限）＋`S.v` の `ds_load_i8` 128回/chunk。`vq4` 経路で `STRATA_PA_FAST=1` (`SPLIT=false`) がハードコード無視 | (a) `ah/al` 再利用 (-16 VGPR) + `S.v` 先書出 (-16 VGPR) (b) `S.v` 4bit転置格納 (`10.2->4.6 KiB`, `SmemW4` 16.6 KiBで **3 block/WGP = Occupancy +50%**, `ds_load_b64` 化) + `S.part` ストライド `WCH+17` (c) `launch_wmma` で `vq4` にも `STRATA_PA_FAST=1` 解禁 | (a)(b) **ビット同一** / (c) **KLゲート必須** | 64K Prefill Attention: (a)(b) +15〜25%, (c) +30〜50% | 低〜中 |
| **G6** | `src/kernels/cuda/fused_gr.cu:37-41, 449-453, 1005-1030, 1307-1310, 1558` | `gfx1101` で `gr_up_fast` / `gr_up_wide` が無効（`LR=320` 第2チャンクで75%レーン遊休）。`gr_down_staged` が `cp.async` なしなのに2x LDS消費（`T=4` で40 KiB = 1 block/WGP）。41 block が30 WGPで深刻なTail（`down_tg` HIP無効） | `xor8` 幅 `64->32` 修正のうえ `gr_up_fast`（`up` のみ）解禁、`gr_up_wide` / `down_tg` の `gfx1101` 解禁、`gr_down` シングルバッファ化 | **ビット同一 (ΔKLD=0)** | Decode HC層 -15〜30% | 低〜中 |
| **G7** | `src/kernels/cuda/native_mmvq.cu:363-368` / `native_bf16.cu:47-265` | `load_int_b2` がHIPでも16bit×2分割ロード（`gfx1101` は2B整列 `global_load_b32` 可）。`native_bf16` に `__launch_bounds__` 欠如・不要な初期 `__syncthreads()`・32bit狭幅ロード・奇数Waveブロック長 | `load_int_b2` のHIP 32bit化、`native_bf16` の `__launch_bounds__`・初期同期削除・`uint4`/`float4` ベクトル化・64倍数ブロック長 | **ビット同一 (ΔKLD=0)** | Dense/BF16射影 +15〜30%（カーネル単体） | 極低〜低 |
| **G8** | `cmake/hip_backend.cmake` | ビルド時のVGPR/LDS/Spill可視化手段なし | `-DSTRATA_HIP_RESOURCE_REPORT=ON`（`-Rpass-analysis=kernel-resource-usage`）を追加し、128 VGPR超ホットカーネルを定量特定 | ビルド診断のみ | チューニング精度向上 | 極低 |

---

## 2. 柱B：CPUエキスパート・スレッドプール・VRAM 6,300スロット・PCIe（すべて ΔKLD = 0）

R0（33.26 tok/s）および R7（45.58 tok/s）の両方で**品質劣化ゼロ**のまま CPU ~14 ms・PCIe ~4 ms を直接削る設計です。

### B-1. コード変更ゼロで即A/Bできる既存未検証ノブ
- **CPU展開・量子化削減**: `STRATA_QL_UNPACK_ONCE=1` (`tq_cpu.cpp:331`), `STRATA_QL_ACTQ_CPU_ROWS=1` (`expert_source.cpp:7780`), `STRATA_QL_CPU_NTFOLD=1` (`tq_avx512.cpp:426`, ビット同一) vs `STRATA_TQ_BIH3_LANES=1` (`tq_cpu.cpp:450`, 加算順のみ変更 ΔKLD=0)
- **Mixed-K PCIe/スワップ解禁**: `STRATA_QL_PCIE_MIXED=1` (`expert_source.cpp:7009, 7544`), `STRATA_QL_SWAP_MIXED=1` (`generate.cpp:749, 850`), `STRATA_PCIE_MIN1=1` (`expert_source.cpp:7551`)
- **PCIe自動バランス永続化・高速収束**: `STRATA_QL_PCIE_AUTO=1`, `STRATA_QL_PCIE_AUTO_STATE=<path>`, `STRATA_QL_PCIE_AUTO_FAST=6`, `STRATA_QL_PCIE_AUTO_FAST_EVERY=2`, `STRATA_QL_PCIE_AUTO_BAND=0.4` (`generate.cpp:84-125`)
- **Windows優先度安定化**: `STRATA_QL_PRIO_CPU=above`, `STRATA_QL_PRIO_GPU=high` (`expert_source.cpp:6777-6808`)

### B-2. 極小・高ROIコード改修（バグ級ボトルネック解消）
| ID | 対象 (`file:line`) | 根本原因 | 改善策 | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1** | `include/strata/kernels/cpu/pool.hpp:340`, `src/kernels/cpu/pool.cpp:1035, 1037, 1196` | `wstate_` (`atomic<int32_t>`×7 = 28B) が**単一64Bキャッシュラインに同居**し、毎タスクclaim時に7コアでMESI False Sharingストーム発生 | `struct alignas(64) WorkerState` へパディング（または非診断時のclaim毎書込を廃止） | -0.3〜0.8 ms/窓 | 極低 |
| **P2** | `src/kernels/cpu/pool.cpp:1197, 1348` | ホストが毎claim `QueryPerformanceCounter` を実行（500〜600回/窓）。`run_phase()` 末尾の冗長な `wait_parked("after a phase")` が `native_quant_h` やGPU通知をブロック | `1197` の毎claim `now_ms()` 削除＋`1348` の末尾 `wait_parked` 除去（冒頭 `before a phase` に一本化、`numa_n_==0` のWindowsで安全） | -0.3〜0.7 ms/窓 | 低 |
| **P3** | `src/kernels/cpu/pool.cpp:1228-1232, 1377-1379` | `g0 = R * j / T` の行分割が64B（16 float）境界に揃わず、`sb.ff` と pinned `h_ymiss_` でFalse Sharing | 分割境界を16行（64B）単位に丸め | -0.1〜0.3 ms/窓 | 極低 |
| **C1** | `src/kernels/cpu/tq_avx512.cpp:105, 198, 281, 382` | 行非依存の `sc.colscale[i]` をソフトウェアFP16デコーダで行ループ内から毎回変換 | `r` ループ前に `float col_f[kTqMaxN/128]` へ1回事前展開 | -0.3〜0.7 ms/窓 | 極低 |
| **C2** | `src/kernels/cpu/tq_avx512.cpp:134-139, 152-156, 188-213` | `KB==8` で0bit `VPSRLVD` が毎回実行、`reduce_halves` が重い `VPHADDD` 3段、`nt==1..2` の1行処理でZen 5 2×512-bitポートが埋まらない | `if constexpr (KB!=8)` 除去、`unpacklo/hi+add` 置換、`nt==1..2` 向け2行同時アンロール＋2行先 `_mm_prefetch` | -1.0〜2.0 ms/窓 | 中 |
| **M3** | `src/core/expert_source.cpp:7547` | `(nmiss * d.pcie_num) >> 8` が切り捨てのため小ミス層（2〜3ミス）でPCIe枠が0になりCPUへ偏る | 四捨五入 `((nmiss * d.pcie_num + 128) >> 8)` | CPU/PCIe偏り圧縮 | 極低 |
| **M4** | `src/core/expert_cache.cpp:272-277`, `src/program/generate.cpp:12859` | `rank_learned_profile()` が **`resident` を `heat` より先に評価**しているため、未使用のVRAM常駐エキスパートがホットな非VRAMエキスパートより上位に固定される。適応スワップの `gain` もバイト重みなし | `heat` 降順を第1キー（`resident` はタイブレーク）へ修正＋適応スワップ `gain` に `expert_bytes` 重み付与＋`--expert-profile-save` によるローカル日本語/コード向けプロファイル作成 | VRAMヒット率 +2〜5pt (-0.5〜1.5 ms/窓) | 低 |

---

## 3. 柱C：投機デコード・窓間オーバーヘッド（`2.9 ms + 5.5 ms`）＆ 64K Prefill

### C-1. 投機デコード・窓間（R0品質完全維持）
- **初回分解プローブ（計測のみ）**: `STRATA_DRAFT_TIMING=1` (`mtp.cpp:1586`) + `STRATA_COMMIT_TIMING=1` (`verify.cpp:4230`) + `STRATA_QL_HOSTSPLIT=1` (`verify.cpp:3740-3778`) + `STRATA_PREFILL_TIMING=1`
- **即A/B候補**:
  - `STRATA_ONE_TOKEN_COMMIT=1` (`verify.cpp:408-410, 4218-4221`): `T==1` 窓の commit グラフ投入を完全省略（**ビット同一**、-0.1〜0.3 ms/窓）。
  - `STRATA_SPEC_COST=1` (`generate.cpp:20764-20835`): 実測の窓幅別レイテンシから期待 tok/ms 最大化でMTP長を動的決定（**R0品質完全維持**、+2〜6%）。
  - `STRATA_MTP_HIP_PRIO=1` (`mtp.cpp:484-502`): `GPU_MAX_HW_QUEUES=1` 環境での単体確認（効果なければ即除外）。
  - `STRATA_MTP_FULL_HEAD=1` (`mtp.cpp:546-551`, 診断用): 採択率 54.1% が `draft_vocab.bin` の語彙落ち起因かを切り分け。
  - **DFlash2 (`--draft dflash2`)** (`dflash2.cpp:594-643`): 単一 `cudaGraphLaunch` で最大7トークン生成しWDDM往復を消滅。Sync-M用パックが用意できる場合に `STRATA_DF2_HEAD=native`（pruned head 213 MiB節約）でA/B。

### C-2. 64K Prefill（`gfx1101` 既定テーブル未登録の高速経路）
現在の `arch_defaults.cpp:90-110` の `gfx1101` テーブルは Decode 専用であり、Prefill 最適化がゼロです。以下の2段階で解禁します。

1. **Tier 1（ビット同一・ΔKLD = 0、最優先で `arch_defaults.cpp` 昇格候補）**:
   - `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2=1`, `STRATA_GDN_NOY=1` (`src/prefill/kernels.cu:2665-2830`) → 64K Prefill +3〜5%
   - `STRATA_TOPK_REG_MIN_BLOCKS=4096`, `STRATA_CVEC_FUSE=1` (`qsa_select.cu:2919`, `prefill.cpp:486`) → 16K〜28K帯のQSA Top-K 1/3〜1/4化
   - `STRATA_PREFILL_COPY_EVENT_EVERY=4`, `STRATA_PREFILL_COPY_WAIT_DEDUPE=1` (`prefill.cpp:3636-3655`) → WDDMコピー同期削減 +1〜3%
2. **Tier 2（長文限定・`ΔKLD ≤ 0.004` ゲート、`STRATA_PF_SWITCH_MIN_T=4096` で短文を完全保護）**:
   - `STRATA_QL_PA_WMMA_K8V4=1` (`qsa_prompt_attn.cu:2298-2343`): `k8v4` 専用WMMA Prompt Attention（64K最有力、まず単体で数値整合と安定性を確認）
   - `STRATA_PF_GEMM=1` + `STRATA_PF_PAD=1` + `STRATA_PF_SWITCH_MIN_T=4096` (`prefill.cpp:467-526`, `wmma_gemm.cu:684-711`) → 密投影 +10〜25%
   - `STRATA_HC_UPMIX=1`（初回 `STRATA_HC_UPMIX_CHECK=4` 確認）+ `STRATA_PF_HCDOWN=1` → HC読み出し融合 +3〜7%
   - `STRATA_GDN_CHUNKED=1` (`prefill/kernels.cu:1677-2010`) → Tier 1 の `GDN_HEAD+PP=2` との排他A/B比較

---

## 4. 統合実装ロードマップ（1本の統合PRブランチ構成）

- **Phase 0（計測のみ）**: 上記タイミングプローブ＋`STRATA_HIP_RESOURCE_REPORT=ON` によるVGPR/LDSダンプ取得。
- **Phase 1（コード変更なし環境変数A/B）**: B-1（CPU/PCIe未検証ノブ）＋C-1（`ONE_TOKEN_COMMIT`, `SPEC_COST`）＋C-2（Tier 1ビット同一Prefill → Tier 2 KLゲートPrefill）。勝ったものだけ `arch_defaults.cpp` の `gfx1101` テーブルへ昇格。
- **Phase 2（統合ブランチ `sync-opt/gfx1101-v2` 実装）**:
  - **Batch 1（ΔKLD=0・極小高ROI）**: `[P1]` `wstate_` 64Bアライン、`[P2]` 毎claim QPC削除＋末尾 `wait_parked` 除去、`[P3]` 64B境界分割、`[C1]` `colscale` ホイスト、`[M3]` PCIe四捨五入、`[M4]` `rank_learned_profile` `heat` 優先化、`[G1]` `qsa_decode_attn` -81 VGPR化＋LDSパディング、`[G8]` リソースレポート。
  - **Batch 2（本命カーネル改修）**: `[G2]` `tqmix` テンプレート分離＋`launch_bounds`、`[G3]` 32/128bitロード統合、`[G5]` `k8v4` WMMA軽量化＋4bit転置LDS、`[G6]` `fused_gr` `gr_up_fast`/`down_tg`、`[G7]` `native_mmvq`/`native_bf16`、`[C2]` `tq_avx512` `KB!=8`/非`VPHADDD`/2行アンロール。
