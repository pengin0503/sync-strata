# RX 7800 XT (`gfx1101`) + Ryzen 7 9700X 根本的アーキテクチャ改革設計書（v5）

- **作成日**: 2026-12-05
- **監査対象**: `pengin0503/Strata`（`sync-engine-gfx1101` @ `d1c309c`）
- **対象環境**: Windows 11 / Ryzen 7 9700X (8C/16T Zen 5 AVX-512, 32 GB DDR5-5600 ~60 GB/s) / Radeon RX 7800 XT (`gfx1101`, 60 CU, 624 GB/s GDDR6, 64 MB Infinity Cache, 16 GB VRAM / WDDM 15,408 MiB) / Sync-M (Qwen3.8-Flash-Next 125B MoE, 48層 = 36 GDN + 12 QSA, 64K `k8v4`)
- **目的**: 設定レベルの削減ではなく、**メモリ構造・キャッシュ置換・カーネル融合・CPUルーフライン・投機検証・ルーティング・Thinking制御のアルゴリズムそのものを抜本改革**する定量設計（SSD負荷 0 B 厳守）。

---

## 全体マップ（8大根本改革）

| 優先 | 領域 | 改革テーマ | 定量効果（速度 / メモリ / 精度 / SSD） | 難易度 |
| :---: | :--- | :--- | :--- | :---: |
| **1** | Thinking / 精度 | **エンジン内蔵 Thinking 自律収束**（Top-Kエントロピー＋n-gramサイクル検知＋スカラー `</think>` ステアリング） | ループ浪費 **-85〜95%**、`repetition_penalty=1.05` 撤廃で **ΔKLD = 0.000** | 低 |
| **2** | 精度＋速度 | **GPU内蔵・層別感度適応ルーティング**（エントロピー連動閾値＋累積質量上限＋再正規化） | **R0並み精度（ΔKLD < 0.001）で R5〜R7並み速度（+18〜28%）** | 低〜中 |
| **3** | VRAM / 速度 | **クロスレイヤー不均等 VRAM エキスパートキャッシュ**（Global Size-Class Slab + W-TinyLFU / ARC） | VRAM増 **0 MiB** でヒット率 **+5〜9 pt**、Decode **+3.5〜6.5 tok/s（49〜52 tok/s）** | 中〜高 |
| **4** | GPU融合 | **Decode 1窓 2,169起動 / 323〜353 MB往復の抜本融合（G1〜G3）** | 起動 **-623〜815回（-35%）**、VRAM往復 **-174〜210 MB（-55%）**、GPU post **-2.9〜4.5 ms（ΔKLD = 0）** | 中〜高 |
| **5** | CPU融合 | **Zen 5 L1/L2 1フェーズ・64/128行タイル融合（C1〜C3）** | バリア **96→48回/窓**、直列量子化撤廃、CPU **14.0→9.5〜10.8 ms（-3.2〜4.5 ms, ΔKLD = 0）** | 中 |
| **6** | VRAM削減 | **排他フェーズ間 VRAM エイリアシング（Unified Phase-Aliased Arena）** | 常駐 VRAM **-37.9〜72.1 MiB（+28〜80 slots）**、Prefill ローン **-55〜74 MiB** | 中 |
| **7** | RAM / Zero-SSD | **3階層 RAM 圧縮スナップショット**（GDN BF16＋MTP 4K＋COW LZ4＋Sparse KV 8K） | 64K収容 **3–4本→6–7本 (Hot) / 21本 (Cold)**、切替 18–70 ms、**SSD I/O 完全 0 B** | 中 |
| **8** | R0高速化 | **MTP Top-2 Tree + Suffix Graft ツリー投機検証**（DFS-GDN 6 MiB退避＋8-bit QSAマスク） | 採択長 **1.69→2.3〜2.8 tok/窓**、**R0完全無劣化で +20〜38% 速度** | 高 |

※品質補強（優先度中）: **非対称混合精度 KV（Sink 128 + Recent 1,024 Rotated-INT8 V）** は **+12 MiB VRAM** で一括逆FWHTを維持したまま64K長文のV量子化誤差を排除可能（長期 `k4v4` 化は16 GB / 64Kでは節約170 MiBに対し精度劣化リスク大のため非推奨）。

---

## 1. メモリアーキテクチャ抜本改革（VRAM・RAM・ゼロSSD）

### 1-A. Unified Phase-Aliased VRAM Arena（常駐 -37.9〜72.1 MiB ＋ ローン -55〜74 MiB）
- **現状の重複（`file:line`）**:
  - `session.cpp:60` / `layer.cpp:212-245`: `gdn_buffers_bytes` **3.33 MiB**（うち 3.12 MiB は `session.cpp:96` の36層確保で完全デッド）＋ `qsa/moe/block` 未使用スクラッチ **5.35 MiB** = **8.68 MiB**。
  - `verify.cpp:1072-1138` (`Verifier::arena_`): 単調バンプ確保で GDN単層 (0.56/0.84)・QSA単層 (7.79/11.68)・MoE一時 (2.44/3.67)・Head (7.58/11.37) が非共有、さらに `STRATA_FUSE_HITS=1` により `hit_out_` (0.78/1.17 MiB) 不要 → 内部4フェーズ・ユニオン化で **-11.36〜17.05 MiB**。
  - `mtp.cpp:424-467, 715-719`: `MtpDrafter::arena_` (6.24〜30.79 MiB) + `head_logits_` (7.58 MiB) が `Verifier` と完全排他なのに重複確保。`ident_` (0.12〜2.00 MiB) と `prefill.cpp:1831` `ident_table` (4.01〜8.01 MiB) は恒等写像でカーネル内計算化可能 → **-17.83〜46.38 MiB**。
- **設計**: 永続状態（`gdn_state 112.22 MiB`, `qsa_state 724.79 MiB`, `ple_hist 0.35 MiB`）と分離した単一固定アドレス `UnifiedTransientArena` を起動時に1回だけ確保（HIP Graph アドレス固定制約を完全遵守）し、Tier 1（層内GDN/QSA/MoE/Headユニオン）・Tier 2（Verify↔MTPユニオン）・Tier 3（Decode↔Prefillローン相殺）を重ねる。

### 1-B. クロスレイヤー不均等 VRAM エキスパートキャッシュ（ヒット率 +5〜9 pt / +3.5〜6.5 tok/s）
- **現状の制約**: `expert_cache.cpp:742-749` (`layer_slot_range`) が全48層に均等割当（131スロット/層）、`expert_cache.cpp:168-172` と `generate.cpp:836-855, 12845-12858` が同一層内1対1置換固定、`usage >= 2.0f` 単純減衰でスラッシング脆弱。
- **設計**:
  - `SlotMeta`（`layer, expert, size_class, arc_list, pinned`, 6300×8B = **50.4 KB**）と `replace_cross_layer(slot, new_layer, new_expert)` を追加。既存の `residency_[layer * n_expert + expert] -> slot` と `slot_off_d_` 契約を100%維持するため **GPUカーネル無変更**。
  - 全 `48 × 512 = 24,576` ペアへの直接4-bit CMS（**12 KB**）＋ Doorkeeper（**3 KB**）＋ ARC ゴーストリスト (`B1`/`B2`, 適応 $p$) により、バイト重み正規化価値密度 $V(l, e) = (\text{freq}_{\text{CMS}} + \beta_{\text{ARC}}) / (\text{slot\_stride} / \text{base\_stride})$ で同一サイズクラス間の全48層グローバル置換（各層下限 `kMinFloor=24`）を実施。VRAM断片化ゼロ・SSD 0 B。

### 1-C. 3階層 RAM 圧縮スナップショットによる完全ゼロSSDマルチセッション
- **現状**: Sync-M 64K `k8v4` は 1セッション **886.58 MiB**（4 Ckpt込 **1,336.86 MiB**）で、32 GB RAM（安全予算 4〜6 GiB）では 3〜4本が限界。
- **設計**:
  - **Tier 1 (Hot: ~520〜593 MiB/本、4 GiBで6–7本、切替 55–70 ms)**: GDN状態 FP32→BF16（112.2→56.1 MiB）＋Ckpt間バイトシャッフルXOR差分LZ4、Indexer `idx_pooled` BF16+LZ4（96→~38 MiB）、MTP KV 末尾4K切詰（66→4.13 MiB, -93.7%）、`ConversationBuffer` の64トークン COW ハッシュ共有チャンク＋ビットプレーン分離 LZ4（612→~495 MiB、共通Prefix 0 B）。
  - **Tier 2 (Cold: ~185 MiB/本、最大21–22本、切替 18–25 ms、SSD 0 B)**: 空きRAM逼迫時に SSD スピルせず LRU 会話の QSA KV を **Sparse KV Demotion**（Attention Sink 64 + Recent 4,096 + Indexer上位 4,032 = 8,192セル/64K = 12.5%, 612→76.5 MiB）。

---

## 2. 計算・融合アーキテクチャ抜本改革（GPU 2,169起動 & CPU 14 ms ルーフライン突破）

### 2-A. GPU デコード 1 窓の 3 大カーネル融合（-623〜815起動 / -174〜210 MB / -2.9〜4.5 ms）
`verify.cpp:1365-2798` の全ノード監査により、現状は 1窓あたり **2,169〜2,265起動**・**323〜353 MB（`T=8`: 431〜470 MB）** の中間VRAM往復が発生（64 MB Infinity Cacheを大幅超過）。
- **G1 (`iq_kernels.cu:3020-3098, 8849-8891`, `verify.cpp:2557, 2581`)**: `R1Q2/bih3` 向け **`native_gut_q8_1_tqmix_kernel`** 新設（1 WG=8 Wave32 が 32/128行の Gate+Up を計算し、LDS内 SwiGLU ＋ 128点 FWHT ＋ `__shfl_xor` Q8_1 量子化まで1カーネル完結）＋ PCIe 0-group時の空 `swiglu`/`quantize` スイープ完全スキップ → **-192〜384起動, -88.5〜118.0 MB, -1.4〜2.1 ms（ΔKLD=0）**。
- **G2 (`fused_gr.cu:628-690, 950-1010`, `verify.cpp:221, 2457`)**: FFN側 **`gr_up_q128_had_kernel`**（`Q128_COLS=128` ブロックで 128点 FWHT + `Q8_1` を直接同時出力）＋ 1-pass `RMSNorm`（`xn` 往復 -47.2 MB）→ **-228起動, -65.2〜71.0 MB, -0.8〜1.3 ms（ΔKLD=0）**。
- **G3 (`native_moe.cu:98-140`, `fused_gr.cu:950`, `verify.cpp:1921, 2092`)**: **`combine_k10_vec4_hits` への次層 Residual 更新＋RMSNorm クロスレイヤー融合**（47層境界の `bo_` 3回転送と `R` 重複読込を消去）→ **-203起動, -20.6 MB, -0.7〜1.1 ms（ΔKLD=0）**。

### 2-B. CPU 14 ms のルーフライン分析と L1/L2 1フェーズ・タイル融合（14.0 → 9.5〜10.8 ms）
- **ルーフライン定量根拠**: Sync-M 平均 ~1.02 MB/expert × 576〜768 experts/窓 = **588〜783 MB/窓**。DDR5-5600（実効 55 GB/s）帯域下限は **9.8〜14.2 ms**、現行 `rows_r1_bih3_t`（~28 cyc/blk）計算時間は **14.9〜19.9 ms**、そこへ **同期・直列・重複アンパック損失 2.8〜4.0 ms**（96バリア/窓・ホスト単一スレッド直列 `native_quant_h`・2,304回の過剰 `unpack_act`）が上乗せされた複合律速。
- **案A（リパック不要・推奨第1段）**: `nb >= 8` の層で2フェーズ行分割を廃止し、**1エキスパート完結の1フェーズ動的 claim（バリア 96→48回/窓）**へ移行。スレッド内で AVX-512 `unpack_act_lean` → **64行ペアタイル Gate/Up 同時走査** → **128行（2タイル）毎の L1D インプレース Hadamard + Q8_0**（`nt=4` で 3.2 KiB、L1D完結）→ **同コア直結 Down（`NTFOLD` + 2行同時アンパックで 28→~20 cyc/blk）** → **合計 -3.2〜4.5 ms（ΔKLD = 0）**。
- **案B（発展）**: ロード時に CPU 常駐 Down 重み `[2560 × 5 blocks]` を `[5 col-tiles × 2560 × 1 block]` へ転置（メモリ増 0 B）し、128行単位で完全ストリーミング累積（追加 -0.3〜0.5 ms）。

---

## 3. アルゴリズム・精度・Thinking 抜本改革

### 3-A. エンジン内蔵 Thinking 自律収束（Zero-Distortion、`sampler.cu:530, 734` / `generate.cpp:19283`）
- `sampled_tail_warp` の既存確率配列 `ex[]` から追加起動ゼロで Top-K シャノンエントロピー $H_t$ を出力（Greedy時は Top-1/Top-2 マージン $\Delta z_t$）。
- `SamplerParams` にスカラー `int32_t steer_token_id; float steer_bias;`（H2D 0 B）を追加し、`<think>` 中のみ 64-bit ローリングハッシュによる **周期サイクル検知（周期 4〜96 または 8-gram 3回）AND 低エントロピー膠着（$\bar{H}_{16} < 0.25$）** の複合条件で誤検知を排除。
- 検知時は文末/改行直後に `</think>` へ **Soft Ramp（+4→+8→+12）→ Graceful Force（+100）** し、MTP長を一時1へ抑制。**`repetition_penalty=1.05` を撤廃（正常時 ΔKLD = 0.000）しつつループ浪費を -85〜95% 削減**。

### 3-B. GPU内蔵・層別感度適応ルーティング（`native_router.cu:99, 265` / `verify.cpp:2370`）
- ホスト側一律 `STRATA_ROUTE_TAIL_SKIP` をやめ、`verify.cpp:2370`（`doorbell_publish_res` 直前・VRAM上に `ids_`/`w_`/`d_res` が全て揃う点）で新規カーネル **`native_route_adaptive_prune`**（< 5 µs/層、追加PCIe 0 B）を実行。
- 初期層（L0–3）・最終層（L44–47）・QSA層は $\alpha_l = 0$ で完全保護。中間 GDN 層のみ、非VRAM常駐かつ順位 $r \ge 4$ に対しエントロピー連動閾値 $w_r < \tau_{\text{base}} \alpha_l (1 - \gamma H)$ かつ累積脱落質量 $\le \epsilon_{\max} (\approx 0.06)$ を満たすテールを `ids[r] = -1` 化して残存重みを再正規化 → **ΔKLD < 0.001（R0同等精度）で +18〜28% 速度**。

### 3-C. MTP Top-2 Tree + Suffix Graft ツリー投機検証（R0完全無劣化、+20〜38%）
- `mtp.cpp:1264` を `top2_rows` 化し、HIP Graph 固定の **7〜8ノード木トポロジ**（Top-1主鎖4 + 深さ0/1のTop-2分岐＆Suffix Graft）を構築。
- **QSA 12層 (`qsa_decode_attn.cu:163`)**: `uint8_t tree_mask` で非祖先セルを既存の `srow[t] = -1` 欠損マスクへ相乗り。
- **GDN 36層 (`verify_kernels.cu:79, 295`)**: `parent[t]` 参照の Conv1D と、DFS順＋分岐点（最大2ノード）のみ全36層共有の **6 MiB スクラッチ** へ状態行列 $S$ を退避・復元する単一カーネル実行。
- 検証は Greedy 完全一致／Sampled は SpecInfer ツリー残差サンプリング（**ΔKLD = 0.0000**）＋パス圧縮 Commit → **1.69 → 2.3〜2.8 tok/窓**。

---

## 4. 段階的実装ロードマップ（統合ブランチ方針）

1. **Wave A（低リスク・即効のアルゴリズム改革）**: `3-A` Thinking自律収束 ＋ `3-B` GPU層別適応ルーティング（いずれも opt-in 既定 OFF）
2. **Wave B（最大スループット改革・ΔKLD = 0）**: `1-B` クロスレイヤー不均等キャッシュ ＋ `2-A (G1/G2)` GPU融合 ＋ `2-B (案A)` CPU 1フェーズ・タイル融合
3. **Wave C（メモリ＆ゼロSSD完成＋R0極限高速化）**: `1-A` Unified Phase-Aliased Arena ＋ `1-C` 3階層RAM圧縮スナップショット ＋ `3-C` MTP Top-2 Tree 投機検証
