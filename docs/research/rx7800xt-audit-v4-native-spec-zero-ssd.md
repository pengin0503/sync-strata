# RX 7800 XT (`gfx1101`) 広範囲監査＆設計書 v4（未監査 `native_*` カーネル・投機デコード/マルチターン・SSD負荷ゼロ監査・チャットアプリ層）

- **作成日**: 2026-12-05
- **関連設計書**: `docs/research/rx7800xt-deep-opt-design-v2.md` / `docs/research/rx7800xt-broad-audit-v3.md`
- **対象環境・制約**: Windows 11 / Ryzen 7 9700X / 32 GB DDR5 / RX 7800 XT (`gfx1101`, 16 GB VRAM) / Sync-M 64K `k8v4`
  - **OS/HW設定は対象外**（コード・ビルド・ランチャー・アプリ・ROCm設定のみ）
  - **SSD負荷（書込・不要な再読込）を増やさないこと**を厳守（起動時間より推論速度優先）
  - 主用途: **付属チャットアプリ（`dsh`）のマルチターン会話**＋**OpenAI互換API**の双方

---

## 0. 【最重要】SSD負荷ゼロ監査（現行構成に潜む隠れSSD負荷と禁止事項）

| 優先度 | 対象 (`file:line`) | 現状のSSD負荷・問題 | 対策（SSD負荷 0 B 化） | 副次効果 |
| :--- | :--- | :--- | :--- | :--- |
| **緊急** | `app/chat/session-proxy.mjs:313-350, 382-387` / `app/launcher/sync_home.py:831-834` | `MIN_SAVE_TOKENS=3000`, `MAX_GIB=24` が既定有効のため、セッション切替ごとに `/slots/0?action=save\|restore` で **数百MB〜数GB（最大24 GiB）をSSD書込/読込**し `pump()` が直列ブロック | `MIN_SAVE_TOKENS=1000000000`・`ROOT_RESTORE=0` を明示設定 | **SSD書込完全ゼロ化**＋切替時の数秒単位のTTFTスパイク解消 |
| **緊急** | `src/program/generate.cpp:5254-5264`, `src/ngram/ple_reader.cpp:182-198` | PLE付きモデルで `STRATA_SSD_KEEPALIVE` が既定ON（**100 ms周期・60秒間＝最大600回/リクエストの4 KiBランダムNVMe読込**） | `STRATA_SSD_KEEPALIVE=0` を設定（または既定 `0` 化） | アイドル時NVMeランダムリード 100% 削減 |
| **禁止** | `src/program/generate.cpp:15888-15898`, `src/core/native_head.cpp:32-85` | `--prefill-head-alias` は毎ターン `output.weight` を破棄し **SSDから数百MB〜1 GBを再読込**する | **`--prefill-head-alias` は使用禁止（OFF固定）** | 毎ターンの大量SSD再読込回避 |
| **禁止** | `feat/qwen4-v7-master-wave10-plus` (`2e05946e`: `STRATA_PLE_RAM_NOPIN=1`) | 32 GB RAMのSync-Mでは既に~22–25 GiB使用中のため、PLE全展開で **31.6 GiB超過→ページファイル（SSDスワップ）暴発** | **32 GB Sync-Mでは不採用（OFF固定）** | SSDスワップ回避 |
| **中** | `app/chat/session-proxy.mjs:69, 95-103` | 毎リクエスト `fs.appendFileSync`（4 MiB超で同期 `readFileSync`+`writeFileSync`）を実行 | 非同期バッファ書込またはメモリ保持化 | 細切れSSD書込とイベントループ停止を排除 |
| **安全確認** | `src/core/conversation_file.cpp:1433-1531` | 明示的 `SAVE`/`RESTORE` 以外（通常マルチターン・`--prompt-cache`・RAMパーク）では **SSD I/O 0 B** | クライアント側からターン毎自動 `SAVE` を発行しない（上記 `MIN_SAVE_TOKENS` で抑止） | RAM完結維持 |

---

## 1. 未監査 `native_*` / `elementwise` GPUカーネル群（すべてビット同一・ΔKLD = 0）

| ID | 対象 (`file:line`) | 根本原因 (`gfx1101` 固有) | 改善策 | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **N1** | `src/kernels/cuda/dequant_bf16.cu:177-194, 271-304, 361-396` | `dequant_wide_on()` が `sm_61/80/86` 限定、`vec` が `sm_75` 限定のため、`gfx1101` では Q8_0 以外の全量子化形式がスカラー2Bストア（64Bストライド＝**バス効率約3%**）に後退。毎起動3回の未キャッシュHIP API呼出、`STRATA_PF_PAD=1`（`ld!=cols`）時の `dequant_q8_0` スカラー後退あり | `dequant_wide_on()` へ `gfx1101` 追加＋`Q4_0` 等へ `wide8`/`VEC=true`（16B `uint4`）適用＋`dequant_q8_0` の `ld` 対応＋属性キャッシュ | **64K Prefill TTFT +5〜15%**（dequant単体数倍〜10倍超） | 低 |
| **N2** | `src/kernels/cuda/native_moe.cu:103-128` + `elementwise.cu:292-293` | `STRATA_FUSE_HITS=1` 時に `copy_rows_from_mapped` がhit行へ `+0.0f`（10 KB/行）を書き、`combine_k10_vec4_hits` がその `parts4` を再読込している（計20 KB/行の無駄VRAM帯域）。さらに毎ブロックLDS＋2回 `__syncthreads()`＋`atomicOr`＋`r/10, r%10` 除算を実行 | hit行の0埋め書込＆`parts4` 読込を省略（`__fadd_rn(0.0f, hh.x)` で `-0.0f` 正規化維持）。`__shfl_xor` ORリダクションで **LDS=0・バリア=0・除算=0** 化 | Decode: MoE combine 帯域 **約45〜50%削減** | 低 |
| **N3** | `src/kernels/cuda/native_moe.cu:37-65, 167-219` | `STRATA_LFUSE=1` 全hit経路 (`native_moe_combine_multi_hits_gated`) がスカラー `combine<true, true>` に後退（`float4` なし・未展開・2560スレッド全員が `sigmoid` 重複計算）。また `blockDim.x=128` は `n4=640` で `grid.x=5`（60 CU中8.3%稼働） | `combine_k10_vec4_hits_gated`（`float4`＋unroll＋`fp contract(off)`）追加＋`blockDim.x=64` でグリッド倍増 | Decode / R0: 全hit層のcombine命令数 **1/4** | 低 |
| **N4** | `src/kernels/cuda/native_rope.cu:81-121, 175-187, 208` | HIPで `asm volatile` FMA防止が無効化されているため `native_norm_rope_usable` が既定OFF（毎QSA層3カーネル分離）。さらに `native_rope_apply` が `n_rot=64` でも128スレッド起動し **75%のWaveが即リターン** | AMDGPU向け `#pragma clang fp contract(off)` で `rope_parity` check 6 を通し融合＋32スレッド起動解禁。`norm_rope_kernel` の二重読込排除＋`head_dim=128` 向け128スレッド化 | Decode / R0: 毎QSA層で最大4起動削減＋VRAM往復消去 | 低〜中 |
| **N5** | `src/kernels/cuda/native_ple_postops.cu:45-174, 247-290` | `STRATA_DF_PLE=1` 未有効（verify窓で毎層最大64起動→7起動へ集約可）。`gate_kernel` の `j=5..7` 無駄ループ＆15 Wave余剰還元、`rms_rep` 二重読込、64-bit除算、`weights` 4回スカラーロード | `STRATA_DF_PLE=1` 有効化＋レジスタキャッシュ＋2Dグリッド＋`uint2` ロード化 | Decode / Prefill: 毎層起動数大幅削減 | 低 |
| **N6** | `src/kernels/cuda/native_gr_postops.cu:42-96` + `native_gr_norm.cu:56-76` | `post`/`post_multi` で実行時除算/剰余・`expf` 2560回重複・`block_out` 4重読込・スカラーアクセス。`weighted_rms_norm` で `input` 二重読込 | `float4` 4チャネル担当ループ（`block_out` 読込1/4・除算0・`expf` 激減）＋`input` 3 VGPRキャッシュ | Decode / Prefill / R0: 毎層2回のHC処理短縮 | 低 |
| **N7** | `src/kernels/cuda/elementwise.cu:51-81, 266-298, 355-508` | HIPで `copy_from_mapped_multi` 無効（`mtp.cpp:1353` で7起動→1起動化可）、PCIe `doorbell_publish*` がスカラー32-bit書込＋冗長 `__threadfence_system()`、`STRATA_DOORBELL_STORE=1` / `STRATA_QL_MAPPED_WIDE=1` 未設定 | `copy_from_mapped_multi` HIP解放、`float4` PCIe書込、`hit_rows` のWarp `__any` 化、2種の既存環境変数A/B | Decode / R0: PCIe同期・MTP起動数削減 | 低〜中 |
| **N8** | `src/kernels/cuda/native_qsa.cu:51-102` + `native_qsa_indexer.cu:36-245` | `native_qsa` の `norm` 二重読込・`gate` 64-bit除算。`native_qsa_indexer` 全カーネルが `THREADS=256` で **50% Wave遊休**＋Warp 0/1でRoPE三角関数2重計算＋`tail` 毎ステップグローバル往復 | `norm<128>`＋レジスタキャッシュ＋`float4`。`indexer` を `THREADS=128` 化＋Warp 0単一三角関数＋`tail` 3 VGPR保持 | Decode / 64K Prefill: Wave効率2倍・三角関数半減 | 極低〜低 |

---

## 2. 投機デコード（R0完全維持で 1.69 → 2.0+ tok/窓）＆ マルチターンRAMキャッシュ

| ID | 対象 (`file:line`) | 根本原因 | 改善策（SSD負荷 0 B・R0完全維持） | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **S1** | `src/program/generate.cpp:18793, 20957` | 非確率R0＋MTP時、`sbuf[0] != drafts[0]` だと12〜64トークンの長一致 suffix lookup 候補でも `policy.choose()` を呼ばず無条件破棄 | 長一致（`sfx_match >= 6`）または `lookup_rate > draft_rate` 時に制約緩和し `DraftPolicy` の `E/cost` 判定へ委ねる | **+0.10〜0.25 tok/窓**（引用・反復・コード編集） | 低 |
| **S2** | `src/program/generate.cpp:1626-1645`, `src/spec/draft_policy.cpp:15-16, 171-202` | `--spec 4 --lookup-max-t 12` で許可幅が `{1..6, 12}` となり **T=7〜11 が全禁止**。初期コスト `kShape` も急峻すぎてワイド窓が不利判定 | `--lookup-sizes 5,6,8,10,12` 指定＋`DraftPolicy::seed_costs()` でRX 7800 XT実測コストを初期注入 | **+0.15〜0.30 tok/窓** | 低 |
| **S3** | `src/program/generate.cpp:13895-13898`, `src/spec/draft_policy.cpp:81-122` | 既定で `policy.set_robust(false)` のため、初回HIP Graphキャプチャ遅延が `cost_[0][T]` を汚染（64ラウンド間ワイド窓排除）＋`<6K/<24K/>=24K` バケット分離も無効 | `policy.set_robust(true)` を `STRATA_SPEC_COST` から独立して有効化 | **+0.05〜0.15 tok/窓** | 極低 |
| **S4** | `include/strata/spec/suffix_drafter.hpp:21`, `src/spec/suffix_drafter.cpp:58-80` | `WAYS = 4` のFIFO退避のため、64Kマルチターンで頻出トライグラム（助詞・記号・インデント）の過去ターン長一致が追い出される | `WAYS = 8`（または `16`）へ拡張（RAM増は数〜十数MBのみ） | **+0.05〜0.15 tok/窓**（64K後半） | 低 |
| **S5** | `src/program/generate.cpp:18808-18825` | `--lookup-chain` が未較正の生確率 `dprob[i]` を渡している。サンプリング時は `STRATA_SPEC_COUPLED=1` + `STRATA_SPEC_GUMBEL=1` が `T=12` と競合せず有効 | `--lookup-chain` へ `draft_rate()` 較正を適用。サンプリング時は `COUPLED` + `GUMBEL` をA/B | R0 **+0.05〜0.15** / サンプリング時 **+0.3〜0.6 tok/窓** | 低 |
| **MC1** | `src/core/conversation_state.cpp:208-231`, `src/program/generate.cpp:542, 12208` | HIPで `ckpt_gather_on()` がハード無効のため、マルチターンチェックポイント保存が毎回37回の個別D2H＋100MB+のホストpage faultで同期ブロック | **`STRATA_CKPT_POOL=1`**＋`--prompt-cache 6 --prompt-cache-spread --prompt-cache-tail` を即時適用＋`ckpt_gather_on()` のHIP解禁（単一キュー安全） | マルチターン切替・巻き戻し数十ms短縮（SSD 0 B） | 極低〜低 |

---

## 3. 未マージ兄弟ブランチ（`ae76b559` / `50bf1ef3` / `21200578`）からの即戦力逆移植

※`hy4-flash-hpc` (`6a6db7ff`) は `main` の祖先で独自差分ゼロ。

| 項目 | 出典 SHA / パッチ | 数値整合 | SSD負荷 | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`STRATA_L2_PF=2`**（128B連続コアレッシング版） | `21200578` (`patches/wave10_l2_pf2_verify_kernels.patch`) | **ビット同一**（既定OFF） | **0 B** | v3の `L2_PF=1` より64 MB Infinity Cacheプリフェッチ効率向上 | 極低 (~25行) |
| **`STRATA_QSA_SEL_BATCH=64`** | `50bf1ef3` (`patches/wave10_qsa_sel_batch64_prefill.patch`) | **ビット同一**（既定256） | **0 B** | 64K Prefill QSA作業領域を64 MB ICへ収容 | 極低 (5行) |
| **`STRATA_GGUF_HEADER_CACHE=1`** | `50bf1ef3` (`patches/wave10_gguf_header_cache.patch`) | **ビット同一**（既定OFF） | **削減** | 起動時のGGUFヘッダ重複読込・再パース回避 | 極低 (~30行) |
| **`STRATA_ZEN5_6WORKERS=1`** | `ae76b559` (`patches/wave13_pool_plan_zen5_6w.patch`) | **ビット同一**（既定OFF） | **0 B** | 9700X単一CCDでCore 0ホスト / Core 1–6 MoE / Core 7 WDDM分離 | 極低 (6行) |
| **`tune_hipblaslt_safe.ps1` / `zero_spill_audit.ps1`** | `80413109` (`tools/`) | 監査ツール | **0 B** | `K=2560`・小`T`バケットの安全チューニング＋VGPRスピル自動検査 | 極低 |
| **`STRATA_GDN_NAN_GUARD=1`** | `2ee9ceeb` (`native_gdn.cu:89-141`) | 正常時ビット同一 | **0 B** | 64K長文でのGDN NaN/Inf崩壊防止 | 低 |

---

## 4. 付属チャットアプリ（`dsh` / `app/chat/`）＆ API層レイテンシ最適化

| ID | 対象 (`file:line`) | 根本原因 | 改善策（SSD負荷 0 B） | 想定効果 | 難易度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | `app/chat/session-proxy.mjs:109-116, 557-559` | 毎リクエストで全メッセージ履歴・全ツール定義を再帰キーソート文字列化 (`canon`)＋SHA-1計算し、64K会話・画像添付時にNodeイベントループを同期ブロック | 直前リクエストのハッシュ列を差分再利用（末尾新規分のみ計算）＋base64画像は長さ＋先頭/末尾軽量指紋化 | 64Kマルチターン・画像添付時の **TTFT 数ms〜100ms+短縮** | 低 |
| **A2** | `app/chat/session-proxy.mjs:220-239, 274, 358-392` | 1リクエストあたり最低2〜3回の直列 `GET /metrics` 往復＋`http.Agent` 未共有 | `holdUntilUp()` の `/metrics` 応答を `prepare()` へ引継ぎ1往復削減＋`http.Agent({ keepAlive: true })` 共有 | **TTFT 数ms〜十数ms短縮** | 極低 |
| **A3** | `app/chat/session-proxy.mjs:441-469`, `app/chat/server.mjs:294, 1205-1211` | SSEパイプ・WebSocket中継で `socket.setNoDelay(true)` 未設定（Nagle＋Delayed ACKジッタ）。さらに閲覧中毎秒 `GET /metrics` を推論中エンジンへ連打 | `socket.setNoDelay(true)` 明示設定＋推論中の `/metrics` ポーリングを2〜3秒間隔へ緩和 | トークン送出の最大40 ms級ジッタ解消 | 極低 |
| **A4** | `app/chat/public/view-chat.js:497-502`, `app/chat/server.mjs:689-710` | 思考欄展開中に毎フレーム `rb.textContent = live.rtext` 全置換＋`scrollHeight` 強制リフロー。また `server.mjs:690` が `nvidia-smi` のみ参照しRX 7800 XTで `vram_gib: 0` → `recommended_r: 4` に誤判定 | 思考欄を `TextNode.appendData()` 差分追記へ変更＋AMD/ランチャーVRAM情報を参照 | 長思考時のUIカクつき解消＋RX 7800 XT推奨 `R` 判定正常化 | 極低 |
