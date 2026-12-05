# RX 7800 XT (`gfx1101`) × 125B MoE クロスエコシステム SOTA 進化ブループリント（v6）

- **作成日**: 2026-12-05
- **調査範囲**: 他推論エンジン（KTransformers / ik_llama.cpp / llama-cpp-rdna-boosts / vLLM / SGLang / ROCm AITER / CK-Tile / Halogen / TensorFold / Fiddler / Fate / MoEpic / ProMoE / PowerInfer-2 / HOBBIT）、2025〜2026年最新論文（TurboQuant / SemKV / KVTC / Graft / EVICT / DFlash 2 / Multi-Future Drafting / LeapQuant / Scale-State Feedback / NoWait / DEER）、本家 `Niko1221/Strata`（`0.1.52`→`0.2.27` / `0.1.74`）、上流 `hiruhiru2005/sync-strata`（`radeon-test-1123`〜`1128`・Issue #7）。
- **対象環境**: Windows 11 / Ryzen 7 9700X (Zen 5 AVX-512, 32 GB DDR5) / Radeon RX 7800 XT (`gfx1101`, RDNA3, 60 CU, 64 MB Infinity Cache, 624 GB/s, 16 GB VRAM) / Sync-M (`Qwen3.8-Flash-Next` 125B MoE, 36 GDN + 12 QSA, 64K `k8v4`, Zero-SSD厳守)。

---

## 1. 最優先アーキテクチャ戦略：本家 `Niko1221/Strata`・上流 `sync-strata`・自前フォークの統合判断

### 1-A. 系譜と差分の事実
- `hiruhiru2005/sync-strata-engine` は本家 `0.1.52` に対して **185コミット / 111ファイル / +22,703行** の大規模改変。一方、本家 Strata は `0.2.16` (`0.1.62`) で `ggml` 行列カーネルを完全撤去し `engine/src/` へ全面刷新済みのため、直接リベースは全面再実装に近い高リスク。
- `pengin0503/Strata` の `sync-engine-gfx1101` は `hiruhiru2005/sync-strata-engine` に対しわずか **+138行（3ファイル）** のクリーンな差分。
- **推奨戦略**: **`sync-engine-gfx1101`（Sync-M専用）と `rx7800xt-opt`（Qwen4/Inkling専用）の二系統を維持し、本家 `0.1.56`〜`0.1.74` および他エコシステムSOTAの高ROI技術を選択的逆移植する**（上流 `sync-strata` `0.2.0` 公開時にも即追従可能）。

### 1-B. 本家 Strata / 上流 `sync-strata` からの最優先逆移植リスト

| 優先 | 出典（リリース / PR / Issue） | 内容 | RX 7800 XT 期待効果 |
| :---: | :--- | :--- | :--- |
| **P0** | [Niko1221/Strata v0.2.10](https://github.com/Niko1221/Strata/releases/tag/v0.2.10) (**PR #4787**) | Windows HIP pinned expert arena の GPU エイリアス破損修正（約1/10の起動で長文プロンプト破損する致命的不具合） | 64K運用の安定性根幹（必須） |
| **P0** | [Niko1221/Strata v0.2.20](https://github.com/Niko1221/Strata/releases/tag/v0.2.20) (**#6431**) | 24K–45K 長文時の 65,535 grid-dim overflow & `0/0` zero-amax による **NaN 修正** | 64K `k8v4` の精度・安定性必須 |
| **P0** | [hiruhiru2005/sync-strata Issue #7](https://github.com/hiruhiru2005/sync-strata/issues/7) | Windows RX 7800 XT + Sync-M で `dma` 方式が 7,294 tok で停止する問題に対し、**`--pcie-mode kernel`** で 8,192 tok 完走・速度低下ゼロ確認 | 長文生成停止の根本回避 |
| **P0** | [radeon-test-1123](https://github.com/hiruhiru2005/sync-strata/releases/tag/radeon-test-1123)（`0.2.0` 候補） | **RDNA3 24-bit 整数乗算（`__mul24` / `v_mul_u32_u24`）**: `gfx1101` では 32-bit 乗算が 1/4 レートなのに対し 24-bit 乗算はフルレート（**4倍高速**） | `bih3` / `R1Q2` GPUデコードの大幅底上げ |
| **P1** | [Niko1221/Strata v0.2.19](https://github.com/Niko1221/Strata/releases/tag/v0.2.19) (`0.1.65`) | **RDNA3 大型最適化**: `3.10x` Wave32 WMMA `DFlash2`、WDDM coherent host staging、`native_h11p_kernel` (`PF_F16=2`)、`moe_p1a` (`FL=3`) | RX 7900 XT 実測: **Prefill 1.44–2.10× / Decode +17–22%** |
| **P1** | [Niko1221/Strata v0.2.20](https://github.com/Niko1221/Strata/releases/tag/v0.2.20) (`0.1.66`) / [v0.2.21.1](https://github.com/Niko1221/Strata/releases/tag/v0.2.21) (`#7022`) | **CPU Cold-Expert SIMD**（`quantize_q8_K` **5.59–5.95×**、AVX-512 dot **+16.5–54.8%**）＋ AMD長文KV予約の 32K 上限化 (`#7022`) | CPUオフロード層高速化＋VRAMホット枠保護 |
| **P1** | [Niko1221/Strata v0.2.27](https://github.com/Niko1221/Strata/releases/tag/v0.2.27) (`7c6efddd`) | HIP per-pair expert kernel の **superblock 2× unroll** | Decode **+4%** クラスのカーネル改善参考 |

---

## 2. 他推論エンジン・GPUライブラリ・MoEシステムからの革新的技術移植

| 技術 / 出典 | 核心メカニズム | RX 7800 XT + 9700X + Sync-M 適用設計 | 期待効果 | 難易度 |
| :--- | :--- | :--- | :--- | :---: |
| **Chunked GDN WMMA Prefill & Sibling Act Reuse**<br>([llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) / [Issue #30](https://github.com/stew675/llama-cpp-rdna-boosts/issues/30) / [GDN-2](https://arxiv.org/abs/2605.22791)) | 逐次再帰のGDN Prefillをチャンク内WY表現＋RDNA3 FP16/BF16 WMMA（FP32累算）へ変換。Gate/Up・Q/K/V間で `q8_1` 活性を再利用 | 48層中36層（75%）のGDNへ Chunkwise WY ($C=64$ Prefill / $C=16$ 検証窓) ＋ LDS FP32前進代入を適用 | **GDN Prefill 3〜6×**、Attention作業VRAM 1〜3 GiB削減 | 中 |
| **CK-Tile LDS XORスウィズル**<br>([ROCm Blog: RDNA3/4 FP16 GEMM](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html) / [LDS Bank Conflicts](https://rocm.blogs.amd.com/software-tools-optimization/lds-bank-conflict/README.html)) | パディングによるLDS増量なしに `K0' = K0 ^ (M % blocks)` で32バンク衝突を完全解消 | QSA Prefill WMMA・GDN Chunked WMMAに適用し、浮いたLDSをGlobal→LDSダブルバッファへ転用 | **RDNA3 WMMA +10〜25%**（VRAM/LDS増 0 B） | 中 |
| **Fate ゼロコストクロスレイヤー事前予測**<br>([arXiv:2502.12224](https://arxiv.org/abs/2502.12224v2)) | 層 $L$ の隠れ状態を層 $L+1$ のRouterへ先行適用し次層エキスパートを予測＋浅層優先キャッシュ配分 | 追加学習ゼロ。層 $L$ のGDN/QSA直後に次層CPUミス候補を9700Xへ事前通知し、L1/L2プリフェッチを開始 | ヒット率向上＋プリフェッチ隠蔽で **Decode 1.2〜1.8×** | 低 |
| **ProMoE 実行順序並替（Reordered Inference）**<br>([arXiv:2410.22134](https://arxiv.org/abs/2410.22134v3)) | VRAMヒット済みエキスパートを最優先実行し、その裏で未ヒット分のCPU演算（Fiddler方式）を並走完了 | `verify.cpp` でGPUヒット計算とCPUミス計算のオーバーラップ率を最大化＋予測外れ時のEarly Preemption | ブロッキング時間削減で **Decode 1.2〜1.5×** | 低〜中 |
| **MoEpic 縦分割キャッシング**<br>([arXiv:2509.08342](https://arxiv.org/abs/2509.08342v1)) | ウォーム・エキスパートの重みをTop/Bottomに縦2分割し、TopのみVRAM常駐させて収容本数を1.5〜2×化 | VRAMでTop（前半チャネル）計算中にPCIe/9700XでBottomを並列計算・合流 | ウォーム層の待ち時間 **-30〜50%**、実効VRAMカバー数 **1.5〜2×** | 中〜高 |
| **PowerInfer-2 Gate先行スパース計算**<br>([arXiv:2406.06282](https://arxiv.org/abs/2406.06282v3)) | CPU側コールドエキスパートで `gate_proj` を先行計算し、活性が閾値未満のチャネルの `up`/`down` 読込を間引く | 9700X（DDR5帯域律速）のR1Q2/bih3 CPU計算で、低活性ニューロンのDDR5転送量を削減（要ΔKLD検証） | CPU側DDR5帯域 **1.3〜2.0×** 相当（要KLゲート） | 中 |
| **Piecewise HIP Graph & 永続デコードカーネル**<br>([vLLM](https://docs.vllm.ai/en/v0.15.0/design/cuda_graphs/) / [ROCm Qwen3.8 Megakernel](https://rocm.blogs.amd.com/software-tools-optimization/megakernel-intro/README.html)) | CPU同期点でグラフを分割キャプチャ（Piecewise）し、GPU常駐部（Norm→GDN/QSA→Router→Hot）を永続カーネル化 | 60 CUモノリシックGCDの `gfx1101` で層内起動遅延を極小化 | GPU常駐部レイテンシ **-15〜50%** | 高 |

---

## 3. 2025〜2026年最新論文アルゴリズムによる飛躍（速度・VRAM/RAM・精度・Thinking）

### 3-A. 次世代ロスレス投機デコード（R0で **3.0〜5.0+ tok/窓** 狙い）
- **Graft（[arXiv:2605.20104](https://arxiv.org/abs/2605.20104)）＋ SuffixDecoding（[arXiv:2411.04975](https://arxiv.org/abs/2411.04975)）**: **学習不要・VRAM 0 B**。MTPの低確信度テールを剪定し、9700XのRAM上Suffix Treeから検索候補を接ぎ木。コード・長文編集で **3.0〜4.5+ tok/窓**、一般会話でも **+15〜30%（ΔKLD = 0）**。
- **EVICT（[arXiv:2605.00342](https://arxiv.org/abs/2605.00342)）＋ D-cut（[arXiv:2607.14647](https://arxiv.org/html/2607.14647v1)）**: **学習不要・MoE特化**。検証ツリー拡大による「DDR5コールドエキスパートの和集合膨張」をコストモデルで予測し、低効用テールを検証前に動的剪定 → **活性エキスパート数 -32.5%、投機速度 +20〜35%（ΔKLD = 0）**。
- **DFlash 2（[arXiv:2602.06036](https://arxiv.org/abs/2602.06036) / [SpecForge](https://sgl-project.github.io/SpecForge/concepts/DFlash2.html)）＋ Multi-Future Drafting / DDTree（[arXiv:2611.13017](https://arxiv.org/html/2611.13017)）**: 1パスのBlock Diffusion並列ドラフト（grouped dynamic conv + low-rank selector）＋ $K$ モード並列未来でキメラ候補（27〜33%）を排除 → **3.5〜5.0+ tok/窓（ΔKLD = 0）**。

### 3-B. 次世代KV圧縮＆GDN状態の鉄則（VRAM/RAM 1/4〜1/40・NaN根絶）
- **TurboQuant（[arXiv:2504.19874](https://arxiv.org/abs/2504.19874), Google Research 2026）**: FWHT直交回転＋3-bit MSE＋1-bit QJL により、**キャリブレーション不要・3.5 bit/ch で完全品質中立**（12層QSAを `k8v4` 比さらに **-40〜50% VRAM削減**）。
- **SemKV（[arXiv:2608.28911](https://arxiv.org/abs/2608.28911)）**: 既存QSAインデクサの重要度スコアを流用し、全トークンを削除せず品質クリフ直上の2精度（2.3〜2.6 bit）へ配分 → **FP16比 6.0〜7.9×圧縮で統計的同等**。
- **KVTC（[arXiv:2511.01815](https://arxiv.org/abs/2511.01815), ICLR 2026）**: PCA無相関化＋適応量子化＋DEFLATE で **20〜40×圧縮**。ゼロSSDマルチセッションのRAM退避に適用すれば、64K QSA KV が **1セッションわずか 15〜30 MB** に収まる。
- **GDN再帰状態の3大鉄則（[Joint KV+State](https://arxiv.org/html/2611.38968v1) / [LeapQuant](https://arxiv.org/abs/2609.38166) / [Scale-State Feedback](https://arxiv.org/abs/2610.15139)）**:
  1. **GDN状態は絶対 4-bit 禁止**（デルタ則の誤差伝播で ~1 nat 崩壊）。**8-bit（＋LeapQuantの検証窓同期 Per-Window Quantization）** で VRAM・帯域を **50〜75%削減しつつニアロスレス**。
  2. 32K超の数値発散（Scale-State Feedback）を防ぐため、動的スケールに **ハードキャップ（Capped/Persistent Scaling）** を入れ、初期4〜6層のGDNと減衰ゲート $\alpha_t, \beta_t$ は **FP32固定**。

### 3-C. Thinking効率化＆精度ブースト（追加学習ゼロ・体感 1.5〜2.5×）
- **NoWait（[arXiv:2506.08343](https://arxiv.org/abs/2506.08343)）**: `<think>` 内のみ `"Wait"` / `"Hmm"` / `"Alternatively"` を回数上限付きで抑制 → **思考トークン -27〜51%（即日実装可能・VRAM 0 B）**。
- **DEER（[arXiv:2504.15895](https://arxiv.org/html/2504.15895v1)）＋ Sufficiency Assessment（[arXiv:2604.06787](https://arxiv.org/pdf/2604.06787), ACL 2026）**: 思考遷移点で投機ロールバック前提の5〜10トークン試行回答を先読みし、幾何平均確信度 $\mathcal{C} > \lambda$ なら即 `</think>` 終了 → **思考長 -40〜65%、過思考誤答を防ぎ精度 +1〜2 pt**。

---

## 4. 総合進化ロードマップ（1000倍の勢いで積み上げる4段階）

1. **Stage 1（安全基盤＋即日効くSOTA）**:
   - 本家 **PR #4787**（Windows HIP破損修正）＋ **#6431**（64K NaN修正）＋ **`--pcie-mode kernel`**（Issue #7長文停止回避）＋ GDN **Capped Scaling**
   - **NoWait（回数上限付き）**＋ v5 **Thinking自律収束**（`repetition_penalty=1.05` 撤廃）
   - **Graft（Suffix Tree 接ぎ木）＋ EVICT（MoEコールド数連動の検証前剪定）**（学習不要・VRAM 0 B・ΔKLD = 0）
2. **Stage 2（RDNA3 `gfx1101` × Zen 5 計算＆キャッシュ革命）**:
   - **RDNA3 24-bit 乗算 (`__mul24`)**（`bih3`/`R1Q2` 最大4×乗算スループット）＋ 本家 `0.1.66` **CPU SIMD (`quantize_q8_K` 5.9×)**
   - **Fate ゼロコスト次層予測**＋ v5 **クロスレイヤー不均等キャッシュ（W-TinyLFU/ARC）**＋ **ProMoE 実行順序並替**
   - **Chunked GDN WMMA Prefill**＋ **CK-Tile LDS XORスウィズル**
3. **Stage 3（VRAM/RAM限界突破＆完全ゼロSSDマルチセッション）**:
   - **TurboQuant 3.5-bit（12層QSA）**＋ **LeapQuant 8-bit 窓量子化（36層GDN）**（VRAM大幅解放→ホットエキスパート枠拡大）
   - **KVTC（20〜40×圧縮）**＋ v5 **3階層RAM圧縮スナップショット**（64K会話数十本をRAM完結・SSD 0 B）
4. **Stage 4（極限到達点）**:
   - 本家 `0.1.65` **Wave32 WMMA `DFlash 2`** ＋ **Multi-Future Drafting / DDTree**（R0で **3.5〜5.0+ tok/窓**）
   - **DEER 確信度ベース早期終了**（GDNロールバック共通利用）＋ **MoEpic 縦分割キャッシング**
