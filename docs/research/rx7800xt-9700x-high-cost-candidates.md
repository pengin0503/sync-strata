# RX 7800 XT (gfx1101) + Ryzen 7 9700X 高コスト最適化候補（初期調査レポート）

- 作成日: 2026-12-03
- 対象機: Ryzen 7 9700X (8C/16T, Zen 5 AVX-512) / 32 GB DDR5 / AMD Radeon RX 7800 XT (gfx1101, 16 GB) / Windows 11
- ベースライン: Sync-M 64K / `k8v4` / R7 / `STRATA_DEFAULTS=027`（9 スイッチ既定、`d1c309c7f`）= **45.58 tok/s**
- 目的: 「何回も読み直すのを直す（重複読み書き削減・融合）」および残りボトルネック（CPU 側 ~14 ms/window・GPU `post` ~13.4 ms/window・PCIe 待ち ~4 ms/window）に対する、実装コストは高いが改善が期待できる候補の整理（未実装・初期調査のみ）。

---

## 1. CPU エキスパートの `gate/up` → `SiLU*mul` → `quantize` → `down` 中間バッファ融合（最有力）

- **該当箇所**: `engine/src/kernels/cpu/pool.cpp`（L1208–L1233: mode 5 `gate/up` → `split_multi_` 書き出し → 量子化 → mode 6 `down`）、`engine/src/kernels/cpu/expert.cpp`
- **重複読み込みの正体**: 1 窓あたり ~14 ms を占める CPU エキスパート計算で、`gate/up` の出力を一度メモリ（`split_multi_`）へ書き出し、別フェーズで再量子化・再読み込みしている（`STRATA_QL_POOL_ONEPHASE=1` はスケジューリング融合のみで、中間バッファのメモリ往復自体は残る）。
- **期待効果（ESTIMATE）**: CPU 側 14 ms の 10〜20% 短縮 → 全体 **+4〜7%（+2〜3 tok/s）**。
- **実装コスト**: 高（AVX-512 カーネル内部のタイリング再設計と `tq_cpu` 出力レイアウト変更、`tq_cpu_parity` 検証が必要）。

## 2. GPU 側 `combine + dense`（`post` 13.4 ms/window）の隣接カーネル融合

- **該当箇所**: `engine/src/core/verify.cpp`（decode verify ループ）、`native_bf16.cu`、`native_dense.cpp`
- **重複読み込みの正体**: 各層で `RMSNorm` 出力を VRAM に書き出し、直後の GEMV（QKV / router / shared expert）が VRAM から即座に読み直している。RDNA3 は 64 MB Infinity Cache を持つが、複数カーネル間のグローバルメモリ往復とローンチ境界が残存している。
- **期待効果（ESTIMATE）**: GPU `post` 13.4 ms の 8〜15% 短縮 → 全体 **+3〜5%（+1.5〜2.5 tok/s）**。
- **実装コスト**: 高（HIP グラフ捕捉対象カーネルの書き換えと全ウィンドウサイズ 1〜12 でのビット同一性検証が必要）。

## 3. RX 7800 XT (gfx1101) 専用 `STRATA_QL_TQMIX_SMEM` の LDS / wave32 占有率チューニング

- **該当箇所**: `engine/src/kernels/iq_kernels.cu`（`STRATA_QL_TQMIX_SMEM` はセッション 1 の実測で 40.54 vs 42.45 tok/s = -4.5% のため gfx1101 既定から除外済み）
- **理由と伸びしろ**: R1Q2 コードブックを LDS にステージングしてグローバルメモリの重複読み込みを減らす狙い自体は合理的だが、gfx1101（wave32 / 30 CU）では LDS 消費増による occupancy 低下が勝って遅くなっていた。ブロックサイズ・LDS パディングを gfx1101 (wave32) 向けに再設計すれば、VRAM 常駐エキスパート（全体の ~75%）の計算を短縮できる可能性がある。
- **期待効果（ESTIMATE）**: 全体 **+2〜4%（+1〜2 tok/s）**。
- **実装コスト**: 中〜高（`iq_kernels.cu` の wave32 向け LDS レイアウト変更＋`tq_mix_parity --r1q2 --bih3 --kmix` 全通過が必要）。

## 4. CPU 側 R1Q2 / bih3 展開の Zen 5（Ryzen 7 9700X）専用マイクロカーネル化

- **該当箇所**: `engine/src/kernels/cpu/expert.cpp`（`tq_avx512` 実装）
- **理由と伸びしろ**: 現行の手書き AVX-512 カーネルは汎用 AVX-512 向けのアンロール幅・レジスタ配分で、Zen 5 特有の 2 ポート 512-bit FMA・高スループット `vpermb` / `vpdpbusd` や DDR5 レイテンシ向けプリフェッチ距離に特化していない。
- **期待効果（ESTIMATE）**: CPU エキスパート帯域・演算効率の改善 → 全体 **+3〜6%（+1.5〜2.5 tok/s）**。
- **実装コスト**: 高（イントリンシック／アセンブリ単位のプロファイリングと `tq_cpu_parity` 検証が必要）。
