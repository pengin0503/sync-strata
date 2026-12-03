# AGY Brief — Sync PC 検証セッション 1（PR #1 の検証と A/B）

対象リポジトリ: `pengin0503/sync-strata`（ブランチ **`rx7800xt-opt`**）、engine サブモジュールは `pengin0503/Strata`。
対象機: この PC（Ryzen 7 9700X / 32 GB DDR5 / RX 7800 XT (gfx1101) / Windows 11）のみ。他の環境は考えない。

先に読むもの:
- `PROGRESS.md` / `SUMMARY.md`（この PC の実測記録）
- `docs/research/sync-decode-analysis.md`（decode 分析と候補の根拠）
- `docs/research/sync-pc-ab-protocol2.md`（9 スイッチ版 A/B 手順の正本。この brief の Step 4 はそれに従う。4 スイッチ版は `sync-pc-ab-protocol.md`）

## 絶対ルール

1. **2 回失敗で停止**: 同じステップで 2 回失敗したら、そのステップを打ち切り、理由を `PROGRESS.md` に書いて報告する
2. **テスト整合性**: テストやゲートを弱めない・スキップしない。仕様変更で直す場合は旧/新/理由を記録する
3. **数値は生のまま**: 良し悪し両方を `PROGRESS.md` / `SUMMARY.md` に追記する（この 2 ファイルは PC 側の記録。ここに書くのは PC の仕事）
4. **リリース/タグ禁止**

## Step 1 — アプリ側を最新化

- `git fetch origin` → `git switch rx7800xt-opt` → `git pull`（先端は `21020709` 以降のはず）
- `git submodule update --init --recursive`
- `refusal_reduction`: フォークの既定は on に変更済み（`cea402da`）。ただし設定ファイルに `off` が既に保存されているとそちらが勝つ。その場合は一度だけ `sync.cmd settings set refusal_reduction on` を実行する

## Step 2 — エンジン PR #1 の取得とビルド

- PR: https://github.com/pengin0503/Strata/pull/1（ブランチ `sync-opt/mmvf-rows-gfx1101` → `sync-engine-gfx1101`）
- engine 側で `git fetch origin sync-opt/mmvf-rows-gfx1101` してチェックアウトする（先端は 9 スイッチ版の `5ca50d94` 以降のはず）
- 既存のビルドツリーでビルドする（Zen 5 ネイティブ、`STRATA_PORTABLE=OFF`）

ビルド時間の注意（差分は `arch_defaults.cpp` とテストの 2 ファイルだけなので、本来は差分ビルドで数分の規模）:

- **再構成（cmake の再実行）や設定変更をしない**。前回のネイティブビルドと同じツリー・同じフラグのまま使う。設定が変わるとほぼ全量ビルドに戻る
- **ターゲットを絞る**: 全体（all）ではなく、必要なものだけビルドする（エンジン本体 + `arch_defaults_test` + `mmvf_rows_parity` + `qsa_slots_parity`）。並列は全コア使う（`--parallel`）
- ブランチの往復を繰り返さない（ヘッダーに触れるたび再ビルドが広がる）。このセッションでは PR ブランチに切り替えたらそのまま通す
- もし全量ビルドが必要な状態になっていたら、その旨と所要時間を `PROGRESS.md` に記録してから進める（黙って待ち続けない）

## Step 3 — パリティ / 単体テスト

- `ctest -R mmvf_rows_parity` → `0 mismatches` が必須
- `arch_defaults_test` → `arch_defaults_test: OK`
- `tq_mix_parity --r1q2 --bih3 --kmix`（QL_TQMIX_SMEM 用）があれば実行する
- 注意: `qsa_slots_parity_lanecell` / `qsa_merge_daily_parity` は CUDA 専用ビルドで、HIP のこの PC では作られない。LANECELL / MERGE_V2 の証明は A/B のトークン ID 一致が担う
- `STRATA_DEFAULTS=027` を付けた起動で、開始行に `strata: gfx1101 (RDNA3): 9 exact speed switches on by default` が出ること

## Step 4 — Sync-M A/B（`docs/research/sync-pc-ab-protocol2.md` の通り）

- 条件固定: Sync-M、64K、KV q4_0、R7、固定 3 プロンプト（JP_explain / EN_code / JP_math）、temperature 0
- **全アーム共通**: `--env STRATA_DEFAULTS=027 --env STRATA_PLE_AUTO_RAM=0`（テンプレートが `STRATA_DEFAULTS=026` を送るため、027 を付けないと gfx1101 の既定テーブル自体が空になり、スイッチが効かない）
- アーム: A0 全 ON（既定）/ A1〜A9 各スイッチを 1 つずつ OFF / A10 全 OFF（`STRATA_GFX11_DEFAULTS=0`）。詳細はプロトコル2
- **greedy のトークン ID が全アームで完全一致すること**。一致しないスイッチは不採用として記録する。特に `STRATA_HEAD_MIX_MULTI` は HIP で既定化された前例がない最高リスク枠なので、そのアーム（A9）を最優先で見る
- 記録: warmup、各プロンプトと総合の tok/s、`STRATA_VERIFY_PROFILE=1` の内訳行、`STRATA_QL_LAG=1` の `post`、空き VRAM / slots

## Step 5 — ゲート判定とマージ

- 全テスト合格 + トークン ID 一致 + 全 ON が全 OFF と比べて同等以上なら、PR #1 を `sync-engine-gfx1101` にマージし、`pengin0503/sync-strata` 側のサブモジュールポインタをそのマージコミットに更新してコミット・push する
- 特定のスイッチだけ遅い/不一致なら、そのスイッチだけを既定から外す追加コミットを PR ブランチに作ってからマージする（理由を `PROGRESS.md` に書く）
- テンプレートの `STRATA_DEFAULTS=026` は**今回変更しない**（A/B の結果を見て pen が判断する）

## Step 6 — 通常起動の確認

- マージ後のエンジンで Sync-M を通常起動（027 なし）し、従来通り動くことだけ確認する（026 の間は新既定が無効なのが現仕様で、異常ではない）

## 完了報告

- `PROGRESS.md` / `SUMMARY.md` に全ステップの生数値・判定・理由を追記し、push まで済ませる
- README の数値更新はこの brief の範囲外
