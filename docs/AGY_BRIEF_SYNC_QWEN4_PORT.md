# AGY BRIEF — Qwen4-35B-A3B を Sync 軽量化環境へ移植する

> **SUPERSEDED (2026-12-04, pen の方針変更)**: Qwen4 移植は Sync 側ではなく
> Strata 側で行うことになった。本ブリーフは実行しないこと。現行ブリーフは
> `pengin0503/Strata` の branch `ink-opt/qwen4-35b` にある
> `docs/AGY_BRIEF_QWEN4_PORT.md`。本書は経緯の記録としてのみ残す。

作成: 2026-12-04（Muse）。改訂: 2026-12-04 — 取り込み方式を「公式 safetensors から
パック作成」から「upstream PR #7774 の取り込み + GGUF 分割」に変更（理由は §0）。
前提資料: 同フォルダ `REPORT.md` / `PLAYBOOK.md`。
対象リポジトリ: アプリ `pengin0503/sync-strata`（PC: `K:\sync-strata`、branch `rx7800xt-opt`）、
エンジン `pengin0503/Strata` branch `sync-engine-gfx1101`。
着手タイミング: Inkling 側の最終計測が終わってから（pen 指示 2026-12-04）。
作業範囲の追加（pen 指示 2026-12-04）: Inkling 最適化の棚卸しと Qwen4 への
転用判定も本ブリーフの Step 0 として agy が行う（Muse は判定結果の検証のみ）。

Budget: max 2 fix rounds per step, max 240 minutes for this run. When the budget is
exhausted, stop, bring `PROGRESS.md` and `SUMMARY.md` up to date, and end with
`TASK_BLOCKED: budget exhausted`.

## 0. 前提（着手前に確認、無ければ TASK_BLOCKED）
- llama.cpp 参照計測が済んでいること: `K:\Qwen4-35B-A3B\RESULTS.md`（ベースライン + MTP ON の
  tok/s、日本語/コードの応答サンプル、VRAM/RAM）が存在する。これが正しさ照合の物差し。
  実測ヘッドライン（2026-12-04、llama.cpp b12973 Vulkan、UD-IQ3_S、32K）: decode
  35.2（日本語）/ 36.1（コード）tok/s、MTP ON で 36.3 / 40.8（コード +13%、受理率 90%）。
  RAM は 29.6–30.4 / 31.19 GB と逼迫（VRAM 専用 ~16.1 GB）— llama.cpp ルートの天井であり、
  本移植で RAM 効率を改善するのが主目的の一つ。全文は `docs/research/qwen4-llamacpp-results-2026-12-04.md`。
- 実 config は Muse が 2026-12-04 に公式リポジトリで確認済み（机上想定と一致）:
  40層 (GDN×3+QSA×1)×10 / hidden 2048 / 256 experts top-8 + shared / 語彙 248,320 /
  文脈 1,048,576 / hc_count 4 / n-gram 10,000,000 (layer 2) / MTP 1層 / BF16 113.68 GB。
  **机上想定との差分は Vision Encoder の追加のみ**（`Qwen4MoeForConditionalGeneration`）。
  初期移植では Vision は明示的に無効化し、テキストのみを対象とする。
- **方式変更の理由**: upstream（Niko1221/Strata）に PR #7774「qwen4exp: Qwen4-35B-A3B
  (q4_lite) support」（saatvik-viniak、2026-12-04、Open）が投稿された。公開 GGUF を
  再量子化せずバイト列のままエンジン配置に切り分ける方式で、公式 safetensors の
  DL（BF16 113.68 GB / FP8 60.2 GB）が不要になった。pen の PC は 60 GB を確保できず
  当初案は保留になっていたため、本ブリーフは PR 取り込み方式に切り替える。
  注意: PR の実測は V100（CUDA）のみで、HIP / gfx1101 は未検証。これが本作業の主リスク。

## Step 0. Inkling 最適化の棚卸しと Qwen4 転用判定（移植に先行）
背景: Inkling 2 Mini は実用投入前に Qwen4 が出たため、pen の方針は「Inkling の
最適化資産のうち Qwen4 に使える部分を移植する」に切り替わった（2026-12-04）。
この棚卸しが Step 1 以降の優先順位を決める。
- 入力: PC の Inkling 側リポジトリ `K:\Strata`（branch `ink-opt/all`）の計測記録。
  主な対象: `docs/research/kvq-ab-results.md`、two-tier KV の stage 結果
  （kvq-stage3-results / kvq-stage4-results）、Program A のスイッチ群
  （`STRATA_INK_KSPLITS16`、`STRATA_INK_FDOT2`、`STRATA_INK_TYPE_FAST2`）、
  MayaInk loadbatch（`mayaink-port/m-a-loadbatch`）、gfx1101 共通の調整
  （hipBLASLt テーブル、wave32 リチューン等）。
- 各項目について、実測値（あれば）を根拠に **transfer（そのまま）/ adapt（適合が必要）/
  dead（Qwen4 では不要）** を判定する。判定の観点: Qwen4 は GDN 主体＋疎な注意で
  KV 構造が違う、投機はネイティブ MTP が正道（DFlash2 系は dead）、量子化パックの
  詰めはモデル固有（dead）、カーネル調整と RAM ストリーミング手法は形状非依存の
  部分が transfer 候補。
- 成果物: `docs/research/qwen4-transfer-map.md`（sync-strata リポジトリ内）に
  項目ごとの表（項目 / Inkling での実測効果 / 判定 / Qwen4 での適用先ステップ）を書く。
  実測が無い項目は「未計測」と明記し、推測で transfer にしない。
- Step 1 以降はこのマップを入力として進める（transfer 項目は取り込み時に優先適用、
  adapt 項目は必要になった時点で個別に扱う）。

## 1. PR #7774 の取り込み（エンジン側）
- 新ブランチ `sync-opt/qwen4-35b` を `sync-engine-gfx1101` から切る。
- upstream PR #7774（Niko1221/Strata）の差分を取り込む。含まれるもの: q4_lite の
  形状宣言（in-file MTP の扱い）、`geometry_from_gguf` の nextn_predict_layers 読み取り、
  `qsa_pattn` の G 導出、`iq_pack` の結合テンソル分割（`qwen4_split_gguf.py`）、
  `tokenizer.ggml.pre 'qwen4'` の認識、`docs/QWEN4_35B.md`。
- Flash-Next の既存動作は bit 一致を維持すること（PR 自身の主張: Flash-Next ファイルは
  nextn キーを持たず n_mtp_layers=0 のまま。取り込み後に既存の検証で確認する）。
- HIP / gfx1101 でビルドが通らない箇所が出たら、最小限の適合修正に留める。
  同じエラーで2回失敗したら、その箇所を記録して停止する（カーネル新規開発はしない）。
- 形状の正しさは PR 側の宣言を正とする: 40層 (GDN 30 + QSA 10) / hidden 2048 /
  256 experts top-8 / 語彙 248,320 / n-gram テーブル (layer 2) / MTP は trunk 外。

## 2. パック作成（GGUF 分割、再量子化なし）
- 変換元は PC に既にある unsloth GGUF `K:\Qwen4-35B-A3B\UD-IQ3_S\`（00001+00002）。
  PR は Q4_K_M で開発されているため、まず IQ3_S で `qwen4_split_gguf.py` を試す。
  分割またはロードが量子化形式を理由に失敗した場合のみ、UD-Q4_K_M（約35 GB）を
  追加 DL して切り替える（その場合は SUMMARY に明記）。
- 分割は量子化バイト列を保持する（dequantize しない）。PLE テーブルは PR の方式通り
  元 shard 2 から `--ple-gguf` で読む。MTP ブロック（blk.40）は trunk から除外する。
- 配置: 既存 Sync の流儀（hot experts VRAM + 残り RAM ストリーミング、トランク VRAM、
  テーブル RAM）。文脈の初期値は 32K（スイープは Step 4）。

## 3. 検証ゲート（I7 手順、合格するまで Step 4 に進まない）
- llama.cpp 参照（RESULTS.md のサンプルと同一プロンプト）との照合: greedy で
  KLD / top-1 一致率を測る。
- 判定: KLD ≤ 0.006 級を合格目安とする。超えたら量子化を1段上げて再作成する
  （最大2ラウンド）。それでも超えたら TASK_BLOCKED で報告する。
- 生成の破綻（繰り返し・文字化け・needle 失敗）があれば、速くても不合格として
  前段の構成に戻す（fail closed）。

## 4. 初回計測（PC4 規律: raw 数値、1変数ずつ、ベースライン先行）
- 32K 文脈: prefill tok/s / decode tok/s / VRAM / RAM（MTP OFF → ON の順）。
- 文脈スイープ: 64K / 128K / 256K の decode と VRAM。
- Sync-M（現行主力、45.58 tok/s / template 027 + k8v4 + R7）との比較表を作る。
- 結果は本ブリーフと同じ場所の `PROGRESS.md` / `SUMMARY.md` に raw のまま記録する。

## ルール（全ステップ共通）
- If `PROGRESS.md` exists in the working directory, read it before doing anything
  and resume from the first incomplete step. Do not redo completed steps.
- Maintain `PROGRESS.md`: after each completed step, append the step name, what was
  done, files changed, and any test results. Update it before starting a long step.
- All deliverables are files (code changes as `implementation.patch` via `git diff`,
  plus a short `SUMMARY.md`). The final chat message is not a deliverable.
- End your final message with exactly `TASK_DONE` — or `TASK_BLOCKED: <one-line reason>`.
- Do not ask questions. Where the brief is ambiguous, take the most conservative
  reasonable interpretation and record the assumption in `PROGRESS.md`.
- Subagents allowed for independent subtasks inside ONE session; integrate their
  results yourself. Custom agents are banned (4x quota).
- If a tool call or command fails twice with the same error, stop that step, record
  what failed in `PROGRESS.md`, and report it in `SUMMARY.md`. Do not keep retrying.
- Do not weaken, delete, skip, or loosen any existing test, assertion, linter rule,
  or gate/CI configuration to make checks pass, and do not reduce the test count.
  If an existing test must change because this brief intentionally changes the
  behaviour it pins, justify it in `SUMMARY.md` (old / new / why).
- 新規スイッチは全て既定OFF。リリース・タグ・ストア提出はしない。
- ローカルでの Gradle 等のビルドは対象外（本作業はエンジン/パック側のみ）。
