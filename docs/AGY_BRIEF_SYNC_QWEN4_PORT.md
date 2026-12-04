# AGY BRIEF — Qwen4-35B-A3B を Sync 軽量化環境へ移植する

作成: 2026-12-04（Muse）。前提資料: 同フォルダ `REPORT.md` / `PLAYBOOK.md`。
対象リポジトリ: アプリ `pengin0503/sync-strata`（PC: `K:\sync-strata`、branch `rx7800xt-opt`）、
エンジン `pengin0503/Strata` branch `sync-engine-gfx1101`。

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

## 1. 形状プラミング（エンジン側）
- 新ブランチ `sync-opt/qwen4-35b` を `sync-engine-gfx1101` から切る。
- 35B-A3B の形状を **既定OFFの形状スイッチ** として追加する。Flash-Next の既存動作は
  bit 一致を維持すること（スイッチOFF時に既存パスと同一になることを差分で示す）。
- 形状パラメータ: 層パターン (GDN3+QSA1)×10、256 experts / top-8、hidden 2048、
  語彙 248,320、n-gram テーブル (10M rows, layer 2)、QSA indexer 予算 2,048、MTP 1層。
- GDN / QSA / GR / PLE のカーネル新規開発はしない（Flash-Next 用の既存実装を使う）。
  形状が合わず既存カーネルで処理できない箇所が出たら、その箇所だけを記録して停止する。

## 2. パック作成
- 変換元は公式 `Qwen/Qwen4-35B-A3B` の safetensors（BF16 113.68 GB。ディスクが
  厳しければ公式 FP8 60.2 GB を変換元としてよい。その場合は SUMMARY に明記）。
  unsloth GGUF は変換元にしない（llama.cpp 参照専用）。
- 量子化の初期値（方式 iii ハイブリッド）: トランク IQ3〜Q4 級 / routed experts IQ3 /
  n-gram テーブル 4bit級以上で RAM 常駐（過激な量子化をしない）。
- 配置: hot experts VRAM 常駐 + 残り RAM ストリーミング、トランク VRAM、テーブル RAM。
  文脈の初期値は 32K（スイープは Step 4）。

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
