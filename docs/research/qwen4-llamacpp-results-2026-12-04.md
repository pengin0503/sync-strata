# Qwen4-35B-A3B 実機スモーク＆初回計測結果

## 計測環境・条件

- **日時**: 2026-12-04
- **環境**: Windows / Ryzen 7 9700X / RAM 32GB (OS認識 31.19 GB) / AMD Radeon RX 7800 XT (VRAM 16GB / 16368 MiB)
- **llama.cpp**: 公式リリース `b12973` (`llama-b12973-bin-win-vulkan-x64.zip`、`K:\llama-b12973` に展開)
- **モデル**:
  - `K:\Qwen4-35B-A3B\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf` (+ `00002-of-00002.gguf`)
  - `K:\Qwen4-35B-A3B\mmproj-BF16.gguf`
- **Vulkan デバイス確認**: `llama-server --list-devices` にて `Vulkan0: AMD Radeon RX 7800 XT (16368 MiB, 15408 MiB free)` を確認。起動時 Dedicated VRAM が約 16,118〜16,133 MiB に達しており、RX 7800 XT (Vulkan) での実行を確認。
- **待受ポート**: `--port` 未指定時、`b12973` の `llama-server` はデフォルトで `http://127.0.0.1:9931` にバインドされたため、同エンドポイント `/v1/chat/completions` へリクエストを送信。
- **生成条件**:
  - `thinking: デフォルトON (high) / max_tokens: 1024`
  - `chat_template_kwargs` は未送信
  - サンプリング設定はサーバー起動フラグ共通: `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`
  - 生成トークン数は `timings.predicted_n`（thinking 分を含む）を使用

### 起動コマンド

- **ベースライン**:
  ```powershell
  K:\llama-b12973\llama-server.exe -m K:\Qwen4-35B-A3B\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf --mmproj K:\Qwen4-35B-A3B\mmproj-BF16.gguf -ngl 999 -fa on --jinja -c 32768 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
  ```
- **MTP ON**:
  上記コマンドに `--spec-type draft-mtp --spec-draft-n-max 1` のみを追加。

---

## 比較表（ベースライン vs MTP ON）

### 推論速度・トークン数（raw 数値）

| プロンプト | 指標 | ベースライン | MTP ON (`draft-mtp`, `n-max=1`) |
| :--- | :--- | ---: | ---: |
| **a) 日本語** | `prompt_n` | 39 | 39 |
| | `cache_n` | 0 | 0 |
| | `prompt_ms` | 5317.597 | 1289.926 |
| | `prompt_per_second` (tok/s) | 7.3341398379756875 | 30.23429250980289 |
| | `predicted_n` | 1024 | 1024 |
| | `predicted_ms` | 29041.229 | 28215.967 |
| | `predicted_per_second` (tok/s) | 35.225781939187215 | 36.256067353637036 |
| | `draft_n` / `draft_n_accepted` | N/A | 611 / 412 (67.43%) |
| | `wall_ms` | 34383.2 | 29532.1 |
| | `finish_reason` | `length` | `length` |
| **b) コード** | `prompt_n` | 20 | 20 |
| | `cache_n` | 13 | 13 |
| | `prompt_ms` | 422.557 | 481.057 |
| | `prompt_per_second` (tok/s) | 47.330892636969686 | 41.575114799285736 |
| | `predicted_n` | 1024 | 1024 |
| | `predicted_ms` | 28362.423 | 25044.942 |
| | `predicted_per_second` (tok/s) | 36.06885067612171 | 40.84657093635913 |
| | `draft_n` / `draft_n_accepted` | N/A | 538 / 485 (90.15%) |
| | `wall_ms` | 28832.3 | 25595.3 |
| | `finish_reason` | `length` | `length` |

### VRAM / RAM 使用量（raw 数値）

※ Windows パフォーマンスカウンタ (`\GPU Adapter Memory(*)\Dedicated Usage`, `\GPU Adapter Memory(*)\Shared Usage`) および `Win32_OperatingSystem` / `llama-server` プロセスより取得。

| 条件 | タイミング | System RAM Used (GB / 31.19 GB) | llama-server WorkingSet (GB) | llama-server Private (GB) | Dedicated VRAM (MiB) | Shared VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **ベースライン** | 起動直後 (Idle) | 29.585 | 20.357 | 19.693 | 16123.3 | 4401.2 |
| | 生成中 (a: 日本語) | 29.915 | 20.717 | 19.999 | 16129.7 | 4499.6 |
| | 生成中 (b: コード) | 30.127 | 20.994 | 20.239 | 16133.2 | 4525.5 |
| **MTP ON** | 起動直後 (Idle) | 30.402 | 21.994 | 21.523 | 16118.4 | 5313.5 |
| | 生成中 (a: 日本語) | 30.325 | 22.156 | 21.624 | 16130.7 | 5479.4 |
| | 生成中 (b: コード) | 30.364 | 22.445 | 21.873 | 16130.7 | 5505.3 |

---

## 生成品質の確認・応答原文

### 1. ベースライン — a) 日本語

- **破綻チェック**: 繰り返し・文字化けによる破綻なし。ただし `max_tokens: 1024` すべてが `reasoning_content` で消費され、`content` は空のまま `finish_reason: length` で終了。また `reasoning_content` 内の下書きに一部簡体字（`对应`、`自信满々`）および英語混入（`トランス formatter`）あり。

#### `reasoning_content`（原文）
```text
The user asks in Japanese for an explanation of how large language models work, about 800 characters (字 = characters in Japanese). "800字程度" means about 800 Japanese characters. Let me write a clear, well-structured explanation in Japanese, roughly 800 characters.

Let me plan the content:
1. What is an LLM — a model that predicts the next word/token
2. Tokenization — splitting text into tokens
3. Embedding — turning tokens into vectors
4. Transformer architecture — self-attention mechanism, layers, context
5. Training — pre-training on massive text, next-token prediction, loss minimization
6. Fine-tuning — instruction tuning, RLHF
7. Generation — sampling, temperature, autoregressive
8. Limitations — hallucination, knowledge cutoff, not real reasoning/database

Target ~800 characters. Let me write and count roughly. Japanese characters — I'll aim for 750-850.

Let me draft:

---

**大規模言語モデルの仕組み**

大規模言語モデル（LLM）は、文章の中に「次にどの語が来やすいか」を統計的に学ぶ機械です。

まず入力された文章は、意味のかたまりである「トークン」に分割されます。一つのトークンは漢字一文字や単語、あるいは語の一部对应することもあり、これらは多次元の数値ベクトル（埋め込み表現）に変換されます。この時点では「王様」と「女王」が近い位置にあり、「猫」と無関係な語は遠い位置にあるといった、意味的な近さが数値として現れます。

中心となるのがトランス formatter（Transformer）という構造で、その核は「自己注意（self-attention）」機構です。文章内のすべてのトークンが互いに情報をやり取りし、「どの語がどの語に関係しているか」を重み付けして見ます。これにより「彼は銀行にお金を入れた」という文で、「銀行」が「お金」と強く結びついていることが計算できます。何層も積み重ねることで、文脈全体を踏まえた表現が作り上げられます。

学習段階では、インターネット上の膨大なテキストを与えられ、正解の次のトークンを当てる訓練を繰り返します。予測と正解のズレ（損失）を減らすよう、モデル内部の数千億規模のパラメータ（重み）が微調整されていきます。この過程で文法や事実関係、推論の手がかりまでが暗黙のうちに獲得されます。さらに、人間の評価データをもとに望ましい応答へ誘導する調整（RLHFなど）に加えられます。

推論時は、生成したトークンを追加で入力し、次のトークンを一語ずつ選び直して文章が形成されていきます。「確率的に選び直す」仕組みのため、同じ質問でも多少異なる返答になります。

なお、LLMは知識を保存したデータベースではなく、学んだパターンからもっともらしい文章を作り出す装置です。そのため、事実と異なる内容を自信满々に述べる「ハルシネーション」が起きやすく、最新情報や正確な計算が苦手です。仕組みを理解することは、こうした限界を知り、使いこなすうえで欠かせません。

---

Let me count roughly. I'll estimate: each paragraph ~150-200 chars. Let me count more carefully.

P1: 「大規模言語モデル（LLM）は、文章の中に「次にどの語が来やすいか」を統計的に学ぶ機械です。」 ~45字

P2: 「まず入力された文章は、意味のかたまりである「トークン」に分割されます。一つのトークンは漢字一文字や単語、あるいは語の一部に対応することもあり、これらは多次元の数値ベクトル（埋め込み表現）に変換されます。この時点では「王様」と「女王」が近い位置にあり、「猫」と無関係な語は遠い位置にあるといった、意味的な近さが数値として現れます。」 ~ let me count: 
"まず入力された文章は、意味のかたまりである「トークン」に分割されます。" = about 36
"一つのトークンは漢字一文字や単語、あるいは語の一部に対応することもあり、これらは多次元の数値ベクトル（埋め込み表現）に変換されます。" = about 64
"この時点では「王様」と「女王」が近い位置にあり、「猫」と無関係な語は遠い位置にあるといった、意味的な近さが数値として現れます。" = about 62
Total ~162

P3: 
"中心となるのがTransformerという構造で、その核は「自己注意（self-attention）」機構です。" ~50
"文章内のすべてのトークン
```

#### `content`（原文）
```text
（空文字列）
```

---

### 2. ベースライン — b) コード

- **破綻チェック**: 繰り返し・文字化け・破綻なし。`reasoning_content` 後に正しい Python コードが `content` に出力され、ヘルパー関数の途中で `max_tokens: 1024` (`finish_reason: length`) に到達。

#### `reasoning_content`（原文）
```text
The user asks for a Python function to merge two sorted linked lists. Straightforward coding task. I should provide clean code, with node definition, iterative approach (probably the most common and preferred — avoids recursion depth issues), explanation, complexity, and maybe a helper to build/print lists for testing, plus a recursive variant.

Let me write it well.

Key details:
- Use a dummy head to simplify.
- Handle None inputs.
- Preserve stability (use <= or < consistently).
- Optionally return a new list vs reuse nodes.

I'll provide:
1. ListNode definition
2. merge_two_lists iterative
3. Example usage with helper functions
4. Complexity notes
5. Recursive alternative
6. Maybe a variant that returns a new list without mutating inputs — but reusing nodes is standard. I can mention it.

Let me write the code carefully.

```python
from __future__ import annotations
from typing import Optional


class ListNode:
    """Singly linked list node."""
    __slots__ = ("val", "next")

    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next

    def __repr__(self):
        return f"ListNode({self.val})"


def merge_two_lists(a: Optional[ListNode], b: Optional[ListNode]) -> Optional[ListNode]:
    dummy = ListNode()
    tail = dummy

    while a and b:
        if a.val <= b.val:
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next

    tail.next = a if a is not None else b
    return dummy.next
```

Helper functions:

```python
def build(values):
    dummy = ListNode()
    tail = dummy
    for v in values:
        tail.next = ListNode(v)
        tail = tail.next
    return dummy.next


def to_list(node):
    out = []
    while node:
        out.append(node.val)
        node = node.next
    return out
```

Example usage:
```python
if __name__ == "__main__":
    l1 = build([1, 3, 5, 7])
    l2 = build([2, 3, 6])
    print(to_list(merge_two_lists(l1, l2)))  # [1, 2, 3, 3, 5, 6, 7]
```

Recursive version:
```python
def merge_recursive(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a.val <= b.val:
        a.next = merge_recursive(a.next, b)
        return a
    b.next = merge_recursive(a, b.next)
    return b
```

Notes: O(m+n) time, O(1) extra space for iterative; recursive uses O(m+n) stack. Reuses nodes (mutates pointers). If you need a copy, create new nodes.

Also mention merging k sorted lists / heapq.merge briefly maybe. Keep concise-ish but complete. Format with headers and code blocks.
```

#### `content`（原文）
```markdown
## Solution

```python
from __future__ import annotations
from typing import Optional


class ListNode:
    """Singly linked list node."""
    __slots__ = ("val", "next")

    def __init__(self, val=0, next: Optional["ListNode"] = None):
        self.val = val
        self.next = next


def merge_two_lists(a: Optional[ListNode],
                    b: Optional[ListNode]) -> Optional[ListNode]:
    """
    Merge two ascending-sorted linked lists into one sorted linked list.

    Reuses the existing nodes (re-links pointers), so both inputs are
    consumed. Returns None if both inputs are empty.

    Time:  O(m + n)
    Space: O(1) extra
    """
    dummy = ListNode()      # sentinel avoids special-casing the head
    tail = dummy

    while a is not None and b is not None:
        if a.val <= b.val:          # '<=' keeps the merge stable
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next

    # One list is exhausted; append whatever remains (possibly None)
    tail.next = a if a is not None else b

    return dummy.next
```

## Helpers and example

```python
def build(values) -> Optional[ListNode]:
    """Build a linked list from an iterable (test helper)."""
    dummy = tail = ListNode()
    for v in
```

---

### 3. MTP ON — a) 日本語

- **破綻チェック**: 繰り返し・文字化けによる破綻なし。`reasoning_content` 後に自然な日本語の `content` が出力開始され、途中で `max_tokens: 1024` (`finish_reason: length`) に到達。`reasoning_content` 内の下書きに一部簡体字（`统计的`）および英語混入（`thus`, `.pattern`）あり。

#### `reasoning_content`（原文）
```text
The user asks for an explanation of how large language models work, in Japanese, about 800 characters (字 = characters in Japanese). Let me write a clear, well-structured explanation of ~800 Japanese characters.

Let me aim for roughly 800 characters. That's a moderate length — maybe 4-6 paragraphs.

Content to cover:
1. What LLMs do: next-token prediction
2. Tokenization
3. Embeddings and vectors
4. Transformer architecture, self-attention, context
5. Training: pre-training on massive text, loss minimization; then fine-tuning/RLHF
6. Why "large" matters: emergent abilities, scaling laws
7. Limitations: hallucination, no true understanding, knowledge cutoff

Let me write it and count approximately. 800 Japanese characters is about 10-15 lines of text. Let me write roughly 800-900 characters.

Let me draft:

---

大規模言語モデル(LLM)の核心は、「次の言葉が何かを当てる」機械です。

まず文章は「トークン」という小さな単位(語や語の切れ端)に分割されます。次に、各トークンは数千〜数万個の数値の並び、つまり埋め込み表現に変換されます。この空間では、「王様」と「女王」、「東京」と「大阪」のように、意味が近いものが近くに配置されます。 thus 言語の意味がベクトル計算に置き換わるわけです。

その数値列を処理するのがトランスフォーマーという回路です。中心にあるのが「自己注意機構」で、各トークンが文章中の他のトークンをどのくらい参照すべきかを、重み付きで計算します。これにより、「これは」が過去のどの名詞を指しているかといった文脈依存の情報を、文章全体から集めて扱えます。重要なのは、この回路を何十層も積み重ねており、層を重ねるごとに「句のまとまり」「文法構造」「話題や意図」のような抽象的な特徴が段階的に形成されていく点です。

訓練では、膨大なテキストを大量に与え、正解の次のトークンを外して予測させ、外したトークンを予測できなかったペナルティ(損失)を指標に、回路内部の数千億個のパラメータ(重み)を微調整します。これを繰り返すうちに、単なる語の連打でなく、文法・事実関係・推論の手がかり・書き方の作法までが重みの中に统计的に符号化されます。人間が「規則」を教えたのではなく、統計的な.patternから自ら抽出したのです。近年はさらに、人間の評価データをもとに有用・安全な返答へ微調整される段階(RLHFなど)加わり、単に次を選ぶだけでなく「役に立つ応答」を生成できるようになります。

規模が重要なのは、パラメータとデータが増えるほど予測精度が滑らかに向上し(スケーリング則)、一定の規模を超えると翻訳や論理推論、コード生成といった、個別に教わっていない能力が現れるためです。

ただし仕組み上、モデルは「もっともらしい続き」を選ぶ装置であり、真偽を検証していません。不確実な場合でもそれらしい事実を生成する「ハルシネーション」は、この本質的な性質から生じる課題です。

---

I should clean up. Let me finalize and check length ~800.

I'll write it in clean Japanese without errors. Let me estimate: each paragraph above ~150-200 chars. Total probably ~850. Good.

I'll use minimal headings or just paragraphs. Maybe a few bold lead-ins would help readability, but the request is a 解説文 (explanatory essay), so flowing paragraphs are fine. I'll keep it as flowing prose with maybe light structure.

Let me write the final version.
```

#### `content`（原文）
```markdown
# 大規模言語モデルの仕組み

大規模言語モデル（LLM）の核心は、「次に続く言葉を当てる」という単純な作業の無限の反復です。

まず、入力された文章は「トークン」という小さな単位（語やその切れ端）に分割されます。次に、各トークンは数千〜数万個の数値の並び、すなわち埋め込みベクトルに変換されます。この空間では「王様」と「女王」、「東京」と「大阪」のように意味が近いものが近くに配置されるため、言語の意味がベクトル演算に置き換えられます。

数値列を処理するのが「トランスフォーマー」という回路で、その中心にあるのが自己注意機構です。各トークンが文章中の他のトークンをどの程度参照すべきかを重み付きで計算することで、「これは」という指示語が過去のどの名詞を指
```

---

### 4. MTP ON — b) コード

- **破綻チェック**: 繰り返し・文字化け・破綻なし。`reasoning_content` 後に Iterative / Recursive の両方を含む正しい Python コードが `content` に出力され、デモ部の途中で `max_tokens: 1024` (`finish_reason: length`) に到達。

#### `reasoning_content`（原文）
```text
The user wants a Python function to merge two sorted linked lists. Let me write a clean, well-documented solution.

I should provide:
1. A Node class definition
2. The merge function (iterative approach with dummy head is cleanest)
3. Maybe recursive version too
4. Example usage

Let me write good code.

Standard approach: use a dummy head node, iterate comparing values, attach smaller node, advance pointers. Then attach remainder.

Let me write it carefully.

```python
class Node:
    """Singly linked list node."""
    __slots__ = ("val", "next")

    def __init__(self, val, next=None):
        self.val = val
        self.next = next

    def __repr__(self):
        return f"Node({self.val})"


def merge_two_sorted(a, b):
    """
    Merge two ascendingly sorted singly linked lists into one sorted list.

    Time:  O(n + m)
    Space: O(1) auxiliary
    """
    dummy = Node(0)          # sentinel so we don't special-case the head
    tail = dummy

    while a and b:
        if a.val <= b.val:   # '<=' keeps the merge stable
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next

    tail.next = a or b       # one list is exhausted; append the remainder
    return dummy.next
```

Then a helper to build list from Python list and print.

Also recursive version:

```python
def merge_recursive(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a.val <= b.val:
        a.next = merge_recursive(a.next, b)
        return a
    b.next = merge_recursive(a, b.next)
    return b
```

Note recursion depth O(n+m).

Example usage with printing.

Let me also mention it works with any comparable values (e.g., strings) and works with a `sorted` key... not needed.

I'll add a helper for building/printing and a demo.

Keep formatting reasonable with a couple of sections.
```

#### `content`（原文）
```markdown
## Iterative solution (preferred)

```python
class Node:
    """A node in a singly linked list."""
    __slots__ = ("val", "next")

    def __init__(self, val, next=None):
        self.val = val
        self.next = next


def merge_two_sorted(a, b):
    """
    Merge two ascendingly sorted singly linked lists into a single sorted list.

    Args:
        a, b: Node heads of the two lists (either may be None).

    Returns:
        Node: Head of the merged, sorted list. The input nodes are reused
              (not copied), so the original lists are destroyed.

    Time:  O(n + m)
    Space: O(1) auxiliary (no extra nodes allocated)
    """
    dummy = Node(0)      # sentinel avoids special-casing the head
    tail = dummy

    while a is not None and b is not None:
        if a.val <= b.val:          # '<=' rather than '<' keeps it stable
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next

    tail.next = a if a is not None else b   # append whichever list remains
    return dummy.next
```

## Recursive alternative

```python
def merge_two_sorted_recursive(a, b):
    """Same result, but O(n + m) call-stack depth."""
    if a is None:
        return b
    if b is None:
        return a
    if a.val <= b.val:
        a.next = merge_two_sorted_recursive(a.next, b)
        return a
    else:
        b.next = merge_two_sorted_recursive(a, b.next)
        return b
```

## Helpers & demo

```python
def from_list(values):
    """Build a linked list from a Python list."""
    dummy = tail = Node(0)
    for v in values:
        tail.next = tail = Node(v)
    return dummy.next


def to_list(head):
    """Convert a linked list back to a Python list."""
    out = []
    while head:
        out.append(head.val)
        head = head.next
    return out


if __name__ == "__main__":
    l1 = from_list([1, 3, 5, 7, 9])
    l2
```
