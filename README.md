# slm — Ollama で動く最小規模の言語モデル

PyTorch で Llama 互換の小さなモデルをゼロから学習し、GGUF に書き出して Ollama に登録する。

## 目的

1. 最小規模のモデルを作ってみる（デフォルト約 17 万パラメータ、F32 で約 0.7MB）
2. 1 文ずつ学習データを追加して、応答がどう変わるかを観察する

## 準備

```sh
uv sync
ollama serve   # 別ターミナル（Ollama.app が起動していれば不要）
```

## 使い方

```sh
uv run slm.py add "猫はかわいい。"     # 文を追加 → 学習 → ollama に slm:s001 として登録 → 評価
uv run slm.py add "今日は晴れです。"   # → slm:s002
uv run slm.py history                  # 評価プロンプトごとの応答の変化（* = 前回から変化）
ollama run slm:s002 "猫は"             # 任意のステップのモデルと直接対話（slm:latest は最新）
```

| コマンド | 内容 |
|---|---|
| `add "文"` | `data/sentences.txt` に追記し、全文で学習し直して記録する |
| `add-file a.txt` | ファイルを文に分割し、1 文ずつ `add` と同じ処理を繰り返す（`--all` で全文まとめて 1 ステップ） |
| `train` | 現在のデータで学習・登録だけ行う（記録しない） |
| `replay` | 1 文目から順に増やして全ステップを再実行（設定を変えて比較したいとき） |
| `history` | `results/history.jsonl` の内容を見やすく表示 |
| `generate "プロンプト"` | Ollama を通さず PyTorch で生成（変換の検証用） |

`add-file` の文分割: 改行で区切り、さらに `。！？!?` の後ろ（直後が `」』）)` なら区切らない）と、英文の「`. `」で区切る。`#` で始まる文は除外。

評価プロンプトは `data/prompts.txt`（1 行 1 プロンプト）。
モデルサイズや学習ステップは `--dim --layers --heads --ffn --ctx --steps --lr --seed` で変更できる。

## 対話実験

最短の動作確認では、挨拶・訂正・資料参照を含む8会話を学習する。

```sh
uv run slm.py chat-train data/chat/smoke.jsonl --ctx 128 --steps 250 --threads 2 --output chat-runs/smoke
uv run slm.py chat chat-runs/smoke --prompt 'こんにちは'
uv run slm.py chat chat-runs/smoke
uv run slm.py chat-eval chat-runs/smoke data/chat/smoke.jsonl --output chat-runs/smoke/eval.json
```

対話モードでは `/reset` で履歴を消去し、`/exit` で終了する。実験用の公開データは [JMultiWOZ 1.0](https://github.com/nu-dialogue/jmultiwoz) を使う。取得元、変換コマンド、出力のハッシュは[設計書](docs/dialogue-slm-design.md#主データは-jmultiwoz-10)にまとめている。

```sh
uv run slm.py chat-train /tmp/slm-jmultiwoz/train.jsonl --dev /tmp/slm-jmultiwoz/dev.jsonl --output chat-runs/jmultiwoz-500
uv run slm.py chat-eval chat-runs/jmultiwoz-500 /tmp/slm-jmultiwoz/test.jsonl --output chat-runs/jmultiwoz-500/test.json
uv run slm.py chat-export chat-runs/smoke
ollama create slm-chat:smoke -f chat-runs/smoke/Modelfile
ollama run slm-chat:smoke 'こんにちは'
```

学習では応答本文と発言終了トークンを教師にする。比較条件は `chat-train --loss all` で会話全体に切り替えられる。評価では各会話の最後の応答を、実際の履歴から生成する。応答数、停止理由、参照文との完全一致、ケース別の出力を JSON に記録する。[初回の検証メモ](docs/dialogue-slm-experiment-notes.md)

## 設計メモ

- **アーキテクチャ**: Llama（RMSNorm / RoPE / SwiGLU / bias なし）。llama.cpp・Ollama がそのまま読める
  `general.architecture = llama` の GGUF を `gguf` パッケージで直接書き出している（llama.cpp のクローンは不要）。
- **トークナイザ**: 文字単位。語彙は「特殊トークン 4 + バイトフォールバック 256 + 学習データの文字（初出順）」。
  文を追加しても既存 ID は変わらない。未知の文字はバイトに分解されるが、バイトは学習の正解に現れないため出力されない。
  （純粋なバイト単位だと、学習不足のモデルが 文字の途中のバイトを出力して文字化けするため、この方式にした。）
- **毎回ゼロから学習**: 各ステップは同じシード・同じステップ数で最初から学習し直す。違いが「データが 1 文増えたこと」だけになるようにするため。
- **補完モードのプロンプト形式**: プロンプトの続きを生成する（`TEMPLATE {{ .Prompt }}`、temperature 0）。対話モードは役割と発言の終わりを表すトークンを使う。
- **成果物**: `runs/sNNN/` に `model.pt`・`model.gguf`・`Modelfile`、`results/history.jsonl` に各ステップの応答を保存する。

## ライセンス

[0BSD](LICENSE)
