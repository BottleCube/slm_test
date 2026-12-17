"""Train, run, and evaluate a Japanese dialogue SLM."""

import argparse
import hashlib
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from slm import BOS, EOS, Config, SLM, Tokenizer, export_gguf, fit_sequences


# 話者ごとの開始トークンと、発言の終わりを表すトークン。<|context|> は追加情報用
ROLE_PIECES = {"user": "<|user|>", "assistant": "<|assistant|>", "context": "<|context|>"}
END_PIECE = "<|end|>"
CONTROL_PIECES = [*ROLE_PIECES.values(), END_PIECE]
IGNORE = -100  # 損失を計算しない位置の教師ラベル


class ChatTokenizer(Tokenizer):
    """文字単位のトークナイザに、役割と発言終了の制御トークンを足したもの。"""

    def __init__(self, texts):
        super().__init__(texts)
        for piece in CONTROL_PIECES:
            self.ids[piece] = len(self.pieces)
            self.pieces.append(piece)

    @property
    def eot(self):
        return self.ids[END_PIECE]

    def message(self, role, content):
        # <|role|>本文<|end|> の形にする
        return [self.ids[ROLE_PIECES[role]], *self.encode(content), self.eot]


def load_conversations(path):
    # JSONL を読み、user と assistant が交互に並んだ会話かを検証する
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            name, messages = row["id"], row["messages"]
            context = row.get("context")
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("id must be a unique, nonempty string")
            if not isinstance(messages, list) or not messages or len(messages) % 2:
                raise ValueError("messages must contain complete pairs")
            for i, message in enumerate(messages):
                if message["role"] != ("user" if i % 2 == 0 else "assistant"):
                    raise ValueError("expected alternating user and assistant roles")
                if not isinstance(message["content"], str) or not message["content"].strip():
                    raise ValueError("message content must be a nonempty string")
            if context is not None and (not isinstance(context, str) or not context.strip()):
                raise ValueError("context must be a nonempty string when provided")
            for field in ("required", "forbidden"):
                if field in row and (
                    not isinstance(row[field], list)
                    or not all(isinstance(value, str) and value for value in row[field])
                ):
                    raise ValueError(f"{field} must be a list of nonempty strings")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        seen.add(name)
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no conversations")
    return rows


def context_prefix(tokenizer, context):
    # 追加情報があれば、会話より前に <|context|>…<|end|> として置く
    return [BOS, *tokenizer.message("context", context)] if context else [BOS]


def encode_conversation(tokenizer, row, response_only=True):
    # 入力 ID 列と教師ラベルを作る。response_only なら assistant の本文と <|end|> だけを教師にする
    ids = context_prefix(tokenizer, row.get("context"))
    labels = [IGNORE] * len(ids) if response_only else ids.copy()
    for message in row["messages"]:
        role = message["role"]
        tokens = tokenizer.message(role, message["content"])
        ids.extend(tokens)
        if not response_only:
            labels.extend(tokens)
        elif role == "assistant":
            labels.extend([IGNORE, *tokens[1:]])  # <|assistant|> 自体は入力側が与えるので教師にしない
        else:
            labels.extend([IGNORE] * len(tokens))
    return torch.tensor(ids), torch.tensor(labels)


def load_chat(path):
    # chat-train が保存した model.pt からモデルとトークナイザを復元する
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    tokenizer = ChatTokenizer([])
    tokenizer.pieces = checkpoint["pieces"]
    tokenizer.ids = {piece: index for index, piece in enumerate(tokenizer.pieces)}
    if not all(piece in tokenizer.ids for piece in CONTROL_PIECES):
        raise ValueError(f"{path}: not a dialogue checkpoint")
    model = SLM(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), tokenizer


@dataclass
class Reply:
    """1 回分の生成結果。stop は eot / eos / control / length のいずれか。"""

    text: str
    stop: str
    tokens: int
    dropped_pairs: int
    first_token_seconds: float
    seconds: float


@torch.inference_mode()
def reply(model, tokenizer, messages, context=None, max_new=64):
    # 最後のユーザー発話に対する返答を貪欲法で生成する
    prefix = context_prefix(tokenizer, context)
    latest = tokenizer.message("user", messages[-1]["content"])
    latest.append(tokenizer.ids[ROLE_PIECES["assistant"]])
    available = model.c.ctx - max_new + 1  # 生成分を残して入力に使える長さ
    if len(prefix) + len(latest) > available:
        raise ValueError("latest input and context do not fit with the generation budget")

    # コンテキストに収まる範囲で、新しい往復から順に履歴を残す
    pairs = []
    used = len(prefix) + len(latest)
    for i in range(len(messages) - 3, -1, -2):
        pair = []
        for message in messages[i : i + 2]:
            pair.extend(tokenizer.message(message["role"], message["content"]))
        if used + len(pair) > available:
            break
        used += len(pair)
        pairs.append(pair)
    ids = prefix + [token for pair in reversed(pairs) for token in pair] + latest
    dropped = (len(messages) - 1) // 2 - len(pairs)

    output = []
    role_ids = {tokenizer.ids[piece] for piece in ROLE_PIECES.values()}
    stop = "length"
    start = time.perf_counter()
    for index in range(max_new):
        next_id = int(model(torch.tensor([ids]))[0, -1].argmax())
        if index == 0:
            first = time.perf_counter() - start
        if next_id == tokenizer.eot:
            stop = "eot"
            break
        if next_id < 4 or next_id in role_ids:  # 特殊トークンや次の話者が出たら打ち切る
            stop = "eos" if next_id == EOS else "control"
            break
        output.append(next_id)
        ids.append(next_id)
    return Reply(tokenizer.decode(output), stop, len(output), dropped, first, time.perf_counter() - start)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def measure_dev(model, tokenizer, rows):
    # dev データの応答トークンあたりの平均 loss。コンテキストに収まらない会話は除く
    loss = 0.0
    tokens = 0
    skipped = 0
    for row in rows:
        ids, targets = encode_conversation(tokenizer, row)
        if len(ids) > model.c.ctx + 1:
            skipped += 1
            continue
        labels = targets[1:]
        logits = model(ids[:-1].unsqueeze(0))[0]
        loss += F.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="sum").item()
        tokens += int((labels != IGNORE).sum())
    return {"loss": loss / tokens if tokens else None, "target_tokens": tokens, "skipped": skipped}


def train_chat(args):
    # chat-train: 学習して model.pt と train.json（設定・データのハッシュ・loss）を保存する
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")
    if args.dim % args.heads or (args.dim // args.heads) % 2:
        raise ValueError("dim must be divisible by heads, and the head dimension must be even")
    if not (0 < args.lr < float("inf")):
        raise ValueError("learning rate must be finite and positive")
    training = load_conversations(args.data)
    dev = load_conversations(args.dev) if args.dev else []
    if {row["id"] for row in training} & {row["id"] for row in dev}:
        raise ValueError("train and dev share conversation IDs")
    texts = [message["content"] for row in training for message in row["messages"]]
    texts.extend(row["context"] for row in training if row.get("context"))
    tokenizer = ChatTokenizer(texts)  # 語彙は学習データの文字だけから作る
    config = Config(len(tokenizer), args.dim, args.layers, args.heads, args.ffn, args.ctx)
    examples = []
    for row in training:
        ids, labels = encode_conversation(tokenizer, row, args.loss == "response")
        if len(ids) <= config.ctx + 1:
            examples.append((ids, labels))
    if not examples:
        raise ValueError("no complete training conversations fit the context")
    print(f"training conversations: {len(examples)} (skipped {len(training) - len(examples)})")
    start = time.perf_counter()
    model, metrics = fit_sequences(examples, config, args.steps, args.lr, args.batch, args.seed)
    metadata = {
        "config": asdict(config),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_sha256": digest(args.data),
        "dev_sha256": digest(args.dev) if args.dev else None,
        "train_conversations": len(examples),
        "train_skipped": len(training) - len(examples),
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "seed": args.seed,
        "threads": args.threads,
        "loss_mode": args.loss,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in ("slm.py", "dialogue.py")},
        "train_seconds": time.perf_counter() - start,
        "train": metrics,
        "dev": measure_dev(model, tokenizer, dev) if dev else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # 途中で失敗しても中途半端な出力が残らないよう、一時ディレクトリに書いてから移動する
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        torch.save({"config": asdict(config), "pieces": tokenizer.pieces, "state_dict": model.state_dict()}, stage / "model.pt")
        write_json(stage / "train.json", metadata)
        stage.rename(args.output)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def chat(args):
    # chat: --prompt があれば 1 回だけ返答し、なければ対話モードで履歴を引き継ぐ
    model, tokenizer = load_chat(args.model)
    max_new = args.max_new or max(1, min(64, model.c.ctx // 4))
    if args.prompt is not None:
        print(reply(model, tokenizer, [{"role": "user", "content": args.prompt}], args.context, max_new).text)
        return
    messages = []
    while True:
        try:
            content = input("user> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if content == "/exit":
            return
        if content == "/reset":
            messages.clear()
            continue
        if not content:
            continue
        turn = {"role": "user", "content": content}
        try:
            answer = reply(model, tokenizer, [*messages, turn], args.context, max_new)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            continue
        print(f"assistant> {answer.text}")
        messages.extend((turn, {"role": "assistant", "content": answer.text}))


def evaluate(args):
    # chat-eval: 各会話の最後の応答を、それまでの履歴から生成して元の返答と比べる
    model, tokenizer = load_chat(args.model)
    max_new = args.max_new or max(1, min(64, model.c.ctx // 4))
    rows = load_conversations(args.data)
    if args.limit is not None:
        rows = rows[: args.limit]
    responses = []
    for row in rows:
        reference = row["messages"][-1]["content"]
        record = {"id": row["id"], "category": row.get("category"), "reference": reference}
        try:
            answer = reply(model, tokenizer, row["messages"][:-1], row.get("context"), max_new)
        except ValueError as exc:
            responses.append({**record, "skipped": str(exc)})
            continue
        record.update(asdict(answer), exact_match=answer.text == reference)
        # required の語をすべて含み、forbidden の語を含まなければ合格
        if "required" in row or "forbidden" in row:
            record["constraints_pass"] = (
                all(value in answer.text for value in row.get("required", []))
                and all(value not in answer.text for value in row.get("forbidden", []))
            )
        responses.append(record)
    scored = [row for row in responses if "stop" in row]
    summary = {
        "data_sha256": digest(args.data),
        "model_sha256": digest(args.model / "model.pt"),
        "max_new": max_new,
        "threads": args.threads,
        "cases": len(responses),
        "generated": len(scored),
        "skipped": len(responses) - len(scored),
        "normal_stop": sum(row["stop"] == "eot" for row in scored),
        "empty": sum(not row["text"] for row in scored),
        "exact_match": sum(row["exact_match"] for row in scored),
        "constraints_cases": sum("constraints_pass" in row for row in scored),
        "constraints_pass": sum(row.get("constraints_pass", False) for row in scored),
        "seconds": sum(row["seconds"] for row in scored),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, {"summary": summary, "responses": responses})
    print(json.dumps(summary, indent=2))


# Ollama 用の Modelfile。system メッセージを追加情報（<|context|>）として渡す
MODELFILE = '''FROM ./model.gguf
TEMPLATE """{{ range .Messages }}{{ if eq .Role "user" }}<|user|>{{ .Content }}<|end|>{{ else if eq .Role "assistant" }}<|assistant|>{{ .Content }}<|end|>{{ else if eq .Role "system" }}<|context|>{{ .Content }}<|end|>{{ end }}{{ end }}<|assistant|>{{ .Response }}"""
PARAMETER stop <|end|>
PARAMETER stop <|user|>
PARAMETER stop <|assistant|>
PARAMETER stop <|context|>
PARAMETER temperature 0
PARAMETER num_ctx {ctx}
PARAMETER num_predict 64
'''


def export_chat(args):
    # chat-export: GGUF と Modelfile を書き出し、ollama create で登録できるようにする
    model, tokenizer = load_chat(args.model)
    export_gguf(
        model,
        tokenizer,
        args.model / "model.gguf",
        controls=[tokenizer.ids[piece] for piece in CONTROL_PIECES],
        eot_id=tokenizer.eot,
    )
    (args.model / "Modelfile").write_text(MODELFILE.replace("{ctx}", str(model.c.ctx)), encoding="utf-8")
    print(args.model / "Modelfile")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def register_chat(commands):
    # slm.py のサブコマンドに chat-train / chat / chat-eval / chat-export を追加する
    train = commands.add_parser("chat-train", help="train a dialogue checkpoint from JSONL")
    train.add_argument("data", type=Path)
    train.add_argument("--dev", type=Path)
    train.add_argument("--output", type=Path, required=True)
    for flag, default in (("dim", 64), ("layers", 2), ("heads", 2), ("ffn", 256),
                          ("ctx", 512), ("steps", 500), ("batch", 16)):
        train.add_argument(f"--{flag}", type=positive_int, default=default)
    train.add_argument("--lr", type=float, default=0.003)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--loss", choices=("response", "all"), default="response")
    train.set_defaults(chat_func=train_chat)

    interactive = commands.add_parser("chat", help="generate replies with a dialogue checkpoint")
    interactive.add_argument("model", type=Path)
    interactive.add_argument("--prompt")
    interactive.add_argument("--context")
    interactive.set_defaults(chat_func=chat)

    test = commands.add_parser("chat-eval", help="evaluate the final reply of each conversation")
    test.add_argument("model", type=Path)
    test.add_argument("data", type=Path)
    test.add_argument("--output", type=Path)
    test.add_argument("--limit", type=positive_int)
    test.set_defaults(chat_func=evaluate)

    export = commands.add_parser("chat-export", help="export a dialogue checkpoint for Ollama")
    export.add_argument("model", type=Path)
    export.set_defaults(chat_func=export_chat)

    for parser in (train, interactive, test, export):
        parser.add_argument("--threads", type=positive_int, default=4)
    for parser in (interactive, test):
        parser.add_argument("--max-new", type=positive_int)


def run_chat(args, parser):
    torch.set_num_threads(args.threads)
    try:
        args.chat_func(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
