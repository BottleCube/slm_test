"""Prepare the pinned JMultiWOZ 1.0 dialogue subset for the SLM experiment."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


# 版を固定した JMultiWOZ_1.0.zip のハッシュ。違うファイルなら処理しない
SOURCE_SHA256 = "283dea36f5abeea8f016fea2bd4df4dfba67a40f89c4600e47ed701c57ea2bc2"
SPLIT_SIZES = {"train": 1000, "dev": 120, "test": 120}
ROLES = ("USER", "SYSTEM")
MAX_PAIRS = 4  # 1 会話あたり先頭から最大 4 往復
TOKEN_BUDGET = 512  # 学習時のコンテキスト長に収まるトークン数


def convert(name, dialogue, train_chars):
    # USER→SYSTEM の往復を、トークン数の上限に収まるところまで user/assistant に変換する
    domains = sorted(set(dialogue["goal"]) - {"general"})
    messages = []
    token_count = 1  # BOS
    turns = dialogue["turns"]
    for start in range(0, min(len(turns) - 1, 2 * MAX_PAIRS), 2):
        pair = turns[start : start + 2]
        if tuple(turn["speaker"] for turn in pair) != ROLES:
            break
        texts = [turn["utterance"].strip() for turn in pair]
        if not all(texts):
            break
        pair_tokens = 4  # Two role tokens and two end-of-turn tokens
        # 学習データにない文字はバイトに分解されるので、UTF-8 のバイト数で数える
        for content in texts:
            if train_chars is None:
                pair_tokens += len(content)
            else:
                normalized = content.replace(" ", "▁")
                pair_tokens += sum(1 if char in train_chars else len(char.encode("utf-8")) for char in normalized)
        if token_count + pair_tokens > TOKEN_BUDGET:
            break
        token_count += pair_tokens
        messages.extend({"role": role, "content": content} for role, content in zip(("user", "assistant"), texts))

    if messages:
        return {
            "id": name,
            "family": name,
            "category": "+".join(domains),
            "messages": messages,
        }
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        parser.exit(1, f"Unexpected source SHA-256: {digest}\n")

    with ZipFile(args.archive) as archive:
        dialogues = json.loads(archive.read("JMultiWOZ_1.0/dialogues.json"))
        splits = json.loads(archive.read("JMultiWOZ_1.0/split_list.json"))

    outputs = {}
    train_chars = None
    for split, limit in SPLIT_SIZES.items():
        # 会話 ID の SHA-256 順に並べ、毎回同じ会話を選ぶ
        names = sorted(splits[split], key=lambda name: hashlib.sha256(name.encode("utf-8")).digest())
        rows = []
        for name in names:
            row = convert(name, dialogues[name], train_chars)
            if row is not None:
                rows.append(row)
            if len(rows) == limit:
                break
        if len(rows) < limit:
            parser.exit(1, f"{split}: only {len(rows)} eligible conversations\n")
        if split == "train":  # dev/test のトークン数は train の文字集合で見積もる
            train_chars = {
                char
                for row in rows
                for message in row["messages"]
                for char in message["content"].replace(" ", "▁")
            }
        outputs[split] = rows

    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in outputs.items():
        data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
        encoded = data.encode("utf-8")
        output = args.output / f"{split}.jsonl"
        output.write_bytes(encoded)
        print(f"{output}: {len(rows)} conversations, sha256 {hashlib.sha256(encoded).hexdigest()}")


if __name__ == "__main__":
    main()
