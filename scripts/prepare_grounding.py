"""Augment prepared JMultiWOZ training data with reproducible fictional facts."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random


# 架空の施設名・駅名を組み立てる部品
PLACES = ("青", "白", "赤", "黒", "緑", "金", "銀", "花", "月", "星", "雪", "風")
AREAS = ("東", "西", "南", "北", "中央", "上", "下", "新", "中", "本")
TRANSFERS = ("緑町駅", "月見駅", "花野駅", "星川駅", "雪谷駅", "風原駅")
HOURS = tuple(f"{hour}時" for hour in range(14, 21))
# 分割ごとの施設数。1 施設につき閉館時刻と乗換駅で 3 件ずつ作る
COUNTS = {"train": 60, "dev": 8, "test": 20}


def make_rows():
    # 1 つの質問に対し、値の違う追加情報 2 件と、答えのない追加情報 1 件を組にする
    rng = Random(0)
    names = [area + place for area in AREAS for place in PLACES]
    rng.shuffle(names)
    offset = 0
    for split, size in COUNTS.items():
        rows = []
        for index, name in enumerate(names[offset : offset + size], offset):
            for category, values in (("hours", HOURS), ("route", TRANSFERS)):
                first, second = rng.sample(values, 2)
                family = f"grounding-{category}-{index:03}"
                if category == "hours":
                    target = name + "館"
                    questions = (f"{target}は何時までですか？", f"{target}の閉館時刻を教えてください。")
                    contexts = [f"{target}は{value}に閉館します。" for value in (first, second)]
                    contexts.append(f"{target}には駐車場があります。")
                    answers = [f"{value}までです。" for value in (first, second)]
                else:
                    start, end = name + "公園駅", name + "港駅"
                    questions = (f"{start}から{end}へはどこで乗り換えますか？",
                                 f"{start}から{end}への行き方を教えてください。")
                    contexts = [f"{start}から{end}へは{value}で乗り換えます。" for value in (first, second)]
                    contexts.append(f"{start}の改札は1つです。")
                    answers = [f"{value}で乗り換えます。" for value in (first, second)]
                answers.append("資料からは分かりません。")
                question = questions[1] if split == "test" else questions[index % 2]
                required = (first, second, "分かりません")
                # 片方の値を答えるときは、もう片方の値や回答保留を含んではいけない
                forbidden = ([second, "分かりません"], [first, "分かりません"], list(values))
                for variant in range(3):
                    rows.append({
                        "id": f"{family}-{variant}",
                        "family": family,
                        "category": category,
                        "context": contexts[variant],
                        "messages": [
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": answers[variant]},
                        ],
                        "required": [required[variant]],
                        "forbidden": forbidden[variant],
                    })
        offset += size
        yield split, rows


def write_rows(output, rows, prefix=b""):
    # prefix に公開データを渡すと、その後ろに合成データを足して書き出す
    tail = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    data = prefix + tail.encode("utf-8")
    output.write_bytes(data)
    print(f"{output}: {len(data.splitlines())} rows, sha256 {hashlib.sha256(data).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jmultiwoz_train", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    public = args.jmultiwoz_train.read_bytes().rstrip(b"\n") + b"\n"
    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in make_rows():
        write_rows(args.output / f"grounding-{split}.jsonl", rows)
        if split == "train":
            write_rows(args.output / "mixed-train.jsonl", rows, public)


if __name__ == "__main__":
    main()
