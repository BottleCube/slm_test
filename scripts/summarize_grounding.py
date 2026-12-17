"""Summarize paired grounding checks from chat-eval JSON reports."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize(report):
    # 同じ質問の 3 件（値 A・値 B・答えなし）を 1 組にまとめて集計する
    groups = defaultdict(dict)
    for row in report["responses"]:
        family, variant = row["id"].rsplit("-", 1)
        groups[family][variant] = row

    metrics = defaultdict(int)
    for rows in groups.values():
        first, second, missing = (rows[variant] for variant in ("0", "1", "2"))
        category = first["category"]
        metrics[f"{category}_pairs"] += 1
        # A と B の両方で正しい値を返して止まれば、差し替え成功
        switched = all(row.get("constraints_pass") and row.get("stop") == "eot" for row in (first, second))
        abstained = missing.get("constraints_pass") and missing.get("stop") == "eot"
        metrics[f"{category}_switch"] += int(bool(switched))
        metrics["abstained"] += int(bool(abstained))
        metrics["groups"] += 1
        metrics["all_three"] += int(bool(switched and abstained))

    return {"cases": report["summary"]["cases"], "exact_match": report["summary"]["exact_match"],
            "normal_stop": report["summary"]["normal_stop"], **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps({"report": str(path), **summarize(report)}))


if __name__ == "__main__":
    main()
