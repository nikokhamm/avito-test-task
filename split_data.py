"""Детерминированное разбиение train.csv по категории и наличию цены."""

import csv
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from random import Random


def main(data_dir: Path = Path("data"), seed: int = 42) -> None:
    with (data_dir / "train.csv").open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        rows = list(reader)
        fields = reader.fieldnames

    # Повторные диалоги оставляем целиком в train, включая разные разметки.
    ids = Counter(r["chat_id"] for r in rows)
    texts = Counter(r["payload"] for r in rows)

    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["vertical"], row["target"] != "NONE"].append(i)

    # Распределяем остатки по наибольшим дробным частям до ровно ceil(15%).
    n = ceil(len(rows) * 0.15)
    sizes = {k: len(v) * n // len(rows) for k, v in groups.items()}
    order = sorted(groups, key=lambda k: len(groups[k]) * n % len(rows), reverse=True)
    for key in order[:n - sum(sizes.values())]:
        sizes[key] += 1

    rng = Random(seed)
    held_out = set()
    for key, indices in groups.items():
        unique = [
            i for i in indices
            if ids[rows[i]["chat_id"]] == 1 and texts[rows[i]["payload"]] == 1
        ]
        held_out.update(rng.sample(unique, sizes[key]))

    for filename, calibration in (("train_split.csv", False), ("calibration.csv", True)):
        path = data_dir / filename
        subset = [r for i, r in enumerate(rows) if (i in held_out) == calibration]
        with path.open("w", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=fields)
            writer.writeheader()
            writer.writerows(subset)
        print(f"{path} | диалогов {len(subset)}")


if __name__ == "__main__":
    main()
