"""Summarize a name dataset before splitting or training."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata


def normalized_spelling(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name).casefold()
    return " ".join(normalized.split())


def iter_records(source: Path):
    if source.is_dir():
        files = sorted(source.glob("*.txt"))
        if not files:
            raise ValueError(f"{source}: expected per-category .txt files")
        for file in files:
            with file.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        yield line.strip(), file.stem
        return

    with source.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2 or not all(field.strip() for field in fields):
                raise ValueError(f"{source}:{line_number}: expected a name and label separated by one tab")
            name, label = fields
            yield name.strip(), label.strip()


def audit(source: Path) -> dict:
    label_counts = Counter()
    labels_by_spelling = defaultdict(set)
    duplicate_rows = 0

    for name, label in iter_records(source):
        spelling = normalized_spelling(name)
        known_labels = labels_by_spelling[spelling]
        if label in known_labels:
            duplicate_rows += 1
        known_labels.add(label)
        label_counts[label] += 1

    if not label_counts:
        raise ValueError(f"{source}: no name records found")

    return {
        "rows": sum(label_counts.values()),
        "categories": len(label_counts),
        "rows_by_category": dict(sorted(label_counts.items())),
        "unique_normalized_names": len(labels_by_spelling),
        "duplicate_name_label_rows": duplicate_rows,
        "names_with_multiple_labels": sum(
            len(labels) > 1 for labels in labels_by_spelling.values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Headerless name/label TSV or a directory of category text files")
    args = parser.parse_args()
    try:
        summary = audit(args.source)
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(2, f"Data audit failed: {error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
