"""Download the reference data and create a spelling-disjoint split."""

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .audit import iter_records, normalized_spelling

DATA_URL = "https://download.pytorch.org/tutorial/data.zip"
DATA_SHA256 = "fb317e80248faeb62dc25ef3390ae24ca34b94e276bbc5141fd8862c2200bff5"
PARTS = ("train", "validation", "test")


def download(destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"{destination} exists; use it or choose a new destination")
    with urlopen(DATA_URL, timeout=40) as response:
        archive = response.read(25_000_001)
    if hashlib.sha256(archive).hexdigest() != DATA_SHA256:
        raise ValueError("The downloaded archive does not match the verified SHA-256")
    destination.mkdir(parents=True)
    with ZipFile(io.BytesIO(archive)) as bundle:
        for filename in bundle.namelist():
            source = PurePosixPath(filename)
            if source.parts[:2] == ("data", "names") and len(source.parts) == 3 and source.suffix == ".txt":
                (destination / source.name).write_bytes(bundle.read(filename))


def read_split(directory: Path):
    data = {}
    for part in PARTS:
        with (directory / f"{part}.tsv").open(encoding="utf-8", newline="") as stream:
            data[part] = [(row["name"], row["label"]) for row in csv.DictReader(stream, delimiter="\t")]
    validate_split(data)
    return data


def validate_split(data) -> None:
    labels = {label for _, label in data["train"]}
    seen = set()
    if len(labels) < 2:
        raise ValueError("Training requires at least two categories")
    for part in PARTS:
        rows = data[part]
        if {label for _, label in rows} != labels:
            raise ValueError(f"Every split must contain all categories; check {part}")
        spellings = {normalized_spelling(name) for name, _ in rows}
        if seen.intersection(spellings):
            raise ValueError(f"Normalized spellings overlap in {part}")
        if any(not name for name in spellings) or len(rows) != len({(normalized_spelling(name), label) for name, label in rows}):
            raise ValueError(f"Empty names or repeated spelling-label pairs in {part}")
        seen.update(spellings)


def split_signature(data) -> str:
    signature = hashlib.sha256()
    for part in PARTS:
        encoded = json.dumps([part, data[part]], ensure_ascii=False, separators=(",", ":"))
        signature.update(encoded.encode("utf-8"))
    return signature.hexdigest()


def prepare(source: Path, destination: Path, seed: int) -> dict:
    if destination.exists():
        raise FileExistsError(f"{destination} exists; choose a new split directory")
    records = list(iter_records(source))
    rows = sorted({(normalized_spelling(name), label) for name, label in records})
    if not rows or any(not name for name, _ in rows):
        raise ValueError("The input must contain non-empty normalized names")
    names, labels = zip(*rows)
    counts = {label: labels.count(label) for label in sorted(set(labels))}
    if len(counts) < 2 or min(counts.values()) < 10:
        raise ValueError("The ten-fold split needs at least two labels and ten unique names per label")

    spellings = sorted(set(names))
    random_order = np.random.default_rng(seed).permutation(len(spellings))
    # Randomize group IDs before stratification to keep each group's counts tied to its ID.
    group_ids = dict(zip(spellings, random_order))
    groups = [group_ids[name] for name in names]
    folds = StratifiedGroupKFold(n_splits=10)
    fold_indices = [test_indices for _, test_indices in folds.split(np.zeros(len(rows)), labels, groups=groups)]
    indices = (np.concatenate(fold_indices[:8]), fold_indices[8], fold_indices[9])
    data = {part: [rows[int(i)] for i in sorted(idx)] for part, idx in zip(PARTS, indices)}
    validate_split(data)

    metadata = {
        "seed": seed,
        "original_rows": len(records),
        "original_by_label": dict(sorted(Counter(label for _, label in records).items())),
        "deduplicated_rows": len(rows),
        "unique_spellings": len(set(names)),
        "split_sha256": split_signature(data),
        "splits": {
            part: {"rows": len(items), "by_label": {
                label: sum(item_label == label for _, item_label in items) for label in counts
            }}
            for part, items in data.items()
        },
    }
    destination.mkdir(parents=True)
    for part, items in data.items():
        with (destination / f"{part}.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["name", "label"])
            writer.writerows(items)
    (destination / "split.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
