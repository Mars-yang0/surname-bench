"""Train the fixed baselines and recurrent models, then evaluate the holdout."""

import copy
import json
import platform
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import joblib
import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from torch import nn
from torch.utils.data import DataLoader

from .dataset import read_split, split_signature
from .metrics import describe_predictions, save_plots, scores
from .models import CharacterClassifier, ModelShape, collate, encode, make_vocabulary

DEFAULT_SEEDS = (42, 123, 2026)
BASELINE_C = (1, 4, 10)
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.0001
PATIENCE = 6
SHAPE = ModelShape()


def make_loader(names, targets, vocabulary, batch, seed=None):
    examples = [(encode(name, vocabulary), int(target)) for name, target in zip(names, targets)]
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(examples, batch_size=batch, shuffle=seed is not None, generator=generator, collate_fn=collate)


@torch.inference_mode()
def classify(model, loader):
    model.eval()
    return np.concatenate([model(tokens, lengths).argmax(dim=1).numpy() for tokens, lengths, _ in loader])


def train_baseline(pairs, weights):
    train_names, train_targets = pairs["train"]
    validation_names, validation_targets = pairs["validation"]
    candidates = []
    for strength in BASELINE_C:
        model = make_pipeline(
            TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=False, min_df=2, sublinear_tf=True),
            LogisticRegression(C=strength, class_weight=weights, max_iter=1200),
        )
        start = perf_counter()
        model.fit(train_names, train_targets)
        elapsed = perf_counter() - start
        validation = scores(validation_targets, model.predict(validation_names))
        linear = model[-1]
        candidates.append((model, {"C": strength, "validation": validation, "training_seconds": elapsed,
                                   "parameters": int(linear.coef_.size + linear.intercept_.size)}))
    winner = max(candidates, key=lambda item: item[1]["validation"]["macro_f1"])
    return winner, [info for _, info in candidates]


def fit_recurrent(kind, seed, pairs, weights, vocabulary, labels, batch, epochs):
    torch.manual_seed(seed)
    train = make_loader(*pairs["train"], vocabulary, batch, seed)
    validation = make_loader(*pairs["validation"], vocabulary, batch)
    model = CharacterClassifier(kind, len(vocabulary) + 2, len(labels), SHAPE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    class_weights = torch.tensor([weights[i] for i in range(len(labels))], dtype=torch.float32)
    loss_function = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")
    history = []
    best_f1 = -1
    best_epoch = 0
    checkpoint = None
    start = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = weight_sum = 0.0
        for tokens, lengths, targets in train:
            optimizer.zero_grad()
            batch_loss = loss_function(model(tokens, lengths), targets)
            batch_weight = class_weights[targets].sum()
            (batch_loss / batch_weight).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += batch_loss.detach().item()
            weight_sum += batch_weight.item()
        validation_metrics = scores(pairs["validation"][1], classify(model, validation))
        history.append({"epoch": epoch, "training_loss": loss_sum / weight_sum,
                        **{f"validation_{key}": value for key, value in validation_metrics.items()}})
        if validation_metrics["macro_f1"] > best_f1:
            best_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch
            checkpoint = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(checkpoint)
    info = {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
            "training_seconds": perf_counter() - start,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "validation": {key: history[best_epoch - 1][f"validation_{key}"] for key in ("accuracy", "macro_f1")}}
    return model, info, history


def aggregate(records):
    return {
        key: {"mean": mean([record["test"][key] for record in records]),
              "std": stdev([record["test"][key] for record in records]) if len(records) > 1 else None}
        for key in ("accuracy", "macro_f1")
    }


def run(data_path: Path, output: Path, epochs: int, seeds, batch: int, threads: int) -> dict:
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new run directory")
    raw = read_split(data_path)
    split = json.loads((data_path / "split.json").read_text(encoding="utf-8"))
    if split["split_sha256"] != split_signature(raw):
        raise ValueError("The split files do not match their manifest; regenerate the split")
    labels = sorted({label for _, label in raw["train"]})
    label_ids = {label: i for i, label in enumerate(labels)}
    pairs = {part: ([name for name, _ in rows], np.array([label_ids[label] for _, label in rows]))
             for part, rows in raw.items()}
    train_names, train_targets = pairs["train"]
    counts = np.bincount(train_targets)
    weights = {i: float(np.sqrt(counts.mean() / count)) for i, count in enumerate(counts)}
    vocabulary = make_vocabulary(train_names)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True)
    curves, representatives, totals = {}, {}, {}
    trained_models = {}

    print("Training character n-gram baseline", flush=True)
    (baseline, baseline_info), search = train_baseline(pairs, weights)
    joblib.dump(baseline, output / "ngram.joblib")
    for kind in ("rnn", "gru"):
        trained_models[kind] = []
        for seed in seeds:
            print(f"Training {kind.upper()} with seed {seed}", flush=True)
            model, info, history = fit_recurrent(kind, seed, pairs, weights, vocabulary, labels, batch, epochs)
            trained_models[kind].append((model, info))
            curves[(kind, seed)] = history
            filename = f"{kind}-{seed}.pt"
            torch.save({"state": model.state_dict(), "vocabulary": vocabulary, "labels": labels,
                        "kind": kind, "shape": SHAPE.__dict__}, output / filename)
            info["checkpoint"] = filename
            print(f"  validation Macro-F1 {info['validation']['macro_f1']:.4f} at epoch {info['best_epoch']}", flush=True)

    # Choose representative runs from validation before scoring the test set.
    selected = {kind: max(records, key=lambda item: item[1]["validation"]["macro_f1"])[1]["seed"]
                for kind, records in trained_models.items()}
    test_names, test_targets = pairs["test"]
    baseline_info["test"] = describe_predictions(test_names, test_targets, baseline.predict(test_names), labels)
    baseline_info["checkpoint"] = "ngram.joblib"
    representatives["ngram"] = baseline_info
    totals["ngram"] = aggregate([baseline_info])
    test_loader = make_loader(test_names, test_targets, vocabulary, batch)
    per_seed = {}
    for kind, records in trained_models.items():
        per_seed[kind] = []
        for model, record in records:
            record["test"] = describe_predictions(test_names, test_targets, classify(model, test_loader), labels)
            per_seed[kind].append(record)
            if record["seed"] == selected[kind]:
                representatives[kind] = record
        totals[kind] = aggregate(per_seed[kind])

    summary = {
        "labels": labels, "split": split, "summary": totals, "representatives": representatives,
        "config": {"device": "cpu", "epochs": epochs, "seeds": list(seeds), "batch_size": batch,
                   "threads": threads, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                   "patience": PATIENCE, "character_count": len(vocabulary), **SHAPE.__dict__},
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "scikit_learn": sklearn.__version__, "numpy": np.__version__, "machine": platform.machine()},
    }
    save_plots(output, labels, representatives, curves)
    summary["baseline_validation_search"] = search
    summary["recurrent_runs"] = per_seed
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(totals, indent=2), flush=True)
    return summary
