"""Train, evaluate, and write data/model.npz plus data/metrics.json."""

import json
import os
import sys
import time
import zlib

import numpy as np

from . import data, features, rules
from .model import IntentModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(HERE, "data")
TEST_SHARE = 0.22


def split(rows, test_share=TEST_SHARE):
    """Deterministic per-intent split: same sentence always lands on the same side."""
    train, test = [], []
    for text, intent in rows:
        bucket = zlib.crc32((text + "|" + intent).encode("utf-8")) % 100
        (test if bucket < test_share * 100 else train).append((text, intent))
    return train, test


def prf(gold, pred, labels):
    out = {}
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return out


def summarise(gold, pred, labels):
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / len(gold)
    per = prf(gold, pred, labels)
    macro_f1 = sum(v["f1"] for v in per.values()) / len(per)
    return {"accuracy": acc, "macro_f1": macro_f1, "per_intent": per, "n": len(gold)}


def main(quiet=False):
    rows = data.rows()
    train, test = split(rows)
    labels = sorted({i for _, i in rows})
    label_index = {label: i for i, label in enumerate(labels)}

    t0 = time.time()
    X_train = features.matrix([t for t, _ in train])
    y_train = np.array([label_index[i] for _, i in train])
    model = IntentModel(labels=labels)
    model.fit(X_train, y_train, epochs=400, lr=0.05, l2=1e-4,
              verbose=not quiet)
    train_seconds = time.time() - t0

    X_test = features.matrix([t for t, _ in test])
    probs = model.predict_proba(X_test)
    pred = [labels[i] for i in probs.argmax(axis=1)]
    gold = [i for _, i in test]
    model_metrics = summarise(gold, pred, labels)

    rule_pred = [rules.predict(t)[0] for t, _ in test]
    rule_metrics = summarise(gold, rule_pred, labels)

    os.makedirs(DATA_DIR, exist_ok=True)
    model.save(os.path.join(DATA_DIR, "model.npz"))
    metrics = {
        "sentences": len(rows),
        "intents": len(labels),
        "train": len(train),
        "test": len(test),
        "train_seconds": round(train_seconds, 2),
        "params": model.meta()["params"],
        "dim": model.meta()["dim"],
        "model": model_metrics,
        "rules": rule_metrics,
    }
    with open(os.path.join(DATA_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)

    if not quiet:
        print(f"\n{len(rows)} sentences, {len(labels)} intents, {len(train)} train / {len(test)} test")
        print(f"trained {model.meta()['params']:,} parameters in {train_seconds:.1f}s on one CPU core\n")
        print(f"{'':22s}{'accuracy':>10s}{'macro F1':>10s}")
        print(f"{'this model':22s}{model_metrics['accuracy']:>10.3f}{model_metrics['macro_f1']:>10.3f}")
        print(f"{'keyword rules':22s}{rule_metrics['accuracy']:>10.3f}{rule_metrics['macro_f1']:>10.3f}")
        worst = sorted(model_metrics["per_intent"].items(), key=lambda kv: kv[1]["f1"])[:3]
        print("\nweakest intents:", ", ".join(f"{k} (F1 {v['f1']:.2f})" for k, v in worst))
    return metrics


if __name__ == "__main__":
    main(quiet="--quiet" in sys.argv)
