"""Command line prediction.

    python -m intent.predict "عايز أحجز طاولة بكرة"
    python -m intent.predict --json "3ayez a7gez table bokra"
    python -m intent.predict --file messages.txt
"""

import argparse
import json
import os
import sys

from .model import IntentModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(HERE, "data", "model.npz")


def load(path=MODEL_PATH):
    return IntentModel.load(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify one message into a lane intent.")
    parser.add_argument("text", nargs="*", help="the message to classify")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    parser.add_argument("--file", help="read one message per line from this file")
    parser.add_argument("--model", default=MODEL_PATH)
    args = parser.parse_args(argv)

    if not os.path.exists(args.model if args.model.endswith(".npz") else args.model + ".npz"):
        print("no trained model yet: run  python -m intent.train  first", file=sys.stderr)
        return 2
    model = load(args.model)

    texts = []
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            texts = [line.strip() for line in fh if line.strip()]
    if args.text:
        texts.append(" ".join(args.text))
    if not texts:
        parser.print_help()
        return 1

    results = []
    for text in texts:
        intent, confidence, top3 = model.predict_one(text)
        results.append({"text": text, "intent": intent, "confidence": round(confidence, 3),
                        "top3": [{"intent": i, "p": round(p, 3)} for i, p in top3]})

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2))
        return 0

    for row in results:
        print(f"{row['intent']:12s} {row['confidence']:.2f}   {row['text']}")
        print("             next: " + ", ".join(f"{t['intent']} {t['p']:.2f}" for t in row["top3"][1:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
