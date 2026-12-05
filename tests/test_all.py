"""Tests for the intent model. Plain python, no framework.

    python -m tests.test_all          # prints "N checks passed, 0 failed"

Every check states what it is checking. The accuracy guards are deliberately
loose (they fail only if the model breaks badly); the real numbers live in
data/metrics.json and the README.
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from intent import data, features, rules, train  # noqa: E402
from intent.model import IntentModel  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(HERE, "data", "model.npz")
METRICS_PATH = os.path.join(HERE, "data", "metrics.json")

passed = 0
failed = 0
failures = []


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        failures.append(f"{name}  {detail}")


def main():
    # ---------- data ----------
    rows = data.rows()
    check("dataset has at least 900 sentences", len(rows) >= 900, f"got {len(rows)}")
    check("dataset covers 20 intents", len({i for _, i in rows}) == 20)
    check("every intent has at least 25 sentences",
          min(len([1 for _, i in rows if i == intent]) for intent in data.INTENTS) >= 25)
    texts = [t for t, _ in rows]
    check("no duplicate sentences", len(texts) == len(set(texts)))
    check("every sentence is non-empty", all(t.strip() for t in texts))

    # ---------- normalisation ----------
    check("tashkeel is stripped", features.normalise("أَهْلاً") == "اهلا")
    check("alef forms unify", features.normalise("إحجز آحجز أحجز") == "احجز احجز احجز")
    check("ta marbuta unifies to ha", features.normalise("طاولة") == "طاوله")
    check("Arabic-Indic digits become ascii", features.normalise("٤ افراد") == "4 افراد")
    check("punctuation is squeezed out", features.normalise("بكام؟!") == "بكام")
    check("latin case is folded", features.normalise("HELLO") == "hello")

    # ---------- features ----------
    v = features.vectorise("عايز أحجز طاولة بكرة")
    check("vector has the declared width", v.shape == (features.DIM,))
    check("vector is non-empty", int((v > 0).sum()) > 20)
    check("vector is L2 normalised", abs(float(np.linalg.norm(v)) - 1.0) < 1e-5)
    check("same text gives the same vector",
          np.allclose(features.vectorise("hello"), features.vectorise(" hello ")))
    check("different text gives a different vector",
          not np.allclose(features.vectorise("بكام"), features.vectorise("فين")))
    check("empty text gives a zero vector",
          float(np.linalg.norm(features.vectorise(""))) == 0.0)
    check("matrix stacks rows", features.matrix(["a", "b", "c"]).shape == (3, features.DIM))

    # ---------- trained artefacts ----------
    check("model file exists (run python -m intent.train)", os.path.exists(MODEL_PATH))
    model = IntentModel.load(MODEL_PATH)
    check("model knows 20 labels", len(model.labels) == 20)
    check("model threshold is set", 0 < model.threshold < 1)

    # ---------- golden cases ----------
    golden = [
        ("عايز أحجز طاولة بكرة", "book"),
        ("3ayez a7gez viewing lel sha22a", "book"),
        ("بكام الاشتراك الشهري", "price"),
        ("bekam el table", "price"),
        ("بتقفلوا امتى", "hours"),
        ("btft7o emta", "hours"),
        ("فين المكان", "location"),
        ("feen el makan", "location"),
        ("عايز ألغي الحجز", "cancel"),
        ("فيه مواعيد فاضية بكرة", "availability"),
        ("ممكن أكلم موظف", "human"),
        ("3ayez akalem 7ad", "human"),
        ("الخدمة سيئة جدا", "complaint"),
        ("ايه الموجود في المنيو", "services"),
        ("اسمي أحمد ورقمي 01001234567", "details"),
        ("تمام ماشي", "confirm"),
        ("لأ مش عايز", "deny"),
        ("شكرا يا باشا", "thanks"),
        ("shokran ya basha", "thanks"),
        ("انت مين", "offtopic"),
        ("بتوصلوا للمعادي", "delivery"),
        ("عايز أجرب جلسة", "trial"),
        ("ميزانيتي ٢ مليون", "budget"),
        ("ابعتلي صور الشقة", "photos"),
        ("مش عايز رسايل تاني", "stop"),
        ("blash rasayl", "stop"),
        ("my budget is 2 million", "budget"),
        ("what are your hours", "hours"),
    ]
    for text, expected in golden:
        intent, confidence, _ = model.predict_one(text)
        check(f"golden: {text!r} -> {expected}", intent == expected, f"got {intent} ({confidence:.2f})")

    # ---------- confidence behaviour ----------
    intent, confidence, top3 = model.predict_one("qwerty zxcvbn")
    check("gibberish falls back to unclear", intent == "unclear", f"got {intent} ({confidence:.2f})")
    check("top3 always has three entries", len(top3) == 3)
    check("top3 is sorted by probability", top3[0][1] >= top3[1][1] >= top3[2][1])
    probs = model.predict_proba(features.vectorise("بكام")[None, :])[0]
    check("probabilities are a distribution", abs(float(probs.sum()) - 1.0) < 1e-5)

    # ---------- persistence ----------
    tmp = os.path.join(HERE, "data", "roundtrip.npz")
    model.save(tmp)
    again = IntentModel.load(tmp)
    same = all(model.predict_one(t)[0] == again.predict_one(t)[0] for t, _ in rows[:40])
    check("save and load give identical predictions", same)
    os.remove(tmp)

    # ---------- quality guards ----------
    metrics = json.load(open(METRICS_PATH, encoding="utf-8"))
    check("held-out accuracy is at least 0.75", metrics["model"]["accuracy"] >= 0.75,
          f"got {metrics['model']['accuracy']}")
    check("macro F1 is at least 0.75", metrics["model"]["macro_f1"] >= 0.75,
          f"got {metrics['model']['macro_f1']}")
    check("model beats the keyword rules on accuracy",
          metrics["model"]["accuracy"] > metrics["rules"]["accuracy"],
          f"{metrics['model']['accuracy']} vs {metrics['rules']['accuracy']}")
    check("model beats the keyword rules on macro F1",
          metrics["model"]["macro_f1"] > metrics["rules"]["macro_f1"])
    check("metrics state the split sizes", metrics["train"] + metrics["test"] == metrics["sentences"])

    # ---------- rules baseline behaves like a baseline ----------
    check("rules find a booking", rules.predict("عايز أحجز طاولة")[0] == "book")
    check("rules give up on gibberish", rules.predict("qwerty")[0] == "unclear")

    # ---------- server ----------
    port = 8199
    env = dict(os.environ, PORT=str(port))
    proc = subprocess.Popen([sys.executable, "-m", "intent.server"], cwd=HERE, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(40):
            try:
                with urllib.request.urlopen(base + "/", timeout=1) as r:
                    ready = r.status == 200
                    page = r.read().decode("utf-8")
                break
            except Exception:
                time.sleep(0.25)
        check("demo server serves the page", ready and "Lane intent model" in page)

        def post(payload):
            req = urllib.request.Request(base + "/api/predict", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3) as r:
                return json.loads(r.read().decode("utf-8"))

        out = post({"text": "عايز أحجز طاولة بكرة"})
        check("api classifies Arabic", out["intent"] == "book", str(out))
        out2 = post({"text": "3ayez a7gez table bokra"})
        check("api classifies Franco", out2["intent"] == "book", str(out2))
        check("api returns three ranked labels", len(out2["top3"]) == 3)
        check("api reports latency", isinstance(out2["ms"], (int, float)))

        try:
            post({"text": ""})
            check("api rejects empty text", False)
        except urllib.error.HTTPError as exc:
            check("api rejects empty text", exc.code == 400)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    print(f"{passed} checks passed, {failed} failed")
    if failures:
        print("\nfailures:")
        for f in failures:
            print("  -", f)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
