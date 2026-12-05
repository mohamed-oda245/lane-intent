"""A small softmax classifier over the hashed features, trained with Adam.

Why not a fine-tuned transformer: this repo has to run on a laptop with no GPU
and no API key, and the honest claim we want to make is "a tiny model that
generalises past our keyword rules", with numbers to back it. The transformer
upgrade path lives in tools/lora_qwen.py and is documented in the README.
"""

import json
import os

import numpy as np

from . import features

SEED = 7


class IntentModel:
    def __init__(self, labels=None, W=None, b=None, threshold=0.35):
        self.labels = labels or []
        self.W = W
        self.b = b
        self.threshold = threshold

    # ---------- training ----------

    def fit(self, X, y, epochs=400, lr=0.05, l2=1e-4, seed=SEED, verbose=False):
        rng = np.random.default_rng(seed)
        n, d = X.shape
        k = len(self.labels)
        Y = np.zeros((n, k), dtype=np.float32)
        Y[np.arange(n), y] = 1.0
        self.W = rng.normal(0, 0.01, size=(d, k)).astype(np.float32)
        self.b = np.zeros(k, dtype=np.float32)
        mW = np.zeros_like(self.W)
        vW = np.zeros_like(self.W)
        mb = np.zeros_like(self.b)
        vb = np.zeros_like(self.b)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, epochs + 1):
            logits = X @ self.W + self.b
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            grad = (probs - Y) / n
            gW = X.T @ grad + l2 * self.W
            gb = grad.sum(axis=0)
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mh = mW / (1 - beta1 ** step)
            vh = vW / (1 - beta2 ** step)
            mhb = mb / (1 - beta1 ** step)
            vhb = vb / (1 - beta2 ** step)
            self.W -= lr * mh / (np.sqrt(vh) + eps)
            self.b -= lr * mhb / (np.sqrt(vhb) + eps)
            if verbose and step % 100 == 0:
                acc = (probs.argmax(axis=1) == y).mean()
                print(f"  step {step:4d}  loss {-np.log(probs[np.arange(n), y] + 1e-9).mean():.3f}  train acc {acc:.3f}")
        return self

    # ---------- inference ----------

    def predict_proba(self, X):
        logits = X @ self.W + self.b
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict_one(self, text):
        """Return (intent, confidence, top3). Below the threshold: 'unclear'."""
        probs = self.predict_proba(features.vectorise(text)[None, :])[0]
        order = np.argsort(probs)[::-1][:3]
        top3 = [(self.labels[i], float(probs[i])) for i in order]
        best, conf = top3[0]
        if conf < self.threshold:
            return "unclear", conf, top3
        return best, conf, top3

    # ---------- persistence ----------

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, W=self.W, b=self.b,
                 labels=np.array(self.labels),
                 threshold=np.array([self.threshold]))
        return path

    @classmethod
    def load(cls, path):
        data = np.load(path if path.endswith(".npz") else path + ".npz", allow_pickle=False)
        return cls(labels=[str(x) for x in data["labels"]], W=data["W"], b=data["b"],
                   threshold=float(data["threshold"][0]))

    def meta(self):
        return {"labels": self.labels, "dim": int(self.W.shape[0]),
                "params": int(self.W.size + self.b.size), "threshold": self.threshold}
