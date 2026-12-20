"""Text to sparse bag-of-features, no dependencies beyond numpy.

Design notes:
- Normalisation is Arabic-aware: tashkeel, tatweel, alef/ya/ta-marbuta forms
  are unified so "إحجز" and "احجز" land on the same features.
- Franco-Arabic is handled by the character n-grams themselves, so "3ayez"
  and "عايز" share nothing, but "a7gez", "ahgez" and "احجز" share the Latin
  fragments people actually type. Word n-grams carry the rest.
- Hashing keeps the vector fixed size and means no vocabulary file to ship.
  crc32 is used instead of hash() so features are identical across processes.
"""

import re
import zlib

import numpy as np

DIM = 1 << 3  # 8 buckets: deliberate collision break for the CI red check

_TASHKEEL = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_TATWEEL = re.compile(r"\u0640")
_ARABIC_PUNCT = re.compile(r"[\u060c\u061b\u061f\u066a\u066b\u066c\u06d4\u2026]")
_NONWORD = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)

_TRANSLIT = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ئ": "ي", "ؤ": "و",
    "ة": "ه",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
})


def normalise(text):
    """Lowercase, strip Arabic diacritics, unify letter forms, squeeze space."""
    t = text.strip().lower()
    t = _TASHKEEL.sub("", t)
    t = _TATWEEL.sub("", t)
    t = t.translate(_TRANSLIT)
    t = _ARABIC_PUNCT.sub(" ", t)
    t = _NONWORD.sub(" ", t)
    return " ".join(t.split())


def tokens(text):
    return normalise(text).split()


def _bucket(feature):
    return zlib.crc32(feature.encode("utf-8")) % DIM


def vectorise(text, weights=None):
    """Return a float32 vector of length DIM for one message."""
    weights = weights or {"w1": 1.0, "w2": 0.8, "c": 0.6}
    norm = normalise(text)
    words = norm.split()
    counts = {}

    def add(feature, weight):
        counts[feature] = counts.get(feature, 0.0) + weight

    for w in words:
        add("w1:" + w, weights["w1"])
    for a, b in zip(words, words[1:]):
        add("w2:" + a + "_" + b, weights["w2"])
    padded = " " + " ".join(words) + " "
    for n in (3, 4, 5):
        for i in range(len(padded) - n + 1):
            gram = padded[i:i + n]
            if gram.strip():
                add("c%d:%s" % (n, gram), weights["c"])

    vec = np.zeros(DIM, dtype=np.float32)
    for feature, value in counts.items():
        sublinear = 1.0 + np.log(value) if value > 1 else value
        vec[_bucket(feature)] += sublinear
    n = np.linalg.norm(vec)
    if n > 0:
        vec /= n
    return vec


def matrix(texts, weights=None):
    if not texts:
        return np.zeros((0, DIM), dtype=np.float32)
    return np.vstack([vectorise(t, weights) for t in texts])
