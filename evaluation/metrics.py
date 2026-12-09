"""
evaluation/metrics.py - Pure-Python metric functions (no numpy/sklearn needed).

WHAT THIS FILE DOES
    Small, well-tested helpers that turn a list of predictions into numbers:
    accuracy, top-k accuracy, macro-F1, confusion matrix, calibration error
    (ECE), accuracy-vs-coverage, word error rate and clue grounding.
    Nothing here runs a model, so it is fast and easy to unit-test.

READ NEXT: evaluation/run_eval.py
"""

import importlib
import re

config = importlib.import_module("01_config")

# Friendly names people type in labels.csv -> the model's own label.
ALIASES = {
    "american": "us", "usa": "us", "united states": "us", "united states english": "us",
    "canadian": "canada", "canadian english": "canada",
    "british": "england", "english": "england", "uk": "england", "england english": "england",
    "scottish": "scotland", "scottish english": "scotland",
    "welsh": "wales", "welsh english": "wales",
    "irish": "ireland", "irish english": "ireland",
    "australian": "australia", "australian english": "australia",
    "new zealand": "newzealand", "new zealander": "newzealand",
    "india": "indian", "south asian": "indian",
    "filipino": "philippines", "singaporean": "singapore", "malaysian": "malaysia",
}


def normalize_label(text):
    """'American', 'US' or 'British (England)' -> 'us' / 'england'. Unknown -> None."""
    key = re.sub(r"\s*\(.*?\)", "", str(text or "")).strip().lower()
    if key in config.ACCENT_NAMES:
        return key
    for label, friendly in config.ACCENT_NAMES.items():
        if key == re.sub(r"\s*\(.*?\)", "", friendly).strip().lower():
            return label
    if key in ALIASES:
        return ALIASES[key]
    for alias, label in ALIASES.items():  # e.g. "indian and south asian (...)" starts with "indian"
        if key.startswith(alias):
            return label
    return None


def ranked(scores):
    """{'us': .7, 'canada': .2} -> ['us', 'canada'] (best first)."""
    return [label for label, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def accuracy(true, pred):
    """Share of predictions equal to the truth (0-1). Empty list -> 0."""
    return sum(t == p for t, p in zip(true, pred)) / len(true) if true else 0.0


def topk_accuracy(true, score_dicts, k):
    """Share of clips whose true label is among the k best-scored labels."""
    if not true:
        return 0.0
    return sum(t in ranked(s)[:k] for t, s in zip(true, score_dicts)) / len(true)


def confusion_matrix(true, pred, labels):
    """Nested dict m[true][pred] = count, for the given label order."""
    matrix = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(true, pred):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1
    return matrix


def per_class(true, pred, labels):
    """Per-label precision / recall / F1 / support, plus the macro-F1 average."""
    rows, f1s = {}, []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(true, pred))
        fp = sum(t != label and p == label for t, p in zip(true, pred))
        fn = sum(t == label and p != label for t, p in zip(true, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = tp + fn
        rows[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        if support:  # macro-F1 averages only over accents that really occur in the test set
            f1s.append(f1)
    return rows, (sum(f1s) / len(f1s) if f1s else 0.0)


def calibration(confidences, correct, bins=10):
    """
    Reliability table + Expected Calibration Error (ECE).

    A well-calibrated system is right ~78% of the time when it says 78%.
    Returns (rows, ece); each row = {lo, hi, n, confidence, accuracy}.
    """
    total = len(confidences)
    rows, ece = [], 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [j for j, c in enumerate(confidences) if lo <= c < hi or (i == bins - 1 and c == 1.0)]
        if not idx:
            continue
        conf = sum(confidences[j] for j in idx) / len(idx)
        acc = sum(correct[j] for j in idx) / len(idx)
        rows.append({"lo": lo, "hi": hi, "n": len(idx), "confidence": conf, "accuracy": acc})
        ece += len(idx) / total * abs(acc - conf)
    return rows, ece


def coverage_accuracy(confidences, correct, thresholds=(0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    """If we only answer when confidence >= t, how many clips do we answer and how accurate are we?"""
    rows = []
    for t in thresholds:
        idx = [j for j, c in enumerate(confidences) if c >= t]
        rows.append({"threshold": t,
                     "coverage": len(idx) / len(confidences) if confidences else 0.0,
                     "accuracy": sum(correct[j] for j in idx) / len(idx) if idx else 0.0})
    return rows


def _words(text):
    return re.sub(r"[^a-z0-9' ]+", " ", str(text).lower()).split()


def wer(reference, hypothesis):
    """Word error rate = (substitutions + deletions + insertions) / reference words."""
    ref, hyp = _words(reference), _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / len(ref)


def clue_grounding(clues, transcript):
    """
    Hallucination check for the Linguistic agent.

    Returns (grounded, total): how many quoted clue phrases really appear in the transcript.
    """
    text = " ".join(_words(transcript))
    texts = [c.get("text", "") for c in clues if isinstance(c, dict)]
    grounded = sum(" ".join(_words(t)) in text for t in texts if _words(t))
    return grounded, len([t for t in texts if _words(t)])


def fuse(scores, ling_label, ling_conf, weight):
    """EXPERIMENT: add weight*confidence to the label the words point at; return the new best label."""
    fused = dict(scores)
    if ling_label in fused:
        fused[ling_label] += weight * ling_conf
    return ranked(fused)[0]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def percentile(values, q):
    """q in 0-100, nearest-rank. Empty -> 0."""
    values = sorted(values)
    if not values:
        return 0.0
    return values[min(len(values) - 1, max(0, round(q / 100 * len(values) + 0.5) - 1))]
