"""Metrics, robust threshold tuning and probability calibration."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C

MIN_POSITIVES = 5     # below this a threshold / calibration cannot be estimated


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def per_label_auc(y, p):
    return {name: (float(roc_auc_score(y[:, j], p[:, j])) if 0 < y[:, j].sum() < len(y) else float("nan"))
            for j, name in enumerate(C.LABELS)}


def per_label_ap(y, p):
    return {name: (float(average_precision_score(y[:, j], p[:, j])) if y[:, j].sum() > 0 else float("nan"))
            for j, name in enumerate(C.LABELS)}


def macro(d):
    v = [x for x in d.values() if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def f1_at(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def tune_threshold(y, p, smooth=5):
    """Best F1 on a SMOOTHED curve, taking the middle of the best plateau. This is far less noisy
    than a raw argmax for rare labels. Returns 0.5 if there are too few positives."""
    if y.sum() < MIN_POSITIVES:
        return 0.5
    grid = np.arange(0.03, 0.971, 0.01)
    scores = np.array([f1_at(y, p, t) for t in grid])
    pad = smooth // 2
    sm = np.convolve(np.pad(scores, pad, mode="edge"), np.ones(smooth) / smooth, mode="valid")
    best = int(np.argmax(sm))
    lo = hi = best
    floor = sm[best] * 0.995
    while lo > 0 and sm[lo - 1] >= floor:
        lo -= 1
    while hi < len(grid) - 1 and sm[hi + 1] >= floor:
        hi += 1
    return float(round(float(grid[(lo + hi) // 2]), 2))


def tune_all(y, p):
    return {name: tune_threshold(y[:, j], p[:, j]) for j, name in enumerate(C.LABELS)}


def fit_calibration(logits, y):
    """Platt scaling per label: p = sigmoid(a * logit + b), fitted on validation data."""
    out = {}
    for j, name in enumerate(C.LABELS):
        pos = int(y[:, j].sum())
        a, b = 1.0, 0.0
        if MIN_POSITIVES <= pos <= len(y) - MIN_POSITIVES:
            lr = LogisticRegression(C=1e4, max_iter=1000)
            lr.fit(logits[:, j: j + 1].astype(np.float64), y[:, j].astype(int))
            if lr.coef_[0, 0] > 0:      # never let calibration reverse the ranking
                a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        out[name] = [a, b]
    return out


def calibration_arrays(calibration, labels):
    a = np.array([calibration.get(l, [1.0, 0.0])[0] for l in labels], dtype=np.float32)
    b = np.array([calibration.get(l, [1.0, 0.0])[1] for l in labels], dtype=np.float32)
    return a, b


def apply_calibration(logits, calibration, labels=C.LABELS):
    a, b = calibration_arrays(calibration, labels)
    return sigmoid(logits * a + b)


def ece(y, p, bins=15):
    """Expected calibration error of one label (0 = perfectly calibrated)."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            total += m.mean() * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(total)
