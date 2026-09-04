"""二分类阈值选择与指标。阈值只在 validation 上选择。"""
import csv

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def pr_curve(y, p):
    y, p = np.asarray(y, int), np.asarray(p, float)
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[p[:-1] != p[1:], True]
    tp, fp, thresholds = tp[last], fp[last], p[last]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    return precision, recall, thresholds


def best_threshold(y, p):
    precision, recall, thresholds = pr_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def binary_metrics(y, p, threshold):
    y, p = np.asarray(y, int), np.asarray(p, float)
    pred = p >= threshold
    tp = int(np.sum((y == 1) & pred)); fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred)); fn = int(np.sum((y == 1) & ~pred))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    accuracy = (tp + tn) / max(len(y), 1)
    tpr_scalar = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)

    pr, rc, _ = pr_curve(y, p)
    pr_auc = float(np.sum(np.diff(np.r_[0.0, rc]) * pr))
    order = np.argsort(-p, kind="stable"); ys, ps = y[order], p[order]
    tp_all, fp_all = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[ps[:-1] != ps[1:], True]
    tpr = np.r_[0.0, tp_all[last] / max(int(y.sum()), 1)]
    fpr = np.r_[0.0, fp_all[last] / max(int((y == 0).sum()), 1)]
    return {
        "threshold": float(threshold), "precision": precision, "recall": recall,
        "f1": f1, "accuracy": accuracy,
        "balanced_accuracy": (tpr_scalar + tnr) / 2,
        "pr_auc": pr_auc,
        "roc_auc": float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
    }


def save_metrics(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
