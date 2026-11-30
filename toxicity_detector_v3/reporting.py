"""Evaluation report: metrics tables (CSV/JSON), graphs (PNG) and one HTML page.

Called automatically at the end of train.py. To regenerate from a trained model without retraining:

    python reporting.py                       # newest / main run
    python reporting.py --model_dir main      # a run name or a model folder

Reads from the model folder:  test_preds.npz, meta.json, history.json (optional)
Writes to <model_dir>/report/ :
    metrics_per_label.csv / metrics.json     precision, recall, F1, specificity, accuracy, AUC, PR-AUC, TP/FP/FN/TN
    confusion_matrices.png                   one 2x2 matrix per label (counts + row %)
    roc_curves.png, pr_curves.png            per-label curves with AUC / AP
    prf_by_label.png                         precision / recall / F1 bars per label
    f1_vs_threshold.png                      F1 across thresholds, chosen threshold marked
    training_curves.png                      train loss and validation AUC per epoch
    label_distribution.png                   how many positive examples each label has in the test split
    calibration.png                          reliability diagram: do "70%" predictions happen 70% of the time?
    report.html                             everything above on one page
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import config as C
import metrics as M


# ------------------------------------------------------------------ numbers
def _div(a, b):
    return float(a) / float(b) if b else 0.0


def label_table(y, p, thresholds, labels):
    """One row per label + macro and micro averages. y, p: [n, n_labels]."""
    rows = []
    for j, l in enumerate(labels):
        yt = y[:, j].astype(int)
        pr = (p[:, j] >= thresholds[l]).astype(int)
        tp = int(((pr == 1) & (yt == 1)).sum()); fp = int(((pr == 1) & (yt == 0)).sum())
        fn = int(((pr == 0) & (yt == 1)).sum()); tn = int(((pr == 0) & (yt == 0)).sum())
        both = 0 < yt.sum() < len(yt)
        rows.append({
            "label": l, "threshold": float(thresholds[l]), "support": int(yt.sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn),
            "f1": _div(2 * tp, 2 * tp + fp + fn), "specificity": _div(tn, tn + fp),
            "accuracy": _div(tp + tn, tp + tn + fp + fn),
            "roc_auc": float(roc_auc_score(yt, p[:, j])) if both else float("nan"),
            "pr_auc": float(average_precision_score(yt, p[:, j])) if yt.sum() > 0 else float("nan"),
        })
    keys = ["precision", "recall", "f1", "specificity", "accuracy", "roc_auc", "pr_auc"]
    macro = {"label": "MACRO avg", "threshold": float("nan"), "support": int(sum(r["support"] for r in rows))}
    for k in ("tp", "fp", "fn", "tn"):
        macro[k] = int(sum(r[k] for r in rows))
    for k in keys:
        v = [r[k] for r in rows if not np.isnan(r[k])]
        macro[k] = float(np.mean(v)) if v else float("nan")
    tp, fp, fn, tn = (macro[k] for k in ("tp", "fp", "fn", "tn"))
    micro = {"label": "MICRO avg", "threshold": float("nan"), "support": macro["support"],
             "tp": macro["tp"], "fp": macro["fp"], "fn": macro["fn"], "tn": macro["tn"],
             "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn), "f1": _div(2 * tp, 2 * tp + fp + fn),
             "specificity": _div(tn, tn + fp), "accuracy": _div(tp + tn, tp + tn + fp + fn),
             "roc_auc": float("nan"), "pr_auc": float("nan")}
    return rows, macro, micro


def _fmt(v, nd=3):
    if isinstance(v, float):
        return "-" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


COLS = ["label", "threshold", "support", "tp", "fp", "fn", "tn",
        "precision", "recall", "f1", "specificity", "accuracy", "roc_auc", "pr_auc"]


def write_tables(rows_all, out):
    lines = [",".join(COLS)]
    for r in rows_all:
        lines.append(",".join(_fmt(r[c], 4) for c in COLS))
    (out / "metrics_per_label.csv").write_text("\n".join(lines), encoding="utf-8")
    clean = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows_all]
    (out / "metrics.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ plots
def _plots(plt, out, y, p, rows, thresholds, labels, history):
    files = []
    nice = [C.DISPLAY.get(l, l) for l in labels]
    ncol = 3
    nrow = int(np.ceil(len(labels) / ncol))

    # confusion matrices
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4 * nrow))
    for ax, r, name in zip(np.ravel(axes), rows, nice):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{cm[a, b]}\n({pct[a, b] * 100:.1f}%)", ha="center", va="center",
                        color="white" if pct[a, b] > 0.5 else "black", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred clean", "Pred toxic"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True clean", "True toxic"])
        ax.set_title(f"{name}  (thr {r['threshold']:.2f})")
    for ax in np.ravel(axes)[len(labels):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices (test set; % = share of each true class)", fontsize=13)
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=130); plt.close(fig)
    files.append(("Confusion matrices", "confusion_matrices.png"))

    # ROC and PR curves
    for kind, fname, title in (("roc", "roc_curves.png", "ROC curves"), ("pr", "pr_curves.png", "Precision-recall curves")):
        fig, ax = plt.subplots(figsize=(7, 6))
        for j, (l, name) in enumerate(zip(labels, nice)):
            yt = y[:, j].astype(int)
            if yt.sum() == 0 or yt.sum() == len(yt):
                continue
            if kind == "roc":
                fpr, tpr, _ = roc_curve(yt, p[:, j])
                ax.plot(fpr, tpr, label=f"{name} (AUC {rows[j]['roc_auc']:.3f})")
            else:
                pr, rc, _ = precision_recall_curve(yt, p[:, j])
                ax.plot(rc, pr, label=f"{name} (AP {rows[j]['pr_auc']:.3f})")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        else:
            ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.set_title(title); ax.legend(loc="lower right" if kind == "roc" else "lower left"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / fname, dpi=130); plt.close(fig)
        files.append((title, fname))

    # precision / recall / F1 bars
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(labels)); w = 0.27
    for k, (key, col) in enumerate((("precision", "#3b82f6"), ("recall", "#22c55e"), ("f1", "#f59e0b"))):
        vals = [r[key] for r in rows]
        bars = ax.bar(x + (k - 1) * w, vals, w, label=key.capitalize(), color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(nice, rotation=15); ax.set_ylim(0, 1.1)
    ax.set_title("Precision / recall / F1 per label (tuned thresholds)"); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "prf_by_label.png", dpi=130); plt.close(fig)
    files.append(("Precision / recall / F1", "prf_by_label.png"))

    # F1 vs threshold
    grid = np.arange(0.02, 0.981, 0.02)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), sharey=True)
    for ax, (j, l), name in zip(np.ravel(axes), enumerate(labels), nice):
        ax.plot(grid, [M.f1_at(y[:, j], p[:, j], t) for t in grid], color="#6366f1")
        ax.axvline(thresholds[l], color="#ef4444", ls="--", label=f"chosen {thresholds[l]:.2f}")
        ax.set_title(name); ax.set_xlabel("threshold"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    for ax in np.ravel(axes)[len(labels):]:
        ax.axis("off")
    fig.suptitle("F1 vs decision threshold (test set)", fontsize=13)
    fig.tight_layout(); fig.savefig(out / "f1_vs_threshold.png", dpi=130); plt.close(fig)
    files.append(("F1 vs threshold", "f1_vs_threshold.png"))

    # reliability diagram (calibration)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow))
    for ax, (j, l), name in zip(np.ravel(axes), enumerate(labels), nice):
        idx = np.minimum((p[:, j] * 10).astype(int), 9)
        xs = [p[idx == k, j].mean() for k in range(10) if (idx == k).any()]
        ys = [y[idx == k, j].mean() for k in range(10) if (idx == k).any()]
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot(xs, ys, "o-", color="#0ea5e9")
        ax.set_title(f"{name}  (ECE {M.ece(y[:, j], p[:, j]):.4f})")
        ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency"); ax.grid(alpha=.3)
    for ax in np.ravel(axes)[len(labels):]:
        ax.axis("off")
    fig.suptitle("Calibration (closer to the dashed line is better; sparse bins are noisy)", fontsize=13)
    fig.tight_layout(); fig.savefig(out / "calibration.png", dpi=130); plt.close(fig)
    files.append(("Calibration", "calibration.png"))

    # training curves
    if history:
        ep = [h["epoch"] for h in history]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(ep, [h["train_loss"] for h in history], "o-", color="#ef4444")
        a1.set_title("Training loss"); a1.set_xlabel("epoch"); a1.grid(alpha=.3)
        a2.plot(ep, [h["val_macro_auc"] for h in history], "o-", color="#22c55e", label="macro", lw=2.5)
        for l, name in zip(labels, nice):
            if f"auc_{l}" in history[0]:
                a2.plot(ep, [h[f"auc_{l}"] for h in history], "o--", alpha=.5, label=name)
        a2.set_title("Validation ROC-AUC"); a2.set_xlabel("epoch"); a2.grid(alpha=.3); a2.legend(fontsize=8)
        for a in (a1, a2):
            a.set_xticks(ep)
        fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=130); plt.close(fig)
        files.append(("Training curves", "training_curves.png"))

    # label distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    sup = [r["support"] for r in rows]
    bars = ax.bar(nice, sup, color="#8b5cf6")
    for b, v in zip(bars, sup):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / len(y) * 100:.1f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"Positive examples per label in the test split (n={len(y)})")
    ax.set_ylim(0, max(sup) * 1.25 if max(sup) else 1); ax.grid(axis="y", alpha=.3)
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout(); fig.savefig(out / "label_distribution.png", dpi=130); plt.close(fig)
    files.append(("Label distribution", "label_distribution.png"))
    return files


# ------------------------------------------------------------------ html
def _html(out, rows_all, files, meta, history):
    head = "".join(f"<th>{c}</th>" for c in COLS)
    body = ""
    for r in rows_all:
        cls = ' class="avg"' if r["label"].endswith("avg") else ""
        body += f"<tr{cls}>" + "".join(f"<td>{html.escape(_fmt(r[c]))}</td>" for c in COLS) + "</tr>"
    hist = ""
    if history:
        hist = ("<h2>Training history</h2><table><tr><th>epoch</th><th>train loss</th><th>val macro AUC</th></tr>"
                + "".join(f"<tr><td>{h['epoch']}</td><td>{h['train_loss']:.4f}</td><td>{h['val_macro_auc']:.4f}</td></tr>"
                          for h in history) + "</table>")
    imgs = "".join(f'<h2>{html.escape(t)}</h2><img src="{f}" style="max-width:100%">' for t, f in files)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Toxicity detector - evaluation report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 16px;color:#111}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}
th{{background:#f3f4f6}}td:first-child,th:first-child{{text-align:left}}tr.avg td{{font-weight:700;background:#eef2ff}}
h1,h2{{margin-top:28px}}.note{{color:#555;font-size:13px}}</style></head><body>
<h1>Toxicity detector - evaluation report</h1>
<p class="note">Model: {html.escape(str(meta.get('model_name', '')))} + layer mix + BiGRU + label-wise attention. All numbers are on the held-out
<b>test split</b>, scored exactly as the app scores text (full length, sliding windows). Calibration and thresholds
were fitted on the validation split. support = positive examples; tp/fp/fn/tn = confusion counts.</p>
<h2>Metrics per label</h2><table><tr>{head}</tr>{body}</table>{hist}{imgs}</body></html>"""
    (out / "report.html").write_text(page, encoding="utf-8")


# ------------------------------------------------------------------ entry
def make_report(model_dir):
    model_dir = Path(model_dir)
    npz = model_dir / "test_preds.npz"
    if not npz.exists():
        raise FileNotFoundError(f"{npz} not found - run train.py first")
    d = np.load(npz)
    y, p = d["test_labels"], d["test_probs"]
    meta = json.loads((model_dir / "meta.json").read_text())
    labels = meta["labels"]
    thresholds = {l: meta["thresholds"].get(l, 0.5) for l in labels}
    hp = model_dir / "history.json"
    history = json.loads(hp.read_text()) if hp.exists() else []

    out = model_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    rows, macro, micro = label_table(y, p, thresholds, labels)
    rows_all = rows + [macro, micro]
    write_tables(rows_all, out)

    print(f"\n{'label':<15}{'prec':>7}{'recall':>8}{'F1':>7}{'spec':>7}{'acc':>7}{'AUC':>7}{'PR-AUC':>8}{'TP':>6}{'FP':>6}{'FN':>6}{'TN':>7}")
    for r in rows_all:
        print(f"{r['label']:<15}{_fmt(r['precision']):>7}{_fmt(r['recall']):>8}{_fmt(r['f1']):>7}"
              f"{_fmt(r['specificity']):>7}{_fmt(r['accuracy']):>7}{_fmt(r['roc_auc']):>7}{_fmt(r['pr_auc']):>8}"
              f"{r['tp']:>6}{r['fp']:>6}{r['fn']:>6}{r['tn']:>7}")

    files = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        files = _plots(plt, out, y, p, rows, thresholds, labels, history)
    except ImportError:
        print("\n[info] matplotlib is not installed, so graphs were skipped:  pip install matplotlib")
    _html(out, rows_all, files, meta, history)
    print(f"\nReport written to {out}\n  open: {out / 'report.html'}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=None, help="run name or model folder")
    make_report(C.resolve_model_dir(ap.parse_args().model_dir))
