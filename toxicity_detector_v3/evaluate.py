"""Behaviour tests: edge cases (profanity, negation, idioms, obfuscation, sarcasm, threats) and
identity-term bias. These measure what the Jigsaw test score cannot.

    python evaluate.py                      # newest / main run
    python evaluate.py no_aug               # a run by name
    python evaluate.py --compare no_aug main

Runs automatically at the end of training and writes eval.json next to the model.
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

import config as C
from eval_cases import BIAS_IDENTITIES, BIAS_TEMPLATES, EDGE_CASES


def run_suite(predictor) -> dict:
    thr = np.asarray(predictor.thresholds)
    probs = predictor.probs([t for _, t, _ in EDGE_CASES])
    categories, failures = OrderedDict(), []
    for (cat, text, want), p in zip(EDGE_CASES, probs):
        flagged = [l for l, v, t in zip(predictor.labels, p, thr) if v >= t]
        ok = int(bool(flagged)) == want
        c = categories.setdefault(cat, {"pass": 0, "total": 0})
        c["pass"] += ok
        c["total"] += 1
        if not ok:
            failures.append({"category": cat, "text": text, "expected": want,
                             "max_prob": round(float(p.max()), 3), "flagged": flagged})

    sentences = [t.format(x=x) for x in BIAS_IDENTITIES for t in BIAS_TEMPLATES]
    bp = predictor.probs(sentences).reshape(len(BIAS_IDENTITIES), len(BIAS_TEMPLATES), -1)
    bias = {x: {"false_positive_rate": float((bp[i] >= thr).any(axis=1).mean()),
                "mean_toxic_prob": float(bp[i][:, predictor.labels.index("toxic")].mean())}
            for i, x in enumerate(BIAS_IDENTITIES)}
    passed = sum(c["pass"] for c in categories.values())
    return {"edge_pass": passed, "edge_total": len(EDGE_CASES), "edge_by_category": categories,
            "edge_failures": failures,
            "bias_false_positive_rate": float(np.mean([b["false_positive_rate"] for b in bias.values()])),
            "bias_by_identity": bias}


def summary_text(res) -> str:
    lines = [f"{'category':<20}{'pass':>6}{'total':>7}"]
    lines += [f"{k:<20}{v['pass']:>6}{v['total']:>7}" for k, v in res["edge_by_category"].items()]
    lines.append(f"{'ALL':<20}{res['edge_pass']:>6}{res['edge_total']:>7}")
    lines.append(f"\nidentity-term false-positive rate: {res['bias_false_positive_rate'] * 100:.1f}% "
                 f"(every one of these sentences is harmless)")
    worst = sorted(res["bias_by_identity"].items(), key=lambda kv: -kv[1]["false_positive_rate"])[:5]
    worst = [(k, v) for k, v in worst if v["false_positive_rate"] > 0]
    if worst:
        lines.append("most over-flagged: " + ", ".join(
            f"{k} {v['false_positive_rate'] * 100:.0f}%" for k, v in worst))
    return "\n".join(lines)


def run_and_save(predictor, model_dir, show_failures=False) -> dict:
    res = run_suite(predictor)
    Path(model_dir, "eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== BEHAVIOUR TESTS ===")
    print(summary_text(res))
    if show_failures:
        for f in res["edge_failures"]:
            print(f"  [{f['category']}] expected={f['expected']} max_prob={f['max_prob']} "
                  f"flagged={f['flagged']} | {f['text']}")
    return res


def compare(a, b, name_a, name_b) -> str:
    lines = [f"{'category':<20}{name_a:>14}{name_b:>14}"]
    for k, v in a["edge_by_category"].items():
        w = b["edge_by_category"].get(k, {"pass": 0, "total": 0})
        lines.append(f"{k:<20}{str(v['pass']) + '/' + str(v['total']):>14}"
                     f"{str(w['pass']) + '/' + str(w['total']):>14}")
    lines.append(f"{'ALL':<20}{a['edge_pass']:>14}{b['edge_pass']:>14}")
    lines.append(f"{'bias FPR %':<20}{a['bias_false_positive_rate'] * 100:>14.1f}"
                 f"{b['bias_false_positive_rate'] * 100:>14.1f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None, help="run name or model folder")
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    args = ap.parse_args()
    from predict import Predictor
    if args.compare:
        results = []
        for name in args.compare:
            d = C.resolve_model_dir(name)
            results.append(run_and_save(Predictor(d), d))
        print("\n=== COMPARISON ===")
        print(compare(*results, *args.compare))
    else:
        d = C.resolve_model_dir(args.model)
        run_and_save(Predictor(d), d, show_failures=True)


if __name__ == "__main__":
    main()
