"""Inference + explanations.

Highlighting = occlusion in calibrated-logit space: remove a word, re-score, and measure how far each
category drops. Two refinements:
  * repeated words are also removed TOGETHER, so "idiot ... idiot" is not hidden by redundancy
  * in long comments each word is judged inside its own sentence, which is sharper and much faster

CLI:  python predict.py "you are a stupid idiot"
      python predict.py --model main --file comments.csv --out scored.csv
"""
import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import config as C
import engine
import metrics as M
from model import ToxicModel
from textnorm import normalize_text, units

LONG_TEXT_WORDS = 80      # above this, words are explained within their sentence
MAX_SENTENCES = 150


@dataclass
class Analysis:
    text: str
    spans: list                  # [(start, end)] character spans of words in `text`
    probs: np.ndarray            # [n_labels] calibrated probabilities of the whole text
    drops: np.ndarray            # [n_words, n_labels] calibrated-logit drop when the word is removed
    flagged: list                # label names whose prob >= their effective threshold
    thresholds: object = None    # [n_labels] effective thresholds (after sensitivity)
    truncated: bool = False      # True if some words were not explained (HL_MAX_WORDS)
    sentences: list = field(default_factory=list)   # [(start, end, probs)]


def scaled_thresholds(thresholds, sensitivity=1.0):
    return np.clip(np.asarray(thresholds, dtype=np.float32) * float(sensitivity), 0.02, 0.98)


def verdict_level(probs, thresholds, labels):
    """-> (level, flagged labels). Levels: Clean < Borderline < Toxic < Severe."""
    flagged = [l for l, p, t in zip(labels, probs, thresholds) if p >= t]
    if any(l in C.SEVERE_LABELS for l in flagged):
        return "Severe", flagged
    if flagged:
        return "Toxic", flagged
    if any(p >= 0.6 * t for p, t in zip(probs, thresholds)):
        return "Borderline", flagged
    return "Clean", flagged


def split_sentences(spans, text):
    """Groups word indices into sentences (end punctuation or newline; very long ones are cut)."""
    groups, cur = [], []
    for i, (s, e) in enumerate(spans):
        cur.append(i)
        gap = text[e: spans[i + 1][0]] if i + 1 < len(spans) else ""
        if re.search(r"[.!?]['\")\]]*$", text[s:e]) or "\n" in gap or len(cur) >= 60:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


class Predictor:
    def __init__(self, model_dir=None, device=None):
        model_dir = Path(C.resolve_model_dir(model_dir))
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("arch") != "ToxicModel-v3":
            raise ValueError(f"{model_dir} was trained with an older version of this project; retrain it.")
        self.model_dir, self.meta = model_dir, meta
        self.labels = meta["labels"]
        self.max_len = meta["max_len"]
        self.thresholds = np.array([meta["thresholds"].get(l, 0.5) for l in self.labels], dtype=np.float32)
        self.cal_a, self.cal_b = M.calibration_arrays(meta.get("calibration", {}), self.labels)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp_dtype = None
        if self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.pad_id = engine.special_ids(self.tok)[2]
        self.model = ToxicModel(str(model_dir), n_labels=len(self.labels), d=meta["head_dim"],
                                n_mix=meta["n_mix"], pretrained=False)
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()

    # ------------------------------------------------------------ scoring
    def calibrated_logits(self, texts, batch_size=32) -> np.ndarray:
        """`texts` must already be normalised."""
        windows, owner = engine.encode_windows(self.tok, texts, self.max_len)
        raw = engine.score_windows(self.model, windows, owner, len(texts), self.pad_id, self.device,
                                   self.amp_dtype, batch_size, n_labels=len(self.labels))
        return raw * self.cal_a + self.cal_b

    def probs(self, texts, batch_size=32) -> np.ndarray:
        if not len(texts):
            return np.zeros((0, len(self.labels)), np.float32)
        return M.sigmoid(self.calibrated_logits([normalize_text(t) for t in texts], batch_size))

    def predict(self, text: str) -> dict:
        return {l: float(v) for l, v in zip(self.labels, self.probs([text])[0])}

    def predict_frame(self, texts, sensitivity=1.0, chunk=256, progress=None) -> pd.DataFrame:
        thr = scaled_thresholds(self.thresholds, sensitivity)
        rows = []
        texts = ["" if pd.isna(t) else str(t) for t in texts]
        for s in range(0, len(texts), chunk):
            part = texts[s: s + chunk]
            for text, p in zip(part, self.probs(part)):
                level, flagged = verdict_level(p, thr, self.labels)
                rows.append({"text": text, "verdict": level, "flagged": ", ".join(flagged),
                             **{l: round(float(v), 4) for l, v in zip(self.labels, p)}})
            if progress:
                progress(min(1.0, (s + len(part)) / len(texts)))
        return pd.DataFrame(rows, columns=["text", "verdict", "flagged", *self.labels])

    # ------------------------------------------------------------ explanation
    def analyze(self, text: str, sensitivity: float = 1.0, max_words: int = C.HL_MAX_WORDS) -> Analysis:
        k = len(self.labels)
        thr = scaled_thresholds(self.thresholds, sensitivity)
        us = [u for u in units(text) if u[2]]
        spans = [(s, e) for s, e, _ in us]
        words = [w for _, _, w in us]
        full = self.calibrated_logits([" ".join(words)])[0]
        probs = M.sigmoid(full)
        _, flagged = verdict_level(probs, thr, self.labels)
        drops = np.zeros((len(words), k), np.float32)
        if not words:
            return Analysis(text, [], probs, drops, flagged, thr)

        groups = split_sentences(spans, text)[:MAX_SENTENCES]
        sentences, sent_logits = [], None
        if len(groups) > 1:
            sent_logits = self.calibrated_logits([" ".join(words[i] for i in g) for g in groups])
            sentences = [(spans[g[0]][0], spans[g[-1]][1], M.sigmoid(lg)) for g, lg in zip(groups, sent_logits)]

        # which contexts are explained: the whole text, or (long text) sentences, most toxic first
        if len(words) <= LONG_TEXT_WORDS or sent_logits is None:
            contexts = [(list(range(len(words))), full)]
        else:
            order = np.argsort(-M.sigmoid(sent_logits).max(axis=1), kind="stable")
            contexts = [(groups[i], sent_logits[i]) for i in order]

        variants, jobs, budget = [], [], max_words
        for idxs, base in contexts:
            if budget <= 0:
                break
            chosen = idxs[:budget]
            budget -= len(chosen)
            repeats = defaultdict(list)
            for i in chosen:
                repeats[re.sub(r"\W+", "", words[i].lower())].append(i)
            removal_sets = [[i] for i in chosen]
            removal_sets += [v for key, v in repeats.items() if key and len(v) > 1]
            for removed in removal_sets:
                gone = set(removed)
                variants.append(" ".join(words[i] for i in idxs if i not in gone))
                jobs.append((removed, base))
        occluded = self.calibrated_logits(variants)
        explained = set()
        for (removed, base), lg in zip(jobs, occluded):
            share = (base - lg) / len(removed)
            for i in removed:
                drops[i] = share if i not in explained else np.maximum(drops[i], share)
                explained.add(i)
        return Analysis(text, spans, probs, drops, flagged, thr, len(explained) < len(words), sentences)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--model", default=None, help="run name or model folder")
    ap.add_argument("--file", help="CSV with a 'comment_text' or 'text' column")
    ap.add_argument("--out", default="scored.csv")
    args = ap.parse_args()
    pred = Predictor(args.model)
    if args.file:
        df = pd.read_csv(args.file)
        col = next((c for c in ("comment_text", "text") if c in df.columns), None)
        if col is None:
            raise SystemExit("CSV needs a 'comment_text' or 'text' column")
        pred.predict_frame(df[col].tolist()).to_csv(args.out, index=False)
        print(f"scored {len(df)} rows -> {args.out}")
        return
    text = " ".join(args.text) or "You are a stupid idiot and nobody likes you"
    p = pred.probs([text])[0]
    level, flagged = verdict_level(p, pred.thresholds, pred.labels)
    print(f"verdict: {level}" + (f"  ({', '.join(flagged)})" if flagged else ""))
    for label, v, t in zip(pred.labels, p, pred.thresholds):
        print(f"{C.DISPLAY[label]:<14}{v * 100:6.1f}%   (flag at {t * 100:.0f}%)")


if __name__ == "__main__":
    main()
