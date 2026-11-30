"""Dataset loading, optional extra data, splitting, tokenisation and length-bucketed batching."""
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Sampler

import config as C
import engine
from textnorm import normalize_text

# column names accepted for each label (Jigsaw first, then Civil Comments / Unintended Bias)
ALIASES = {
    "toxic": ["toxic", "toxicity", "target"],
    "severe_toxic": ["severe_toxic", "severe_toxicity"],
    "obscene": ["obscene"],
    "threat": ["threat"],
    "insult": ["insult"],
    "identity_hate": ["identity_hate", "identity_attack"],
}
TEXT_ALIASES = ["comment_text", "text"]


def find_train_csv(path=None) -> Path:
    cands = [Path(path)] if path else C.DATA_CANDIDATES
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Jigsaw train.csv not found. Download it from\n"
        "  https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data\n"
        "and put train.csv (or train.csv.zip) inside the 'data' folder of this project.\n"
        f"Looked for: {[str(c) for c in cands]}"
    )


def load_frame(path=None, max_samples=None, seed=42) -> pd.DataFrame:
    df = pd.read_csv(find_train_csv(path))
    missing = {"comment_text", *C.LABELS} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    df["comment_text"] = df["comment_text"].fillna("").astype(str)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed)
    return df[["comment_text", *C.LABELS]].reset_index(drop=True)


def load_extra(path, max_rows=150_000, neg_ratio=2.0, seed=42) -> pd.DataFrame:
    """Reads a second dataset (Civil Comments / Unintended Bias / Jigsaw-style) for TRAINING only.
    Fractional scores are binarised at 0.5. All positives are kept (up to max_rows / 2) and
    negatives are subsampled to `neg_ratio` times the positives."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"--extra_data file not found: {path}")
    header = list(pd.read_csv(path, nrows=0).columns)
    text_col = next((c for c in TEXT_ALIASES if c in header), None)
    cols = {lab: next((c for c in names if c in header), None) for lab, names in ALIASES.items()}
    if text_col is None or cols["toxic"] is None:
        raise ValueError(f"{path.name}: need a text column {TEXT_ALIASES} and a toxicity column "
                         f"{ALIASES['toxic']}. Found columns: {header}")
    absent = [lab for lab, c in cols.items() if c is None]
    if absent:
        raise ValueError(f"{path.name}: no column for {absent}. Training on it would teach the model that "
                         f"these labels are always 0.")
    raw = pd.read_csv(path, usecols=[text_col, *cols.values()])
    df = pd.DataFrame({"comment_text": raw[text_col].fillna("").astype(str)})
    for lab in C.LABELS:
        df[lab] = (pd.to_numeric(raw[cols[lab]], errors="coerce").fillna(0) >= 0.5).astype(int)
    is_pos = df[C.LABELS].max(axis=1) == 1
    pos, neg = df[is_pos], df[~is_pos]
    pos = pos.sample(n=min(len(pos), max_rows // 2), random_state=seed)
    n_neg = int(min(len(neg), max_rows - len(pos), max(1, len(pos)) * neg_ratio))
    neg = neg.sample(n=n_neg, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def text_key(t) -> str:
    return normalize_text(t).lower()


def drop_overlap(extra: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Removes extra rows whose text also appears in validation/test (prevents leakage)."""
    blocked = {text_key(t) for t in holdout["comment_text"]}
    keep = [text_key(t) not in blocked for t in extra["comment_text"]]
    return extra[np.asarray(keep, dtype=bool)].reset_index(drop=True)


def split_frame(df: pd.DataFrame, seed=42):
    """80 / 10 / 10 stratified on (toxic, any rare label)."""
    key = df["toxic"].astype(str) + df[["severe_toxic", "threat", "identity_hate"]].max(axis=1).astype(str)
    try:
        train, rest = train_test_split(df, test_size=0.2, random_state=seed, stratify=key)
        val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=key.loc[rest.index])
    except ValueError:  # a stratum too small
        train, rest = train_test_split(df, test_size=0.2, random_state=seed)
        val, test = train_test_split(rest, test_size=0.5, random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class TokenizedDataset(Dataset):
    """Training set: long comments keep their beginning AND end (head + tail truncation)."""

    def __init__(self, texts, labels, tokenizer, max_len):
        cls_id, sep_id, _ = engine.special_ids(tokenizer)
        enc = engine.raw_ids(tokenizer, [normalize_text(t) for t in texts])
        body = max(8, max_len - 2)
        self.ids = [engine.wrap(engine.head_tail(x, body), cls_id, sep_id) for x in enc]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.lengths = np.array([len(x) for x in self.ids])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i], i


def make_collate(pad_id: int):
    def collate(batch):
        ids, mask = engine.pad_batch([b[0] for b in batch], pad_id)
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": torch.tensor(np.stack([b[1] for b in batch])),
            "idx": torch.tensor([b[2] for b in batch], dtype=torch.long),
        }
    return collate


class BucketBatchSampler(Sampler):
    """Batches of similar length (much less padding => much faster).
    The order depends only on (seed, epoch), which makes mid-epoch resume exact."""

    def __init__(self, lengths, batch_size, shuffle, seed=42, chunk_mult=50):
        self.lengths = np.asarray(lengths)
        self.bs, self.shuffle, self.seed, self.chunk_mult = batch_size, shuffle, seed, chunk_mult
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)

    def __iter__(self):
        n = len(self.lengths)
        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable")
            for s in range(0, n, self.bs):
                yield order[s: s + self.bs].tolist()
            return
        rng = np.random.RandomState(self.seed + self.epoch)
        order = rng.permutation(n)
        chunk = self.bs * self.chunk_mult
        batches = []
        for s in range(0, n, chunk):
            c = order[s: s + chunk]
            c = c[np.argsort(self.lengths[c], kind="stable")]
            batches += [c[i: i + self.bs].tolist() for i in range(0, len(c), self.bs)]
        random.Random(self.seed + self.epoch).shuffle(batches)
        yield from batches
