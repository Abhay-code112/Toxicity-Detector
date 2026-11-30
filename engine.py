"""Tokenisation windows and scoring.

training validation, the test report and the live app ALL score text through `score_windows`,
so the reported metrics describe exactly what the app does (including on long comments).
"""
import contextlib

import numpy as np
import torch
from tqdm import tqdm

import config as C


def special_ids(tok):
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    return cls_id, sep_id, pad_id


def raw_ids(tok, texts) -> list:
    if not len(texts):
        return []
    return tok(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]


def wrap(ids, cls_id, sep_id) -> list:
    return ([] if cls_id is None else [cls_id]) + list(ids) + ([] if sep_id is None else [sep_id])


def head_tail(ids, body: int, head_frac: float = 0.65) -> list:
    """Training truncation: keep the start AND the end of long comments."""
    if len(ids) <= body:
        return list(ids)
    head = int(body * head_frac)
    return list(ids[:head]) + list(ids[len(ids) - (body - head):])


def window_starts(n: int, body: int, overlap: int, max_windows: int) -> list:
    if n <= body:
        return [0]
    step = max(1, body - overlap)
    starts = list(range(0, n - body, step)) + [n - body]
    if len(starts) > max_windows:   # keep first windows plus the final one
        starts = starts[: max_windows - 1] + [starts[-1]]
    return starts


def encode_windows(tok, texts, max_len, overlap=C.WINDOW_OVERLAP, max_windows=C.MAX_WINDOWS):
    """-> (list of token-id windows, np.array saying which text each window belongs to)."""
    cls_id, sep_id, _ = special_ids(tok)
    body = max(8, max_len - 2)
    overlap = min(overlap, body // 2)
    windows, owner = [], []
    for t, ids in enumerate(raw_ids(tok, texts)):
        for s in window_starts(len(ids), body, overlap, max_windows):
            windows.append(wrap(ids[s: s + body], cls_id, sep_id))
            owner.append(t)
    return windows, np.asarray(owner, dtype=np.int64)


def pad_batch(seqs, pad_id):
    longest = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), longest), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[r, : len(s)] = 1
    return ids, mask


def autocast_ctx(device, amp_dtype):
    if amp_dtype is not None and device.type == "cuda":
        return torch.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


@torch.inference_mode()
def score_windows(model, windows, owner, n_texts, pad_id, device, amp_dtype=None, batch_size=32,
                  n_labels=len(C.LABELS), desc=None) -> np.ndarray:
    """Raw logits per text = per-label MAXIMUM over the text's windows."""
    model.eval()
    out = np.full((n_texts, n_labels), -np.inf, np.float32)
    if n_texts == 0:
        return out
    order = np.argsort([len(w) for w in windows], kind="stable")
    steps = range(0, len(order), batch_size)
    if desc:
        steps = tqdm(steps, desc=desc, leave=False, dynamic_ncols=True)
    for s in steps:
        idx = order[s: s + batch_size]
        ids, mask = pad_batch([windows[i] for i in idx], pad_id)
        with autocast_ctx(device, amp_dtype):
            logits = model(ids.to(device), mask.to(device))["logits"]
        np.maximum.at(out, owner[idx], logits.float().cpu().numpy())
    return out
