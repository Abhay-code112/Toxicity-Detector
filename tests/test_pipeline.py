"""Offline tests: a tiny random DeBERTa + tiny word-level tokenizer, so no downloads and no GPU needed.
Run:  pytest -q tests"""
import json
import random

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import DebertaV2Config, PreTrainedTokenizerFast

import augment
import config as C
import engine
import metrics as M
import render
from data import BucketBatchSampler, drop_overlap, load_extra, make_collate, split_frame
from eval_cases import protected_texts
from model import EMA, ToxicModel, multilabel_loss
from textnorm import normalize_text, units

CLEAN_WORDS = ["hello", "great", "day", "thanks", "nice", "movie", "love", "paper", "good", "work",
               "you", "are", "a", "the", "and", "very", "this", "is"]
TOXIC_WORDS = ["idiot", "stupid", "moron", "hate", "kill", "ugly"]


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    vocab = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3}
    for w in TOXIC_WORDS + CLEAN_WORDS:
        vocab[w] = len(vocab)
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                      special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")
    fast.save_pretrained(str(d))
    DebertaV2Config(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                    intermediate_size=64, max_position_embeddings=512, pad_token_id=0).save_pretrained(str(d))
    return d


def make_csv(path, n=700, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        toxic = rng.random() < 0.4
        words = [rng.choice(CLEAN_WORDS) for _ in range(rng.randint(3, 9))]
        lab = {l: 0 for l in C.LABELS}
        if toxic:
            words.insert(rng.randrange(len(words) + 1), rng.choice(["idiot", "stupid", "moron"]))
            lab["toxic"] = lab["insult"] = 1
            if rng.random() < 0.15:
                lab["threat"] = 1
                words.append("kill")
        rows.append({"id": i, "comment_text": " ".join(words), **lab})
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------- text, windows, data
def test_normalize_undoes_evasion_but_keeps_normal_text():
    assert normalize_text("f u c k  o f f  loser") == "fuck off loser"
    assert normalize_text("you id10t a$$hole") == "you idiot asshole"
    assert normalize_text("sooooooo good​") == "sooo good"
    for same in ["I am a doctor", "covid19 cases rose to 100000", "mail me at bob@site.com", "an mp3 file"]:
        assert normalize_text(same) == same
    text = "go  f u c k  now"
    spans = units(text)
    assert [w for _, _, w in spans] == ["go", "fuck", "now"]
    assert text[spans[1][0]:spans[1][1]] == "f u c k"          # highlight maps to what was typed


def test_windows_and_head_tail():
    assert engine.head_tail(list(range(10)), 20) == list(range(10))
    cut = engine.head_tail(list(range(100)), 20)
    assert len(cut) == 20 and cut[0] == 0 and cut[-1] == 99
    starts = engine.window_starts(1000, 100, 20, 64)
    covered = set().union(*(set(range(s, s + 100)) for s in starts))
    assert covered == set(range(1000))
    capped = engine.window_starts(100000, 100, 20, 8)
    assert len(capped) == 8 and capped[-1] == 99900


def test_sampler_covers_everything_once_and_is_reproducible():
    lengths = np.random.RandomState(0).randint(5, 120, size=1000)
    s = BucketBatchSampler(lengths, 16, shuffle=True, seed=1)
    first = list(s)
    assert sorted(i for b in first for i in b) == list(range(1000)) and len(first) == len(s)
    assert list(s) == first                                    # needed for mid-epoch resume
    assert np.mean([np.ptp(lengths[b]) for b in first]) < np.ptp(lengths) / 3
    s.set_epoch(1)
    assert list(s) != first


def test_collate_pads_and_masks():
    batch = [([1, 5, 2], np.zeros(6, np.float32), 0), ([1, 2], np.ones(6, np.float32), 1)]
    out = make_collate(0)(batch)
    assert out["input_ids"].tolist() == [[1, 5, 2], [1, 2, 0]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_split_frame_sizes(tmp_path):
    make_csv(tmp_path / "t.csv", 500)
    tr, va, te = split_frame(pd.read_csv(tmp_path / "t.csv"))
    assert (len(tr), len(va), len(te)) == (400, 50, 50)


def test_extra_data_civil_format_and_leak_removal(tmp_path):
    rows = [{"text": f"comment {i}", "toxicity": 0.9 if i % 5 == 0 else 0.1, "severe_toxicity": 0.0,
             "obscene": 0.0, "threat": 0.0, "insult": 0.7 if i % 5 == 0 else 0.0, "identity_attack": 0.0}
            for i in range(200)]
    pd.DataFrame(rows).to_csv(tmp_path / "civil.csv", index=False)
    extra = load_extra(tmp_path / "civil.csv", max_rows=200, neg_ratio=2)
    assert extra["toxic"].sum() == 40 and len(extra) == 120
    held = pd.DataFrame({"comment_text": [extra["comment_text"].iloc[0].upper()]})
    assert len(drop_overlap(extra, held)) == len(extra) - 1
    pd.DataFrame({"text": ["x"], "toxicity": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        load_extra(tmp_path / "bad.csv")


# ---------------------------------------------------------------- augmentation
def test_augmentation_never_leaks_evaluation_sentences():
    rows, _ = augment.synthetic_rows(10 ** 6, seed=0)           # every sentence it can ever produce
    generated = {r["comment_text"].lower() for r in rows}
    assert all(augment.leaks(t) for t in protected_texts())     # the guard recognises them
    assert not any(augment.leaks(t) for t in generated)
    assert not generated & {t.lower() for t in protected_texts()}


def test_augmentation_is_balanced_scaled_and_reports_real_counts():
    rows, counts = augment.synthetic_rows(4000, seed=1)
    assert sum(counts.values()) == len(rows) and 3500 <= len(rows) <= 4100
    toxic = sum(r["toxic"] for r in rows)
    assert 0.45 < toxic / len(rows) < 0.55
    base = pd.DataFrame([{"comment_text": "this is shit you absolute idiot", **{l: int(l == "toxic") for l in C.LABELS}},
                         {"comment_text": "damn that was good", **{l: 0 for l in C.LABELS}}] * 200)
    out = augment.augment_train(base, seed=1, ratio=0.1)
    assert list(out.columns) == ["comment_text"] + C.LABELS
    assert len(base) < len(out) < 2 * len(base)


# ---------------------------------------------------------------- metrics
def test_threshold_calibration_and_nan_guard():
    rng = np.random.RandomState(0)
    y = (rng.rand(2000) < 0.1).astype(int)
    p = np.clip(0.15 + 0.6 * y + rng.normal(0, 0.1, 2000), 0, 1)
    assert 0.3 <= M.tune_threshold(y, p) <= 0.6
    assert M.tune_threshold(np.zeros(5), rng.rand(5)) == 0.5
    yy = np.zeros((10, 6)); yy[:5, 0] = 1
    assert np.isnan(M.per_label_auc(yy, rng.rand(10, 6))["threat"])
    labels = np.repeat(y[:, None], 6, axis=1)
    logits = np.repeat((4 * y - 2 + rng.normal(0, 1, 2000))[:, None], 6, axis=1).astype(np.float32)
    cal = M.fit_calibration(logits * 5, labels)                 # badly over-confident model
    assert M.ece(y, M.apply_calibration(logits * 5, cal)[:, 0]) < M.ece(y, M.sigmoid(logits[:, 0] * 5))


# ---------------------------------------------------------------- model
def test_model_shapes_losses_and_padding_invariance(tiny_dir):
    torch.manual_seed(0)
    m = ToxicModel(str(tiny_dir), pretrained=False, d=32).eval()
    short = torch.tensor([[1, 5, 6, 2]])
    alone = m(short, torch.ones_like(short))["logits"]
    ids = torch.tensor([[1, 5, 6, 2, 0, 0, 0, 0], [1, 5, 6, 7, 8, 9, 10, 2]])
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1] * 8])
    both = m(ids, mask, labels=torch.zeros(2, 6))
    assert both["logits"].shape == (2, 6) and torch.isfinite(both["loss"])
    assert torch.allclose(alone[0], both["logits"][0], atol=1e-4)          # padding must not leak
    for kind in ("bce", "focal", "asl"):
        assert torch.isfinite(multilabel_loss(both["logits"], torch.eye(6)[:2], kind, torch.ones(6) * 2))


def test_gradients_param_groups_and_ema(tiny_dir):
    m = ToxicModel(str(tiny_dir), pretrained=False, d=32)
    assert all(p.dtype == torch.float32 for p in m.parameters())
    m.freeze_embeddings(); m.enable_grad_checkpointing(); m.train()
    groups = m.param_groups(2e-5, 5e-4, 0.9)
    grouped = [id(p) for g in groups for p in g["params"]]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == {id(p) for p in m.parameters() if p.requires_grad}
    assert min(g["lr"] for g in groups) < 2e-5 < max(g["lr"] for g in groups) == 5e-4
    ema = EMA(m, 0.9)
    ids = torch.tensor([[1, 5, 6, 7, 2], [1, 5, 2, 0, 0]]); mask = (ids != 0).long()
    m(ids, mask, labels=torch.tensor([[1, 0, 0, 0, 1, 0], [0] * 6]))["loss"].backward()
    assert m.enc.embeddings.word_embeddings.weight.grad is None
    assert m.gru.weight_ih_l0.grad.abs().sum() > 0 and m.attn.queries.weight.grad.abs().sum() > 0
    torch.optim.AdamW(groups).step()
    live = m.head_bias.detach().clone()
    ema.update(); ema.swap(); ema.swap()
    assert torch.equal(live, m.head_bias.detach())


# ---------------------------------------------------------------- rendering
def test_render_escapes_and_highlights():
    from predict import Analysis, verdict_level
    text = "you <b>idiot</b> hello"
    spans = [(0, 3), (4, 16), (17, 22)]
    drops = np.array([[0.0] * 6, [3.0, 0, 0, 0, 2.5, 0], [0.1] * 6], dtype=np.float32)
    thr = np.full(6, 0.5)
    a = Analysis(text, spans, np.array([.9, 0, 0, 0, .8, 0]), drops, ["toxic", "insult"], thr,
                 sentences=[(0, 16, np.array([.9, 0, 0, 0, .8, 0])), (17, 22, np.zeros(6))])
    out = render.highlight_html(a, C.LABELS)
    assert "&lt;b&gt;idiot&lt;/b&gt;" in out and "<b>idiot" not in out
    assert out.count("rgba(239,68,68") == 1 and "Insult" in out
    assert "rgba(239,68,68" not in render.highlight_html(a, C.LABELS, "threat")
    assert "<b>idiot" not in render.sentences_html(a, C.LABELS)
    assert "FLAGGED" in render.bars_html(a.probs, C.LABELS, thr)
    assert render.top_words(a, C.LABELS)[0][0] == "<b>idiot</b>"
    assert verdict_level(a.probs, thr, C.LABELS)[0] == "Toxic"
    assert verdict_level([0, 0, 0, .9, 0, 0], thr, C.LABELS)[0] == "Severe"
    assert verdict_level([.35, 0, 0, 0, 0, 0], thr, C.LABELS)[0] == "Borderline"
    assert verdict_level([0] * 6, thr, C.LABELS)[0] == "Clean"


# ---------------------------------------------------------------- end to end
@pytest.fixture(scope="session")
def trained(tiny_dir, tmp_path_factory):
    import train
    root = tmp_path_factory.mktemp("e2e")
    csv = root / "train.csv"
    make_csv(csv, 700)
    common = ["--data", str(csv), "--model_name", str(tiny_dir), "--no_pretrained", "--runs_dir", str(root / "runs"),
              "--batch_size", "16", "--effective_batch", "16", "--max_len", "32", "--lr", "3e-3",
              "--head_lr", "5e-3", "--llrd", "1.0", "--ema", "0.99", "--patience", "50"]
    report = train.main(common + ["--epochs", "10", "--no-augment"])
    return root, common, report


def test_training_outputs_and_predictions(trained):
    from predict import Predictor
    root, _, report = trained
    best = root / "runs" / "main" / "best"
    for f in ["model.pt", "config.json", "meta.json", "report.json", "tokenizer.json", "test_preds.npz",
              "eval.json", "report/report.html", "report/metrics_per_label.csv", "report/calibration.png"]:
        assert (best / f).exists(), f
    assert report["test_macro_auc"] > 0.9
    pred = Predictor(best, device="cpu")
    toxic, clean = pred.predict("you are a stupid idiot"), pred.predict("you are a nice good day")
    assert toxic["toxic"] > clean["toxic"] + 0.3, (toxic["toxic"], clean["toxic"])

    a = pred.analyze("hello this is great stupid thanks")
    assert a.drops.shape == (6, 6) and int(np.argmax(a.drops[:, 0])) == 4
    assert pred.analyze("   ").drops.shape == (0, 6)
    long_a = pred.analyze("hello this is great thanks. " * 40 + "you are a stupid idiot.")
    assert long_a.sentences and long_a.probs[0] > 0.5          # toxic END of a long text is found
    frame = pred.predict_frame(["you moron", "", "nice day"])
    assert list(frame.columns[:3]) == ["text", "verdict", "flagged"] and len(frame) == 3


def test_app_builds_and_handlers_run(trained, tmp_path):
    import app
    from predict import Predictor
    root, _, _ = trained
    pred = Predictor(root / "runs" / "main" / "best", device="cpu")
    demo = app.build_ui(pred)
    out = demo.handlers["analyze"]("you stupid idiot. hello nice day.", "Balanced", app.ALL, [])
    assert len(out) == 8 and "idiot" in out[2]
    pd.DataFrame({"text": ["=cmd() idiot", "nice day"]}).to_csv(tmp_path / "in.csv", index=False)
    summary, table, path = demo.handlers["score_file"](str(tmp_path / "in.csv"), "", "Balanced",
                                                       progress=lambda *_: None)
    assert "2 rows" in summary and len(table) == 2
    assert pd.read_csv(path, encoding="utf-8-sig")["text"].iloc[0].startswith("'=")
    table, images, text = app.load_report(pred.model_dir)
    assert len(table) == 8 and images and "Behaviour tests" in text


def test_interrupt_resume_and_overwrite_protection(trained):
    import train
    root, common, _ = trained
    args = common + ["--run_name", "resume_me", "--epochs", "2", "--save_every", "5"]   # augment on
    assert train.main(args + ["--stop_after_steps", "7"]) is None
    last = root / "runs" / "resume_me" / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=False)
    assert state["progress"]["batch"] == 7 and state["args"]["augment"] is True
    with pytest.raises(SystemExit):
        train.main(args)                                        # never silently overwrite a run
    report = train.main(["--runs_dir", str(root / "runs"), "--run_name", "resume_me", "--resume"])
    assert report["settings"]["augment"] is True and report["settings"]["epochs"] == 2
    assert len(json.loads((root / "runs" / "resume_me" / "history.json").read_text())) == 2
    assert (root / "runs" / "main" / "best" / "model.pt").exists()
