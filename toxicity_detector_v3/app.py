"""Gradio UI.    python app.py              (newest / main run)
                 python app.py --model no_aug
Tabs: Analyze · Batch (CSV) · Model report · About
"""
import argparse
import csv
import inspect
import json
import tempfile
import time
from pathlib import Path

import gradio as gr
import pandas as pd

import config as C
import render
from predict import Predictor, verdict_level

EXAMPLES = [
    "You are such a stupid idiot, nobody likes you.",
    "u are fucking amazing, seriously the best",
    "I know where you live, you should be careful.",
    "I don't hate you, I just disagree with your argument.",
    "Thanks for the write-up. The second section was very clear. But you are a pathetic clown. "
    "Anyway, see you at the meeting.",
]
ALL = "All categories"
WORD_HEADERS = ["word", "strongest category", "impact"]
HISTORY_HEADERS = ["text", "verdict", "flagged", "highest score"]
CSS = """
.gradio-container {max-width: 1150px !important; margin: auto !important;}
#tx-header {padding: 22px 24px; border-radius: 16px; color: #fff;
            background: linear-gradient(120deg, #1e293b, #4338ca 60%, #be123c);}
#tx-header h1 {margin: 0; color: #fff; font-size: 1.7rem;}
#tx-header p {margin: 6px 0 0; color: #e2e8f0;}
"""


def csv_safe(value):
    """Stops spreadsheet programs from executing user text as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def load_report(model_dir):
    """-> (metrics dataframe, [image paths], markdown summary)."""
    rep = Path(model_dir) / "report"
    table = pd.DataFrame()
    csv_path = rep / "metrics_per_label.csv"
    if csv_path.exists():
        table = pd.read_csv(csv_path, dtype=str).fillna("-")
    images = [str(p) for p in sorted(rep.glob("*.png"))]
    lines = []
    summary = Path(model_dir) / "report.json"
    if summary.exists():
        r = json.loads(summary.read_text(encoding="utf-8"))
        lines.append(f"**Test split:** macro ROC-AUC {r['test_macro_auc']:.4f} · macro PR-AUC "
                     f"{r['test_macro_pr_auc']:.4f} · macro F1 {r['test_macro_f1']:.4f} · "
                     f"trained on {r['train_rows']:,} rows")
    behaviour = Path(model_dir) / "eval.json"
    if behaviour.exists():
        e = json.loads(behaviour.read_text(encoding="utf-8"))
        lines.append(f"**Behaviour tests:** {e['edge_pass']}/{e['edge_total']} passed · identity-term "
                     f"false-positive rate {e['bias_false_positive_rate'] * 100:.1f}%\n")
        lines.append("| category | passed |\n|---|---|")
        lines += [f"| {k} | {v['pass']}/{v['total']} |" for k, v in e["edge_by_category"].items()]
    return table, images, "\n".join(lines) or "No report found. It is created at the end of training."


def css_goes_to_launch() -> bool:
    """Gradio 6 moved `css` from Blocks() to launch(); older versions take it in Blocks()."""
    return "css" in inspect.signature(gr.Blocks.launch).parameters


def build_ui(predictor: Predictor):
    labels = predictor.labels
    name_to_key = {C.DISPLAY[l]: l for l in labels}

    def category_key(choice):
        return None if choice == ALL else name_to_key[choice]

    def analyze(text, sensitivity, choice, history):
        history = history or []
        text = (text or "").strip()
        if not text:
            return render.EMPTY, "", "", "", pd.DataFrame(columns=WORD_HEADERS), None, history, gr.update()
        cut = len(text) > C.MAX_INPUT_CHARS
        text = text[: C.MAX_INPUT_CHARS]
        start = time.perf_counter()
        a = predictor.analyze(text, C.SENSITIVITY[sensitivity])
        ms = (time.perf_counter() - start) * 1000
        level, flagged = verdict_level(a.probs, a.thresholds, labels)
        notice = (f'<div style="opacity:.75;margin-bottom:6px">Only the first {C.MAX_INPUT_CHARS} '
                  f'characters were analysed.</div>' if cut else "")
        short = text if len(text) <= 80 else text[:77] + "..."
        history = ([[short, level, ", ".join(flagged) or "-", f"{a.probs.max() * 100:.1f}%"]] + history)[:15]
        return (notice + render.verdict_html(level, flagged, a.probs, ms),
                render.bars_html(a.probs, labels, a.thresholds),
                render.highlight_html(a, labels, category_key(choice)),
                render.sentences_html(a, labels),
                pd.DataFrame(render.top_words(a, labels), columns=WORD_HEADERS),
                a, history, pd.DataFrame(history, columns=HISTORY_HEADERS))

    def rehighlight(choice, a):
        return render.EMPTY if a is None else render.highlight_html(a, labels, category_key(choice))

    def clear():
        return "", render.EMPTY, "", "", "", pd.DataFrame(columns=WORD_HEADERS), None

    def score_file(path, column, sensitivity, progress=gr.Progress()):
        if not path:
            raise gr.Error("Upload a CSV file first.")
        try:
            df = pd.read_csv(path, nrows=C.MAX_BATCH_ROWS + 1)
        except Exception as exc:
            raise gr.Error(f"Could not read the CSV: {exc}")
        column = (column or "").strip() or next((c for c in ("comment_text", "text") if c in df.columns), None)
        if column not in df.columns:
            raise gr.Error(f"Text column not found. Columns in this file: {', '.join(map(str, df.columns))}")
        cut = len(df) > C.MAX_BATCH_ROWS
        texts = df[column].head(C.MAX_BATCH_ROWS).fillna("").astype(str).str.slice(0, C.MAX_INPUT_CHARS)
        if not len(texts):
            raise gr.Error("The file has no rows.")
        result = predictor.predict_frame(texts.tolist(), C.SENSITIVITY[sensitivity], progress=progress)
        out = Path(tempfile.mkdtemp(prefix="toxicity_")) / "scored_comments.csv"
        safe = result.copy()
        for col in ("text", "verdict", "flagged"):
            safe[col] = safe[col].map(csv_safe)
        safe.to_csv(out, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        counts = result["verdict"].value_counts()
        summary = f"**{len(result):,} rows scored.** " + " · ".join(
            f"{lvl}: {int(counts.get(lvl, 0)):,}" for lvl in render.LEVELS)
        if cut:
            summary += f"\n\nOnly the first {C.MAX_BATCH_ROWS:,} rows were processed."
        order = result[list(labels)].max(axis=1).sort_values(ascending=False).index
        return summary, result.loc[order].head(200), str(out)

    blocks_kwargs = {"title": "Toxicity Detector"}
    if not css_goes_to_launch():
        blocks_kwargs["css"] = CSS
    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML('<div id="tx-header"><h1>Toxicity Detector</h1><p>Six-category comment moderation with '
                'word-level and sentence-level explanations.</p></div>')
        state, history_state = gr.State(None), gr.State([])

        with gr.Tab("Analyze"):
            with gr.Row():
                with gr.Column(scale=6):
                    box = gr.Textbox(lines=8, label="Text to analyse", placeholder="Type or paste a comment ...")
                    sens = gr.Radio(list(C.SENSITIVITY), value="Balanced", label="Moderation sensitivity")
                    with gr.Row():
                        go = gr.Button("Analyze", variant="primary")
                        clr = gr.Button("Clear")
                    gr.Examples(examples=[[e] for e in EXAMPLES], inputs=box, cache_examples=False)
                with gr.Column(scale=5):
                    verdict = gr.HTML(render.EMPTY)
                    bars = gr.HTML("")
            gr.Markdown("### Why: highlighted words")
            choice = gr.Dropdown([ALL] + [C.DISPLAY[l] for l in labels], value=ALL, label="Highlight words for")
            highlighted = gr.HTML(render.EMPTY)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Sentence by sentence")
                    sentences = gr.HTML("")
                with gr.Column():
                    gr.Markdown("### Most influential words")
                    words = gr.Dataframe(headers=WORD_HEADERS, interactive=False, wrap=True)
            with gr.Accordion("This session's history", open=False):
                history_table = gr.Dataframe(headers=HISTORY_HEADERS, interactive=False, wrap=True)

        with gr.Tab("Batch (CSV)"):
            gr.Markdown(f"Upload a CSV with a text column (up to {C.MAX_BATCH_ROWS:,} rows).")
            with gr.Row():
                upload = gr.File(label="CSV file", file_types=[".csv"], type="filepath")
                with gr.Column():
                    column = gr.Textbox(label="Text column (blank = auto: comment_text / text)")
                    batch_sens = gr.Radio(list(C.SENSITIVITY), value="Balanced", label="Moderation sensitivity")
                    run_batch = gr.Button("Score file", variant="primary")
            batch_summary = gr.Markdown()
            batch_table = gr.Dataframe(label="Highest-scoring 200 rows", interactive=False, wrap=True)
            download = gr.File(label="Download all results")

        with gr.Tab("Model report"):
            table, images, summary = load_report(predictor.model_dir)
            gr.Markdown(summary)
            if len(table):
                gr.Dataframe(value=table, interactive=False)
            if images:
                gr.Gallery(value=images, columns=2, height="auto", object_fit="contain", label="Graphs")

        with gr.Tab("About"):
            gr.Markdown(
                "**Model:** DeBERTa-v3 encoder, learned layer mix, residual BiGRU, label-wise attention; "
                "weights averaged (EMA); probabilities calibrated per label.\n\n"
                "**Explanations:** each word is removed and the text re-scored; the bigger the drop, the "
                "darker the highlight. This shows what influenced the model, not whether it is right.\n\n"
                "**Limits:** trained mainly on English Wikipedia talk-page comments. It can miss sarcasm, "
                "coded language and other languages, and it can over-flag identity terms. Use it to help "
                "human moderators, not to replace them.")

        outputs = [verdict, bars, highlighted, sentences, words, state, history_state, history_table]
        inputs = [box, sens, choice, history_state]
        go.click(analyze, inputs, outputs)
        box.submit(analyze, inputs, outputs)
        choice.change(rehighlight, [choice, state], highlighted)
        clr.click(clear, None, [box, verdict, bars, highlighted, sentences, words, state])
        run_batch.click(score_file, [upload, column, batch_sens], [batch_summary, batch_table, download])
    demo.handlers = {"analyze": analyze, "score_file": score_file}   # exposed for tests
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="run name or model folder")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="PUBLIC link, no password: use with care")
    args = ap.parse_args()
    print("Loading model ...")
    predictor = Predictor(args.model)
    print(f"Using {predictor.model_dir}")
    demo = build_ui(predictor)
    demo.queue(default_concurrency_limit=1)       # one request at a time on the GPU
    launch_kwargs = {"server_name": "127.0.0.1", "server_port": args.port, "share": args.share,
                     "inbrowser": True, "allowed_paths": [str(Path(predictor.model_dir) / "report")]}
    if css_goes_to_launch():
        launch_kwargs["css"] = CSS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
