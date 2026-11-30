"""Pure HTML rendering helpers for the UI (no gradio import, so they are unit-testable).
Every piece of user text is HTML-escaped."""
import html

import numpy as np

import config as C

LEVELS = {  # level: (colour, title, subtitle)
    "Clean": ("#16a34a", "Clean", "No category crossed its threshold."),
    "Borderline": ("#d97706", "Borderline", "Close to a threshold. Worth a human look."),
    "Toxic": ("#ea580c", "Toxic", "One or more categories were flagged."),
    "Severe": ("#dc2626", "Severe", "A high-severity category was flagged."),
}
EMPTY = '<div class="tx-empty" style="opacity:.6;padding:18px;text-align:center">Enter some text and press Analyze.</div>'


def word_highlights(drops, probs, labels, category=None,
                    min_prob=C.HL_MIN_PROB, min_drop=C.HL_MIN_DROP, min_rel=C.HL_MIN_REL,
                    thresholds=None):
    """Returns, per word, None or {"score": 0..1, "cats": [(label, drop), ...]}."""
    n = drops.shape[0]
    result = [None] * n
    for j, label in enumerate(labels):
        if category is not None and label != category:
            continue
        eff_min = min(min_prob, float(thresholds[j])) if thresholds is not None else min_prob
        if probs[j] < eff_min or n == 0:
            continue
        col = drops[:, j]
        mx = float(col.max())
        if mx < min_drop:
            continue
        for i in range(n):
            if col[i] >= min_drop and col[i] / mx >= min_rel:
                score = float(col[i] / mx) * (0.4 + 0.6 * float(probs[j]))
                if result[i] is None:
                    result[i] = {"score": score, "cats": [(label, float(col[i]))]}
                else:
                    result[i]["score"] = max(result[i]["score"], score)
                    result[i]["cats"].append((label, float(col[i])))
    return result


def highlight_html(analysis, labels, category=None) -> str:
    text, spans = analysis.text, analysis.spans
    hl = word_highlights(analysis.drops, analysis.probs, labels, category, thresholds=analysis.thresholds)
    parts, pos = [], 0
    for (s, e), h in zip(spans, hl):
        parts.append(html.escape(text[pos:s]))
        word = html.escape(text[s:e])
        if h is None:
            parts.append(word)
        else:
            alpha = 0.22 + 0.63 * min(1.0, h["score"])
            tip = " | ".join(f"{C.DISPLAY[l]} (+{d:.1f})" for l, d in sorted(h["cats"], key=lambda x: -x[1]))
            parts.append(
                f'<span title="{html.escape(tip)}" style="background:rgba(239,68,68,{alpha:.2f});'
                f'border-bottom:2px solid rgb(239,68,68);border-radius:4px;padding:1px 3px;'
                f'font-weight:600">{word}</span>')
        pos = e
    parts.append(html.escape(text[pos:]))
    n_hl = sum(h is not None for h in hl)
    if n_hl:
        note = f"{n_hl} word(s) highlighted. Hover a word to see its categories. Darker = bigger contribution."
    else:
        note = "No specific words stand out for the selected category."
    if analysis.truncated:
        note += " Long text: only the most relevant part was explained word by word (scores cover all of it)."
    return (f'<div style="white-space:pre-wrap;line-height:2.1;font-size:1.05rem;padding:16px;'
            f'border:1px solid rgba(128,128,128,.3);border-radius:12px;max-height:420px;overflow:auto">'
            f'{"".join(parts)}</div><div style="opacity:.7;font-size:.85rem;margin-top:6px">{note}</div>')


def bars_html(probs, labels, thresholds) -> str:
    rows = []
    for l, p, t in zip(labels, probs, thresholds):
        flagged = p >= t
        color = "#ef4444" if flagged else ("#f59e0b" if p >= 0.6 * t else "#22c55e")
        badge = ('<span style="background:#ef4444;color:#fff;border-radius:99px;padding:1px 8px;'
                 'font-size:.68rem;margin-left:8px">FLAGGED</span>') if flagged else ""
        rows.append(
            f'<div style="margin:11px 0"><div style="display:flex;justify-content:space-between;'
            f'font-weight:600"><span>{C.DISPLAY[l]}{badge}</span><span>{p * 100:.1f}%</span></div>'
            f'<div style="position:relative;background:rgba(128,128,128,.22);border-radius:99px;height:12px">'
            f'<div style="width:{max(p * 100, 0.6):.1f}%;background:{color};height:100%;border-radius:99px"></div>'
            f'<div title="flag threshold {t * 100:.0f}%" style="position:absolute;left:{t * 100:.1f}%;top:-3px;'
            f'width:2px;height:18px;background:currentColor;opacity:.65"></div></div></div>')
    rows.append('<div style="opacity:.6;font-size:.8rem">The thin marker on each bar is its flag threshold.</div>')
    return "".join(rows)


def verdict_html(level, flagged, probs=None, latency_ms=None) -> str:
    color, title, sub = LEVELS[level]
    names = ", ".join(C.DISPLAY[l] for l in flagged)
    detail = f"Flagged: {names}" if flagged else sub
    meta = []
    if probs is not None and len(probs):
        meta.append(f"highest score {float(np.max(probs)) * 100:.1f}%")
    if latency_ms is not None:
        meta.append(f"{latency_ms:.0f} ms")
    return (f'<div style="padding:18px 20px;border-radius:14px;border:1px solid {color};'
            f'border-left:10px solid {color};background:{color}1f">'
            f'<div style="font-size:1.6rem;font-weight:800;color:{color}">{title}</div>'
            f'<div>{html.escape(detail)}</div>'
            f'<div style="opacity:.6;font-size:.8rem;margin-top:4px">{" · ".join(meta)}</div></div>')


def sentences_html(analysis, labels) -> str:
    if not analysis.sentences:
        return '<div style="opacity:.6">Only one sentence, so there is nothing to break down.</div>'
    rows = []
    for n, (s, e, p) in enumerate(analysis.sentences, 1):
        j = int(np.argmax(p / np.maximum(analysis.thresholds, 1e-6)))
        hit = p[j] >= analysis.thresholds[j]
        color = "#ef4444" if hit else "#22c55e"
        tag = f"{C.DISPLAY[labels[j]]} {p[j] * 100:.0f}%" if hit else "ok"
        snippet = analysis.text[s:e]
        snippet = snippet if len(snippet) <= 260 else snippet[:257] + "..."
        rows.append(
            f'<div style="display:flex;gap:10px;padding:8px 10px;margin:6px 0;border-radius:8px;'
            f'border-left:6px solid {color};background:rgba(128,128,128,.08)">'
            f'<span style="opacity:.5">{n}</span><span style="flex:1">{html.escape(snippet)}</span>'
            f'<span style="color:{color};font-weight:700;white-space:nowrap">{tag}</span></div>')
    return f'<div style="max-height:420px;overflow:auto">{"".join(rows)}</div>'


def top_words(analysis, labels, limit=10) -> list:
    """Rows [word, strongest category, impact] for the explanation table."""
    hl = word_highlights(analysis.drops, analysis.probs, labels, thresholds=analysis.thresholds)
    rows = []
    for (s, e), h in zip(analysis.spans, hl):
        if h:
            label, drop = max(h["cats"], key=lambda x: x[1])
            rows.append([analysis.text[s:e], C.DISPLAY[label], round(drop, 2)])
    return sorted(rows, key=lambda r: -r[2])[:limit]
