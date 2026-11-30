"""Shared UI building blocks for Finlytic AI.

Pure HTML/logic helpers live here so every page uses the same cards, badges,
headers and status rules. Anything that does not need Streamlit is unit-tested
in ``tests/test_ui_components.py``.
"""
from __future__ import annotations

import html
import re
from datetime import datetime

import streamlit as st

GREEN, AMBER, RED, BLUE, PURPLE = "#10B981", "#F59E0B", "#EF4444", "#3B82F6", "#8B5CF6"


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


def inr(value: float, decimals: int = 2) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}₹{abs(value):,.{decimals}f}"


# ---------------------------------------------------------------- page chrome
def page_header(title: str, subtitle: str, kicker: str | None = None, chip: str | None = None) -> None:
    """One consistent hero for every page: kicker, title, subtitle and a status chip."""
    kicker_html = f'<div class="hero-kicker">{esc(kicker)}</div>' if kicker else ""
    chip_html = f'<div class="hero-chip">● {esc(chip)}</div>' if chip else ""
    st.markdown(
        f'<div class="hero"><div class="hero-main">{kicker_html}<h1>{esc(title)}</h1>'
        f"<p>{esc(subtitle)}</p></div>{chip_html}</div>",
        unsafe_allow_html=True,
    )


def section_header(title: str, caption: str | None = None) -> None:
    cap = f'<div class="section-caption">{esc(caption)}</div>' if caption else ""
    st.markdown(f'<div class="section-head">{esc(title)}</div>{cap}', unsafe_allow_html=True)


def kpi_card_html(label: str, value: str, sub: str = "", icon: str = "", accent: str = "green") -> str:
    """Same structure for every KPI card so heights and spacing always match."""
    return (
        f'<div class="kpi-card {esc(accent)} dash-fade">'
        f'<div class="kpi-top"><span class="kpi-icon">{icon}</span><span class="kpi-label">{esc(label)}</span></div>'
        f'<div class="kpi-value">{esc(value)}</div><div class="kpi-sub">{esc(sub)}</div></div>'
    )


def empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="empty-state"><div class="empty-icon">{icon}</div>'
        f'<div class="empty-title">{esc(title)}</div><div class="empty-text">{esc(text)}</div></div>',
        unsafe_allow_html=True,
    )


def badge(text: str, kind: str = "info", icon: str = "") -> str:
    """Pill badge. ``kind`` is one of safe/warning/danger/info/neutral/high/medium/low."""
    return f'<span class="pill {esc(kind)}">{icon + " " if icon else ""}{esc(text)}</span>'


# ---------------------------------------------------------------- flash messages
def set_flash(kind: str, message: str) -> None:
    """Remember a message across ``st.rerun()`` so success feedback is not lost."""
    st.session_state["_flash"] = (kind, message)


def show_flash() -> None:
    flash = st.session_state.pop("_flash", None)
    if not flash:
        return
    kind, message = flash
    {"success": st.success, "error": st.error, "warning": st.warning}.get(kind, st.info)(message)


# ---------------------------------------------------------------- password strength
def password_checks(password: str) -> dict[str, bool]:
    return {
        "At least 8 characters": len(password) >= 8,
        "Upper and lower case letters": bool(re.search(r"[a-z]", password) and re.search(r"[A-Z]", password)),
        "A number": bool(re.search(r"\d", password)),
        "A symbol (e.g. ! @ #)": bool(re.search(r"[^A-Za-z0-9]", password)),
    }


def password_strength(password: str) -> tuple[int, str, str]:
    """Return (score 0-4, label, colour). Length under 8 can never exceed 'Too short'."""
    if not password:
        return 0, "", "#334155"
    if len(password) < 8:
        return 1, "Too short", RED
    checks = password_checks(password)
    score = sum(checks.values())  # the length check is already true here
    if len(password) >= 12 and score >= 3:
        score = min(score + 1, 5)
    score = min(score, 4)
    label, colour = {1: ("Weak", RED), 2: ("Fair", AMBER), 3: ("Good", BLUE), 4: ("Strong", GREEN)}[max(score, 1)]
    return score, label, colour


def strength_meter_html(password: str) -> str:
    score, label, colour = password_strength(password)
    if not password:
        return ""
    segments = "".join(
        f'<span class="seg" style="background:{colour if i < score else "#243244"}"></span>' for i in range(4)
    )
    checks = "".join(
        f'<li class="{"ok" if ok else ""}">{"✓" if ok else "○"} {esc(name)}</li>'
        for name, ok in password_checks(password).items()
    )
    return (
        f'<div class="pw-meter"><div class="pw-bar">{segments}</div>'
        f'<div class="pw-label" style="color:{colour}">Password strength: <b>{esc(label)}</b></div>'
        f'<ul class="pw-checks">{checks}</ul></div>'
    )


# ---------------------------------------------------------------- budget status
SAFE_BELOW, WARN_BELOW = 80.0, 100.0


def budget_status(used_pct: float) -> tuple[str, str, str, str]:
    """(label, kind, colour, icon). Distinct label + icon + colour so it is not colour-only."""
    if used_pct > WARN_BELOW:
        return "Exceeded", "danger", RED, "✖"
    if used_pct >= SAFE_BELOW:
        return "Warning", "warning", AMBER, "⚠"
    return "Safe", "safe", GREEN, "✔"


def progress_bar_html(pct: float, colour: str, height: int = 8) -> str:
    return (
        f'<div class="bar-track" style="height:{height}px" role="progressbar" aria-valuenow="{min(max(pct, 0), 999):.0f}" '
        f'aria-valuemin="0" aria-valuemax="100"><div class="bar-fill" style="width:{min(max(pct, 0), 100):.1f}%;background:{colour}"></div></div>'
    )


# ---------------------------------------------------------------- priorities
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def priority_badge(priority: str) -> str:
    label = {"high": "High priority", "medium": "Medium priority", "low": "Low priority"}[priority]
    return badge(label, priority)


def recommendation_card(priority: str, icon: str, title: str, body: str, action: str = "") -> str:
    act = f'<div class="rec-action"><b>Suggested action:</b> {esc(action)}</div>' if action else ""
    return (
        f'<div class="rec-card {esc(priority)}"><div class="rec-head"><div class="rec-title">{icon} {esc(title)}</div>'
        f"{priority_badge(priority)}</div><div class=\"rec-body\">{esc(body)}</div>{act}</div>"
    )


def alert_card(kind: str, title: str, body: str) -> str:
    icon = {"danger": "🚨", "warning": "⚠️", "info": "ℹ️"}.get(kind, "ℹ️")
    return f'<div class="alert-card {esc(kind)}"><div class="alert-icon">{icon}</div><div><div class="alert-title">{esc(title)}</div><div class="alert-body">{esc(body)}</div></div></div>'


# ---------------------------------------------------------------- long text
def split_preview(text: str, limit: int = 520) -> tuple[str, str]:
    """Split long text at a paragraph/sentence boundary -> (preview, remainder)."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text, ""
    cut = text.rfind("\n\n", 0, limit)
    if cut < limit * 0.4:
        cut = max(text.rfind(". ", 0, limit) + 1, 0)
    if cut < limit * 0.4:
        cut = limit
    return text[:cut].rstrip(), text[cut:].lstrip()


def readable_block(text: str, limit: int = 520, label: str = "Read the full response") -> None:
    preview, rest = split_preview(text, limit)
    st.markdown(preview)
    if rest:
        with st.expander(label):
            st.markdown(rest)


# ---------------------------------------------------------------- citations / RAG sources
def relevance_of(passage: dict) -> float | None:
    """Best available 0-1 relevance for a retrieved passage (None when the tool did not report one)."""
    vals = [passage.get(k) for k in ("score", "bm25_score", "dense_score")]
    vals = [float(v) for v in vals if v is not None]
    return min(max(max(vals), 0.0), 1.0) if vals else None


def relevance_label(value: float | None) -> tuple[str, str]:
    if value is None:
        return "Relevant", "info"
    if value >= 0.6:
        return "High relevance", "safe"
    if value >= 0.35:
        return "Medium relevance", "warning"
    return "Low relevance", "neutral"


def anchor_id(prefix: str, n) -> str:
    return f"src-{re.sub(r'[^a-zA-Z0-9_-]', '', str(prefix))}-{n}"


def linkify_citations(text: str, prefix: str, valid: set[int] | None = None) -> str:
    """Turn ``[n]`` markers into links that jump to the matching source card."""
    def repl(match: re.Match) -> str:
        n = int(match.group(1))
        if valid is not None and n not in valid:
            return match.group(0)
        return f"[\\[{n}\\]](#{anchor_id(prefix, n)})"

    return re.sub(r"(?<!\[)\[(\d{1,2})\](?!\()", repl, text or "")


def source_card_html(passage: dict, n: int, prefix: str, preview_chars: int = 240) -> str:
    rel = relevance_of(passage)
    label, kind = relevance_label(rel)
    meter = ""
    if rel is not None:
        meter = f'<div class="rel-row">{progress_bar_html(rel * 100, {"safe": GREEN, "warning": AMBER}.get(kind, "#64748B"), 6)}<span>{rel * 100:.0f}%</span></div>'
    text = str(passage.get("text", "")).strip()
    snippet = text if len(text) <= preview_chars else text[:preview_chars].rsplit(" ", 1)[0] + "…"
    return (
        f'<div class="source-card" id="{anchor_id(prefix, n)}"><div class="source-top">'
        f'<span class="cite-num">{n}</span><div class="source-title">{esc(passage.get("section", "Untitled section"))}</div>{badge(label, kind)}</div>'
        f'<div class="source-file">📄 {esc(passage.get("source", "knowledge base"))}</div>{meter}'
        f'<div class="source-snippet">{esc(snippet)}</div></div>'
    )


def render_sources(passages: list[dict], prefix: str, expand_text: bool = True) -> None:
    """Sources footer: one card per passage, full passage text in an expander."""
    if not passages:
        return
    st.markdown(f'<div class="sources-head">📚 Sources <span>({len(passages)})</span></div>', unsafe_allow_html=True)
    for i, passage in enumerate(passages, start=1):
        n = int(passage.get("cite", i))
        st.markdown(source_card_html(passage, n, prefix), unsafe_allow_html=True)
        if expand_text and len(str(passage.get("text", ""))) > 240:
            with st.expander(f"Show full passage [{n}]"):
                st.markdown(str(passage["text"]))


def no_source_state(query: str | None = None, topics: list[str] | None = None) -> None:
    topic_html = ""
    if topics:
        topic_html = '<div class="topic-row">' + "".join(f'<span class="pill neutral">{esc(t)}</span>' for t in topics[:8]) + "</div>"
    who = f" for “{esc(query)}”" if query else ""
    st.markdown(
        f'<div class="empty-state"><div class="empty-icon">🔍</div><div class="empty-title">No relevant source found{who}</div>'
        f'<div class="empty-text">The knowledge base does not appear to cover this. Try different wording, or ask about one of these topics:</div>{topic_html}</div>',
        unsafe_allow_html=True,
    )


def typing_indicator_html(label: str = "Finlytic AI is thinking") -> str:
    return f'<div class="typing"><span class="typing-label">{esc(label)}</span><span class="dot"></span><span class="dot"></span><span class="dot"></span></div>'


def now_label() -> str:
    return datetime.now().strftime("%H:%M")


# ---------------------------------------------------------------- anomalies
def anomaly_severity(ratio: float, score: float, score_cut: float) -> tuple[str, str]:
    """Rank a flagged transaction. Uses how far above the category median it is
    and how isolated the model found it (``score <= score_cut`` = most isolated)."""
    if ratio >= 3 or score <= score_cut:
        return "High", "high"
    if ratio >= 2:
        return "Medium", "medium"
    return "Low", "low"


def prediction_confidence(r2: float, beats_baseline: bool, mae: float, predicted: float) -> tuple[str, str, str]:
    """(label, kind, explanation) for the forecast quality — deliberately conservative."""
    rel_err = mae / predicted if predicted > 0 else 9.9
    if beats_baseline and r2 >= 0.5 and rel_err <= 0.5:
        return "High confidence", "safe", "Beats the naive 7-day baseline and explains most day-to-day variation."
    if beats_baseline or r2 >= 0.2:
        return "Moderate confidence", "warning", "Some predictive signal, but daily spending is noisy — treat as an estimate."
    return "Low confidence", "danger", "Does not beat the simple 7-day average — use only as a rough guide."


def strip_sources_footer(text: str) -> str:
    """Drop the plain-text 'Sources' list an answer may end with (the UI shows source cards instead)."""
    return re.sub(r"\n+\s*(?:#{1,6}\s*)?\**Sources\**:?\s*\n(?:\s*[-*]\s*\[\d+\].*(?:\n|$))+\s*$", "", text or "").rstrip()
