"""Anomaly Detection page: severity, plain-language explanations and a timeline of unusual spending."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.anomaly_detection import detect_anomalies
from src.ui.components import (
    anomaly_severity, badge, empty_state, esc, inr, kpi_card_html, page_header, section_header,
)

PLOT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#D7E0EB"),
            hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font_color="#F8FAFC"))
CONFIG = {"displayModeBar": False, "responsive": True}
SEVERITY_RANK = {"High": 0, "Medium": 1, "Low": 2}


def add_severity(flagged: pd.DataFrame) -> pd.DataFrame:
    """Add ``severity`` (High/Medium/Low) and a plain-language ``explanation`` column."""
    out = flagged.copy()
    if out.empty:
        out["severity"], out["severity_kind"], out["explanation"] = [], [], []
        return out
    cut = float(out["anomaly_score"].quantile(0.25))
    labels = [anomaly_severity(float(r), float(s), cut) for r, s in zip(out["category_amount_ratio"], out["anomaly_score"])]
    out["severity"] = [l[0] for l in labels]
    out["severity_kind"] = [l[1] for l in labels]
    explanations = []
    for _, r in out.iterrows():
        ratio, typical = float(r["category_amount_ratio"]), float(r["category_median_amount"])
        parts = []
        if ratio >= 1.5:
            parts.append(f"{inr(float(r['amount']))} is {ratio:.1f}× the typical {r['category']} expense ({inr(typical)}).")
        elif ratio <= 0.5:
            parts.append(f"{inr(float(r['amount']))} is unusually small for {r['category']} (typical {inr(typical)}).")
        else:
            parts.append(f"The amount is close to normal for {r['category']} (typical {inr(typical)}), "
                         "so the model flagged the combination of other signals.")
        parts.append(f"Paid by {r['payment_method']}." if pd.notna(r.get("payment_method")) else "")
        explanations.append(" ".join(p for p in parts if p))
    out["explanation"] = explanations
    return out


def _timeline(full: pd.DataFrame) -> None:
    section_header("🕒 Unusual transactions in context", "Every expense over time — flagged transactions are highlighted.")
    dates = pd.to_datetime(full["date"], errors="coerce")
    normal, flagged = full[full["anomaly_prediction"] == 1], full[full["anomaly_prediction"] == -1]
    fig = go.Figure()
    fig.add_scatter(x=pd.to_datetime(normal["date"]), y=normal["amount"], mode="markers", name="Normal",
                    marker=dict(color="rgba(148,163,184,.55)", size=7), customdata=normal[["category", "description"]].values,
                    hovertemplate="%{x|%d %b %Y}<br><b>%{customdata[0]}</b> · %{customdata[1]}<br>₹%{y:,.0f}<extra>Normal</extra>")
    fig.add_scatter(x=pd.to_datetime(flagged["date"]), y=flagged["amount"], mode="markers", name="Flagged",
                    marker=dict(color="#EF4444", size=13, line=dict(color="#FCA5A5", width=2), symbol="diamond"),
                    customdata=flagged[["category", "description"]].values,
                    hovertemplate="%{x|%d %b %Y}<br><b>%{customdata[0]}</b> · %{customdata[1]}<br>₹%{y:,.0f}<extra>🚨 Flagged</extra>")
    fig.update_layout(**PLOT, height=340, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.12, x=0),
                      xaxis=dict(showgrid=False, title="Date", range=[dates.min(), dates.max()]),
                      yaxis=dict(gridcolor="#1F2937", tickprefix="₹", title="Amount (₹)"), hovermode="closest")
    st.plotly_chart(fig, width="stretch", config=CONFIG, key="anomaly_timeline")


def render(transactions_df: pd.DataFrame) -> None:
    page_header("Spending Anomaly Detection", "Find unusual expenses and understand why each one was flagged.",
                kicker="FINLYTIC AI • UNSUPERVISED ML", chip="ISOLATION FOREST")
    try:
        with st.spinner("Scanning your expenses…"):
            full = detect_anomalies()
        if full is None:
            empty_state("🔎", "Not enough data yet", "Anomaly detection needs at least 10 valid expense transactions.")
            return
        flagged = add_severity(full[full["anomaly_prediction"] == -1])
        flagged = flagged.assign(_rank=flagged["severity"].map(SEVERITY_RANK)).sort_values(["_rank", "anomaly_score"]) if not flagged.empty else flagged
        total, count = len(full), len(flagged)
        high = int((flagged["severity"] == "High").sum()) if count else 0
        cards = [
            ("EXPENSES SCANNED", f"{total:,}", "Valid expense transactions", "💳", "blue"),
            ("FLAGGED", f"{count:,}", f"{count / total * 100:.1f}% of expenses" if total else "", "🚨", "red"),
            ("HIGH SEVERITY", f"{high:,}", "Review these first", "🔥", "orange"),
            ("NORMAL", f"{total - count:,}", "No unusual signal", "✅", "green"),
        ]
        for col, card in zip(st.columns(4, gap="medium"), cards):
            col.markdown(kpi_card_html(*card), unsafe_allow_html=True)

        if count == 0:
            st.markdown('<div class="alert-card info"><div class="alert-icon">🟢</div><div><div class="alert-title">No unusual spending detected</div>'
                        '<div class="alert-body">The model found no expenses that stand out from your normal pattern.</div></div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-card danger"><div class="alert-icon">🚨</div><div><div class="alert-title">{count} transaction{"s" if count != 1 else ""} need review</div>'
                        '<div class="alert-body">Each card below explains why the transaction was flagged. An anomaly is a statistical signal, not proof of an error or fraud.</div></div></div>',
                        unsafe_allow_html=True)

        _timeline(full)

        if count:
            section_header("🚨 Flagged transactions", "Sorted by severity. Severity is relative: it combines how large the amount is for its category with how isolated the model found it.")
            for _, r in flagged.iterrows():
                st.markdown(
                    f"<div class='anom-card {r['severity_kind']}'><div class='anom-top'><div><div class='anom-amount'>{inr(float(r['amount']))}</div>"
                    f"<div class='anom-meta'>{pd.to_datetime(r['date']).strftime('%d %b %Y')} · {esc(r['category'])} · {esc(r['description'] if pd.notna(r['description']) and str(r['description']).strip() else '—')}</div></div>"
                    f"{badge(r['severity'] + ' severity', r['severity_kind'])}</div>"
                    f"<div class='anom-why'><b>Why flagged:</b> {esc(r['explanation'])}</div></div>",
                    unsafe_allow_html=True)

            left, right = st.columns([1.2, 1], gap="medium")
            with left:
                section_header("📊 Flagged spending by category")
                by_cat = flagged.groupby("category")["amount"].sum().sort_values(ascending=False)
                fig = go.Figure(go.Bar(x=by_cat.index, y=by_cat.values, marker_color="#EF4444",
                                       hovertemplate="<b>%{x}</b><br>Flagged: ₹%{y:,.0f}<extra></extra>"))
                fig.update_layout(**PLOT, height=300, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(showgrid=False, title="Category"),
                                  yaxis=dict(gridcolor="#1F2937", tickprefix="₹", title="Flagged amount (₹)"))
                st.plotly_chart(fig, width="stretch", config=CONFIG, key="anomaly_by_cat")
            with right:
                section_header("📖 How to read this")
                st.markdown(
                    "<div class='method-card'>"
                    f"<div class='method-row'><span>{badge('High', 'high')}</span><strong>Far above its category norm or most isolated</strong></div>"
                    f"<div class='method-row'><span>{badge('Medium', 'medium')}</span><strong>2× or more the category median</strong></div>"
                    f"<div class='method-row'><span>{badge('Low', 'low')}</span><strong>Unusual mix of signals only</strong></div>"
                    "<div class='method-row'><span>Anomaly score</span><strong>Lower = more unusual</strong></div></div>",
                    unsafe_allow_html=True)

            with st.expander("📋 Full table & export"):
                table = flagged[["date", "category", "description", "amount", "severity", "anomaly_score", "explanation"]]
                st.dataframe(table, width="stretch", hide_index=True, column_config={
                    "date": "Date", "category": "Category", "description": "Description",
                    "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"), "severity": "Severity",
                    "anomaly_score": st.column_config.NumberColumn("Anomaly score", format="%.4f"), "explanation": "Why flagged"})

        with st.expander("🧩 Method & data notes"):
            st.markdown(
                "<div class='method-card'>"
                "<div class='method-row'><span>Model</span><strong>Isolation Forest (unsupervised)</strong></div>"
                "<div class='method-row'><span>Features</span><strong>Amount, category-relative amount, date, category, payment method</strong></div>"
                "<div class='method-row'><span>Labels required</span><strong>No</strong></div>"
                "<div class='method-row'><span>Expected flag rate</span><strong>≈ 5% of expenses</strong></div></div>",
                unsafe_allow_html=True)
    except Exception as exc:
        st.error(f"Unable to run anomaly detection: {exc}")
