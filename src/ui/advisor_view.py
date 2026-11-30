"""AI Advisor: rule-based insights and (optional) AI-generated recommendations, kept clearly separate."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import MOCK_LLM, is_llm_configured
from src.ui.components import (
    PRIORITY_ORDER, alert_card, badge, esc, inr, kpi_card_html, page_header, progress_bar_html, readable_block,
    recommendation_card, section_header,
)


def compute_metrics(df: pd.DataFrame) -> dict:
    work = df.copy()
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0)
    kind = work["type"].astype(str).str.strip().str.lower()
    income = float(work.loc[kind == "income", "amount"].sum())
    expenses_df = work[kind == "expense"]
    expenses = float(expenses_df["amount"].sum())
    by_cat = expenses_df.groupby("category")["amount"].sum().sort_values(ascending=False) if not expenses_df.empty else pd.Series(dtype=float)
    top_cat = str(by_cat.index[0]) if not by_cat.empty else "—"
    top_amt = float(by_cat.iloc[0]) if not by_cat.empty else 0.0
    return {
        "income": income, "expenses": expenses, "savings": income - expenses,
        "rate": ((income - expenses) / income * 100) if income > 0 else 0.0,
        "by_cat": by_cat, "top_cat": top_cat, "top_amt": top_amt,
        "top_pct": (top_amt / expenses * 100) if expenses > 0 else 0.0,
        "avg_expense": float(expenses_df["amount"].mean()) if not expenses_df.empty else 0.0,
    }


def build_alerts(m: dict, over_budget: list[str]) -> list[tuple[str, str, str]]:
    """Important warnings only: (kind, title, body). Empty list = nothing urgent."""
    alerts = []
    if m["income"] > 0 and m["savings"] < 0:
        alerts.append(("danger", "Spending exceeds income", f"Expenses are {inr(abs(m['savings']))} higher than recorded income."))
    elif m["income"] > 0 and m["rate"] < 10:
        alerts.append(("warning", "Very low savings rate", f"You are keeping only {m['rate']:.1f}% of income. Aim for at least 10–20%."))
    if m["top_pct"] >= 40 and len(m["by_cat"]) >= 2:  # one category is trivially 100%
        alerts.append(("warning", f"{m['top_cat']} dominates your spending", f"{m['top_pct']:.0f}% of all expenses are in this one category."))
    if over_budget:
        alerts.append(("danger", f"{len(over_budget)} budget{'s' if len(over_budget) != 1 else ''} exceeded this month",
                       "Over limit: " + ", ".join(over_budget[:5]) + ("…" if len(over_budget) > 5 else "") + "."))
    return alerts


def build_recommendations(m: dict) -> list[dict]:
    """Deterministic, rule-based recommendations, each with a priority and a concrete action."""
    recs: list[dict] = []
    income, expenses, savings, rate = m["income"], m["expenses"], m["savings"], m["rate"]
    if savings <= 0:
        recs.append(dict(priority="high", icon="🔴", title="Review your cash flow",
                         body="Expenses currently meet or exceed income, so nothing is being saved.",
                         action="List your discretionary categories and cut or cap the largest one first."))
    elif rate < 10:
        recs.append(dict(priority="high", icon="🟠", title="Build a savings buffer",
                         body=f"Your savings rate is {rate:.1f}%, below the 10% minimum most guidelines suggest.",
                         action="Move a fixed amount to savings on payday, before spending."))
    elif rate < 20:
        recs.append(dict(priority="medium", icon="🔵", title="Strengthen your savings rate",
                         body=f"Your savings rate is {rate:.1f}% — decent, with room to grow toward 20%.",
                         action="Raise the amount you save by 1–2 percentage points each month."))
    else:
        recs.append(dict(priority="low", icon="🟢", title="Maintain your savings habit",
                         body=f"Your savings rate is {rate:.1f}%, at or above the 20% benchmark.",
                         action="Keep tracking expenses so the pattern holds."))
    if not m["by_cat"].empty:
        if m["top_pct"] >= 30:
            recs.append(dict(priority="medium", icon="🎯", title=f"Watch your largest category: {m['top_cat']}",
                             body=f"{m['top_cat']} accounts for {m['top_pct']:.1f}% of expenses ({inr(m['top_amt'])}).",
                             action="Set a monthly budget for this category on the Budget page."))
        else:
            recs.append(dict(priority="low", icon="📊", title="Spending is reasonably spread out",
                             body=f"Your largest category, {m['top_cat']}, is {m['top_pct']:.1f}% of expenses.",
                             action="Keep an eye on category trends over time."))
        recs.append(dict(priority="low", icon="🧮", title=f"Optional {m['top_cat']} target",
                         body=f"Trimming {m['top_cat']} by 10% would free about {inr(m['top_amt'] * 0.10)} over the recorded period. "
                              "This is an illustration, not a required cut.",
                         action="Only if it fits your goals."))
    if income > 0 and expenses / income > 0.8 and savings > 0:
        recs.append(dict(priority="medium", icon="⚠️", title="Spending ratio is high",
                         body=f"Expenses use {expenses / income * 100:.1f}% of income, leaving a thin margin.",
                         action="Review recurring bills and subscriptions."))
    elif income > 0 and savings > 0:
        recs.append(dict(priority="low", icon="📌", title="Keep your records current",
                         body="Up-to-date transactions make budgets, forecasts and recommendations more accurate.",
                         action="Log new transactions weekly."))
    return sorted(recs, key=lambda r: PRIORITY_ORDER[r["priority"]])


def _over_budget_categories(df: pd.DataFrame) -> list[str]:
    try:
        from src.repository import get_budgets
        budgets = get_budgets()
        if budgets.empty:
            return []
        month = pd.Timestamp.today().strftime("%Y-%m")
        work = df[df["type"].astype(str).str.lower() == "expense"].copy()
        work["m"] = pd.to_datetime(work["date"], errors="coerce").dt.to_period("M").astype(str)
        spent = work[work["m"] == month].groupby("category")["amount"].sum()
        return [c for c, b in zip(budgets["category"], budgets["budget"]) if float(spent.get(c, 0)) > float(b)]
    except Exception:
        return []


def _health_panel(m: dict) -> None:
    rate = m["rate"]
    if rate >= 30:
        title, text, icon, kind = "Strong savings position", "Your savings rate is at least 30%.", "🟢", "safe"
    elif rate >= 20:
        title, text, icon, kind = "Good savings position", "Your savings rate is between 20% and 30%.", "🔵", "info"
    elif rate >= 10:
        title, text, icon, kind = "Moderate savings position", "Your savings rate is between 10% and 20%.", "🟠", "warning"
    else:
        title, text, icon, kind = "Savings need attention", "Your savings rate is below 10% or expenses exceed income.", "🔴", "danger"
    colour = {"safe": "#10B981", "info": "#3B82F6", "warning": "#F59E0B", "danger": "#EF4444"}[kind]
    st.markdown(
        f"<div class='ui-card'><div class='ui-card-title'>❤️ Financial health</div>"
        f"<div style='display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0 10px'>"
        f"<div style='color:#F8FAFC;font-weight:800'>{icon} {title}</div>{badge(f'{max(rate, 0):.1f}% saved', kind)}</div>"
        f"{progress_bar_html(max(rate, 0) / 50 * 100, colour, 10)}"
        f"<div class='ui-card-subtitle' style='margin-top:8px'>{text} Scale: 0–50% of income.</div></div>",
        unsafe_allow_html=True,
    )


def _focus_panel(m: dict) -> None:
    if m["by_cat"].empty:
        st.info("No expense transactions available.")
        return
    st.markdown(
        f"<div class='ui-card'><div class='ui-card-title'>🏆 Spending focus</div>"
        f"<div style='color:#F8FAFC;font-weight:800;font-size:18px;margin-top:6px'>🛒 {esc(m['top_cat'])}</div>"
        f"<div class='ui-card-subtitle'>{inr(m['top_amt'])} · {m['top_pct']:.1f}% of expenses<br>"
        f"Average expense: {inr(m['avg_expense'])}</div></div>",
        unsafe_allow_html=True,
    )


def _ai_tab(transactions_df: pd.DataFrame, m: dict) -> None:
    if MOCK_LLM:
        mode, kind = "Local mock mode — responses are placeholders, not real AI output", "warning"
    elif is_llm_configured():
        mode, kind = "Live language model", "safe"
    else:
        mode, kind = "API key missing — live generation unavailable", "danger"
    st.markdown(
        f"<div class='origin-banner'>🧠 <div><b style='color:#F8FAFC'>AI-generated recommendations</b><br>"
        f"Written by a language model from a summary of your data. They can be wrong — verify before acting. "
        f"{badge(mode, kind)}</div></div>",
        unsafe_allow_html=True,
    )
    state_key = "advisor_ai_text"
    if st.button("✨ Generate AI recommendations", key="advisor_generate_ai", type="primary"):
        from src.llm_client import answer_with_llm
        prompt = ("Give 4 prioritised, practical recommendations to improve my personal finances. "
                  "Use short headings with High/Medium/Low priority labels, and base them only on my recorded data.")
        with st.spinner("Generating recommendations…"):
            try:
                st.session_state[state_key] = answer_with_llm(prompt, transactions_df, None)
            except Exception as exc:
                st.session_state[state_key] = None
                st.error(f"Could not generate recommendations: {exc}")
    text = st.session_state.get(state_key)
    if text:
        st.markdown(badge("AI-generated", "info", "🧠"), unsafe_allow_html=True)
        readable_block(text, limit=700, label="Read the rest of this response")
    else:
        st.caption("Nothing generated yet. The rule-based insights tab works without any AI service.")


def render(transactions_df: pd.DataFrame) -> None:
    page_header("Financial Advisor", "Understand your spending patterns and get practical, prioritised recommendations.",
                kicker="FINLYTIC AI • EXPLAINABLE FINANCIAL INSIGHTS", chip="RULE-BASED + OPTIONAL AI")
    if transactions_df.empty:
        st.info("No financial data available yet. Add transactions to generate financial insights.")
        return

    m = compute_metrics(transactions_df)
    cards = [
        ("TOTAL INCOME", inr(m["income"]), "Money received across your records", "💵", "green"),
        ("TOTAL EXPENSES", inr(m["expenses"]), "Total spending recorded", "💸", "red"),
        ("NET SAVINGS", inr(m["savings"]), "Income minus expenses", "💰", "blue"),
        ("SAVINGS RATE", f"{m['rate']:.1f}%", "Savings as a share of income", "📈", "purple"),
    ]
    for col, card in zip(st.columns(4, gap="medium"), cards):
        col.markdown(kpi_card_html(*card), unsafe_allow_html=True)

    alerts = build_alerts(m, _over_budget_categories(transactions_df))
    if alerts:
        section_header("⚠️ Needs your attention")
        for kind, title, body in alerts:
            st.markdown(alert_card(kind, title, body), unsafe_allow_html=True)

    rules_tab, ai_tab = st.tabs(["📐 Rule-based insights", "🧠 AI-generated recommendations"])
    with rules_tab:
        st.markdown(f"<div class='origin-banner'>📐 <div><b style='color:#F8FAFC'>Rule-based insights</b><br>"
                    "Calculated from fixed thresholds on your recorded data — no AI model involved, so the same data always gives the same result.</div></div>",
                    unsafe_allow_html=True)
        left, right = st.columns([1.05, 1], gap="medium")
        with left:
            _health_panel(m)
        with right:
            _focus_panel(m)
        section_header("💡 Recommendations", "Sorted by priority — start at the top.")
        for rec in build_recommendations(m):
            st.markdown(recommendation_card(rec["priority"], rec["icon"], rec["title"], rec["body"], rec["action"]), unsafe_allow_html=True)
        if not m["by_cat"].empty:
            section_header("📊 Spending signals", "Your five largest expense categories.")
            for category, amount in m["by_cat"].head(5).items():
                pct = float(amount) / m["expenses"] * 100 if m["expenses"] else 0
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;margin:10px 0 5px;color:#E2E8F0;font-size:13px;font-weight:700'>"
                    f"<span>{esc(category)}</span><span>{inr(float(amount))} · {pct:.1f}%</span></div>{progress_bar_html(pct, '#3B82F6', 8)}",
                    unsafe_allow_html=True)
    with ai_tab:
        _ai_tab(transactions_df, m)
