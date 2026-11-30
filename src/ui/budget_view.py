"""Budget page: monthly budget vs actual with clear safe / warning / exceeded states."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.budget_manager import delete_budget, save_budget
from src.repository import get_budgets
from src.ui.components import (
    GREEN, AMBER, RED, badge, budget_status, empty_state, esc, inr, kpi_card_html, page_header,
    progress_bar_html, section_header, set_flash, show_flash,
)

NEW_CATEGORY = "➕ New category…"
PLOT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#D7E0EB"),
            hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font_color="#F8FAFC"))
CONFIG = {"displayModeBar": False, "responsive": True}


def build_budget_frame(budgets_df: pd.DataFrame, spent_df: pd.DataFrame) -> pd.DataFrame:
    """Merge limits with actual spend and add remaining / usage / status columns."""
    frame = budgets_df.merge(spent_df, on="category", how="left")
    frame["amount"] = frame["amount"].fillna(0.0)
    frame["remaining"] = frame["budget"] - frame["amount"]
    frame["usage_pct"] = [(a / b * 100) if b > 0 else 0.0 for a, b in zip(frame["amount"], frame["budget"])]
    frame["status"] = [budget_status(p)[0] for p in frame["usage_pct"]]
    return frame


def _kpis(frame: pd.DataFrame, month: str) -> tuple[float, float, float]:
    budget, spent = float(frame["budget"].sum()), float(frame["amount"].sum())
    remaining, usage = budget - spent, (spent / budget * 100) if budget > 0 else 0.0
    exceeded, warning = int((frame["status"] == "Exceeded").sum()), int((frame["status"] == "Warning").sum())
    over = remaining < 0
    cards = [
        ("TOTAL BUDGET", inr(budget), f"Planned across {len(frame)} categories", "💰", "green"),
        (f"SPENT IN {month}", inr(spent), f"{usage:.1f}% of total budget used", "💸", "red"),
        ("OVER BUDGET BY" if over else "REMAINING", inr(abs(remaining)),
         "Combined amount above limits" if over else "Left to spend this month", "📌", "red" if over else "blue"),
        ("NEEDS ATTENTION", str(exceeded + warning), f"{exceeded} exceeded · {warning} warning", "⚠️", "orange"),
    ]
    for col, card in zip(st.columns(4, gap="medium"), cards):
        col.markdown(kpi_card_html(*card), unsafe_allow_html=True)
    return budget, spent, usage


def _legend() -> None:
    st.markdown(
        "<div class='legend-row'><b style='color:#E2E8F0'>Status key</b>"
        f"{badge('Safe · under 80%', 'safe', '✔')}{badge('Warning · 80–100%', 'warning', '⚠')}"
        f"{badge('Exceeded · over 100%', 'danger', '✖')}</div>",
        unsafe_allow_html=True,
    )


def _charts(frame: pd.DataFrame) -> None:
    left, right = st.columns([1.2, 1], gap="medium")
    colours = [budget_status(p)[2] for p in frame["usage_pct"]]
    with left:
        st.markdown('<div class="ui-card-title">📊 Category comparison</div><div class="ui-card-subtitle">Budget limit next to actual spending; the actual bar is coloured by status.</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_bar(name="Budget limit", x=frame["category"], y=frame["budget"], marker_color="#3B82F6",
                    hovertemplate="<b>%{x}</b><br>Budget: ₹%{y:,.0f}<extra></extra>")
        fig.add_bar(name="Actual spend", x=frame["category"], y=frame["amount"], marker_color=colours,
                    customdata=frame[["usage_pct", "remaining"]].values,
                    hovertemplate="<b>%{x}</b><br>Spent: ₹%{y:,.0f}<br>Used: %{customdata[0]:.0f}%<br>Remaining: ₹%{customdata[1]:,.0f}<extra></extra>")
        fig.update_layout(**PLOT, barmode="group", height=340, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=1.12, x=0), xaxis=dict(showgrid=False, title="Category"),
                          yaxis=dict(gridcolor="#1F2937", tickprefix="₹", title="Amount (₹)"))
        st.plotly_chart(fig, width="stretch", config=CONFIG, key="budget_compare")
    with right:
        st.markdown('<div class="ui-card-title">🎯 Budget used by category</div><div class="ui-card-subtitle">Dotted lines mark the 80% warning and 100% limit.</div>', unsafe_allow_html=True)
        ordered = frame.sort_values("usage_pct")
        fig = go.Figure(go.Bar(
            x=ordered["usage_pct"], y=ordered["category"], orientation="h",
            marker_color=[budget_status(p)[2] for p in ordered["usage_pct"]],
            text=[f"{p:.0f}%" for p in ordered["usage_pct"]], textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>%{x:.0f}% of budget used<extra></extra>"))
        fig.add_vline(x=80, line_dash="dot", line_color=AMBER)
        fig.add_vline(x=100, line_dash="dot", line_color=RED)
        fig.update_layout(**PLOT, height=340, margin=dict(l=10, r=40, t=10, b=10), showlegend=False,
                          xaxis=dict(gridcolor="#1F2937", ticksuffix="%", title="Share of budget used",
                                     range=[0, max(120, float(ordered["usage_pct"].max()) * 1.15)]),
                          yaxis=dict(showgrid=False))
        st.plotly_chart(fig, width="stretch", config=CONFIG, key="budget_usage")


def _category_cards(frame: pd.DataFrame) -> None:
    section_header("🗂️ Category budgets", "Most-used budgets first, so the ones that need attention are at the top.")
    ordered = frame.sort_values("usage_pct", ascending=False)
    cols = st.columns(3, gap="medium")
    for i, (_, row) in enumerate(ordered.iterrows()):
        label, kind, colour, icon = budget_status(float(row["usage_pct"]))
        remaining = float(row["remaining"])
        foot = f"{inr(remaining)} remaining" if remaining >= 0 else f"{inr(abs(remaining))} over limit"
        cols[i % 3].markdown(
            f"<div class='budget-card' style='--accent:{colour}'><div class='bc-head'><div class='bc-name'>{esc(row['category'])}</div>"
            f"{badge(label, kind, icon)}</div>"
            f"<div class='bc-amount'>{inr(float(row['amount']))} <small>/ {inr(float(row['budget']))}</small></div>"
            f"<div style='margin-top:12px'>{progress_bar_html(float(row['usage_pct']), colour, 9)}</div>"
            f"<div class='bc-foot'><span>{foot}</span><span style='color:{colour};font-weight:800'>{row['usage_pct']:.0f}% used</span></div></div>",
            unsafe_allow_html=True,
        )


def _details_table(frame: pd.DataFrame) -> None:
    section_header("📋 Budget details")
    table = frame[["category", "budget", "amount", "remaining", "usage_pct", "status"]].copy()
    table["status"] = table["status"].map({"Safe": "✔ Safe", "Warning": "⚠ Warning", "Exceeded": "✖ Exceeded"})
    st.dataframe(
        table, width="stretch", hide_index=True,
        column_config={
            "category": "Category",
            "budget": st.column_config.NumberColumn("Budget", format="₹%.2f"),
            "amount": st.column_config.NumberColumn("Actual spending", format="₹%.2f"),
            "remaining": st.column_config.NumberColumn("Remaining", format="₹%.2f", help="Negative = over the limit"),
            "usage_pct": st.column_config.NumberColumn("Used", format="%.0f%%"),
            "status": "Status",
        },
    )


def _manage(budgets_df: pd.DataFrame, unbudgeted: list[str]) -> None:
    with st.expander("⚙️ Create, edit or delete a category budget", expanded=False):
        add_tab, delete_tab = st.tabs(["➕ Add / update", "🗑️ Delete"])
        existing = budgets_df["category"].dropna().astype(str).tolist()
        with add_tab:
            st.caption("Pick an existing category to change its limit, or add a new one. Limits are monthly.")
            options = existing + [c for c in unbudgeted if c not in existing] + [NEW_CATEGORY]
            choice = st.selectbox("Category", options, key="budget_cat_choice",
                                  help="Categories with spending but no budget are listed so you can cover them.")
            is_new = choice == NEW_CATEGORY
            current = None if is_new else budgets_df.loc[budgets_df["category"] == choice, "budget"]
            current_value = float(current.iloc[0]) if current is not None and not current.empty else None
            if current_value is not None:
                st.caption(f"Current limit for {choice}: **{inr(current_value)}**")
            with st.form("save_category_budget_form"):
                name = st.text_input("New category name", placeholder="e.g. Travel", max_chars=60) if is_new else choice
                amount = st.number_input("Monthly budget (₹)", min_value=1.0, value=current_value or 5000.0,
                                         step=500.0, format="%.2f", key=f"budget_amount_{choice}")
                if st.form_submit_button("💾 Save budget", width="stretch", type="primary"):
                    try:
                        save_budget(name, amount)
                        set_flash("success", f"✅ Budget for {str(name).strip().title()} saved ({inr(amount)} / month).")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(f"Could not save budget: {exc}")
        with delete_tab:
            if not existing:
                st.info("There are no category budgets to delete yet.")
            else:
                with st.form("delete_category_budget_form"):
                    target = st.selectbox("Category to delete", existing)
                    confirm = st.checkbox("I understand this removes the budget limit for this category")
                    if st.form_submit_button("🗑️ Delete budget", width="stretch"):
                        if not confirm:
                            st.warning("Tick the confirmation box to delete this budget.")
                        else:
                            try:
                                if delete_budget(target):
                                    set_flash("success", f"✅ Budget for {target} deleted.")
                                    st.rerun()
                                else:
                                    st.warning("That budget no longer exists.")
                            except Exception as exc:
                                st.error(f"Could not delete budget: {exc}")


def _history(expenses_df: pd.DataFrame) -> None:
    section_header("📅 Monthly spending history",
                   "Actual recorded expenses by month and category. No illustrative limits are added to your data.")
    if expenses_df.empty:
        st.info("Add expense transactions to see monthly spending history.")
        return
    work = expenses_df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"])
    if work.empty:
        return
    work["month"] = work["date"].dt.to_period("M").astype(str)
    totals = work.groupby(["month", "category"], as_index=False)["amount"].sum()
    pivot = totals.pivot(index="month", columns="category", values="amount").fillna(0)
    fig = go.Figure()
    for category in pivot.columns:
        fig.add_bar(name=str(category), x=pivot.index, y=pivot[category],
                    hovertemplate=f"<b>{esc(category)}</b><br>%{{x}}: ₹%{{y:,.0f}}<extra></extra>")
    fig.update_layout(**PLOT, barmode="stack", height=360, margin=dict(l=10, r=10, t=20, b=10),
                      legend=dict(orientation="h", y=1.14, x=0), xaxis=dict(title="Month", showgrid=False),
                      yaxis=dict(title="Recorded expenses (₹)", tickprefix="₹", gridcolor="#1F2937"))
    st.plotly_chart(fig, width="stretch", config=CONFIG, key="budget_history")
    summary = totals.groupby("month", as_index=False)["amount"].sum()
    st.dataframe(summary, width="stretch", hide_index=True, column_config={
        "month": "Month", "amount": st.column_config.NumberColumn("Recorded expenses", format="₹%.2f")})


def render(transactions_df: pd.DataFrame) -> None:
    page_header("Budget Health", "Track planned spending, actual expenses and how much room you have left.",
                kicker="FINLYTIC AI • MONTHLY LIMITS", chip="BUDGET TRACKER")
    show_flash()
    try:
        budgets_df = get_budgets()
        if budgets_df.empty:
            empty_state("💰", "No budgets yet", "Create your first category budget below to start tracking.")
            _manage(budgets_df, [])
            return

        expenses_df = transactions_df[transactions_df["type"] == "Expense"].copy()
        expenses_df["_month"] = pd.to_datetime(expenses_df["date"], errors="coerce").dt.to_period("M").astype(str)
        current_month = pd.Timestamp.today().strftime("%Y-%m")
        months = sorted({m for m in expenses_df["_month"] if m != "NaT"} | {current_month}, reverse=True)
        month = st.selectbox("Budget month", months, index=months.index(current_month),
                             help="Budgets are monthly limits; spending shown is for this month only.")
        period = expenses_df[expenses_df["_month"] == month]
        spent = period.groupby("category")["amount"].sum().reset_index() if not period.empty \
            else pd.DataFrame(columns=["category", "amount"])
        frame = build_budget_frame(budgets_df, spent)

        _, _, usage = _kpis(frame, month)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        _legend()

        label, kind, colour, icon = budget_status(usage)
        total_budget, total_spent = float(frame["budget"].sum()), float(frame["amount"].sum())
        st.markdown(
            f"<div class='ui-card'><div style='display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center'>"
            f"<div><div class='ui-card-title'>🎯 Overall budget usage</div><div class='ui-card-subtitle'>"
            f"{inr(total_spent)} spent of {inr(total_budget)} · {inr(total_budget - total_spent) if total_budget >= total_spent else inr(total_spent - total_budget) + ' over'}"
            f"{' remaining' if total_budget >= total_spent else ''}</div></div>{badge(label, kind, icon)}</div>"
            f"<div class='usage-big' style='color:{colour}'>{usage:.1f}%</div>{progress_bar_html(usage, colour, 12)}</div>",
            unsafe_allow_html=True,
        )

        _charts(frame)
        _category_cards(frame)
        _details_table(frame)

        budgeted = set(budgets_df["category"].dropna().astype(str))
        unbudgeted = period[~period["category"].astype(str).isin(budgeted)]
        if not unbudgeted.empty:
            summary = unbudgeted.groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
            section_header("🧾 Spending without a category budget",
                           f"{inr(float(summary['amount'].sum()))} of {month} spending has no budget and is excluded from the totals above.")
            st.dataframe(summary, width="stretch", hide_index=True, column_config={
                "category": "Unbudgeted category", "amount": st.column_config.NumberColumn("Recorded spending", format="₹%.2f")})
        _manage(budgets_df, sorted(unbudgeted["category"].astype(str).unique().tolist()) if not unbudgeted.empty else [])
        _history(expenses_df)
    except Exception as exc:
        st.error(f"Budget analysis failed: {exc}")
