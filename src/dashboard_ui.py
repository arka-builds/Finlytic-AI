"""Interactive dashboard for Finlytic AI.

Everything on the Dashboard page lives here so `app.py` only has to call `render_dashboard`.
Interactivity provided:
  * a filter bar (period presets, custom date range, category filter) that drives every widget
  * KPI cards with period-over-period deltas and sparklines
  * cash-flow chart with bar/line/area toggle, granularity toggle, range buttons and a cumulative line
  * category chips + donut: pick a category to pull its slice out and open a drill-down
  * treemap (click to zoom), ranked category bars, rolling-average trend and a weekday heatmap
"""
from __future__ import annotations

import html
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

GREEN, RED, BLUE, PURPLE, AMBER = "#10B981", "#EF4444", "#3B82F6", "#8B5CF6", "#F59E0B"
PALETTE = [BLUE, PURPLE, GREEN, AMBER, RED, "#38BDF8", "#EC4899", "#64748B", "#14B8A6", "#F97316"]
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"], "responsive": True}

PERIODS = ["All time", "Last 7 days", "Last 30 days", "This month", "Last month", "Last 90 days", "This year", "Custom"]


# --------------------------------------------------------------------------- helpers
def _inr(v: float, decimals: int = 0) -> str:
    sign = "-" if v < 0 else ""
    return f"{sign}₹{abs(v):,.{decimals}f}"


def _style(fig: go.Figure, height: int = 340, **layout) -> go.Figure:
    base = dict(
        height=height,
        margin=dict(l=6, r=6, t=14, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1"),
        legend=dict(orientation="h", y=1.1, x=0),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font_color="#F8FAFC"),
        transition=dict(duration=350, easing="cubic-in-out"),
    )
    base.update(layout)
    fig.update_layout(**base)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#1E2A3D", zeroline=False)
    return fig


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce").fillna(0.0)
    d["kind"] = d["type"].astype(str).str.strip().str.lower()
    d["category"] = d["category"].astype(str).str.strip().replace("", "Uncategorised")
    if "description" not in d:
        d["description"] = ""
    d["description"] = d["description"].fillna("").astype(str)
    return d.dropna(subset=["date"])


def _window(df: pd.DataFrame, period: str, custom: tuple[date, date] | None):
    """Return (start, end, previous_start, previous_end, label). Anchored to the latest record."""
    latest, earliest = df["date"].max().normalize(), df["date"].min().normalize()
    if period == "Last 7 days":
        start, end = latest - pd.Timedelta(days=6), latest
    elif period == "Last 30 days":
        start, end = latest - pd.Timedelta(days=29), latest
    elif period == "This month":
        start, end = latest.replace(day=1), latest
    elif period == "Last month":
        end = latest.replace(day=1) - pd.Timedelta(days=1)
        start = end.replace(day=1)
    elif period == "Last 90 days":
        start, end = latest - pd.Timedelta(days=89), latest
    elif period == "This year":
        start, end = pd.Timestamp(year=latest.year, month=1, day=1), latest
    elif period == "Custom" and custom:
        start, end = pd.Timestamp(custom[0]), pd.Timestamp(custom[1])
    else:
        return earliest, latest, None, None, None
    if period == "This year":
        return start, end, None, None, None  # no comparable prior window inside the data
    length = (end - start).days + 1
    prev_end = start - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=length - 1)
    return start, end, prev_start, prev_end, f"previous {length} days"


def _slice(df, start, end, categories):
    m = (df["date"] >= start) & (df["date"] <= end + pd.Timedelta(hours=23, minutes=59, seconds=59))
    out = df[m]
    if categories:  # category filter applies to expenses; income is never hidden
        out = out[(out["kind"] != "expense") | (out["category"].isin(categories))]
    return out


def _totals(d: pd.DataFrame) -> dict:
    income = float(d.loc[d.kind == "income", "amount"].sum())
    expenses = float(d.loc[d.kind == "expense", "amount"].sum())
    net = income - expenses
    return dict(income=income, expenses=expenses, net=net, rate=(net / income * 100) if income > 0 else 0.0)


def _delta_chip(cur: float, prev: float | None, label: str | None, higher_is_good: bool) -> str:
    if prev is None or label is None:
        return '<span class="dash-delta flat">All-time view · no comparison</span>'
    if prev == 0:
        return f'<span class="dash-delta flat">— vs {label}</span>'
    pct = (cur - prev) / abs(prev) * 100
    if abs(pct) < 0.05:
        return f'<span class="dash-delta flat">● 0.0% vs {label}</span>'
    good = (pct > 0) == higher_is_good
    arrow = "▲" if pct > 0 else "▼"
    return f'<span class="dash-delta {"good" if good else "bad"}">{arrow} {abs(pct):.1f}% vs {label}</span>'


def _sparkline(values: list[float], color: str) -> str:
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = hi - lo
    w, h = 120, 34
    pts = [(i / (len(values) - 1) * w, (h / 2) if span == 0 else h - 4 - (v - lo) / span * (h - 8)) for i, v in enumerate(values)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"0,{h} {line} {w},{h}"
    return (
        f'<svg class="dash-spark" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
        f'<polygon points="{area}" fill="{color}" opacity="0.14"/>'
        f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="2.8" fill="{color}"/></svg>'
    )


def _bucket(d: pd.DataFrame, grain: str) -> pd.DataFrame:
    rule = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "MS"}[grain]
    parts = {}
    for kind in ("income", "expense"):
        s = d[d.kind == kind].set_index("date")["amount"].resample(rule).sum()
        parts[kind] = s
    out = pd.DataFrame(parts).fillna(0.0)
    if out.empty:
        return out
    full = pd.date_range(out.index.min(), out.index.max(), freq=rule)
    out = out.reindex(full, fill_value=0.0)
    out["net"] = out["income"] - out["expense"]
    return out


def _kpi_card(css: str, icon: str, label: str, value: str, chip: str, spark: str, hint: str) -> str:
    spark = spark or '<span class="dash-spark"></span>'
    return (
        f'<div class="kpi-card {css} dash-fade" title="{html.escape(hint)}">'
        f'<div class="kpi-top"><span class="kpi-icon">{icon}</span><span class="kpi-label">{label}</span></div>'
        f'<div class="kpi-value">{value}</div>{chip}{spark}</div>'
    )


# --------------------------------------------------------------------------- sections
def _reset_filters() -> None:
    # Runs as a button callback (before widgets are re-created), so widget state may be changed safely.
    st.session_state["dash_period"] = "All time"
    st.session_state["dash_cats"] = []
    st.session_state["dash_donut_n"] = st.session_state.get("dash_donut_n", 0) + 1
    st.session_state.pop("dash_custom", None)


def _filters(df: pd.DataFrame):
    expense_cats = sorted(df.loc[df.kind == "expense", "category"].unique().tolist())
    st.session_state.setdefault("dash_period", "All time")
    st.session_state.setdefault("dash_cats", [])
    st.session_state.setdefault("dash_donut_n", 0)

    with st.container(border=True):
        period = st.pills("📅 Period", PERIODS, key="dash_period", selection_mode="single",
                          help="Periods are measured back from your latest transaction.")
        period = period or "All time"
        c2, c3 = st.columns([4, 1], vertical_alignment="bottom")
        with c2:
            cats = st.multiselect("🏷️ Expense categories", expense_cats, key="dash_cats", placeholder="All categories")
        with c3:
            st.button("↺ Reset", key="dash_reset", width="stretch", help="Clear all dashboard filters", on_click=_reset_filters)
        custom = None
        if period == "Custom":
            lo, hi = df["date"].min().date(), df["date"].max().date()
            custom = st.date_input("Custom range", value=(lo, hi), min_value=lo, max_value=hi, key="dash_custom")
            if not (isinstance(custom, tuple) and len(custom) == 2):
                st.caption("Pick an end date to apply the range.")
                custom = None
    return period, cats, custom


def _kpis(cur_df, prev_df, prev_label, window_df):
    cur = _totals(cur_df)
    prev = _totals(prev_df) if prev_df is not None else None
    span_days = max((cur_df["date"].max() - cur_df["date"].min()).days, 0) if not cur_df.empty else 0
    grain = "Monthly" if span_days >= 75 else "Weekly"
    b = _bucket(cur_df, grain)
    spark_inc = _sparkline(b["income"].tolist(), GREEN) if not b.empty else ""
    spark_exp = _sparkline(b["expense"].tolist(), RED) if not b.empty else ""
    spark_net = _sparkline(b["net"].cumsum().tolist(), BLUE) if not b.empty else ""
    rate_series = (b["net"] / b["income"].where(b["income"] > 0)).fillna(0) * 100 if not b.empty else pd.Series(dtype=float)
    spark_rate = _sparkline(rate_series.tolist(), PURPLE) if not b.empty else ""

    deficit = cur["net"] < 0
    cols = st.columns(4, gap="medium")
    cards = [
        ("kpi-income", "💵", "TOTAL INCOME", _inr(cur["income"], 2), _delta_chip(cur["income"], prev and prev["income"], prev_label, True), spark_inc, "Income in the selected period"),
        ("kpi-expense", "💸", "TOTAL EXPENSES", _inr(cur["expenses"], 2), _delta_chip(cur["expenses"], prev and prev["expenses"], prev_label, False), spark_exp, "Expenses in the selected period (category filter applied)"),
        ("kpi-saving", "💰", "NET DEFICIT" if deficit else "NET SAVINGS", _inr(cur["net"], 2), _delta_chip(cur["net"], prev and prev["net"], prev_label, True), spark_net, "Income minus expenses; the sparkline is the running total"),
        ("kpi-rate", "📈", "SAVINGS RATE", f"{cur['rate']:.1f}%", _delta_chip(cur["rate"], prev and prev["rate"], prev_label, True), spark_rate, "Net savings as a share of income"),
    ]
    for col, card in zip(cols, cards):
        col.markdown(_kpi_card(*card), unsafe_allow_html=True)
    return cur


def _flow_strip(cur: dict, prev: dict | None, prev_label: str | None) -> None:
    """Income vs expenses vs savings in one glance: where each rupee of income went."""
    income, expenses, net = cur["income"], cur["expenses"], cur["net"]
    if income <= 0 and expenses <= 0:
        return
    base = max(income, expenses) or 1.0
    spent_w = min(expenses, income) / base * 100 if income > 0 else 100.0
    saved_w = max(net, 0) / base * 100
    over_w = max(expenses - income, 0) / base * 100
    segments = f'<div class="spent" style="width:{spent_w:.1f}%"></div>'
    segments += f'<div class="saved" style="width:{saved_w:.1f}%"></div>' if saved_w else ""
    segments += f'<div class="over" style="width:{over_w:.1f}%"></div>' if over_w else ""
    share = (expenses / income * 100) if income > 0 else 0.0
    headline = (f"You spent <b>{share:.0f}%</b> of your income and kept <b>{max(100 - share, 0):.0f}%</b>."
                if income > 0 and net >= 0 else
                f"Expenses are <b>{_inr(abs(net))}</b> above income in this view." if net < 0 else "No income recorded in this view.")
    compare = ""
    if prev is not None and prev_label:
        def d(a, b):
            return "—" if not b else f"{(a - b) / abs(b) * 100:+.0f}%"
        compare = (f'<div class="flow-legend" style="margin-top:6px">vs {html.escape(prev_label)}: '
                   f'income <b>{d(income, prev["income"])}</b> · expenses <b>{d(expenses, prev["expenses"])}</b> · '
                   f'savings <b>{d(net, prev["net"])}</b></div>')
    st.markdown(
        f'<div class="flow-card dash-fade"><div class="chart-card-title" style="margin:0">⚖️ Income, expenses and savings</div>'
        f'<div style="color:#B6C5D6;font-size:13.5px;margin-top:4px">{headline}</div><div class="flow-bar">{segments}</div>'
        f'<div class="flow-legend"><span><i style="background:#EF4444"></i>Expenses <b>{_inr(expenses)}</b></span>'
        f'<span><i style="background:#10B981"></i>{"Savings" if net >= 0 else "Shortfall"} <b>{_inr(abs(net))}</b></span>'
        f'<span><i style="background:#64748B"></i>Income <b>{_inr(income)}</b></span></div>{compare}</div>',
        unsafe_allow_html=True,
    )


def _insights(cur: dict, prev: dict | None, prev_label: str | None, expenses_df: pd.DataFrame) -> None:
    """Short, plain-language takeaways so the key finding is not buried in the charts."""
    cards: list[tuple[str, str, str, str]] = []  # (tone, icon, title, text)
    rate = cur["rate"]
    if cur["income"] > 0:
        if rate >= 20:
            cards.append(("good", "🟢", "Healthy savings", f"You are saving {rate:.1f}% of income — at or above the 20% guideline."))
        elif rate >= 10:
            cards.append(("warn", "🟡", "Savings could be stronger", f"Savings rate is {rate:.1f}%. Aim for 20% where possible."))
        else:
            cards.append(("bad", "🔴", "Low savings", f"Only {rate:.1f}% of income is being saved in this view."))
    if prev is not None and prev_label and prev["expenses"] > 0:
        change = (cur["expenses"] - prev["expenses"]) / prev["expenses"] * 100
        if abs(change) >= 5:
            cards.append(("bad" if change > 0 else "good", "📈" if change > 0 else "📉",
                          f"Spending {'up' if change > 0 else 'down'} {abs(change):.0f}%",
                          f"Expenses are {_inr(cur['expenses'])} versus {_inr(prev['expenses'])} in the {prev_label}."))
    if not expenses_df.empty:
        by_cat = expenses_df.groupby("category")["amount"].sum().sort_values(ascending=False)
        share = float(by_cat.iloc[0]) / float(by_cat.sum()) * 100 if by_cat.sum() else 0
        cards.append(("warn" if share >= 40 else "info", "🏆", f"{html.escape(str(by_cat.index[0]))} leads spending",
                      f"{share:.0f}% of expenses ({_inr(float(by_cat.iloc[0]))})."))
        big = expenses_df.sort_values("amount", ascending=False).iloc[0]
        label = html.escape(str(big["description"]) or str(big["category"]))
        cards.append(("info", "🔎", "Largest single expense", f"{_inr(float(big['amount']))} · {label} on {big['date']:%d %b %Y}."))
    if not cards:
        return
    st.markdown('<div class="chart-card-title">💡 Key insights</div>', unsafe_allow_html=True)
    for col, (tone, icon, title, text) in zip(st.columns(len(cards[:4]), gap="medium"), cards[:4]):
        col.markdown(f'<div class="insight-card {tone} dash-fade"><div class="insight-icon">{icon}</div>'
                     f'<div class="insight-title">{title}</div><div class="insight-text">{text}</div></div>', unsafe_allow_html=True)


def _mini_cards(d: pd.DataFrame, expenses_df: pd.DataFrame):
    by_cat = expenses_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    top = f"{by_cat.index[0]} · {_inr(by_cat.iloc[0])}" if not by_cat.empty else "No expense data"
    biggest = expenses_df.sort_values("amount", ascending=False).head(1)
    big = f"{_inr(float(biggest.amount.iloc[0]))} · {html.escape(str(biggest.description.iloc[0]) or biggest.category.iloc[0])}" if not biggest.empty else "—"
    days = max((d["date"].max() - d["date"].min()).days + 1, 1) if not d.empty else 1
    items = [
        ("🧾 TRANSACTIONS", f"{len(d):,}", "In the selected view"),
        ("🛒 AVG. EXPENSE", _inr(float(expenses_df.amount.mean()) if not expenses_df.empty else 0), "Average per expense"),
        ("📆 DAILY BURN", _inr(float(expenses_df.amount.sum()) / days), "Expenses ÷ calendar days"),
        ("🏆 TOP CATEGORY", top, "Highest spend"),
        ("🔎 LARGEST EXPENSE", big, "Single biggest outflow"),
    ]
    cols = st.columns(len(items), gap="small")
    for col, (t, v, s) in zip(cols, items):
        small = " small" if len(v) > 14 else ""
        col.markdown(f'<div class="mini-card dash-fade"><div class="mini-title">{t}</div><div class="mini-value{small}">{v}</div><div class="mini-text">{s}</div></div>', unsafe_allow_html=True)


def _cashflow_chart(d: pd.DataFrame):
    st.markdown('<div class="chart-card-title">📈 Cash flow</div>', unsafe_allow_html=True)
    t1, t2, t3 = st.columns([1.3, 1.6, 1.0], vertical_alignment="center")
    span_days = (d["date"].max() - d["date"].min()).days
    auto = "Monthly" if span_days > 75 else "Weekly" if span_days > 14 else "Daily"
    with t1:
        style = st.segmented_control("Style", ["Bars", "Lines", "Area"], default="Bars", key="dash_cf_style", label_visibility="collapsed") or "Bars"
    with t2:
        grain = st.segmented_control("Granularity", ["Daily", "Weekly", "Monthly"], default=auto, key=f"dash_cf_grain_{auto}", label_visibility="collapsed") or auto
    with t3:
        show_net = st.toggle("Net line", value=True, key="dash_cf_net", help="Overlay running net savings")
    b = _bucket(d, grain)
    if b.empty:
        st.info("No data in this view.")
        return
    fig = go.Figure()
    hover = "%{x|%d %b %Y}<br><b>%{fullData.name}</b>: ₹%{y:,.0f}<extra></extra>"
    if style == "Bars":
        fig.add_bar(x=b.index, y=b["income"], name="Income", marker_color=GREEN, hovertemplate=hover)
        fig.add_bar(x=b.index, y=b["expense"], name="Expenses", marker_color=RED, hovertemplate=hover)
        fig.update_layout(barmode="group", bargap=0.25)
    else:
        for name, col, color in (("Income", "income", GREEN), ("Expenses", "expense", RED)):
            fig.add_scatter(x=b.index, y=b[col], name=name, mode="lines+markers" if grain != "Daily" else "lines",
                            line=dict(color=color, width=2.5, shape="spline", smoothing=0.6), fill="tozeroy" if style == "Area" else None,
                            fillcolor=("rgba(16,185,129,.15)" if col == "income" else "rgba(239,68,68,.15)"), hovertemplate=hover)
    if show_net:
        fig.add_scatter(x=b.index, y=b["net"].cumsum(), name="Cumulative net", mode="lines", yaxis="y2",
                        line=dict(color=BLUE, width=2.5, dash="dot"), hovertemplate=hover)
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, tickprefix="₹", tickfont=dict(color="#93C5FD"),
                                      title=dict(text="Cumulative net (₹)", font=dict(color="#93C5FD"))))
    _style(fig, 360, hovermode="x unified", yaxis=dict(tickprefix="₹", gridcolor="#1E2A3D", title="Amount (₹)"),
           xaxis=dict(title=f"{grain} periods"), legend=dict(orientation="h", y=1.14, x=0, font=dict(size=12)))
    span = (b.index.max() - b.index.min()).days
    if span > 40:
        fig.update_xaxes(rangeselector=dict(
            bgcolor="#111C2D", activecolor="#1F4E5F", font=dict(color="#CBD5E1"), x=1, xanchor="right", y=1.17,
            buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                     dict(count=3, label="3M", step="month", stepmode="backward"),
                     dict(step="all", label="All")]))
    st.plotly_chart(fig, width="stretch", config=CONFIG, key="dash_cashflow")
    st.caption("Tip: click legend items to hide a series · drag to zoom · double-click to reset.")


def _donut_and_drill(expenses_df: pd.DataFrame):
    st.markdown('<div class="chart-card-title">🍩 Expense breakdown</div>', unsafe_allow_html=True)
    by_cat = expenses_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    if by_cat.empty:
        st.info("No expenses in this view.")
        return None, by_cat
    # Plotly pies cannot report clicks to Streamlit, so category chips drive the drill-down
    # and the chosen slice is pulled out of the donut as visual feedback.
    picked = st.pills("Drill into a category", by_cat.index.tolist(), selection_mode="single",
                      key=f"dash_drill_{st.session_state['dash_donut_n']}", label_visibility="collapsed",
                      help="Pick a category to open its drill-down")
    total = float(by_cat.sum())
    fig = go.Figure(go.Pie(
        labels=by_cat.index.tolist(), values=by_cat.values.tolist(), hole=0.62, sort=False,
        marker=dict(colors=PALETTE[: len(by_cat)], line=dict(color="#0B1220", width=2)),
        textinfo="percent", pull=[0.09 if c == picked else 0.0 for c in by_cat.index],
        hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percent} of expenses<extra></extra>",
    ))
    centre = f"<b>{html.escape(picked)}</b><br>{_inr(float(by_cat[picked]))}" if picked else f"<b>{_inr(total)}</b><br><span style='font-size:11px;color:#94A3B8'>total spend</span>"
    fig.add_annotation(text=centre, showarrow=False, font=dict(size=18, color="#F8FAFC"))
    _style(fig, 330, showlegend=True, legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center", yanchor="top", font=dict(size=11)))
    st.plotly_chart(fig, width="stretch", config=CONFIG, key="dash_donut")
    return picked, by_cat


def _drilldown(expenses_df: pd.DataFrame, category: str, total_expenses: float):
    d = expenses_df[expenses_df.category == category]
    st.markdown(f'<div class="dash-drill-head dash-fade">🔍 Drill-down · <b>{html.escape(category)}</b></div>', unsafe_allow_html=True)
    cA, cB, cC, cD, cE = st.columns([1, 1, 1, 1, 0.8], vertical_alignment="center")
    cA.metric("Spent", _inr(float(d.amount.sum())))
    cB.metric("Share of spend", f"{(d.amount.sum() / total_expenses * 100) if total_expenses else 0:.1f}%")
    cC.metric("Transactions", f"{len(d):,}")
    cD.metric("Average", _inr(float(d.amount.mean()) if len(d) else 0))
    if cE.button("✕ Clear", key="dash_clear_drill", width="stretch"):
        st.session_state["dash_donut_n"] += 1
        st.rerun()
    left, right = st.columns([1.2, 1], gap="medium")
    m = d.set_index("date")["amount"].resample("MS").sum()
    fig = go.Figure(go.Bar(x=m.index, y=m.values, marker_color=PALETTE[0], hovertemplate="%{x|%b %Y}<br>₹%{y:,.0f}<extra></extra>"))
    left.plotly_chart(_style(fig, 260, yaxis=dict(tickprefix="₹", gridcolor="#1E2A3D")), width="stretch", config=CONFIG, key="dash_drill_chart")
    top = d.sort_values("amount", ascending=False).head(8)[["date", "description", "amount", "payment_method"]] if "payment_method" in d else d.sort_values("amount", ascending=False).head(8)[["date", "description", "amount"]]
    right.dataframe(top.assign(date=top["date"].dt.strftime("%d %b %Y")), width="stretch", hide_index=True,
                    column_config={"amount": st.column_config.NumberColumn("Amount", format="₹%.2f")})


def _categories_tab(expenses_df: pd.DataFrame, total_expenses: float):
    by_cat = expenses_df.groupby("category")["amount"].sum()
    if by_cat.empty:
        st.info("No expenses in this view.")
        return
    c1, c2 = st.columns([1, 1.15], gap="medium")
    with c1:
        st.markdown('<div class="chart-card-title">📊 Ranked categories</div>', unsafe_allow_html=True)
        o1, o2 = st.columns(2)
        order = o1.segmented_control("Sort", ["Highest", "Lowest", "A–Z"], default="Highest", key="dash_cat_sort", label_visibility="collapsed") or "Highest"
        topn = o2.slider("Show", 3, max(3, len(by_cat)), min(8, max(3, len(by_cat))), key="dash_cat_n", label_visibility="collapsed") if len(by_cat) > 3 else len(by_cat)
        s = by_cat.sort_values(ascending=(order == "Lowest")) if order != "A–Z" else by_cat.sort_index()
        s = s.head(topn).iloc[::-1]
        fig = go.Figure(go.Bar(
            x=s.values, y=s.index, orientation="h", marker=dict(color=s.values, colorscale=[[0, "#1E3A5F"], [1, BLUE]]),
            text=[f"{_inr(v)}  ·  {v / total_expenses * 100:.1f}%" for v in s.values], textposition="auto",
            hovertemplate="<b>%{y}</b><br>₹%{x:,.0f}<extra></extra>"))
        st.plotly_chart(_style(fig, 380, xaxis=dict(tickprefix="₹", gridcolor="#1E2A3D", title="Total spent (₹)")), width="stretch", config=CONFIG, key="dash_cat_bar")
    with c2:
        st.markdown('<div class="chart-card-title">🧩 Where exactly? (click to zoom)</div>', unsafe_allow_html=True)
        tm = expenses_df.groupby(["category", "description"], as_index=False)["amount"].sum()
        tm["description"] = tm["description"].replace("", "(no description)")
        fig = px.treemap(tm, path=[px.Constant("All expenses"), "category", "description"], values="amount",
                         color="category", color_discrete_sequence=PALETTE)
        fig.update_traces(hovertemplate="<b>%{label}</b><br>₹%{value:,.0f}<br>%{percentParent:.1%} of parent<extra></extra>",
                          textinfo="label+value", marker=dict(line=dict(color="#0B1220", width=2)), root_color="#0B1220")
        st.plotly_chart(_style(fig, 380, margin=dict(l=0, r=0, t=0, b=0)), width="stretch", config=CONFIG, key="dash_treemap")


def _trends_tab(expenses_df: pd.DataFrame):
    if expenses_df.empty:
        st.info("No expenses in this view.")
        return
    st.markdown('<div class="chart-card-title">🌊 Daily spending & rolling average</div>', unsafe_allow_html=True)
    win = st.slider("Rolling window (days)", 3, 30, 7, key="dash_roll")
    daily = expenses_df.set_index("date")["amount"].resample("D").sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)
    roll = daily.rolling(win, min_periods=1).mean()
    fig = go.Figure()
    fig.add_bar(x=daily.index, y=daily.values, name="Daily spend", marker_color="rgba(148,163,184,.35)", hovertemplate="%{x|%d %b %Y}<br><b>Daily spend</b>: ₹%{y:,.0f}<extra></extra>")
    fig.add_scatter(x=roll.index, y=roll.values, name=f"{win}-day average", line=dict(color=AMBER, width=3, shape="spline"), hovertemplate="%{x|%d %b %Y}<br><b>Rolling average</b>: ₹%{y:,.0f}<extra></extra>")
    peak = daily.idxmax()
    fig.add_annotation(x=peak, y=float(daily.max()), text=f"Peak {_inr(float(daily.max()))}", showarrow=True, arrowcolor="#94A3B8", font=dict(color="#E2E8F0"), ay=-30)
    _style(fig, 340, hovermode="x unified", yaxis=dict(tickprefix="₹", gridcolor="#1E2A3D", title="Spend per day (₹)"))
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07, bgcolor="#0E1728"))
    st.plotly_chart(fig, width="stretch", config=CONFIG, key="dash_rolling")

    st.markdown('<div class="chart-card-title">🗓️ When do you spend? (weekday × week)</div>', unsafe_allow_html=True)
    h = daily.to_frame("amt")
    h["week"] = h.index.to_period("W-SUN").start_time
    h["dow"] = h.index.dayofweek
    pivot = h.pivot_table(index="dow", columns="week", values="amt", aggfunc="sum").reindex(range(7))
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], xgap=3, ygap=3,
        colorscale=[[0, "#0F1B2D"], [0.5, "#1D4ED8"], [1, "#F59E0B"]], colorbar=dict(title="₹ / day", thickness=10),
        hovertemplate="Week of %{x|%d %b %Y}<br><b>%{y}</b>: ₹%{z:,.0f}<extra></extra>"))
    st.plotly_chart(_style(fig, 280, yaxis=dict(autorange="reversed")), width="stretch", config=CONFIG, key="dash_heat")


def _forecast_tab(get_prediction, summary: dict, top_category: tuple[str, float] | None):
    st.markdown('<div class="section-heading">🤖 Expense prediction</div>', unsafe_allow_html=True)
    st.caption("Machine-learning estimate from your full expense history (not affected by the filters above).")
    try:
        prediction = get_prediction()
    except Exception as exc:
        st.warning(f"Expense prediction unavailable: {exc}")
        prediction = None
    if prediction is None:
        st.info("Not enough expense data to generate a prediction.")
    else:
        predicted = float(prediction["prediction"])
        avg = float(prediction.get("historical_daily_average", 0))
        change = (predicted - avg) / avg * 100 if avg > 0 else 0
        from src.ui.components import badge, prediction_confidence
        mae = float(prediction["mae"])
        low, high = max(predicted - mae, 0.0), predicted + mae
        conf_label, conf_kind, conf_text = prediction_confidence(float(prediction["r2"]), bool(prediction["beats_baseline"]), mae, predicted)
        p1, p2, p3, p4 = st.columns(4, gap="medium")
        p1.markdown(f'<div class="prediction-card purple-border dash-fade"><div class="prediction-label">PREDICTED NEXT-DAY TOTAL</div><div class="prediction-value">{_inr(predicted, 2)}</div><div class="prediction-note">For {prediction["date"].date()}</div></div>', unsafe_allow_html=True)
        p2.markdown(f'<div class="prediction-card blue-border dash-fade"><div class="prediction-label">LIKELY RANGE (± MAE)</div><div class="prediction-value" style="font-size:19px">{_inr(low)} – {_inr(high)}</div><div class="prediction-note">Typical miss on held-out days: ±{_inr(mae)}</div></div>', unsafe_allow_html=True)
        p3.markdown(f'<div class="prediction-card dash-fade" style="border-top:3px solid {AMBER};"><div class="prediction-label">AVERAGE DAILY SPENDING</div><div class="prediction-value">{_inr(avg, 2)}</div><div class="prediction-note">Calendar-day average, incl. zero-spend days</div></div>', unsafe_allow_html=True)
        colr = RED if change > 0 else GREEN
        p4.markdown(f'<div class="prediction-card dash-fade" style="border-top:3px solid {colr};"><div class="prediction-label">EXPECTED CHANGE</div><div class="prediction-value">{change:+.1f}%</div><div class="prediction-note">Versus average daily spending</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="confidence-strip"><span>Model confidence:</span>{badge(conf_label, conf_kind)}<span>{conf_text}</span></div>', unsafe_allow_html=True)
        gauge = go.Figure(go.Indicator(mode="gauge+number+delta", value=predicted, number=dict(prefix="₹", valueformat=",.0f"),
                                       delta=dict(reference=avg, valueformat=",.0f", increasing=dict(color=RED), decreasing=dict(color=GREEN)),
                                       gauge=dict(axis=dict(range=[0, max(high, avg) * 1.4 or 1]), bar=dict(color=PURPLE, thickness=0.35),
                                                  steps=[dict(range=[low, high], color="rgba(139,92,246,.28)")],
                                                  threshold=dict(line=dict(color=AMBER, width=3), value=avg), bgcolor="#0F1B2D", borderwidth=0)))
        st.plotly_chart(_style(gauge, 230, margin=dict(l=30, r=30, t=20, b=0)), width="stretch", config=CONFIG, key="dash_gauge")
        st.caption("Bar = predicted next-day spend · shaded band = likely range (± typical error) · amber marker = historical daily average.")
        last = prediction.get("latest_record_date")
        if last is not None:
            last = pd.to_datetime(last).date()
            st.caption(f"Forecast is based on records through {last}; it estimates the next calendar day, not real time.")
            if (pd.Timestamp.today().date() - last).days > 14:
                st.warning("Your transaction history is more than 14 days old. Add recent transactions before relying on this forecast.")
        (st.warning if change > 0 else st.success)(f"Predicted daily spending is {abs(change):.1f}% {'higher' if change > 0 else 'lower'} than your historical daily average.") if change else st.info("Predicted spending is close to your historical daily average.")
        with st.expander("⚙️ ML model performance"):
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE", _inr(float(prediction["mae"]), 2))
            m2.metric("RMSE", _inr(float(prediction["rmse"]), 2))
            m3.metric("R²", f"{prediction['r2']:.4f}")
            base = _inr(float(prediction["baseline_mae"]), 2)
            if prediction["beats_baseline"]:
                st.success(f"Beats the naive 7-day-average baseline (MAE {base}) on held-out days.")
            else:
                st.warning(f"Does not beat the naive 7-day-average baseline (MAE {base}); treat the forecast as indicative only.")

    st.markdown('<div class="section-heading">💡 Financial health snapshot</div>', unsafe_allow_html=True)
    rate = summary["rate"]
    if rate >= 20:
        title, text, cls, icon = "Healthy savings performance", "Your savings rate in this view is above 20%.", "health-success", "🟢"
    elif rate >= 10:
        title, text, cls, icon = "Moderate savings performance", "Your savings rate is between 10% and 20%.", "health-warning", "🟡"
    elif rate >= 0:
        title, text, cls, icon = "Low savings performance", "Expenses are consuming most of the recorded income.", "health-danger", "🔴"
    else:
        title, text, cls, icon = "Spending exceeds income", "Expenses are higher than recorded income in this view.", "health-danger", "🔴"
    h1, h2 = st.columns(2, gap="medium")
    h1.markdown(f'<div class="health-card {cls} dash-fade"><div class="health-icon">{icon}</div><div><div class="health-title">{title}</div><div class="health-text">{text}</div></div></div>', unsafe_allow_html=True)
    if top_category:
        h2.markdown(f'<div class="health-card health-info dash-fade"><div class="health-icon">🏆</div><div><div class="health-title">Highest spending: {html.escape(top_category[0])}</div><div class="health-text">{_inr(top_category[1], 2)} recorded in this category.</div></div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- entry point
def render_dashboard(transactions_df: pd.DataFrame, get_prediction, user_name: str = "") -> None:
    hour = pd.Timestamp.now().hour
    greet = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    first = html.escape(str(user_name).split()[0]) if user_name else ""
    st.markdown(
        f"""<div class="hero dash-fade"><div>
<div class="hero-kicker">FINLYTIC AI • PERSONAL FINANCE COMMAND CENTER</div>
<h1>{greet}{', ' + first if first else ''} 👋</h1>
<p>Filter, click and drill into your money — every card and chart responds to the controls below.</p></div>
<div class="hero-chip">● LIVE FINANCIAL OVERVIEW</div></div>""",
        unsafe_allow_html=True,
    )
    if transactions_df is None or transactions_df.empty:
        st.info("No financial data available yet. Add your first transaction to start building your dashboard.")
        return
    df = _clean(transactions_df)
    if df.empty:
        st.info("Valid transaction dates are needed to build the dashboard.")
        return

    period, cats, custom = _filters(df)
    start, end, pstart, pend, plabel = _window(df, period, custom)
    cur_df = _slice(df, start, end, cats)
    prev_df = _slice(df, pstart, pend, cats) if pstart is not None else None
    if cur_df.empty:
        st.warning("No transactions match the current filters. Try a wider period or clear the category filter.")
        return
    st.caption(f"Showing **{start:%d %b %Y} → {end:%d %b %Y}** · {len(cur_df):,} transactions"
               + (f" · {len(cats)} categor{'y' if len(cats) == 1 else 'ies'} selected" if cats else "")
               + ("  ·  Periods are anchored to your latest record." if period != "All time" else ""))

    summary = _kpis(cur_df, prev_df, plabel, df)
    expenses_df = cur_df[cur_df.kind == "expense"]
    prev_totals = _totals(prev_df) if prev_df is not None else None
    st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
    _insights(summary, prev_totals, plabel, expenses_df)
    st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
    _flow_strip(summary, prev_totals, plabel)
    st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
    _mini_cards(cur_df, expenses_df)
    st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)

    # Lazy tabs: only the open tab renders, which keeps Plotly charts correctly sized and the page fast.
    tab_over, tab_cat, tab_trend, tab_fore = st.tabs(["📊 Overview", "🏷️ Categories", "📈 Trends", "🤖 Forecast & health"],
                                                     key="dash_tabs", on_change="rerun")
    with tab_over:
        if tab_over.open:
            c1, c2 = st.columns([1.55, 1], gap="medium")
            with c1:
                _cashflow_chart(cur_df)
            with c2:
                picked, by_cat = _donut_and_drill(expenses_df)
            if picked:
                _drilldown(expenses_df, picked, float(by_cat.sum()))
            elif not by_cat.empty:
                st.info("👆 Pick a category chip above the donut to drill into it.")
    with tab_cat:
        if tab_cat.open:
            _categories_tab(expenses_df, float(expenses_df.amount.sum()) or 1.0)
    with tab_trend:
        if tab_trend.open:
            _trends_tab(expenses_df)
    with tab_fore:
        if tab_fore.open:
            by = expenses_df.groupby("category")["amount"].sum().sort_values(ascending=False)
            _forecast_tab(get_prediction, summary, (str(by.index[0]), float(by.iloc[0])) if not by.empty else None)
