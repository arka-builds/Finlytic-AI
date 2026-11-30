import html

import streamlit as st
import pandas as pd
from src.database import (
    initialize_user_database,
    set_current_user,
    clear_current_user,
)
from src.repository import get_transactions
from src.finance_chat import answer_question as module_answer_question
from src.llm_client import answer_with_llm
from src.auth import init_auth_db

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Finlytic AI",
    page_icon="💰",
    layout="wide",
)


# ============================================================
# THEME
# ============================================================

from pathlib import Path

_STYLES = Path(__file__).parent / "assets" / "styles.css"
st.markdown(f"<style>{_STYLES.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ============================================================
# AUTHENTICATION
# ============================================================

init_auth_db()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "user_name" not in st.session_state:
    st.session_state.user_name = None
if "user_email" not in st.session_state:
    st.session_state.user_email = None


from src.ui.auth_view import show_authentication


if not st.session_state.authenticated:
    show_authentication()
    st.stop()

# ------------------------------------------------------------
# Background RAG warm-up
# ------------------------------------------------------------
# Start loading the semantic embedding model after authentication,
# without blocking the login page or dashboard rendering. The first
# RAG question will reuse the same cached model if warm-up finishes.
if not st.session_state.get("rag_warmup_started", False):
    st.session_state.rag_warmup_started = True

    def _warmup_rag_model():
        try:
            from src.rag_engine import get_embedding_model
            get_embedding_model()
        except Exception:
            pass

    import threading
    threading.Thread(target=_warmup_rag_model, daemon=True).start()

# Heavy analytics/visualization modules are loaded only after authentication.
# This keeps the login/register screen fast.
import plotly.graph_objects as go
import plotly.express as px
from src.ml_expense_prediction import get_prediction
from src.anomaly_detection import get_anomalies


# ============================================================
# CURRENT USER DATABASE
# ============================================================

CURRENT_USER_ID = int(st.session_state.user_id)
set_current_user(CURRENT_USER_ID)

initialize_user_database(CURRENT_USER_ID, load_demo=True)




# ============================================================
# LOAD DATA
# ============================================================

try:
    transactions_df = get_transactions()
except Exception as exc:
    transactions_df = pd.DataFrame()
    st.error(f"Unable to load transaction data: {exc}")


# ============================================================
# FINANCE CHAT HELPERS
# ============================================================

def detect_chat_intent(question):
    """Detect the user's Finance Chat intent using deterministic keyword rules."""
    text = str(question).strip().lower()

    # General overview questions
    if any(term in text for term in [
        "overview",
        "summarize my finances",
        "summary of my finances",
        "financial overview",
        "financial situation",
        "how am i doing financially",
        "give me an overview",
        "show me an overview",
    ]):
        return "general"

    # Advice questions
    if any(term in text for term in [
        "what should i do",
        "how can i improve",
        "improve my finances",
        "improve my financial",
        "financial advice",
        "give me advice",
        "advise me",
        "recommend something",
        "recommendation",
        "how should i manage my money",
        "how can i save more",
    ]):
        return "advice"

    # Savings-health questions must come before generic income/expense rules.
    if any(term in text for term in [
        "am i saving enough",
        "is my savings enough",
        "are my savings enough",
        "saving enough",
        "savings rate",
        "saving rate",
        "how much did i save",
        "how much have i saved",
        "my savings",
        "how much savings",
    ]):
        return "savings"

    # Savings projection questions
    if any(term in text for term in [
        "how much can i save next month",
        "how much will i save next month",
        "how much could i save next month",
        "projected savings",
        "savings projection",
        "savings forecast",
        "future savings",
        "next month savings",
        "next month's savings",
    ]):
        return "savings_projection"

    # Expense-analysis questions
    if any(term in text for term in [
        "why are my expenses high",
        "why is my spending high",
        "why are my expenses so high",
        "why is my spending so high",
        "what is driving my expenses",
        "what drives my expenses",
        "main contributors to my expenses",
        "main expense drivers",
        "why do i spend so much",
        "why am i spending so much",
    ]):
        return "expense_analysis"

    # ML prediction questions
    if any(term in text for term in [
        "predict",
        "prediction",
        "forecast expense",
        "next expense",
        "future expense",
        "expected expense",
    ]):
        return "prediction"

    # Anomaly detection questions
    if any(term in text for term in [
        "anomaly",
        "unusual spending",
        "unusual transaction",
        "abnormal spending",
    ]):
        return "anomaly"

    # Income questions
    if any(term in text for term in [
        "income",
        "salary",
        "earn",
        "earned",
        "make",
        "made",
        "received",
    ]):
        return "income"

    # General financial-education questions must be routed to RAG
    # before broad expense keywords. Words such as "expenses" may appear
    # as context in a question without asking for the user's expense total.
    knowledge_question_cues = [
        "emergency fund",
        "emergency savings",
        "how much should i keep",
        "how much money should i keep",
        "monthly essential expenses",
        "essential monthly expenses",
        "what is ",
        "explain ",
        "difference between",
        "how do i calculate",
        "how should i calculate",
        "how can i calculate",
        "how should i build",
        "how can i build",
        "how do i build",
        "what should i know about",
        "how does ",
    ]
    explicit_personal_data_cues = [
        "how much did i spend",
        "how much have i spent",
        "what are my expenses",
        "what is my total expense",
        "what are my total expenses",
        "show my expenses",
        "total spending",
        "my total spending",
    ]
    if (
        any(term in text for term in knowledge_question_cues)
        and not any(term in text for term in explicit_personal_data_cues)
    ):
        return "general"

    # Expense/category questions
    if any(term in text for term in [
        "expense",
        "expenses",
        "spending",
        "spent",
        "spend",
    ]):
        if any(term in text for term in [
            "biggest",
            "highest",
            "top",
            "most",
            "category",
            "where am i spending",
            "spending the most",
            "should i reduce",
            "which category should i reduce",
            "reduce my spending",
        ]):
            return "category"

        return "expenses"

    return "general"



def answer_chat_question(question, df):
    """Answer Finance Chat questions using local analytics first, then the LLM."""
    text = str(question).strip().lower()

    if df is None or df.empty:
        return "There is no financial transaction data available."

    work = df.copy()
    work["type_clean"] = (
        work["type"].astype(str).str.strip().str.lower()
    )
    work["amount"] = pd.to_numeric(
        work["amount"],
        errors="coerce",
    ).fillna(0.0)

    income = float(
        work.loc[
            work["type_clean"] == "income",
            "amount",
        ].sum()
    )

    expenses_df = work[
        work["type_clean"] == "expense"
    ].copy()

    expenses = float(expenses_df["amount"].sum())
    savings = income - expenses
    savings_rate = (
        savings / income * 100
        if income > 0
        else 0.0
    )

    intent = detect_chat_intent(question)

    # --------------------------------------------------------
    # Basic deterministic financial answers
    # --------------------------------------------------------

    if intent == "income":
        return f"Your total income is ₹{income:,.2f}."

    if intent == "expenses":
        return f"Your total expenses are ₹{expenses:,.2f}."

    # --------------------------------------------------------
    # Savings health
    # --------------------------------------------------------

    if intent == "savings":
        if "rate" in text:
            return f"📈 Your savings rate is {savings_rate:.2f}%."

        if any(term in text for term in [
            "am i saving enough",
            "is my savings enough",
            "are my savings enough",
            "saving enough",
        ]):
            if savings_rate >= 30:
                assessment = (
                    "Your recorded savings rate is relatively high. "
                    "You are retaining a substantial portion of your "
                    "recorded income."
                )
            elif savings_rate >= 20:
                assessment = (
                    "Your recorded savings rate shows that you are "
                    "retaining a meaningful portion of your income. "
                    "You can still review your largest expense "
                    "categories if you want to save more."
                )
            elif savings_rate >= 10:
                assessment = (
                    "Your recorded savings rate is positive, but there "
                    "may be room to increase savings by reviewing "
                    "discretionary expenses."
                )
            else:
                assessment = (
                    "Your recorded savings rate is low. Reviewing your "
                    "largest expense categories may help you increase "
                    "the amount you save."
                )

            return (
                "### 💰 Savings Health\n\n"
                "| Metric | Value |\n"
                "|---|---:|\n"
                f"| 💵 Recorded income | ₹{income:,.2f} |\n"
                f"| 💸 Recorded expenses | ₹{expenses:,.2f} |\n"
                f"| 💰 Net savings | ₹{savings:,.2f} |\n"
                f"| 📈 Savings rate | {savings_rate:.1f}% |\n\n"
                f"**Finlytic AI insight:** {assessment}"
            )

        return (
            "### 💰 Savings Summary\n\n"
            "| Metric | Value |\n"
            "|---|---:|\n"
            f"| 💰 Net savings | ₹{savings:,.2f} |\n"
            f"| 📈 Savings rate | {savings_rate:.2f}% |"
        )

    # --------------------------------------------------------
    # Savings projection
    # --------------------------------------------------------

    if intent == "savings_projection":
        monthly = work.copy()
        monthly["date_clean"] = pd.to_datetime(
            monthly["date"],
            errors="coerce",
        )
        monthly = monthly.dropna(subset=["date_clean"])

        if monthly.empty:
            return (
                "I need valid transaction dates to estimate "
                "next month's savings."
            )

        monthly["month"] = (
            monthly["date_clean"]
            .dt.to_period("M")
            .astype(str)
        )

        monthly_income = (
            monthly[monthly["type_clean"] == "income"]
            .groupby("month")["amount"]
            .sum()
        )

        monthly_expenses = (
            monthly[monthly["type_clean"] == "expense"]
            .groupby("month")["amount"]
            .sum()
        )

        months = sorted(
            set(monthly_income.index)
            | set(monthly_expenses.index)
        )

        if not months:
            return (
                "There is not enough monthly transaction data "
                "to estimate next month's savings."
            )

        average_monthly_income = (
            float(monthly_income.reindex(months, fill_value=0).mean())
        )
        average_monthly_expenses = (
            float(monthly_expenses.reindex(months, fill_value=0).mean())
        )
        projected_savings = (
            average_monthly_income - average_monthly_expenses
        )

        return (
            "### 🔮 Next-Month Savings Projection\n\n"
            "| Metric | Estimated Value |\n"
            "|---|---:|\n"
            f"| 💵 Average monthly income | ₹{average_monthly_income:,.2f} |\n"
            f"| 💸 Average monthly expenses | ₹{average_monthly_expenses:,.2f} |\n"
            f"| 💰 Estimated monthly savings | ₹{projected_savings:,.2f} |\n\n"
            "> This is a simple historical-average projection, not a "
            "guarantee of future income or expenses."
        )

    # --------------------------------------------------------
    # Expense analysis
    # --------------------------------------------------------

    if intent == "expense_analysis":
        if expenses_df.empty:
            return "There are no expense transactions available for analysis."

        category_spending = (
            expenses_df
            .groupby("category")["amount"]
            .sum()
            .sort_values(ascending=False)
        )

        total_expenses = float(category_spending.sum())

        if total_expenses <= 0:
            return "There is no positive expense amount available for analysis."

        top_categories = category_spending.head(3)

        lines = []
        for category, amount in top_categories.items():
            percentage = float(amount) / total_expenses * 100
            lines.append(
                f"• **{category}** — ₹{float(amount):,.2f} "
                f"({percentage:.1f}%)"
            )

        return (
            "### 📊 Expense Analysis\n\n"
            "| Category | Amount | Share of expenses |\n"
            "|---|---:|---:|\n"
            + "\n".join(
                f"| {category} | ₹{float(amount):,.2f} | "
                f"{float(amount) / total_expenses * 100:.1f}% |"
                for category, amount in top_categories.items()
            )
            + "\n\n"
            f"**Total recorded expenses:** ₹{total_expenses:,.2f}\n\n"
            "These categories explain where most of your recorded "
            "spending is concentrated. The data shows the main "
            "contributors, but it cannot by itself determine the "
            "personal reasons behind the spending."
        )

    # --------------------------------------------------------
    # Category spending
    # --------------------------------------------------------

    if intent == "category":
        if expenses_df.empty:
            return "There are no expense transactions available."

        category_spending = (
            expenses_df
            .groupby("category")["amount"]
            .sum()
            .sort_values(ascending=False)
        )

        if any(term in text for term in [
            "biggest",
            "highest",
            "top",
            "most",
            "where am i spending",
            "spending the most",
            "should i reduce",
            "which category should i reduce",
            "reduce my spending",
        ]):
            category = str(category_spending.index[0])
            amount = float(category_spending.iloc[0])
            percentage = (
                amount / expenses * 100
                if expenses > 0
                else 0.0
            )

            return (
                "### 💡 Highest Spending Category\n\n"
                "| Metric | Value |\n"
                "|---|---:|\n"
                f"| 📊 Category | **{category}** |\n"
                f"| 💸 Amount | ₹{amount:,.2f} |\n"
                f"| 📈 Share of expenses | {percentage:.1f}% |\n\n"
                "This is the first category you could review if you "
                "want to reduce spending."
            )

        return (
            "### 📊 Spending by Category\n\n"
            "| Category | Amount |\n"
            "|---|---:|\n"
            + "\n".join(
                f"| {category} | ₹{float(amount):,.2f} |"
                for category, amount in category_spending.items()
            )
        )

    # --------------------------------------------------------
    # ML prediction
    # --------------------------------------------------------

    if intent == "prediction":
        try:
            prediction = get_prediction()
            predicted = float(
                prediction.get(
                    "predicted_expense",
                    prediction.get("prediction", 0),
                )
            )

            return (
                f"Your predicted next expense is "
                f"approximately ₹{predicted:,.2f}."
            )
        except Exception:
            return "Expense prediction is currently unavailable."

    # --------------------------------------------------------
    # Anomaly detection
    # --------------------------------------------------------

    if intent == "anomaly":
        try:
            anomalies = get_anomalies()
            count = (
                len(anomalies)
                if anomalies is not None
                else 0
            )

            return (
                f"I detected {count} unusual expense "
                f"transaction(s) using the anomaly detection model."
            )
        except Exception:
            return "Anomaly detection results are currently unavailable."

    # --------------------------------------------------------
    # General questions -> local semantic RAG
    # --------------------------------------------------------

    if intent in {"general", "advice"}:
        try:
            # Load semantic RAG only when the user actually asks a
            # knowledge-base question. This avoids loading
            # SentenceTransformer/Transformers during login.
            from src.rag_engine import (
                NO_CONTEXT_MESSAGE,
                format_context,
                format_sources,
                retrieve_chunks,
            )

            # The retriever already drops chunks below its per-mode
            # relevance threshold, so no further filtering is needed here.
            rag_chunks = retrieve_chunks(question, top_k=3)
            rag_context = format_context(rag_chunks)

            if rag_context != NO_CONTEXT_MESSAGE:
                try:
                    reply = answer_with_llm(
                        question,
                        df,
                        retrieved_context=rag_context,
                    )
                    return f"{reply}\n\n{format_sources(rag_chunks)}"
                except Exception:
                    # Keep the retrieved material available if the live model fails.
                    return (
                        "📚 **Finlytic AI Knowledge Base**\n\n"
                        "Relevant local reference material:\n\n"
                        f"{rag_context}\n\n"
                        "The language model could not generate a response, "
                        "so the retrieved passages are shown directly."
                    )
        except Exception:
            pass

    # --------------------------------------------------------
    # General/advice fallback -> local/mock/real LLM
    # --------------------------------------------------------

    try:
        return answer_with_llm(
            question,
            df,
        )
    except Exception:
        return module_answer_question(question)



# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div class="finance-brand">
        <div class="finance-brand-title">💰 Finlytic<span>AI</span></div>
        <div class="finance-brand-subtitle">Personal Finance Command Center</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    f"""
<div class="user-card">
<div class="k">SIGNED IN AS</div>
<div class="n">👤 {html.escape(str(st.session_state.user_name))}</div>
<div class="e">{html.escape(str(st.session_state.user_email))}</div>
</div>
""",
    unsafe_allow_html=True,
)

if st.sidebar.button(
    "🚪 Logout",
    width="stretch",
    key="logout_button",
):
    clear_current_user()
    for key in [
        "authenticated",
        "user_id",
        "user_name",
        "user_email",
        "chat_history",
        "chat_pending",
        "chat_confirm_clear",
        "advisor_ai_text",
        "reset_code_generated",
        "dev_reset_code",
        "reset_email",
    ]:
        st.session_state.pop(key, None)
    st.rerun()

# Navigation is one radio so every page is reachable the same way. The two
# group headings (FINANCES / AI & INSIGHTS) are drawn by CSS in assets/styles.css
# and sit before the 1st and 5th entries - keep that in mind when reordering.
NAV_PAGES = [
    "🏠 Dashboard",
    "💳 Transactions",
    "📊 Analysis",
    "💰 Budget",
    "🤖 AI Advisor",
    "💬 Finance Chat",
    "📚 Knowledge Base",
    "🚨 Anomaly Detection",
]
page = st.sidebar.radio(
    "Go to",
    NAV_PAGES,
    key="main_navigation",
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":
    from src.dashboard_ui import render_dashboard

    render_dashboard(transactions_df, get_prediction, st.session_state.get("user_name", ""))


# ============================================================
# TRANSACTIONS
# ============================================================

elif page == "💳 Transactions":
    from src.ui import transactions_view

    transactions_view.render()



# ============================================================
# ANALYSIS
# ============================================================

elif page == "📊 Analysis":

    from src.ui.components import page_header

    page_header(
        "Financial Analytics",
        "Explore spending patterns, cash flow and the categories driving your expenses.",
        kicker="FINLYTIC AI • SPENDING INTELLIGENCE",
        chip="ANALYTICS OVERVIEW",
    )

    if transactions_df.empty:
        st.info("No financial data available yet. Add transactions to start analyzing your finances.")
    else:
        analysis_df = transactions_df.copy()
        analysis_df["date"] = pd.to_datetime(analysis_df["date"], errors="coerce")
        analysis_df["amount"] = pd.to_numeric(analysis_df["amount"], errors="coerce").fillna(0)
        analysis_df["type_clean"] = analysis_df["type"].astype(str).str.strip().str.lower()

        # ----------------------------------------------------
        # FILTERS
        # ----------------------------------------------------
        st.markdown('<div class="ui-card-title">🔎 Explore your data</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1.1, 1.1, 1.4], gap="medium")

        with f1:
            analysis_type = st.selectbox(
                "Transaction type",
                ["All", "Income", "Expense"],
                key="analysis_type_filter",
            )

        with f2:
            category_options = ["All"] + sorted(
                analysis_df["category"].dropna().astype(str).unique().tolist()
            )
            analysis_category = st.selectbox(
                "Category",
                category_options,
                key="analysis_category_filter",
            )

        with f3:
            valid_dates = analysis_df["date"].dropna()
            if not valid_dates.empty:
                min_date = valid_dates.min().date()
                max_date = valid_dates.max().date()
                analysis_dates = st.date_input(
                    "Date range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                    key="analysis_date_range",
                )
            else:
                analysis_dates = ()

        filtered = analysis_df.copy()

        if analysis_type != "All":
            filtered = filtered[filtered["type_clean"] == analysis_type.lower()]

        if analysis_category != "All":
            filtered = filtered[filtered["category"].astype(str) == analysis_category]

        if isinstance(analysis_dates, tuple) and len(analysis_dates) == 2:
            start_date, end_date = analysis_dates
            filtered = filtered[
                (filtered["date"].dt.date >= start_date)
                & (filtered["date"].dt.date <= end_date)
            ]

        # ----------------------------------------------------
        # KPI SUMMARY
        # ----------------------------------------------------
        income = float(filtered.loc[filtered["type_clean"] == "income", "amount"].sum())
        expenses = float(filtered.loc[filtered["type_clean"] == "expense", "amount"].sum())
        savings = income - expenses
        savings_rate = (savings / income * 100) if income > 0 else 0
        expense_rows = filtered[filtered["type_clean"] == "expense"]
        avg_expense = float(expense_rows["amount"].mean()) if not expense_rows.empty else 0

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            st.markdown(f"<div class='kpi-card kpi-income'><div class='kpi-top'><span class='kpi-icon'>💵</span><span class='kpi-label'>INCOME</span></div><div class='kpi-value'>₹{income:,.0f}</div><div class='kpi-meta'>Filtered income</div></div>", unsafe_allow_html=True)
        with k2:
            st.markdown(f"<div class='kpi-card kpi-expense'><div class='kpi-top'><span class='kpi-icon'>💸</span><span class='kpi-label'>EXPENSES</span></div><div class='kpi-value'>₹{expenses:,.0f}</div><div class='kpi-meta'>{len(expense_rows)} expense records</div></div>", unsafe_allow_html=True)
        with k3:
            saving_class = "negative" if savings < 0 else ""
            st.markdown(f"<div class='kpi-card kpi-saving {saving_class}'><div class='kpi-top'><span class='kpi-icon'>💰</span><span class='kpi-label'>NET SAVINGS</span></div><div class='kpi-value'>₹{savings:,.0f}</div><div class='kpi-meta'>Income minus expenses</div></div>", unsafe_allow_html=True)
        with k4:
            st.markdown(f"<div class='kpi-card kpi-rate'><div class='kpi-top'><span class='kpi-icon'>📈</span><span class='kpi-label'>SAVINGS RATE</span></div><div class='kpi-value'>{savings_rate:.1f}%</div><div class='kpi-meta'>Average expense ₹{avg_expense:,.0f}</div></div>", unsafe_allow_html=True)

        if filtered.empty:
            st.warning("No transactions match the selected filters.")
        else:
            plot_bg = "rgba(0,0,0,0)"
            grid_color = "rgba(148,163,184,0.14)"
            text_color = "#CBD5E1"

            # ------------------------------------------------
            # CASH FLOW + CATEGORY BREAKDOWN
            # ------------------------------------------------
            c1, c2 = st.columns([1.55, 1], gap="medium")

            with c1:
                st.markdown('<div class="ui-card-title">📈 Cash Flow Trend</div>', unsafe_allow_html=True)
                st.markdown('<div class="ui-card-subtitle">Monthly income and expenses in the selected period</div>', unsafe_allow_html=True)

                trend_df = filtered.dropna(subset=["date"]).copy()
                if not trend_df.empty:
                    trend_df["month"] = trend_df["date"].dt.to_period("M").astype(str)
                    monthly = trend_df.pivot_table(
                        index="month", columns="type_clean", values="amount", aggfunc="sum", fill_value=0
                    ).reset_index()
                    if "income" not in monthly.columns:
                        monthly["income"] = 0
                    if "expense" not in monthly.columns:
                        monthly["expense"] = 0
                    monthly = monthly.sort_values("month")

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=monthly["month"], y=monthly["income"], name="Income",
                        mode="lines+markers", line=dict(color="#10B981", width=3), marker=dict(size=7)
                    ))
                    fig.add_trace(go.Scatter(
                        x=monthly["month"], y=monthly["expense"], name="Expenses",
                        mode="lines+markers", line=dict(color="#EF4444", width=3), marker=dict(size=7)
                    ))
                    fig.update_layout(
                        height=330, margin=dict(l=10,r=10,t=10,b=10), paper_bgcolor=plot_bg,
                        plot_bgcolor=plot_bg, font=dict(color=text_color),
                        legend=dict(orientation="h", y=1.08, x=0),
                        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor=grid_color, tickprefix="₹")
                    )
                    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                else:
                    st.info("Date information is unavailable for a trend chart.")

            with c2:
                st.markdown('<div class="ui-card-title">🍩 Expense Breakdown</div>', unsafe_allow_html=True)
                st.markdown('<div class="ui-card-subtitle">Where your money is going</div>', unsafe_allow_html=True)

                category_data = expense_rows.groupby("category")["amount"].sum().sort_values(ascending=False)
                if not category_data.empty:
                    fig = go.Figure(go.Pie(
                        labels=category_data.index,
                        values=category_data.values,
                        hole=0.62,
                        textinfo="percent",
                        hovertemplate="%{label}<br>₹%{value:,.2f}<extra></extra>",
                        marker=dict(line=dict(color="#111827", width=3)),
                    ))
                    fig.update_layout(
                        height=330, margin=dict(l=5,r=5,t=10,b=5), paper_bgcolor=plot_bg,
                        plot_bgcolor=plot_bg, font=dict(color=text_color), showlegend=True,
                        legend=dict(font=dict(size=11))
                    )
                    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                else:
                    st.info("No expense data for the selected filters.")

            # ------------------------------------------------
            # CATEGORY RANKING + MONEY FLOW
            # ------------------------------------------------
            c3, c4 = st.columns([1, 1.55], gap="medium")

            with c3:
                st.markdown('<div class="ui-card-title">🏆 Top Spending Categories</div>', unsafe_allow_html=True)
                st.markdown('<div class="ui-card-subtitle">Highest expense categories for the selected period</div>', unsafe_allow_html=True)
                category_data = expense_rows.groupby("category")["amount"].sum().sort_values(ascending=False)
                if not category_data.empty:
                    top_total = float(category_data.sum())
                    for category, amount in category_data.head(6).items():
                        pct = (float(amount) / top_total * 100) if top_total else 0
                        st.markdown(
                            f"<div style='margin:12px 0;'><div style='display:flex;justify-content:space-between;color:#E2E8F0;font-size:13px;font-weight:700;'><span>{category}</span><span>₹{amount:,.0f}</span></div><div style='height:7px;background:#1F2937;border-radius:99px;margin-top:7px;overflow:hidden;'><div style='width:{min(pct,100):.1f}%;height:100%;background:linear-gradient(90deg,#8B5CF6,#3B82F6);border-radius:99px;'></div></div><div style='color:#94A3B8;font-size:11px;margin-top:4px;'>{pct:.1f}% of expenses</div></div>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No category data available.")

            with c4:
                st.markdown('<div class="ui-card-title">💸 Income vs Expenses</div>', unsafe_allow_html=True)
                st.markdown('<div class="ui-card-subtitle">A direct comparison of money received and money spent</div>', unsafe_allow_html=True)
                flow = pd.DataFrame({"Type": ["Income", "Expenses"], "Amount": [income, expenses]})
                fig = px.bar(
                    flow, x="Type", y="Amount", text="Amount",
                    color="Type", color_discrete_map={"Income":"#10B981", "Expenses":"#EF4444"}
                )
                fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
                fig.update_layout(
                    height=300, margin=dict(l=10,r=10,t=15,b=10), paper_bgcolor=plot_bg,
                    plot_bgcolor=plot_bg, font=dict(color=text_color), showlegend=False,
                    xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor=grid_color, tickprefix="₹")
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

            # ------------------------------------------------
            # ANALYTICAL TAKEAWAY
            # ------------------------------------------------
            category_data = expense_rows.groupby("category")["amount"].sum().sort_values(ascending=False)
            top_category = str(category_data.index[0]) if not category_data.empty else "N/A"
            top_amount = float(category_data.iloc[0]) if not category_data.empty else 0
            top_pct = (top_amount / expenses * 100) if expenses > 0 else 0

            if savings >= 0:
                health_title = "Positive cash flow"
                health_text = "Recorded income is currently higher than recorded expenses."
                health_icon = "🟢"
            else:
                health_title = "Negative cash flow"
                health_text = "Recorded expenses are currently higher than recorded income."
                health_icon = "🔴"

            st.markdown('<div class="section-head">💡 Financial Takeaways</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Quick signals derived from the transactions in your selected view.</div>', unsafe_allow_html=True)
            q1, q2, q3 = st.columns(3, gap="medium")

            with q1:
                st.markdown(f"<div class='insight-card'><div class='insight-icon'>🏆</div><div class='insight-title'>Top category</div><div class='insight-text'><b>{top_category}</b> accounts for {top_pct:.1f}% of filtered expenses (₹{top_amount:,.0f}).</div></div>", unsafe_allow_html=True)
            with q2:
                st.markdown(f"<div class='insight-card'><div class='insight-icon'>{health_icon}</div><div class='insight-title'>{health_title}</div><div class='insight-text'>{health_text}</div></div>", unsafe_allow_html=True)
            with q3:
                st.markdown(f"<div class='insight-card'><div class='insight-icon'>🧾</div><div class='insight-title'>{len(filtered)} records analyzed</div><div class='insight-text'>Filters can be changed above to investigate a different slice of your financial data.</div></div>", unsafe_allow_html=True)

# ============================================================
# BUDGET
# ============================================================

elif page == "💰 Budget":
    from src.ui import budget_view

    budget_view.render(transactions_df)



# ============================================================
# AI ADVISOR
# ============================================================

elif page == "🤖 AI Advisor":
    from src.ui import advisor_view

    advisor_view.render(transactions_df)


# ============================================================
# FINANCE CHAT
# ============================================================

elif page == "💬 Finance Chat":
    from src.ui import chat_view

    chat_view.render(transactions_df, answer_chat_question, detect_chat_intent)


# ============================================================
# KNOWLEDGE BASE (RAG)
# ============================================================

elif page == "📚 Knowledge Base":
    from src.ui import knowledge_view

    knowledge_view.render()


# ============================================================
# ANOMALY DETECTION
# ============================================================

elif page == "🚨 Anomaly Detection":
    from src.ui import anomaly_view

    anomaly_view.render(transactions_df)
