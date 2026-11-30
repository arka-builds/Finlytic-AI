"""Finance Chat: clear message layout, suggested questions, sources and history."""
from __future__ import annotations

import streamlit as st

from src import agent as finance_agent
from src.config import MOCK_LLM, is_llm_configured
from src.ui.components import (
    esc, linkify_citations, no_source_state, now_label, page_header, render_sources, strip_sources_footer, typing_indicator_html,
)

SUGGESTIONS = [
    ("💸", "How much did I spend?"),
    ("📊", "Which category am I spending the most on?"),
    ("⚖️", "Compare last month with this month"),
    ("🔮", "What is my predicted expense?"),
    ("🚨", "Did you detect unusual spending?"),
    ("🛟", "What is an emergency fund?"),
]
INTENT_LABELS = {
    "income": "💵 Income", "expenses": "💸 Total Expenses", "savings": "💰 Savings", "category": "📊 Category Spending",
    "expense_analysis": "📊 Expense Analysis", "savings_projection": "🔮 Savings Projection",
    "prediction": "🔮 Expense Prediction", "anomaly": "🚨 Anomaly Detection", "comparison": "⚖️ Prediction Comparison",
    "advice": "💡 Financial Advice", "general": "🧠 General Financial Question",
}
MAX_HISTORY_SHOWN = 12


def _ask(question: str) -> None:
    st.session_state["chat_pending"] = question


def _mode_banner() -> tuple[str, str]:
    if MOCK_LLM:
        return "RULE-BASED + LOCAL MOCK RESPONSES", "Live LLM generation is off. Add an API key and set MOCK_LLM=false to enable it."
    if is_llm_configured():
        return "LIVE LLM CONFIGURED", "General questions can use the configured language model; account calculations stay grounded in your records."
    return "LOCAL MODE · API KEY MISSING", "Add OPENAI_API_KEY to .env and set MOCK_LLM=false to enable live generation."


def _render_trace(trace: list[dict]) -> None:
    with st.expander(f"🔧 How this was answered · {len(trace)} tool call{'s' if len(trace) != 1 else ''}"):
        for step in trace:
            st.code(f"{step['tool']}({step['args']})  ·  {step['ms']} ms", language="python")
            if step["error"]:
                st.error(step["error"])


def _render_message(message: dict, index: int) -> None:
    role = message["role"]
    with st.chat_message(role, avatar="👤" if role == "user" else "🤖"):
        who = ("You", "you-tag") if role == "user" else ("Finlytic AI", "ai-tag")
        st.markdown(
            f'<div class="msg-meta"><b>{who[0]}</b><span class="{who[1]}">{"question" if role == "user" else "answer"}</span>'
            f'<span>{esc(message.get("ts", ""))}</span></div>', unsafe_allow_html=True)
        sources = message.get("sources") or []
        if role == "assistant" and sources:
            valid = {int(p.get("cite", i)) for i, p in enumerate(sources, start=1)}
            st.markdown(linkify_citations(strip_sources_footer(message["content"]), f"m{index}", valid))
        else:
            st.markdown(message["content"])
        if role != "assistant":
            return
        if sources:
            render_sources(sources, f"m{index}")
        elif message.get("kb_searched"):
            no_source_state()
        if message.get("trace"):
            _render_trace(message["trace"])
        if "intent" in message:
            st.caption(f"🔎 Detected intent: `{INTENT_LABELS.get(message['intent'], message['intent'])}`")


def _answer(question: str, transactions_df, answer_chat_question, detect_chat_intent, agent_mode: bool) -> dict:
    """Run the question and return the assistant message dict."""
    trace, sources, intent, kb_searched = None, [], None, False
    try:
        if agent_mode:
            result = finance_agent.answer(question, transactions_df)
            response = result.answer
            sources = list(result.sources or [])
            trace = [{"tool": c.name, "args": c.args, "ms": c.ms, "error": c.error} for c in result.calls]
            kb_searched = any(c.name == "search_knowledge_base" for c in result.calls)
        else:
            response = answer_chat_question(question, transactions_df)
            intent = detect_chat_intent(question)
    except Exception as exc:
        response = "Sorry, I couldn't process that question right now."
        st.error(f"Technical error: {exc}")
    message = {"role": "assistant", "content": response, "ts": now_label()}
    if trace:
        message["trace"] = trace
    if sources:
        message["sources"] = sources
    if kb_searched and not sources:
        message["kb_searched"] = True
    if intent:
        message["intent"] = intent
    return message


def _history_panel() -> None:
    questions = [(i, m) for i, m in enumerate(st.session_state.chat_history) if m["role"] == "user"]
    with st.expander(f"🕘 Conversation history · {len(questions)} question{'s' if len(questions) != 1 else ''}", expanded=False):
        if not questions:
            st.caption("Your questions will appear here so you can ask them again.")
            return
        for i, m in reversed(questions[-MAX_HISTORY_SHOWN:]):
            c1, c2 = st.columns([5, 1], vertical_alignment="center")
            c1.markdown(f'<div class="history-item"><span>{esc(m["content"])}</span><span class="t">{esc(m.get("ts", ""))}</span></div>',
                        unsafe_allow_html=True)
            c2.button("↻ Ask again", key=f"hist_ask_{i}", on_click=_ask, args=(m["content"],), width="stretch")
        if len(questions) > MAX_HISTORY_SHOWN:
            st.caption(f"Showing the latest {MAX_HISTORY_SHOWN} of {len(questions)} questions.")


def _clear_controls() -> None:
    st.markdown("---")
    left, right = st.columns([4, 1.2], vertical_alignment="center")
    if st.session_state.get("chat_confirm_clear"):
        left.warning("Clear the whole conversation? This cannot be undone.")
        c1, c2 = right.columns(2)
        if c1.button("Yes", key="chat_clear_yes", type="primary", width="stretch"):
            st.session_state.chat_history = []
            st.session_state.chat_confirm_clear = False
            st.rerun()
        if c2.button("No", key="chat_clear_no", width="stretch"):
            st.session_state.chat_confirm_clear = False
            st.rerun()
    else:
        if right.button("🗑️ Clear Chat", key="finance_chat_clear_button", width="stretch"):
            st.session_state.chat_confirm_clear = True
            st.rerun()


def render(transactions_df, answer_chat_question, detect_chat_intent) -> None:
    label, detail = _mode_banner()
    page_header("Finance Chat", "Ask about income, spending, savings, forecasts and finance concepts. Every answer shows its sources.",
                kicker="FINLYTIC AI • GROUNDED ASSISTANT", chip=label)
    st.caption(f"💡 {detail}")
    st.session_state.setdefault("chat_history", [])
    history = st.session_state.chat_history

    top_l, top_r = st.columns([3, 1.4], vertical_alignment="center")
    top_l.markdown("##### 💡 Suggested questions" if not history else "##### 💡 Try another question")
    agent_mode = top_r.toggle("🛠️ Agent mode (tool calling)", value=True, key="agent_mode",
                              help="The assistant picks tools that query your data, forecast and anomaly models and the "
                                   "knowledge base. Every figure comes from a tool result.")
    cols = st.columns(3, gap="small")
    for i, (icon, text) in enumerate(SUGGESTIONS):
        cols[i % 3].button(f"{icon} {text}", key=f"suggest_{i}", on_click=_ask, args=(text,), width="stretch")

    if not history:
        st.markdown('<div class="empty-state"><div class="empty-icon">💬</div><div class="empty-title">Start a conversation</div>'
                    '<div class="empty-text">Pick a suggested question above or type your own below. Answers about your money come from '
                    'your records; general finance answers cite the knowledge base.</div></div>', unsafe_allow_html=True)

    for index, message in enumerate(history):
        _render_message(message, index)

    with st.form("finance_chat_form", clear_on_submit=True):
        composer, submit = st.columns([5, 1], vertical_alignment="bottom")
        with composer:
            typed = st.text_input("Type your question", key="finance_chat_input", label_visibility="collapsed",
                                  placeholder="Ask about your income, spending, savings or financial concepts…")
        with submit:
            submitted = st.form_submit_button("Send", width="stretch", type="primary")

    question = st.session_state.pop("chat_pending", None) or (typed.strip() if submitted and typed else None)
    if question:
        history.append({"role": "user", "content": question, "ts": now_label()})
        _render_message(history[-1], len(history) - 1)
        with st.chat_message("assistant", avatar="🤖"):
            slot = st.empty()
            slot.markdown(typing_indicator_html("Finlytic AI is checking your data and sources"), unsafe_allow_html=True)
            message = _answer(question, transactions_df, answer_chat_question, detect_chat_intent, agent_mode)
            slot.empty()
        history.append(message)
        st.rerun()  # re-render the new pair through the single, consistent message renderer

    if history:
        _history_panel()
        _clear_controls()
