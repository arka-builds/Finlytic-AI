"""End-to-end smoke test: drive the real Streamlit app through every page."""
import importlib
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = [
    "🏠 Dashboard", "💳 Transactions", "📊 Analysis",
    "💰 Budget", "🤖 AI Advisor", "💬 Finance Chat", "📚 Knowledge Base", "🚨 Anomaly Detection",
]


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("FINLYTIC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MOCK_LLM", "true")
    import src.auth, src.database, src.config, src.llm_client
    for module in (src.config, src.database, src.auth, src.llm_client):
        importlib.reload(module)
    return AppTest.from_file(APP, default_timeout=90).run()


def _sign_up_and_log_in(at):
    from src import auth
    ok, msg, _ = auth.register_user("Smoke Tester", "smoke@example.com", "correct-horse-battery")
    assert ok, msg
    at.text_input[0].set_value("smoke@example.com")
    at.text_input[1].set_value("correct-horse-battery")
    at.button[0].click()
    return at.run()


def test_login_screen_renders_without_errors(app):
    assert not app.exception
    assert [t.label for t in app.tabs][:3] == ["🔐 Login", "📝 Register", "🔑 Forgot Password"]


def test_every_page_renders_after_login(app):
    at = _sign_up_and_log_in(app)
    assert not at.exception, at.exception
    assert at.session_state["authenticated"] is True
    for page in PAGES:
        at.sidebar.radio[0].set_value(page)
        at.run()
        assert not at.exception, f"{page}: {at.exception}"


def test_chat_agent_answers_from_tools_and_shows_trace(app):
    at = _sign_up_and_log_in(app)
    at.sidebar.radio[0].set_value("💬 Finance Chat")
    at.run()
    at.text_input(key="finance_chat_input").set_value("Compare my spending last month with this month")
    submit = [b for b in at.button if b.label == "Send"][0]
    submit.click()
    at.run()
    assert not at.exception, at.exception
    reply = at.session_state["chat_history"][-1]
    assert reply["role"] == "assistant" and reply["trace"]
    assert reply["trace"][0]["tool"] == "compare_months"


def test_suggested_question_button_runs_the_agent(app):
    at = _sign_up_and_log_in(app)
    at.sidebar.radio[0].set_value("💬 Finance Chat")
    at.run()
    [b for b in at.button if b.key == "suggest_0"][0].click()
    at.run()
    assert not at.exception, at.exception
    history = at.session_state["chat_history"]
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == "How much did I spend?"


def test_knowledge_question_attaches_cited_sources(app):
    at = _sign_up_and_log_in(app)
    at.sidebar.radio[0].set_value("💬 Finance Chat")
    at.run()
    at.text_input(key="finance_chat_input").set_value("What is an emergency fund?")
    [b for b in at.button if b.label == "Send"][0].click()
    at.run()
    assert not at.exception, at.exception
    reply = at.session_state["chat_history"][-1]
    assert reply["sources"] and "section" in reply["sources"][0]


def test_registration_shows_field_errors_and_blocks_weak_input(app):
    at = app
    at.text_input(key="register_name").set_value("Ada")
    at.text_input(key="register_email").set_value("not-an-email")
    at.text_input(key="register_password").set_value("short")
    at.text_input(key="register_confirm").set_value("different")
    [b for b in at.button if b.key == "register_submit"][0].click()
    at.run()
    assert not at.exception, at.exception
    errors = at.session_state["register_errors"]
    assert set(errors) == {"email", "password", "confirm"}


def test_knowledge_base_search_and_no_result_state(app):
    at = _sign_up_and_log_in(app)
    at.sidebar.radio[0].set_value("📚 Knowledge Base")
    at.run()
    at.text_input(key="kb_query").set_value("emergency fund")
    [b for b in at.button if b.label == "🔎 Search"][0].click()
    at.run()
    assert not at.exception, at.exception
    at.text_input(key="kb_query").set_value("zzzz qqqq xxxx")
    [b for b in at.button if b.label == "🔎 Search"][0].click()
    at.run()
    assert not at.exception, at.exception
    assert any("No relevant source found" in m.value for m in at.markdown)
