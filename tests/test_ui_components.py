"""Unit tests for the shared UI helpers and the pure logic behind the redesigned pages."""
import pandas as pd

from src.ui import components as c
from src.ui.advisor_view import build_alerts, build_recommendations, compute_metrics
from src.ui.anomaly_view import add_severity
from src.ui.auth_view import _validate_registration
from src.ui.budget_view import build_budget_frame
from src.ui.transactions_view import paginate, validate_transaction
from src import dashboard_ui as d


def test_password_strength_never_calls_short_passwords_acceptable():
    assert c.password_strength("")[0] == 0
    assert c.password_strength("Ab1!")[1] == "Too short"
    assert c.password_strength("password")[1] in {"Weak", "Fair"}
    assert c.password_strength("Correct-Horse-9-Battery")[1] == "Strong"
    assert "Password strength" in c.strength_meter_html("abc")
    assert c.strength_meter_html("") == ""


def test_registration_validation_reports_each_field():
    assert _validate_registration("Ada", "ada@example.com", "longenough1", "longenough1") == {}
    errors = _validate_registration("", "bad", "short", "x")
    assert set(errors) == {"name", "email", "password", "confirm"}
    assert _validate_registration("A", "a@b.co", "longenough1", "")["confirm"]


def test_budget_status_has_three_distinct_states_with_icons():
    assert c.budget_status(10)[0] == "Safe" and c.budget_status(79.9)[0] == "Safe"
    assert c.budget_status(80)[0] == "Warning" and c.budget_status(100)[0] == "Warning"
    assert c.budget_status(100.1)[0] == "Exceeded"
    assert len({c.budget_status(p)[3] for p in (10, 90, 150)}) == 3  # not colour-only


def test_budget_frame_computes_remaining_usage_and_status():
    budgets = pd.DataFrame({"category": ["Food", "Bills", "Fun"], "budget": [1000.0, 500.0, 200.0]})
    spent = pd.DataFrame({"category": ["Food", "Bills"], "amount": [900.0, 650.0]})
    frame = build_budget_frame(budgets, spent).set_index("category")
    assert frame.loc["Food", "status"] == "Warning" and frame.loc["Food", "remaining"] == 100
    assert frame.loc["Bills", "status"] == "Exceeded" and frame.loc["Bills", "remaining"] == -150
    assert frame.loc["Fun", "amount"] == 0 and frame.loc["Fun", "status"] == "Safe"


def test_paginate_clamps_and_slices():
    df = pd.DataFrame({"n": range(23)})
    page, number, pages = paginate(df, 1, 10)
    assert (len(page), number, pages) == (10, 1, 3)
    page, number, _ = paginate(df, 99, 10)
    assert (len(page), number) == (3, 3)
    assert paginate(df.iloc[0:0], 5, 10)[1:] == (1, 1)


def test_transaction_validation():
    assert validate_transaction(10, "ok", "Food") == []
    assert validate_transaction(0, "", "Food")
    assert validate_transaction("abc", "", "Food")
    assert validate_transaction(5, "x" * 201, "Food")
    assert validate_transaction(5, "", " ")


def test_citations_become_links_only_for_real_sources():
    text = c.linkify_citations("Keep 3-6 months [1]. See also [7] and a list [x].", "m0", {1, 2})
    assert "(#src-m0-1)" in text and "[7]" in text and "#src-m0-7" not in text


def test_split_preview_breaks_on_paragraphs_and_keeps_short_text():
    assert c.split_preview("short") == ("short", "")
    long = ("Sentence one. " * 30) + "\n\n" + ("More text. " * 40)
    preview, rest = c.split_preview(long, 520)
    assert len(preview) <= 520 and rest and (preview + " " + rest).replace("\n", "").replace(" ", "") == long.replace("\n", "").replace(" ", "")


def test_source_card_shows_relevance_and_escapes_html():
    card = c.source_card_html({"section": "<b>Budgeting</b>", "source": "kb.md", "text": "x" * 400, "score": 0.8}, 2, "m1")
    assert 'id="src-m1-2"' in card and "High relevance" in card and "&lt;b&gt;" in card and "…" in card
    assert "Relevant" in c.source_card_html({"section": "S", "source": "f", "text": "t"}, 1, "p")  # no score reported


def test_relevance_labels():
    assert c.relevance_label(0.9)[0] == "High relevance"
    assert c.relevance_label(0.4)[0] == "Medium relevance"
    assert c.relevance_label(0.1)[0] == "Low relevance"
    assert c.relevance_of({"score": 0.2, "bm25_score": 0.7}) == 0.7 and c.relevance_of({}) is None


def test_prediction_confidence_is_conservative():
    assert c.prediction_confidence(0.7, True, 100, 400)[1] == "safe"
    assert c.prediction_confidence(0.0, False, 100, 400)[1] == "danger"
    assert c.prediction_confidence(0.3, False, 100, 400)[1] == "warning"
    assert c.prediction_confidence(0.9, True, 500, 100)[1] != "safe"  # huge relative error


def test_advisor_alerts_and_recommendations_are_prioritised():
    df = pd.DataFrame({"type": ["Income", "Expense", "Expense"], "category": ["Salary", "Rent", "Food"], "amount": [1000, 1100, 100]})
    m = compute_metrics(df)
    assert m["savings"] < 0
    kinds = [a[0] for a in build_alerts(m, ["Food"])]
    assert "danger" in kinds
    recs = build_recommendations(m)
    assert recs[0]["priority"] == "high"
    assert [r["priority"] for r in recs] == sorted((r["priority"] for r in recs), key=c.PRIORITY_ORDER.get)
    healthy = compute_metrics(pd.DataFrame({"type": ["Income", "Expense"], "category": ["Salary", "Food"], "amount": [1000, 300]}))
    assert build_alerts(healthy, []) == []


def test_anomaly_severity_and_explanations():
    flagged = pd.DataFrame({
        "amount": [900.0, 120.0], "category": ["Food", "Food"], "payment_method": ["UPI", "Cash"],
        "anomaly_score": [-0.20, -0.02], "category_amount_ratio": [6.0, 1.1], "category_median_amount": [150.0, 110.0],
        "anomaly_reason": ["Amount is 6.0× the median transaction in Food.", "Combination of amount, category, date and payment-method patterns is unusual."],
    })
    out = add_severity(flagged)
    assert list(out["severity"]) == ["High", "Low"]
    assert "6.0×" in out["explanation"].iloc[0] and "close to normal" in out["explanation"].iloc[1]
    assert add_severity(flagged.iloc[0:0]).empty


def test_new_dashboard_periods_are_anchored_to_latest_record():
    df = d._clean(pd.DataFrame({
        "date": ["2026-01-05", "2026-02-10", "2026-03-01", "2026-03-15"], "type": ["Income", "Expense", "Income", "Expense"],
        "category": ["Salary", "Food", "Salary", "Food"], "amount": [1000, 100, 1000, 50]}))
    start, end, *_ = d._window(df, "Last 7 days", None)
    assert (end - start).days == 6 and end == pd.Timestamp("2026-03-15")
    start, end, pstart, pend, _ = d._window(df, "This month", None)
    assert start == pd.Timestamp("2026-03-01") and end == pd.Timestamp("2026-03-15") and pend == pd.Timestamp("2026-02-28")
    start, end, *_ = d._window(df, "Last month", None)
    assert (start, end) == (pd.Timestamp("2026-02-01"), pd.Timestamp("2026-02-28"))
    assert "Last 7 days" in d.PERIODS and "This month" in d.PERIODS


def test_strip_sources_footer_removes_only_the_trailing_list():
    text = "Answer [1].\n\n**Sources**\n- [1] Emergency Fund — `finance_basics.md`"
    assert c.strip_sources_footer(text) == "Answer [1]."
    assert c.strip_sources_footer("No sources here") == "No sources here"
