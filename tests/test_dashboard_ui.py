"""Unit tests for the interactive dashboard helpers (pure functions, no Streamlit session needed)."""
import pandas as pd

from src import dashboard_ui as d


def _df():
    return d._clean(pd.DataFrame({
        "date": ["2026-01-05", "2026-01-20", "2026-02-10", "2026-03-01", "2026-03-15", "not-a-date"],
        "type": ["Income", "Expense", "Expense", "Income", "Expense", "Expense"],
        "category": ["Salary", "Food", "Bills", "Salary", "Food", "Food"],
        "description": ["", "Lunch", "Rent", "", "Dinner", "bad"],
        "amount": [1000, 100, 300, 1000, 50, 5],
    }))


def test_clean_drops_invalid_dates_and_normalises_kind():
    df = _df()
    assert len(df) == 5 and set(df.kind) == {"income", "expense"}


def test_totals_report_true_net_including_deficit():
    t = d._totals(_df())
    assert (t["income"], t["expenses"], t["net"]) == (2000.0, 450.0, 1550.0)
    deficit = d._totals(d._clean(pd.DataFrame({"date": ["2026-01-01"] * 2, "type": ["Income", "Expense"],
                                               "category": ["Salary", "Food"], "amount": [100, 250]})))
    assert deficit["net"] == -150 and deficit["rate"] < 0  # no abs() masking


def test_window_is_anchored_to_latest_record_and_has_previous_period():
    df = _df()
    start, end, pstart, pend, label = d._window(df, "Last 30 days", None)
    assert end == df["date"].max().normalize() and (end - start).days == 29
    assert (start - pend).days == 1 and (pend - pstart).days == 29 and "30" in label
    assert d._window(df, "All time", None)[2] is None


def test_category_filter_only_hides_expenses():
    df = _df()
    out = d._slice(df, df["date"].min(), df["date"].max(), ["Bills"])
    assert set(out[out.kind == "expense"].category) == {"Bills"}
    assert (out.kind == "income").sum() == 2


def test_bucket_fills_gaps_and_net_is_income_minus_expense():
    b = d._bucket(_df(), "Monthly")
    assert len(b) == 3 and (b["net"] == b["income"] - b["expense"]).all()


def test_sparkline_handles_flat_and_short_series():
    assert d._sparkline([1.0], "#fff") == ""
    assert "<polyline" in d._sparkline([5.0, 5.0, 5.0], "#fff")


def test_delta_chip_semantics():
    assert "bad" in d._delta_chip(120, 100, "prev", higher_is_good=False)
    assert "good" in d._delta_chip(120, 100, "prev", higher_is_good=True)
    assert "no comparison" in d._delta_chip(1, None, None, True)
