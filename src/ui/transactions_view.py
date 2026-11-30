"""Transactions page: summary, filters, paginated table, add / edit / delete."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.repository import add_transaction, delete_transaction, get_transactions, update_transaction
from src.ui.components import badge, empty_state, esc, inr, kpi_card_html, page_header, set_flash, show_flash

CATEGORIES = ["Food", "Travel", "Shopping", "Bills", "Entertainment", "Health", "Education", "Salary", "Investment", "Other"]
PAYMENT_METHODS = ["UPI", "Cash", "Credit Card", "Debit Card", "Bank Transfer", "Other"]
PAGE_SIZES = [10, 25, 50, 100]
SORTS = {
    "Newest first": ("date", False),
    "Oldest first": ("date", True),
    "Highest amount": ("amount", False),
    "Lowest amount": ("amount", True),
}
FILTER_KEYS = {
    "transaction_search": "", "transaction_type_filter": "All Types", "transaction_category_filter": "All Categories",
    "transaction_payment_filter": "All Methods", "transaction_date_filter": False,
}


def validate_transaction(amount, description: str, category: str) -> list[str]:
    """Return human-readable problems; empty list means the form is valid."""
    problems = []
    try:
        if float(amount) <= 0:
            problems.append("Amount must be greater than zero.")
    except (TypeError, ValueError):
        problems.append("Enter a valid amount.")
    if len(str(description or "").strip()) > 200:
        problems.append("Description must be 200 characters or fewer.")
    if not str(category or "").strip():
        problems.append("Choose a category.")
    return problems


def paginate(df: pd.DataFrame, page: int, size: int) -> tuple[pd.DataFrame, int, int]:
    """Return (page slice, clamped page number, total pages)."""
    pages = max(math.ceil(len(df) / size), 1)
    page = min(max(int(page), 1), pages)
    return df.iloc[(page - 1) * size: page * size], page, pages


def _clear_filters() -> None:
    for key, default in FILTER_KEYS.items():
        st.session_state[key] = default
    st.session_state.pop("transaction_date_range", None)
    st.session_state["txn_page"] = 1


def _go(delta: int) -> None:
    st.session_state["txn_page"] = max(int(st.session_state.get("txn_page", 1)) + delta, 1)


def _summary(df: pd.DataFrame) -> None:
    if df.empty:
        income = expenses = 0.0
    else:
        kind = df["type"].astype(str).str.lower()
        income = float(df.loc[kind.eq("income"), "amount"].sum())
        expenses = float(df.loc[kind.eq("expense"), "amount"].sum())
    cards = [
        ("TOTAL INCOME", inr(income), "All recorded income", "💚", "green"),
        ("TOTAL EXPENSES", inr(expenses), "All recorded expenses", "💸", "red"),
        ("NET BALANCE", inr(income - expenses), "Income minus expenses", "💰", "blue" if income >= expenses else "red"),
        ("TRANSACTIONS", f"{len(df):,}", "Records in your account", "🧾", "purple"),
    ]
    for col, card in zip(st.columns(4, gap="medium"), cards):
        col.markdown(kpi_card_html(*card), unsafe_allow_html=True)


def _form(transactions_df: pd.DataFrame) -> None:
    mode = st.session_state.transaction_mode
    edit_row = None
    if mode == "edit" and st.session_state.editing_transaction_id is not None:
        match = transactions_df[transactions_df["id"] == st.session_state.editing_transaction_id]
        if match.empty:
            st.session_state.transaction_mode, st.session_state.editing_transaction_id = "view", None
            return
        edit_row = match.iloc[0]

    if edit_row is None:
        title, d_date, d_type, d_cat, d_desc, d_amt, d_pay = (
            "➕ Add New Transaction", pd.Timestamp.today().date(), "Expense", "Other", "", 100.0, "UPI")
    else:
        title = "✏️ Edit Transaction"
        d_date = pd.to_datetime(edit_row["date"]).date()
        d_type, d_cat = str(edit_row["type"]), str(edit_row["category"])
        d_desc = "" if pd.isna(edit_row["description"]) else str(edit_row["description"])
        d_amt = float(edit_row["amount"])
        d_pay = "UPI" if pd.isna(edit_row["payment_method"]) else str(edit_row["payment_method"])

    categories = CATEGORIES + ([d_cat] if d_cat not in CATEGORIES else [])
    methods = PAYMENT_METHODS + ([d_pay] if d_pay not in PAYMENT_METHODS else [])

    st.markdown(
        f"<div class='transaction-panel'><h3 style='margin:0;color:#F8FAFC'>{title}</h3>"
        "<p style='margin:5px 0 0;color:#94A3B8;font-size:13px'>Fields marked * are required.</p></div>",
        unsafe_allow_html=True,
    )
    with st.form("transaction_form", clear_on_submit=False):
        r1 = st.columns(3)
        transaction_date = r1[0].date_input("Date *", value=d_date)
        transaction_type = r1[1].selectbox("Type *", ["Income", "Expense"], index=0 if d_type == "Income" else 1)
        amount = r1[2].number_input("Amount (₹) *", min_value=0.01, value=max(d_amt, 0.01), step=100.0, format="%.2f")
        r2 = st.columns(3)
        category = r2[0].selectbox("Category *", categories, index=categories.index(d_cat))
        payment_method = r2[1].selectbox("Payment method", methods, index=methods.index(d_pay))
        description = r2[2].text_input("Description", value=d_desc, max_chars=200,
                                       placeholder="e.g. Monthly salary or grocery shopping")
        save_col, cancel_col = st.columns(2)
        save_clicked = save_col.form_submit_button("💾 Save Transaction", width="stretch", type="primary")
        cancel_clicked = cancel_col.form_submit_button("Cancel", width="stretch")

    if cancel_clicked:
        st.session_state.transaction_mode, st.session_state.editing_transaction_id = "view", None
        st.rerun()
    if save_clicked:
        problems = validate_transaction(amount, description, category)
        if problems:
            for problem in problems:
                st.error(problem)
            return
        try:
            if edit_row is None:
                add_transaction(transaction_date, transaction_type, category, description, amount, payment_method)
                set_flash("success", "✅ Transaction added successfully.")
            else:
                update_transaction(st.session_state.editing_transaction_id, transaction_date, transaction_type,
                                   category, description, amount, payment_method)
                set_flash("success", "✅ Transaction updated successfully.")
            st.session_state.transaction_mode, st.session_state.editing_transaction_id = "view", None
            st.rerun()
        except Exception as exc:  # surface DB problems instead of crashing the page
            st.error(f"Unable to save transaction: {exc}")


def _delete_confirmation(transactions_df: pd.DataFrame) -> None:
    delete_id = st.session_state.delete_transaction_id
    if delete_id is None:
        return
    match = transactions_df[transactions_df["id"] == delete_id]
    if match.empty:
        st.session_state.delete_transaction_id = None
        return
    row = match.iloc[0]
    label = str(row["description"]) if pd.notna(row["description"]) and str(row["description"]).strip() else str(row["category"])
    st.markdown(
        "<div class='transaction-panel' style='border-color:rgba(239,68,68,.45);'>"
        "<h3 style='margin:0;color:#FCA5A5'>🗑️ Delete this transaction?</h3>"
        f"<p style='color:#CBD5E1;margin:8px 0 0'><b>{esc(label)}</b> · {esc(row['type'])} · "
        f"<b>{inr(float(row['amount']))}</b> on {pd.to_datetime(row['date']).strftime('%d %b %Y')}.<br>"
        "This cannot be undone.</p></div>",
        unsafe_allow_html=True,
    )
    confirm_col, cancel_col = st.columns(2)
    if confirm_col.button("🗑️ Yes, delete it", key="confirm_delete_transaction", width="stretch", type="primary"):
        try:
            delete_transaction(delete_id)
            st.session_state.delete_transaction_id = None
            set_flash("success", "✅ Transaction deleted.")
            st.rerun()
        except Exception as exc:
            st.error(f"Unable to delete transaction: {exc}")
    if cancel_col.button("Keep transaction", key="cancel_delete_transaction", width="stretch"):
        st.session_state.delete_transaction_id = None
        st.rerun()


def _filters(df: pd.DataFrame) -> pd.DataFrame:
    for key, default in FILTER_KEYS.items():
        st.session_state.setdefault(key, default)
    st.markdown("### 🔎 Find a transaction")
    with st.container(border=True):
        c = st.columns([2.2, 1, 1.2, 1.2, 1.2])
        search = c[0].text_input("Search", placeholder="Search transactions…",
                                 key="transaction_search", label_visibility="collapsed")
        types = ["All Types"] + (sorted(df["type"].dropna().astype(str).unique()) if not df.empty else [])
        cats = ["All Categories"] + (sorted(df["category"].dropna().astype(str).unique()) if not df.empty else [])
        pays = ["All Methods"] + (sorted(df["payment_method"].dropna().astype(str).unique()) if not df.empty else [])
        sel_type = c[1].selectbox("Type", types, key="transaction_type_filter", label_visibility="collapsed")
        sel_cat = c[2].selectbox("Category", cats, key="transaction_category_filter", label_visibility="collapsed")
        sel_pay = c[3].selectbox("Payment", pays, key="transaction_payment_filter", label_visibility="collapsed")
        sort_label = c[4].selectbox("Sort", list(SORTS), key="transaction_sort", label_visibility="collapsed")

        d1, d2, d3 = st.columns([1.2, 2, 1], vertical_alignment="center")
        use_dates = d1.checkbox("Filter by date range", key="transaction_date_filter")
        date_range = None
        if use_dates and not df.empty:
            lo, hi = pd.to_datetime(df["date"]).min().date(), pd.to_datetime(df["date"]).max().date()
            date_range = d2.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi,
                                       key="transaction_date_range", label_visibility="collapsed")
        d3.button("✕ Clear filters", key="clear_txn_filters", on_click=_clear_filters, width="stretch")

    out = df.copy()
    active: list[str] = []
    if not out.empty:
        if search.strip():
            needle = search.strip().lower()
            blob = (out["description"].fillna("").astype(str).str.lower() + " " + out["category"].fillna("").astype(str).str.lower()
                    + " " + out["payment_method"].fillna("").astype(str).str.lower())
            out = out[blob.str.contains(needle, regex=False)]
            active.append(f"“{search.strip()}”")
        if sel_type != "All Types":
            out = out[out["type"] == sel_type]; active.append(sel_type)
        if sel_cat != "All Categories":
            out = out[out["category"] == sel_cat]; active.append(sel_cat)
        if sel_pay != "All Methods":
            out = out[out["payment_method"] == sel_pay]; active.append(sel_pay)
        if use_dates and isinstance(date_range, tuple) and len(date_range) == 2:
            dates = pd.to_datetime(out["date"]).dt.date
            out = out[(dates >= date_range[0]) & (dates <= date_range[1])]
            active.append(f"{date_range[0]:%d %b} → {date_range[1]:%d %b %Y}")
        column, ascending = SORTS[sort_label]
        out = out.sort_values([column, "id"], ascending=[ascending, ascending])

    signature = (search, sel_type, sel_cat, sel_pay, use_dates, str(date_range), sort_label)
    if st.session_state.get("_txn_sig") != signature:  # new filter => back to page 1
        st.session_state["_txn_sig"] = signature
        st.session_state["txn_page"] = 1
    if active:
        chips = "".join(badge(a, "info") for a in active)
        st.markdown(f"<div class='chip-row'>Active filters: {chips}</div>", unsafe_allow_html=True)
    return out


def _table(filtered: pd.DataFrame, total: int) -> None:
    st.markdown("### 📋 Transaction history")
    if filtered.empty:
        empty_state("🔍", "No transactions match these filters",
                    "Try a different search term or widen the date range.")
        st.button("Clear all filters", key="empty_clear_filters", on_click=_clear_filters)
        return

    size = st.session_state.get("txn_page_size", 10)
    page_df, page, pages = paginate(filtered, st.session_state.get("txn_page", 1), size)
    st.session_state["txn_page"] = page

    view = pd.DataFrame({
        "ID": page_df["id"].astype(int).values,
        "Date": pd.to_datetime(page_df["date"]).dt.strftime("%d %b %Y").values,
        "Type": page_df["type"].map(lambda t: "🟢 Income" if str(t).lower() == "income" else "🔴 Expense").values,
        "Category": page_df["category"].astype(str).values,
        "Description": page_df["description"].fillna("—").astype(str).values,
        "Amount": [f"+{inr(a)}" if str(t).lower() == "income" else f"-{inr(a)}"
                   for a, t in zip(page_df["amount"].astype(float), page_df["type"])],
        "Payment": page_df["payment_method"].fillna("—").astype(str).values,
    })
    event = st.dataframe(
        view, width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", key="txn_table",
        column_config={
            "ID": st.column_config.NumberColumn("ID", width="small"),
            "Date": st.column_config.TextColumn("Date", width="small"),
            "Type": st.column_config.TextColumn("Type", width="small"),
            "Category": st.column_config.TextColumn("Category", width="small"),
            "Description": st.column_config.TextColumn("Description", width="large"),
            "Amount": st.column_config.TextColumn("Amount", width="small", help="+ income / − expense"),
            "Payment": st.column_config.TextColumn("Payment", width="small"),
        },
    )

    p1, p2, p3, p4 = st.columns([1, 1.4, 1, 1.2], vertical_alignment="center")
    p1.button("◀ Previous", key="txn_prev", on_click=_go, args=(-1,), disabled=page <= 1, width="stretch")
    p2.markdown(f"<div class='pager'>Page <b>&nbsp;{page}&nbsp;</b> of <b>&nbsp;{pages}</b></div>", unsafe_allow_html=True)
    p3.button("Next ▶", key="txn_next", on_click=_go, args=(1,), disabled=page >= pages, width="stretch")
    p4.selectbox("Rows per page", PAGE_SIZES, key="txn_page_size", label_visibility="collapsed",
                 format_func=lambda n: f"{n} per page")
    first, last = (page - 1) * size + 1, min(page * size, len(filtered))
    st.caption(f"Showing {first:,}–{last:,} of {len(filtered):,} matching transactions ({total:,} in total).")

    # ---- Edit / delete the row that is selected in the table
    st.markdown("### ⚙️ Edit or delete")
    rows = event.selection.rows if event and event.selection else []
    selected = page_df.iloc[rows[0]] if rows and rows[0] < len(page_df) else None
    if selected is None:
        st.markdown(
            "<div class='selected-txn'><div><div class='t'>No transaction selected</div>"
            "<div class='s'>Click a row in the table above to edit or delete it.</div></div></div>",
            unsafe_allow_html=True,
        )
    else:
        label = str(selected["description"]) if pd.notna(selected["description"]) and str(selected["description"]).strip() else str(selected["category"])
        st.markdown(
            f"<div class='selected-txn'><div><div class='t'>#{int(selected['id'])} · {esc(label)}</div>"
            f"<div class='s'>{esc(selected['type'])} · {esc(selected['category'])} · {inr(float(selected['amount']))} · "
            f"{pd.to_datetime(selected['date']).strftime('%d %b %Y')}</div></div></div>",
            unsafe_allow_html=True,
        )
    b1, b2 = st.columns(2)
    if b1.button("✏️ Edit selected", key="edit_transaction", width="stretch", type="primary", disabled=selected is None):
        st.session_state.transaction_mode = "edit"
        st.session_state.editing_transaction_id = int(selected["id"])
        st.session_state.delete_transaction_id = None
        st.rerun()
    if b2.button("🗑️ Delete selected", key="delete_transaction", width="stretch", disabled=selected is None):
        st.session_state.delete_transaction_id = int(selected["id"])
        st.session_state.transaction_mode = "view"
        st.rerun()


def render() -> None:
    page_header("Transactions", "Add, search and manage every income and expense record.",
                kicker="FINLYTIC AI • MONEY IN & OUT", chip="LIVE DATABASE")
    st.session_state.setdefault("transaction_mode", "view")
    st.session_state.setdefault("editing_transaction_id", None)
    st.session_state.setdefault("delete_transaction_id", None)
    show_flash()

    transactions_df = get_transactions()  # always fresh so CRUD is reflected immediately
    _summary(transactions_df)
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    a, b = st.columns([1, 3], vertical_alignment="center")
    if a.button("➕ Add transaction", key="add_transaction_button", width="stretch", type="primary"):
        st.session_state.transaction_mode = "add"
        st.session_state.editing_transaction_id = None
        st.session_state.delete_transaction_id = None
        st.rerun()
    b.caption("Add income or expenses, then use the filters below to find and manage records.")

    if st.session_state.transaction_mode in ("add", "edit"):
        _form(transactions_df)
        transactions_df = get_transactions()
    _delete_confirmation(transactions_df)

    if transactions_df.empty:
        empty_state("🧾", "No transactions yet",
                    "Your account is empty. Use “Add transaction” above to record your first income or expense.")
        return
    filtered = _filters(transactions_df)
    _table(filtered, len(transactions_df))
    st.caption("Transactions are stored in your account's own SQLite database.")
