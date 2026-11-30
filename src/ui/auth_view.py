"""Login, registration and password-reset screens."""
from __future__ import annotations

import streamlit as st

from src.auth import (
    authenticate_user,
    create_password_reset_code,
    register_user,
    reset_password,
    validate_email,
)
from src.config import SHOW_RESET_CODE
from src.database import initialize_user_database, set_current_user
from src.ui.components import esc, password_checks, strength_meter_html

ART_SVG = """
<svg viewBox="0 0 320 150" role="img" aria-label="Illustration of a rising savings chart with coins">
  <defs><linearGradient id="g" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#34D399"/><stop offset="1" stop-color="#10B981" stop-opacity=".25"/></linearGradient></defs>
  <g stroke="#2B4766" stroke-width="1"><line x1="20" y1="30" x2="300" y2="30"/><line x1="20" y1="65" x2="300" y2="65"/><line x1="20" y1="100" x2="300" y2="100"/><line x1="20" y1="132" x2="300" y2="132"/></g>
  <g fill="url(#g)"><rect x="36" y="98" width="30" height="34" rx="5"/><rect x="82" y="84" width="30" height="48" rx="5"/><rect x="128" y="92" width="30" height="40" rx="5"/><rect x="174" y="64" width="30" height="68" rx="5"/><rect x="220" y="48" width="30" height="84" rx="5"/></g>
  <polyline points="51,88 97,70 143,78 189,48 235,28 280,16" fill="none" stroke="#38BDF8" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="280" cy="16" r="6" fill="#38BDF8"/>
  <g><circle cx="272" cy="112" r="15" fill="#F59E0B"/><circle cx="272" cy="112" r="10" fill="none" stroke="#FDE68A" stroke-width="2"/><text x="272" y="117" text-anchor="middle" font-size="14" font-weight="800" fill="#7C4A03">₹</text></g>
</svg>
"""


def _brand() -> None:
    st.markdown(
        '<div class="auth-brand"><div class="logo">💰</div>'
        '<h1>Finlytic<span style="color:#10B981;">AI</span></h1>'
        "<p>Personal Finance Command Center</p></div>",
        unsafe_allow_html=True,
    )


def _art_panel() -> None:
    st.markdown(
        f'<div class="auth-art">{ART_SVG}<h3>Know where your money goes</h3><ul>'
        "<li>Track income, expenses and monthly budgets in one place</li>"
        "<li>Forecast spending and spot unusual transactions with ML</li>"
        "<li>Ask questions in plain language — answers cite their sources</li>"
        "<li>Your data stays in a private per-account database</li></ul></div>",
        unsafe_allow_html=True,
    )


def _hint(text: str, good: bool = False) -> None:
    st.markdown(f'<div class="field-hint {"good" if good else "bad"}">{esc(text)}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ login
def _login_tab() -> None:
    st.markdown("### Welcome back")
    st.caption("Sign in to open your dashboard.")
    with st.form("login_form"):
        email = st.text_input("Email", placeholder="you@example.com", autocomplete="email")
        password = st.text_input("Password", type="password", placeholder="Your password", autocomplete="current-password",
                                 help="Use the eye icon at the right of the field to show or hide your password.")
        submitted = st.form_submit_button("🔐 Login", width="stretch", type="primary")

    if not submitted:
        return
    if not email.strip() and not password:
        _hint("Enter your email and password to continue.")
    elif not email.strip():
        _hint("Email is required.")
    elif not validate_email(email):
        _hint("That doesn't look like a valid email address (e.g. you@example.com).")
    elif not password:
        _hint("Password is required.")
    else:
        result = authenticate_user(email, password)
        if result.get("success"):
            st.session_state.authenticated = True
            st.session_state.user_id = result["user_id"]
            st.session_state.user_name = result["name"]
            st.session_state.user_email = result["email"]
            st.session_state.chat_history = []
            initialize_user_database(result["user_id"], load_demo=True)
            set_current_user(result["user_id"])
            st.rerun()
        else:
            st.error(result.get("message", "Invalid email or password."))
            st.caption("Forgot your password? Use the “Forgot Password” tab.")


# ------------------------------------------------------------------ register
_REG_KEYS = ("register_name", "register_email", "register_password", "register_confirm")


def _validate_registration(name: str, email: str, password: str, confirm: str) -> dict[str, str]:
    """Field-level errors so each message sits next to the field that caused it."""
    errors: dict[str, str] = {}
    if not name.strip():
        errors["name"] = "Please enter your full name."
    if not email.strip():
        errors["email"] = "Email is required."
    elif not validate_email(email):
        errors["email"] = "Enter a valid email address, e.g. you@example.com."
    if not password:
        errors["password"] = "Choose a password."
    elif len(password) < 8:
        errors["password"] = "Use at least 8 characters."
    if not confirm:
        errors["confirm"] = "Re-enter your password to confirm it."
    elif password and confirm != password:
        errors["confirm"] = "Passwords do not match."
    return errors


def _submit_registration() -> None:
    """Button callback: may safely clear widget state because it runs before widgets are re-created."""
    name = st.session_state.get("register_name", "")
    email = st.session_state.get("register_email", "")
    password = st.session_state.get("register_password", "")
    confirm = st.session_state.get("register_confirm", "")
    errors = _validate_registration(name, email, password, confirm)
    st.session_state["register_errors"] = errors
    st.session_state["register_result"] = None
    if errors:
        return
    success, message, user_id = register_user(name, email, password)
    if success:
        initialize_user_database(user_id, load_demo=True)
        for key in _REG_KEYS:
            st.session_state[key] = ""
        st.session_state["register_result"] = ("success", "Account created. Switch to the Login tab to sign in.")
    else:
        # Server-side rule (e.g. e-mail already registered) shown next to the e-mail field.
        field = "email" if "mail" in message.lower() else "password" if "assword" in message.lower() else "form"
        st.session_state["register_errors"] = {field: message}


def _register_tab() -> None:
    st.markdown("### Create your account")
    st.caption("It takes less than a minute. Demo data is loaded so you can explore straight away.")
    errors = st.session_state.get("register_errors", {})
    result = st.session_state.get("register_result")
    if result:
        st.success(f"✅ {result[1]}")

    st.text_input("Full name", placeholder="Your name", key="register_name", autocomplete="name")
    if "name" in errors:
        _hint(errors["name"])
    email = st.text_input("Email address", placeholder="you@example.com", key="register_email", autocomplete="email")
    if "email" in errors:
        _hint(errors["email"])
    elif email and not validate_email(email):
        _hint("Keep going — this doesn't look like a complete email address yet.")

    password = st.text_input("Password", type="password", key="register_password", placeholder="At least 8 characters",
                             help="Use the eye icon to show or hide the password.", autocomplete="new-password")
    meter = strength_meter_html(password)
    if meter:
        st.markdown(meter, unsafe_allow_html=True)
    if "password" in errors:
        _hint(errors["password"])

    confirm = st.text_input("Confirm password", type="password", key="register_confirm", placeholder="Repeat your password",
                            autocomplete="new-password")
    if "confirm" in errors:
        _hint(errors["confirm"])
    elif confirm and password:
        _hint("Passwords match.", good=True) if confirm == password else _hint("Passwords do not match yet.")
    if "form" in errors:
        st.error(errors["form"])

    st.button("📝 Create Account", key="register_submit", width="stretch", type="primary", on_click=_submit_registration)
    if password and not all(password_checks(password).values()):
        st.caption("Tip: a longer password with mixed case, numbers and symbols is much harder to guess.")


# ------------------------------------------------------------------ forgot password
def _forgot_tab() -> None:
    st.markdown("### Reset your password")
    st.caption("Enter your registered email and we'll generate a 6-digit reset code.")
    reset_email = st.text_input("Registered email", placeholder="you@example.com", key="forgot_email", autocomplete="email")

    if st.button("📩 Generate Reset Code", key="generate_reset_code", width="stretch"):
        if not reset_email.strip():
            _hint("Enter the email address you registered with.")
        elif not validate_email(reset_email):
            _hint("Enter a valid email address, e.g. you@example.com.")
        else:
            success, message, reset_code = create_password_reset_code(reset_email)
            if success:
                st.session_state.reset_email = reset_email.strip().lower()
                st.session_state.reset_code_generated = True
                st.session_state.dev_reset_code = reset_code
                st.success("Reset code generated successfully.")
                if SHOW_RESET_CODE:
                    # No email service is wired up, so demo mode shows the code
                    # on screen. Set FINLYTIC_SHOW_RESET_CODE=false in production.
                    st.warning(f"🔐 Demo-mode reset code: {reset_code}")
                else:
                    st.info("If the account exists, a reset code has been sent.")
            else:
                st.error(message)

    if st.session_state.get("reset_code_generated", False):
        st.divider()
        st.markdown("### Create a new password")
        entered_code = st.text_input("Reset code", placeholder="Enter 6-digit code", key="entered_reset_code")
        new_password = st.text_input("New password", type="password", key="new_password", autocomplete="new-password")
        meter = strength_meter_html(new_password)
        if meter:
            st.markdown(meter, unsafe_allow_html=True)
        confirm_new_password = st.text_input("Confirm new password", type="password", key="confirm_new_password",
                                             autocomplete="new-password")
        if st.button("🔐 Reset Password", key="reset_password_button", width="stretch", type="primary"):
            if not entered_code:
                _hint("Enter the reset code.")
            elif not new_password:
                _hint("Enter a new password.")
            elif len(new_password) < 8:
                _hint("Use at least 8 characters.")
            elif new_password != confirm_new_password:
                _hint("Passwords do not match.")
            else:
                success, message = reset_password(st.session_state.reset_email, entered_code, new_password)
                if success:
                    st.success("✅ Password reset successfully! You can now log in with your new password.")
                    for key in ("reset_code_generated", "dev_reset_code", "reset_email"):
                        st.session_state.pop(key, None)
                else:
                    st.error(message)


def show_authentication() -> None:
    _brand()
    art_col, form_col = st.columns([1, 1.05], gap="large")
    with art_col:
        _art_panel()
    with form_col:
        login_tab, register_tab, forgot_tab = st.tabs(["🔐 Login", "📝 Register", "🔑 Forgot Password"])
        with login_tab:
            _login_tab()
        with register_tab:
            _register_tab()
        with forgot_tab:
            _forgot_tab()
