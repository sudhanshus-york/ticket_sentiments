"""Google OAuth gate for the Streamlit dashboard (Streamlit native OIDC)."""

from __future__ import annotations

import base64
import logging
import os
import textwrap
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

logger = logging.getLogger(__name__)

_ACCESS_LOG = Path(__file__).resolve().parent / "logs" / "dashboard_access.log"


def _render_html(html: str) -> None:
    """Render raw HTML inside the login gate (unsafe_allow_html bypasses markdown parser)."""
    st.markdown(textwrap.dedent(html).strip(), unsafe_allow_html=True)


def _truthy(value: str | None, *, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def auth_enabled() -> bool:
    """When false, the dashboard runs without Google sign-in (local/dev)."""
    return _truthy(os.getenv("GOOGLE_AUTH_ENABLED"), default=True)


def auth_configured() -> bool:
    """True when Streamlit secrets contain Google OAuth client settings."""
    try:
        auth = st.secrets.get("auth", {})
    except (FileNotFoundError, KeyError):
        return False
    return bool(
        auth.get("client_id")
        and auth.get("client_secret")
        and auth.get("server_metadata_url")
    )


def _parse_csv_env(name: str) -> set[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return set()
    return {part.strip().lower() for part in raw.split(",") if part.strip()}


def get_user_email() -> str:
    if not st.user.is_logged_in:
        return ""
    return str(st.user.get("email") or "").strip().lower()


def get_user_display_name() -> str:
    if not st.user.is_logged_in:
        return ""
    name = str(st.user.get("name") or "").strip()
    if name:
        return name
    email = get_user_email()
    return email.split("@")[0] if email else "User"


def is_user_allowed() -> bool:
    """Optional allowlist via GOOGLE_ALLOWED_EMAILS and/or GOOGLE_ALLOWED_DOMAINS."""
    email = get_user_email()
    if not email:
        return False

    allowed_emails = _parse_csv_env("GOOGLE_ALLOWED_EMAILS")
    if allowed_emails and email not in allowed_emails:
        return False

    allowed_domains = _parse_csv_env("GOOGLE_ALLOWED_DOMAINS")
    if allowed_domains:
        domain = email.rsplit("@", 1)[-1]
        if domain not in allowed_domains:
            return False

    return True


def log_dashboard_access(event: str) -> None:
    if not st.user.is_logged_in:
        return

    email = get_user_email()
    name = get_user_display_name()
    sub = str(st.user.get("sub") or "")
    message = (
        f"DASHBOARD_ACCESS | event={event} | email={email} | name={name} | sub={sub}"
    )
    logger.info(message)

    try:
        _ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).isoformat()
        with _ACCESS_LOG.open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp} | {message}\n")
    except OSError:
        logger.exception("Failed to write dashboard access log.")


def _log_session_start_once() -> None:
    session_key = f"access_logged_{st.user.get('sub', get_user_email())}"
    if st.session_state.get(session_key):
        return
    log_dashboard_access("session_start")
    st.session_state[session_key] = True


def _york_logo_src() -> str:
    """YORK · IE brand banner as a data URI (assets/york-logo.png)."""
    logo_path = Path(__file__).resolve().parent / "assets" / "york-logo.png"
    return _york_logo_src_cached(int(logo_path.stat().st_mtime))


@lru_cache(maxsize=4)
def _york_logo_src_cached(file_mtime: int) -> str:
    logo_path = Path(__file__).resolve().parent / "assets" / "york-logo.png"
    encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_login_gate() -> None:
    """Block the app until the user signs in with Google."""
    _render_html('<div class="google-signin-page-marker" aria-hidden="true"></div>')

    _, center_col, _ = st.columns([1, 1.12, 1], gap="large")

    with center_col:
        _render_html(
            f"""
            <div class="google-signin-panel dashboard-fade-in">
                <img class="york-logo-banner" src="{_york_logo_src()}"
                     alt="YORK · IE" />
                <h1 class="google-signin-title">Sentiment Analytics</h1>
                <p class="google-signin-subtitle">
                    Authenticate to access the sentiments dashboard
                </p>
            </div>
            """
        )

        if st.button(
            "Sign in with Google",
            key="google_sign_in",
            use_container_width=True,
            type="secondary",
        ):
            st.login()

    _, foot_col, _ = st.columns([1, 1.15, 1], gap="large")
    with foot_col:
        _render_html(
            '<p class="google-signin-footer">'
            "Authorized users only · access is logged for audit"
            "</p>"
        )

    st.stop()


def render_access_denied() -> None:
    email = get_user_email()
    st.error(
        f"Access denied. The Google account `{email}` is not authorized "
        "for this dashboard."
    )
    if st.button("Sign out", key="google_sign_out_denied"):
        st.logout()
    st.stop()


def require_google_login() -> None:
    """Enforce Google login when enabled and configured."""
    if not auth_enabled():
        return

    if not auth_configured():
        st.error(
            "Google sign-in is enabled but OAuth is not configured. "
            "Add credentials to `.streamlit/secrets.toml` "
            "(see `.streamlit/secrets.toml.example`)."
        )
        st.stop()

    if not st.user.is_logged_in:
        render_login_gate()
        return

    if not is_user_allowed():
        render_access_denied()

    _log_session_start_once()


def render_signed_in_user_controls() -> None:
    """Compact signed-in user label and sign-out in the header toolbar."""
    if not auth_enabled() or not st.user.is_logged_in:
        return

    user_cols = st.columns([1.6, 0.7], gap="small")
    with user_cols[0]:
        st.caption(
            f"Signed in as **{get_user_display_name()}** · `{get_user_email()}`"
        )
    with user_cols[1]:
        if st.button("Sign out", key="google_sign_out", use_container_width=True):
            log_dashboard_access("sign_out")
            st.logout()


def auth_is_active() -> bool:
    """True when Google sign-in is enabled and the user is authenticated."""
    return auth_enabled() and st.user.is_logged_in
