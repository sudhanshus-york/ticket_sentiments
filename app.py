
import html as _html
import os
import logging
import textwrap
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dotenv import load_dotenv
from sqlalchemy import create_engine

from google_auth import render_signed_in_user_controls, require_google_login

load_dotenv()

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Enterprise Sentiment Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ORG_HEALTH_UI_REVISION = "org-health-v6"

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

_APP_DIR = Path(__file__).resolve().parent


def dashboard_build_id() -> str:
    """Deploy fingerprint (BUILD_VERSION.txt); used for CSS cache-bust and logs."""
    version_file = _APP_DIR / "BUILD_VERSION.txt"
    try:
        return version_file.read_text(encoding="utf-8").strip().splitlines()[0]
    except OSError:
        return "dev-local"


def render_html(html: str) -> None:
    """Render raw HTML inside the dashboard (unsafe_allow_html bypasses markdown parser)."""
    st.markdown(textwrap.dedent(html).strip(), unsafe_allow_html=True)


def kpi_card_html(title, value, subtitle, bg) -> str:
    """Single KPI card with consistent height for grid alignment."""
    return (
        f'<div class="kpi-card" style="background:{bg};">'
        f'<div class="kpi-card-title">{_html.escape(str(title))}</div>'
        f'<div class="kpi-card-value">{_html.escape(str(value))}</div>'
        f'<div class="kpi-card-subtitle">{_html.escape(str(subtitle))}</div>'
        "</div>"
    )


def kpi_card_link_html(title, value, subtitle, bg, anchor_id: str) -> str:
    """KPI card that scrolls to a ticket list section when clicked."""
    card = kpi_card_html(title, value, subtitle, bg)
    return (
        f'<a href="#{_html.escape(anchor_id)}" class="kpi-card-link">'
        f"{card}</a>"
    )


def _kpi_item_html(item) -> str:
    if len(item) == 4:
        title, value, subtitle, bg = item
        return kpi_card_html(title, value, subtitle, bg)
    title, value, subtitle, bg, anchor_id, is_link = item
    if is_link:
        return kpi_card_link_html(title, value, subtitle, bg, anchor_id)
    return kpi_card_html(title, value, subtitle, bg)


def _kpi_metrics_grid_html(items, columns: int) -> str:
    cells = "".join(_kpi_item_html(item) for item in items)
    return (
        f'<div class="kpi-metrics-grid kpi-metrics-grid-{columns}">{cells}</div>'
    )


def render_kpi_metrics_section(primary_items, status_items) -> None:
    """Render both KPI rows with equal-height cards in aligned CSS grids."""
    render_html(
        '<div class="kpi-metrics-section">'
        + _kpi_metrics_grid_html(primary_items, 5)
        + _kpi_metrics_grid_html(status_items, 3)
        + "</div>"
    )


TICKET_LIST_PAGE_SIZE = 10
TICKET_TABLE_FONT_SIZE = 15
TICKET_TABLE_BADGE_FONT_SIZE = 13
TICKET_LIST_HEADER_FONT_SIZE = 17
TICKET_LIST_SUBTITLE_FONT_SIZE = 13
TICKET_LIST_SEARCH_COLUMNS = (
    "ticket_number",
    "submitter_email",
    "subject",
    "help_topic",
    "first_message",
    "primary_emotion",
    "ticket_status",
)
TICKET_TABLE_COLSPAN = 7


def prepare_ticket_display_df(source_df: pd.DataFrame) -> pd.DataFrame:
    out = source_df.copy()
    out["first_message"] = out["first_message"].astype(str).str.strip()
    if "submitter_email" in out.columns:
        out["submitter_email"] = out["submitter_email"].astype(str).str.strip()
    if "urgency_score" in out.columns:
        out = out.sort_values("urgency_score", ascending=False)
    return out


def filter_tickets_by_search(tickets_df: pd.DataFrame, query: str) -> pd.DataFrame:
    if tickets_df.empty or not str(query).strip():
        return tickets_df
    needle = str(query).strip().lower()
    mask = pd.Series(False, index=tickets_df.index)
    for col in TICKET_LIST_SEARCH_COLUMNS:
        if col in tickets_df.columns:
            mask |= (
                tickets_df[col]
                .astype(str)
                .str.lower()
                .str.contains(needle, na=False)
            )
    return tickets_df.loc[mask]


def build_ticket_table_rows(tickets_df: pd.DataFrame) -> str:
    rows = []
    for _, row in tickets_df.iterrows():
        emotion = _html.escape(str(row["primary_emotion"]).title())
        emo = emotion_style(row["primary_emotion"])
        status = str(row["ticket_status"]).upper()
        st_style = status_style(status)
        urgency = float(row["urgency_score"])
        first_message_summary = _html.escape(
            summarize_message(row["first_message"])
        )
        ticket_cell = ticket_link_html(row["ticket_number"], row["ticket_link"])
        submitter = str(row.get("submitter_email", "") or "").strip()
        submitter_cell = _html.escape(submitter) if submitter else "—"
        closing_time = _html.escape(
            format_closing_time(row["ticket_closing_time_hrs"], status)
        )
        rows.append(
            "<tr style='border-bottom:1px solid #2f3642;'>"
            f"<td style='padding:11px 10px;'>{ticket_cell}</td>"
            f"<td style='max-width:220px;padding:11px 10px;'>{submitter_cell}</td>"
            f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;"
            f"background:{st_style['bg']};color:{st_style['text']};"
            f"font-size:{TICKET_TABLE_BADGE_FONT_SIZE}px;"
            f"border:1px solid {st_style['border']};'>{status}</span></td>"
            f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;"
            f"background:{emo['bg']};color:{emo['text']};"
            f"font-size:{TICKET_TABLE_BADGE_FONT_SIZE}px;"
            f"border:1px solid {emo['border']};'>{emotion}</span></td>"
            f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;"
            f"background:#3f1f22;color:#fecaca;"
            f"font-size:{TICKET_TABLE_BADGE_FONT_SIZE}px;'>{urgency:.2f}</span></td>"
            f"<td style='padding:11px 10px;'>{closing_time}</td>"
            f"<td style='max-width:480px;padding:11px 10px;'>"
            f"{first_message_summary}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_ticket_table_html(
    tickets_df: pd.DataFrame, empty_message: str = "No tickets to display."
) -> str:
    body = build_ticket_table_rows(tickets_df)
    if not body:
        body = (
            f"<tr><td colspan='{TICKET_TABLE_COLSPAN}' "
            f"style='padding:14px 10px;color:#9ca3af;"
            f"font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
            f"{_html.escape(empty_message)}</td></tr>"
        )
    return (
        f"<table class='ticket-list-table' style='width:100%;border-collapse:collapse;"
        f"font-size:{TICKET_TABLE_FONT_SIZE}px;color:#e5e7eb;'>"
        "<thead><tr style='text-align:left;color:#d1d5db;background:#232833;"
        "border-bottom:1px solid #3b4350;'>"
        f"<th style='padding:11px 10px;font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
        "Ticket</th>"
        f"<th style='padding:11px 10px;font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
        "Submitter email</th>"
        f"<th style='padding:11px 10px;font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
        "Status</th>"
        f"<th style='padding:11px 10px;font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
        "Emotion</th>"
        f"<th style='padding:11px 10px;font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
        "Urgency</th>"
        f"<th style='padding:11px 10px;font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
        "Closing time</th>"
        f"<th style='padding:11px 10px;font-size:{TICKET_TABLE_FONT_SIZE}px;'>"
        "First message summary</th>"
        "</tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def _ticket_list_empty_message(total_rows: int, source_count: int) -> str:
    if total_rows == 0 and source_count == 0:
        return "No tickets in this category for the selected period."
    if total_rows == 0:
        return "No tickets match your search."
    return "No tickets to display."


def render_ticket_list_section(
    tickets_df: pd.DataFrame,
    list_id: str,
    anchor_id: str,
    title: str,
    subtitle: str,
) -> None:
    st.markdown(
        f'<div id="{_html.escape(anchor_id)}" style="scroll-margin-top:88px;"></div>',
        unsafe_allow_html=True,
    )

    page_key = f"page_{list_id}"
    search_key = f"search_{list_id}"
    last_search_key = f"last_search_{list_id}"

    if page_key not in st.session_state:
        st.session_state[page_key] = 1
    if search_key not in st.session_state:
        st.session_state[search_key] = ""

    search_query = st.session_state[search_key]
    if st.session_state.get(last_search_key) != search_query:
        st.session_state[page_key] = 1
    st.session_state[last_search_key] = search_query

    filtered_df = filter_tickets_by_search(tickets_df, search_query)
    total_rows = len(filtered_df)
    total_pages = max(1, (total_rows + TICKET_LIST_PAGE_SIZE - 1) // TICKET_LIST_PAGE_SIZE)

    current_page = int(st.session_state[page_key])
    if current_page > total_pages:
        current_page = total_pages
        st.session_state[page_key] = current_page
    if current_page < 1:
        current_page = 1
        st.session_state[page_key] = current_page

    start_idx = (current_page - 1) * TICKET_LIST_PAGE_SIZE
    end_idx = start_idx + TICKET_LIST_PAGE_SIZE
    page_df = filtered_df.iloc[start_idx:end_idx]
    empty_message = _ticket_list_empty_message(total_rows, len(tickets_df))

    showing_from = start_idx + 1 if total_rows else 0
    showing_to = min(end_idx, total_rows)

    with st.container(border=True):
        render_html(
            f'<div style="font-size:{TICKET_LIST_HEADER_FONT_SIZE}px;'
            f'font-weight:700;color:#f3f4f6;">'
            f"{_html.escape(title)}</div>"
            f'<div style="font-size:{TICKET_LIST_SUBTITLE_FONT_SIZE}px;color:#9ca3af;'
            f'margin:2px 0 12px 0;">'
            f"{_html.escape(subtitle)}</div>"
        )

        search_col, count_col = st.columns([4, 1])
        with search_col:
            st.text_input(
                f"Search — {title}",
                key=search_key,
                placeholder=(
                    "Ticket #, submitter email, subject, help topic, "
                    "message, emotion, status…"
                ),
            )
        with count_col:
            st.markdown(
                f"<div style='color:#9ca3af;font-size:14px;padding-top:32px;"
                f"text-align:right;'>{len(tickets_df)} ticket(s)</div>",
                unsafe_allow_html=True,
            )

        render_html(build_ticket_table_html(page_df, empty_message=empty_message))

        st.markdown(
            "<div style='border-top:1px solid #2f3642;margin-top:12px;padding-top:14px;'>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='text-align:center;color:#9ca3af;font-size:14px;"
            f"margin-bottom:10px;'>Page {current_page} of {total_pages} · "
            f"Showing {showing_from}–{showing_to} of {total_rows}</div>",
            unsafe_allow_html=True,
        )
        _, nav_center, _ = st.columns([1, 2, 1])
        with nav_center:
            prev_btn, next_btn = st.columns(2)
            with prev_btn:
                if st.button(
                    "← Previous",
                    key=f"prev_{list_id}",
                    disabled=current_page <= 1,
                    use_container_width=True,
                ):
                    st.session_state[page_key] = current_page - 1
                    st.rerun()
            with next_btn:
                if st.button(
                    "Next →",
                    key=f"next_{list_id}",
                    disabled=current_page >= total_pages,
                    use_container_width=True,
                ):
                    st.session_state[page_key] = current_page + 1
                    st.rerun()


def ensure_ticket_url(link: str) -> str:
    url = str(link or "").strip()
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"
    return url


def ticket_link_html(ticket_number: str, ticket_link: str) -> str:
    label = _html.escape(str(ticket_number))
    url = ensure_ticket_url(ticket_link)
    if not url:
        return label
    safe_url = _html.escape(url, quote=True)
    return (
        f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer" '
        f'style="color:#60a5fa;text-decoration:none;font-weight:600;">{label}</a>'
    )


def format_closing_time(value, status: str) -> str:
    """Human-readable resolution time; OPEN tickets show em dash."""
    if str(status).upper() == "OPEN":
        return "—"

    try:
        hours = float(value)
    except (TypeError, ValueError):
        return "Not recorded"

    if hours <= 0:
        return "Not recorded"
    if hours < 1:
        return f"{int(round(hours * 60))} min"
    if hours < 24:
        return f"{hours:.1f} hrs"
    return f"{hours / 24:.1f} days"


def summarize_message(message: str, max_chars: int = 170) -> str:
    text = " ".join(str(message).split())
    if not text:
        return "No message available"

    sentence_end = text.find(". ")
    if 40 <= sentence_end <= max_chars:
        return text[: sentence_end + 1]
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


OPERATIONAL_PAGE_SIZE = 15
OPERATIONAL_SUMMARY_MAX_CHARS = 120
OPERATIONAL_SORT_OPTIONS = {
    "Urgency": "urgency_score",
    "Ticket number": "ticket_number",
    "Closing time": "ticket_closing_time_hrs",
}
OPERATIONAL_DISTRESS_EMOTIONS = frozenset({"frustrated", "anxious"})


def format_operational_closing_time(value, status: str) -> str:
    """Display closing time for the operational intelligence table."""
    if str(status).upper() == "OPEN":
        return "Open"
    if value is None or pd.isna(value):
        return "Open"
    try:
        hours = float(value)
    except (TypeError, ValueError):
        return "Open"
    if hours <= 0:
        return "Open"
    return f"{hours:.1f} hrs"


def urgency_display_html(score) -> str:
    try:
        urgency = float(score)
    except (TypeError, ValueError):
        urgency = 0.0
    if urgency >= 0.8:
        bg, text, border = "#450a0a", "#fecaca", "#dc2626"
    elif urgency >= 0.5:
        bg, text, border = "#431407", "#fed7aa", "#ea580c"
    else:
        bg, text, border = "#1f2937", "#e5e7eb", "#4b5563"
    return (
        f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;'
        f"background:{bg};color:{text};font-size:13px;"
        f'border:1px solid {border};">{urgency:.2f}</span>'
    )


def operational_row_class(row: pd.Series) -> str:
    try:
        urgency = float(row["urgency_score"])
    except (TypeError, ValueError):
        urgency = 0.0
    if urgency >= 0.8:
        return "op-row-critical"
    emotion = str(row.get("primary_emotion", "")).strip().lower()
    polarity = str(row.get("sentiment_polarity", "")).strip().lower()
    if polarity == "negative" and emotion in OPERATIONAL_DISTRESS_EMOTIONS:
        return "op-row-amber"
    return ""


def _operational_filter_options(series: pd.Series) -> list[str]:
    if series is None or series.empty:
        return []
    values = series.fillna("").astype(str).str.strip()
    values = values[values != ""].unique().tolist()
    return sorted(values, key=str.lower)


def filter_by_ticket_number(tickets_df: pd.DataFrame, ticket_query: str) -> pd.DataFrame:
    """Match ticket numbers exactly (case-insensitive)."""
    if not str(ticket_query).strip() or "ticket_number" not in tickets_df.columns:
        return tickets_df
    needle = str(ticket_query).strip().lower()
    mask = (
        tickets_df["ticket_number"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        == needle
    )
    return tickets_df.loc[mask]


def apply_operational_filters(
    tickets_df: pd.DataFrame,
    selected_emails: list,
    selected_emotions: list,
    selected_statuses: list,
    selected_topics: list,
) -> pd.DataFrame:
    filtered = tickets_df.copy()

    if selected_emails and "submitter_email" in filtered.columns:
        filtered = filtered[
            filtered["submitter_email"].fillna("").astype(str).isin(selected_emails)
        ]

    if selected_emotions and "primary_emotion" in filtered.columns:
        filtered = filtered[
            filtered["primary_emotion"].fillna("").astype(str).isin(selected_emotions)
        ]

    if selected_statuses and "ticket_status" in filtered.columns:
        filtered = filtered[
            filtered["ticket_status"].fillna("").astype(str).str.upper().isin(
                [s.upper() for s in selected_statuses]
            )
        ]

    if selected_topics and "help_topic" in filtered.columns:
        filtered = filtered[
            filtered["help_topic"].fillna("").astype(str).isin(selected_topics)
        ]

    return filtered


def sort_operational_dataframe(
    tickets_df: pd.DataFrame, sort_label: str, ascending: bool
) -> pd.DataFrame:
    sort_col = OPERATIONAL_SORT_OPTIONS.get(sort_label, "urgency_score")
    if sort_col not in tickets_df.columns:
        return tickets_df
    return tickets_df.sort_values(
        by=sort_col,
        ascending=ascending,
        na_position="last",
        kind="mergesort",
    )


def build_operational_table_rows(tickets_df: pd.DataFrame) -> str:
    rows = []
    for _, row in tickets_df.iterrows():
        row_class = operational_row_class(row)
        class_attr = f' class="{row_class}"' if row_class else ""
        status = str(row.get("ticket_status", "") or "").upper()
        st_style = status_style(status)
        emo = emotion_style(row.get("primary_emotion", ""))
        emotion_label = _html.escape(str(row.get("primary_emotion", "")).title())
        submitter = str(row.get("submitter_email", "") or "").strip()
        submitter_cell = _html.escape(submitter) if submitter else "—"
        summary = _html.escape(
            summarize_message(
                row.get("first_message", ""),
                max_chars=OPERATIONAL_SUMMARY_MAX_CHARS,
            )
        )
        ticket_cell = ticket_link_html(
            row.get("ticket_number", ""),
            row.get("ticket_link", ""),
        )
        closing_label = _html.escape(
            format_operational_closing_time(
                row.get("ticket_closing_time_hrs"),
                status,
            )
        )
        rows.append(
            f"<tr{class_attr}>"
            f"<td>{ticket_cell}</td>"
            f"<td>{submitter_cell}</td>"
            f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;"
            f"background:{st_style['bg']};color:{st_style['text']};font-size:13px;"
            f"border:1px solid {st_style['border']};'>"
            f"{_html.escape(status or '—')}</span></td>"
            f"<td><span style='display:inline-block;padding:2px 8px;border-radius:999px;"
            f"background:{emo['bg']};color:{emo['text']};font-size:13px;"
            f"border:1px solid {emo['border']};'>{emotion_label}</span></td>"
            f"<td>{urgency_display_html(row.get('urgency_score'))}</td>"
            f"<td>{closing_label}</td>"
            f"<td class='op-col-summary'>{summary}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_operational_table_html(
    tickets_df: pd.DataFrame,
    ticket_query: str = "",
) -> str:
    if tickets_df.empty:
        if str(ticket_query).strip():
            return (
                '<div class="op-intel-empty">'
                "<div class='op-intel-empty-title'>No tickets found</div>"
                "<div class='op-intel-empty-sub'>"
                "No ticket number matches your search. Try another number or Reset all."
                "</div></div>"
            )
        return (
            '<div class="op-intel-empty">'
            "<div class='op-intel-empty-title'>No tickets match your filters.</div>"
            "<div class='op-intel-empty-sub'>"
            "Adjust or clear filters to see results."
            "</div></div>"
        )
    body = build_operational_table_rows(tickets_df)
    return (
        '<div class="op-intel-table-wrap">'
        '<table class="op-intel-table ticket-list-table">'
        "<thead><tr>"
        "<th>Ticket</th><th>Submitter Email</th><th>Status</th>"
        "<th>Emotion</th><th>Urgency</th><th>Closing Time</th>"
        "<th>First Message Summary</th>"
        "</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


OP_INTEL_WIDGET_KEYS = (
    "op_intel_ticket_search",
    "op_intel_emails",
    "op_intel_emotions",
    "op_intel_statuses",
    "op_intel_topics",
    "op_intel_sort",
    "op_intel_sort_order",
)

URGENCY_HIGH_THRESHOLD = 0.8
URGENCY_MEDIUM_THRESHOLD = 0.5


def default_op_intel_applied() -> dict:
    return {
        "ticket_search": "",
        "emails": [],
        "emotions": [],
        "statuses": [],
        "topics": [],
        "sort": "Urgency",
        "sort_ascending": False,
    }


def apply_operational_reset_state() -> None:
    """Reset filters, search, sort, and applied state before widgets render."""
    for key in OP_INTEL_WIDGET_KEYS:
        st.session_state.pop(key, None)
    st.session_state["op_intel_applied"] = default_op_intel_applied()
    st.session_state["op_intel_page"] = 1
    st.session_state.pop("op_intel_filter_sig", None)
    st.session_state["op_intel_ticket_search"] = ""
    st.session_state["op_intel_emails"] = []
    st.session_state["op_intel_emotions"] = []
    st.session_state["op_intel_statuses"] = []
    st.session_state["op_intel_topics"] = []
    st.session_state["op_intel_sort"] = "Urgency"
    st.session_state["op_intel_sort_order"] = "Descending"


def request_operational_reset() -> None:
    """Schedule reset on next run (before widgets are created)."""
    st.session_state["op_intel_do_reset"] = True


def compute_urgency_tier_counts(tickets_df: pd.DataFrame) -> tuple[int, int, int]:
    """Count tickets by urgency tier: high, medium, low."""
    if tickets_df.empty or "urgency_score" not in tickets_df.columns:
        return 0, 0, 0
    scored = tickets_df.drop_duplicates(subset=["id"]).copy()
    scores = pd.to_numeric(scored["urgency_score"], errors="coerce").fillna(0)
    high = int((scores >= URGENCY_HIGH_THRESHOLD).sum())
    medium = int(
        ((scores >= URGENCY_MEDIUM_THRESHOLD) & (scores < URGENCY_HIGH_THRESHOLD)).sum()
    )
    low = int((scores < URGENCY_MEDIUM_THRESHOLD).sum())
    return high, medium, low


def render_urgency_metric_strip(high: int, medium: int, low: int) -> None:
    """Urgency score breakdown — ticket counts per tier for the selected period."""
    render_html(
        f"""
        <div class="urgency-score-panel dashboard-fade-in">
            <div class="urgency-score-title">Urgency score</div>
            <div class="urgency-score-desc">
                Number of tickets in each urgency tier (selected time period)
            </div>
            <div class="urgency-metric-strip">
                <span class="urgency-strip-item urgency-metric-high">
                    <span class="urgency-strip-dot"></span>
                    <span class="urgency-strip-text">
                        <strong>High</strong>
                        <span class="urgency-strip-count">{high} tickets</span>
                        <em>score ≥ {URGENCY_HIGH_THRESHOLD}</em>
                    </span>
                </span>
                <span class="urgency-strip-item urgency-metric-medium">
                    <span class="urgency-strip-dot"></span>
                    <span class="urgency-strip-text">
                        <strong>Medium</strong>
                        <span class="urgency-strip-count">{medium} tickets</span>
                        <em>score {URGENCY_MEDIUM_THRESHOLD}–{URGENCY_HIGH_THRESHOLD - 0.01:.2f}</em>
                    </span>
                </span>
                <span class="urgency-strip-item urgency-metric-low">
                    <span class="urgency-strip-dot"></span>
                    <span class="urgency-strip-text">
                        <strong>Low</strong>
                        <span class="urgency-strip-count">{low} tickets</span>
                        <em>score &lt; {URGENCY_MEDIUM_THRESHOLD}</em>
                    </span>
                </span>
            </div>
        </div>
        """
    )


ORG_HEALTH_RISK_COLUMNS = (
    "frustration_score",
    "anxiety_score",
    "urgency_score",
    "anger_score",
)

ORG_HEALTH_DIRECTION_THRESHOLD = 2.0


def classify_organizational_risk_level(score: float) -> str:
    """Map organizational risk score (0–100) to executive risk band."""
    value = round(float(score))
    if value <= 25:
        return "LOW"
    if value <= 50:
        return "MEDIUM"
    if value <= 75:
        return "HIGH"
    return "CRITICAL"


def _risk_level_css_class(level: str) -> str:
    slug = str(level).lower().replace("/", "").replace(" ", "-")
    return f"org-health-risk-{slug}"


def _dominant_emotion_for_month(emotions: pd.Series) -> str:
    cleaned = emotions.fillna("").astype(str).str.strip()
    cleaned = cleaned[cleaned != ""]
    if cleaned.empty:
        return "N/A"
    return str(cleaned.mode().iloc[0]).strip().title()


def _compute_ticket_organizational_risk(tickets_df: pd.DataFrame) -> pd.Series:
    """Per-ticket risk from average of existing sentiment score columns (0–100)."""
    available = [c for c in ORG_HEALTH_RISK_COLUMNS if c in tickets_df.columns]
    if not available:
        return pd.Series(0.0, index=tickets_df.index)
    numeric = tickets_df[available].apply(pd.to_numeric, errors="coerce").fillna(0)
    numeric = numeric.clip(lower=0, upper=1)
    return numeric.mean(axis=1) * 100


def build_organizational_health_monthly_data(
    tickets_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """
    Monthly organizational risk from existing frustration, anxiety,
    urgency, and anger scores (monthly averages).
    """
    empty_summary = {
        "months_analyzed": 0,
        "current_risk_level": "N/A",
        "highest_risk_month": "N/A",
        "current_direction": "Stable",
        "current_risk_score": 0.0,
    }
    if tickets_df.empty or "ticket_created_at" not in tickets_df.columns:
        return pd.DataFrame(), empty_summary

    monthly_df = tickets_df.drop_duplicates(subset=["id"]).copy()
    monthly_df["month_period"] = monthly_df["ticket_created_at"].dt.to_period("M")
    monthly_df["month"] = monthly_df["ticket_created_at"].dt.strftime("%b '%y")
    monthly_df["ticket_risk"] = _compute_ticket_organizational_risk(monthly_df)

    monthly = (
        monthly_df.groupby(["month_period", "month"], as_index=False)
        .agg(
            risk_score=("ticket_risk", "mean"),
            total_tickets=("id", "nunique"),
            dominant_emotion=(
                "primary_emotion",
                lambda s: _dominant_emotion_for_month(s),
            ),
        )
        .sort_values("month_period")
    )
    if monthly.empty:
        return pd.DataFrame(), empty_summary

    monthly["risk_score"] = monthly["risk_score"].round(1)
    monthly["risk_level"] = monthly["risk_score"].apply(classify_organizational_risk_level)

    latest = monthly.iloc[-1]
    peak_row = monthly.loc[monthly["risk_score"].idxmax()]

    if len(monthly) >= 2:
        delta = float(latest["risk_score"]) - float(monthly.iloc[-2]["risk_score"])
        if delta <= -ORG_HEALTH_DIRECTION_THRESHOLD:
            direction = "Improving"
        elif delta >= ORG_HEALTH_DIRECTION_THRESHOLD:
            direction = "Deteriorating"
        else:
            direction = "Stable"
    else:
        direction = "Stable"

    summary = {
        "months_analyzed": int(len(monthly)),
        "current_risk_level": classify_organizational_risk_level(latest["risk_score"]),
        "highest_risk_month": str(peak_row["month"]),
        "current_direction": direction,
        "current_risk_score": float(latest["risk_score"]),
    }
    return monthly, summary


def _compute_monthly_negative_share(tickets_df: pd.DataFrame) -> pd.DataFrame:
    """Monthly % of tickets with negative polarity (presentation-only)."""
    if tickets_df.empty or "ticket_created_at" not in tickets_df.columns:
        return pd.DataFrame(columns=["month_period", "negative_pct"])
    if "sentiment_polarity" not in tickets_df.columns:
        return pd.DataFrame(columns=["month_period", "negative_pct"])

    monthly_df = tickets_df.drop_duplicates(subset=["id"]).copy()
    monthly_df["month_period"] = monthly_df["ticket_created_at"].dt.to_period("M")
    monthly_df["is_negative"] = (
        monthly_df["sentiment_polarity"].fillna("").astype(str).str.lower() == "negative"
    )
    grouped = monthly_df.groupby("month_period", as_index=False).agg(
        negative_pct=("is_negative", lambda s: round(float(s.mean()) * 100, 1)),
    )
    return grouped


def _build_org_health_leadership_brief(
    monthly: pd.DataFrame,
    summary: dict,
    negative_by_month: pd.DataFrame | None = None,
) -> dict:
    """Data-driven narrative for leadership (no change to risk score math)."""
    latest = monthly.iloc[-1]
    prev = monthly.iloc[-2] if len(monthly) >= 2 else None
    bullets: list[str] = []

    score_now = float(summary["current_risk_score"])
    level = summary["current_risk_level"]
    direction = summary["current_direction"]

    if direction == "Improving":
        trend_clause = "risk pressure is easing compared with last month"
    elif direction == "Deteriorating":
        trend_clause = "risk pressure is building compared with last month"
    else:
        trend_clause = "risk pressure is broadly unchanged month over month"

    headline = (
        f"{trend_clause.capitalize()} — organizational risk is {level} "
        f"at {score_now:.0f}/100 across {int(latest['total_tickets'])} tickets "
        f"in {latest['month']}."
    )

    if prev is not None:
        ticket_delta = int(latest["total_tickets"]) - int(prev["total_tickets"])
        if ticket_delta > 0:
            bullets.append(
                f"Ticket volume increased by {ticket_delta} "
                f"({int(prev['total_tickets'])} in {prev['month']} → "
                f"{int(latest['total_tickets'])} in {latest['month']})."
            )
        elif ticket_delta < 0:
            bullets.append(
                f"Ticket volume decreased by {abs(ticket_delta)} "
                f"({int(prev['total_tickets'])} in {prev['month']} → "
                f"{int(latest['total_tickets'])} in {latest['month']})."
            )
        else:
            bullets.append(
                f"Ticket volume was unchanged at {int(latest['total_tickets'])} tickets."
            )

        risk_delta = score_now - float(prev["risk_score"])
        if abs(risk_delta) >= ORG_HEALTH_DIRECTION_THRESHOLD:
            word = "rose" if risk_delta > 0 else "fell"
            bullets.append(
                f"Risk score {word} by {abs(risk_delta):.0f} points "
                f"({float(prev['risk_score']):.0f} → {score_now:.0f})."
            )
        else:
            bullets.append(
                f"Risk score moved slightly ({float(prev['risk_score']):.0f} → {score_now:.0f})."
            )

        if str(latest["dominant_emotion"]) != str(prev["dominant_emotion"]):
            bullets.append(
                f"Dominant ticket emotion shifted from {prev['dominant_emotion']} "
                f"to {latest['dominant_emotion']}."
            )
        else:
            bullets.append(
                f"Dominant ticket emotion stayed {latest['dominant_emotion']}."
            )
    else:
        bullets.append(
            f"Single month in view: {int(latest['total_tickets'])} tickets, "
            f"dominant emotion {latest['dominant_emotion']}."
        )

    if negative_by_month is not None and not negative_by_month.empty:
        neg_latest = negative_by_month.loc[
            negative_by_month["month_period"] == latest["month_period"],
            "negative_pct",
        ]
        if not neg_latest.empty:
            neg_val = float(neg_latest.iloc[0])
            bullets.append(
                f"{neg_val:.0f}% of tickets in {latest['month']} carried negative sentiment."
            )
            if prev is not None:
                neg_prev = negative_by_month.loc[
                    negative_by_month["month_period"] == prev["month_period"],
                    "negative_pct",
                ]
                if not neg_prev.empty:
                    neg_delta = neg_val - float(neg_prev.iloc[0])
                    if abs(neg_delta) >= 3:
                        word = "rose" if neg_delta > 0 else "fell"
                        bullets.append(
                            f"Negative-sentiment share {word} by {abs(neg_delta):.0f} "
                            f"percentage points month over month."
                        )

    if str(summary["highest_risk_month"]) != str(latest["month"]):
        bullets.append(
            f"Peak risk month in this period: {summary['highest_risk_month']}."
        )

    return {
        "headline": headline,
        "bullets": bullets[:3],
        "direction": direction,
        "level": level,
        "score_now": score_now,
    }


def _render_org_health_section_header_and_guide() -> None:
    """Compact leadership intro directly under the section title."""
    render_html(
        f"""
        <div class="panel-title dashboard-fade-in">Organizational Health Trend</div>
        <div class="panel-subtitle org-health-panel-subtitle">
            Monthly workforce risk and ticket volume — is pressure rising or easing?
        </div>
        <div class="org-health-guide-compact dashboard-fade-in"
             data-section="{ORG_HEALTH_UI_REVISION}">
            <p>
                <strong>Organizational Risk Score (0–100)</strong> combines average
                frustration, anxiety, urgency, and anger on tickets each month.
                Higher scores mean stronger negative workforce signals—not more
                tickets alone.
                <strong>Levels:</strong> 0–25 Low · 26–50 Medium · 51–75 High · 76–100 Critical.
                <strong>Trend</strong> compares the latest month to the previous month.
            </p>
        </div>
        """
    )


def _render_org_health_leadership_brief(brief: dict) -> None:
    bullets_html = "".join(
        f"<li>{_html.escape(item)}</li>" for item in brief["bullets"]
    )
    direction_class = {
        "Improving": "org-health-direction-improving",
        "Deteriorating": "org-health-direction-deteriorating",
        "Stable": "org-health-direction-stable",
    }.get(brief["direction"], "org-health-direction-stable")
    render_html(
        f"""
        <div class="org-health-brief dashboard-fade-in">
            <div class="org-health-brief-label">This month at a glance</div>
            <div class="org-health-brief-headline">{_html.escape(brief["headline"])}</div>
            <div class="org-health-brief-meta">
                Risk band:
                <span class="{_risk_level_css_class(brief['level'])}">
                    {_html.escape(brief['level'])}
                </span>
                · Trend:
                <span class="{direction_class}">{_html.escape(brief['direction'])}</span>
            </div>
            <ul class="org-health-brief-list">{bullets_html}</ul>
        </div>
        """
    )


def _build_org_health_line_chart(monthly: pd.DataFrame):
    """Risk score trend with monthly ticket volume for executive review."""
    customdata = list(
        zip(
            monthly["total_tickets"].astype(int),
            monthly["dominant_emotion"].astype(str),
        )
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=monthly["month"],
            y=monthly["total_tickets"],
            name="Tickets",
            marker_color="rgba(59, 130, 246, 0.35)",
            yaxis="y2",
            hovertemplate="Month: %{x}<br>Tickets: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["risk_score"],
            mode="lines+markers",
            name="Organizational Risk Score",
            line=dict(color="#f97316", width=3),
            marker=dict(size=9, color="#fb923c", line=dict(width=1, color="#1b1d22")),
            customdata=customdata,
            hovertemplate=(
                "Month: %{x}<br>"
                "Risk Score: %{y:.0f}<br>"
                "Total Tickets: %{customdata[0]}<br>"
                "Dominant Emotion: %{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )
    for y_val, _label, _color in (
        (25, "Low", "rgba(34, 197, 94, 0.08)"),
        (50, "Medium", "rgba(234, 179, 8, 0.06)"),
        (75, "High", "rgba(249, 115, 22, 0.06)"),
    ):
        fig.add_hline(
            y=y_val,
            line_dash="dot",
            line_color="rgba(148, 163, 184, 0.35)",
            line_width=1,
        )
    fig.add_hrect(y0=76, y1=100, fillcolor="rgba(239, 68, 68, 0.07)", line_width=0)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1b1d22",
        plot_bgcolor="#1b1d22",
        font=dict(color="#e5e7eb", size=14),
        height=max(380, len(monthly) * 28),
        margin=dict(l=36, r=28, t=24, b=40),
        showlegend=False,
        xaxis=dict(
            title="Month",
            type="category",
            categoryorder="array",
            categoryarray=monthly["month"].tolist(),
            tickangle=-35,
            title_font=dict(size=15, color="#d1d5db"),
            tickfont=dict(size=13, color="#cbd5e1"),
        ),
        yaxis=dict(
            title="Organizational Risk Score",
            range=[0, 100],
            dtick=25,
            title_font=dict(size=15, color="#d1d5db"),
            tickfont=dict(size=13, color="#cbd5e1"),
            gridcolor="#334155",
        ),
        yaxis2=dict(
            title="Tickets",
            overlaying="y",
            side="right",
            showgrid=False,
            title_font=dict(size=14, color="#93c5fd"),
            tickfont=dict(size=12, color="#93c5fd"),
        ),
    )
    return fig


def render_monthly_trend_section(tickets_df: pd.DataFrame) -> None:
    """Executive organizational health trend — guide, brief, and trend chart."""
    _render_org_health_section_header_and_guide()

    monthly, summary = build_organizational_health_monthly_data(tickets_df)
    if monthly.empty:
        st.info("No organizational health trend data for the selected period.")
        return

    negative_by_month = _compute_monthly_negative_share(tickets_df)
    brief = _build_org_health_leadership_brief(monthly, summary, negative_by_month)

    _render_org_health_leadership_brief(brief)
    render_html(
        '<div class="org-health-chart-caption">'
        "Orange line = risk score · blue bars = tickets · hover for dominant emotion"
        "</div>"
    )
    st.plotly_chart(_build_org_health_line_chart(monthly), width="stretch")


def _operational_filter_signature(
    ticket_query: str,
    selected_emails: list,
    selected_emotions: list,
    selected_statuses: list,
    selected_topics: list,
    sort_label: str,
    sort_ascending: bool,
) -> tuple:
    return (
        ticket_query.strip(),
        tuple(selected_emails),
        tuple(selected_emotions),
        tuple(selected_statuses),
        tuple(selected_topics),
        sort_label,
        sort_ascending,
    )


def render_operational_ticket_intelligence_section(tickets_df: pd.DataFrame) -> None:
    """Operational console: ticket search, then filters + table."""
    st.markdown(
        '<div class="panel-title dashboard-fade-in">Operational Ticket Intelligence</div>'
        '<div class="panel-subtitle">'
        "Press Enter to search by ticket number · Apply filters to update the table"
        "</div>",
        unsafe_allow_html=True,
    )

    page_key = "op_intel_page"
    sig_key = "op_intel_filter_sig"
    if page_key not in st.session_state:
        st.session_state[page_key] = 1

    if st.session_state.pop("op_intel_do_reset", False):
        apply_operational_reset_state()

    if "op_intel_applied" not in st.session_state:
        st.session_state["op_intel_applied"] = default_op_intel_applied()

    applied = st.session_state["op_intel_applied"]

    status_options = [
        s
        for s in ("OPEN", "CLOSED")
        if s
        in set(
            tickets_df.get("ticket_status", pd.Series(dtype=str))
            .fillna("")
            .astype(str)
            .str.upper()
        )
    ] or ["OPEN", "CLOSED"]

    search_col, reset_col = st.columns([6, 1], vertical_alignment="center")
    with search_col:
        render_html('<div class="op-intel-search-marker"></div>')
        with st.form("op_intel_search_form", clear_on_submit=False, border=False):
            search_input_col, _ = st.columns([1, 0.001])
            with search_input_col:
                st.text_input(
                    "Ticket search",
                    key="op_intel_ticket_search",
                    label_visibility="collapsed",
                    placeholder="Search by ticket number… (press Enter)",
                )
            search_submitted = st.form_submit_button("Search")
        if search_submitted:
            st.session_state["op_intel_applied"] = {
                **st.session_state["op_intel_applied"],
                "ticket_search": str(
                    st.session_state.get("op_intel_ticket_search", "")
                ).strip(),
            }
            st.session_state[page_key] = 1
            st.session_state.pop(sig_key, None)
            st.rerun()
    with reset_col:
        if st.button("Reset all", key="op_intel_reset", use_container_width=True):
            request_operational_reset()
            st.rerun()

    with st.container(border=True):
        render_html('<div class="op-intel-console-marker"></div>')
        render_html(
            '<div class="op-intel-filter-head">'
            "<span>Email</span><span>Emotion</span><span>Status</span>"
            "<span>Help topic</span><span>Sort</span><span>Order</span>"
            "</div>"
        )
        (
            email_col,
            emotion_col,
            status_col,
            topic_col,
            sort_col,
            order_col,
        ) = st.columns([1.35, 1.25, 1.05, 1.35, 1.15, 0.95])

        with email_col:
            selected_emails = st.multiselect(
                "Email",
                options=_operational_filter_options(
                    tickets_df.get("submitter_email", pd.Series(dtype=str))
                ),
                key="op_intel_emails",
                label_visibility="collapsed",
                placeholder="All emails",
            )
        with emotion_col:
            selected_emotions = st.multiselect(
                "Emotion",
                options=_operational_filter_options(
                    tickets_df.get("primary_emotion", pd.Series(dtype=str))
                ),
                key="op_intel_emotions",
                label_visibility="collapsed",
                placeholder="All emotions",
            )
        with status_col:
            selected_statuses = st.multiselect(
                "Status",
                options=status_options,
                key="op_intel_statuses",
                label_visibility="collapsed",
                placeholder="All statuses",
            )
        with topic_col:
            selected_topics = st.multiselect(
                "Help topic",
                options=_operational_filter_options(
                    tickets_df.get("help_topic", pd.Series(dtype=str))
                ),
                key="op_intel_topics",
                label_visibility="collapsed",
                placeholder="All topics",
            )
        with sort_col:
            sort_label = st.selectbox(
                "Sort by",
                options=list(OPERATIONAL_SORT_OPTIONS.keys()),
                index=0,
                key="op_intel_sort",
                label_visibility="collapsed",
            )
        with order_col:
            sort_ascending = st.selectbox(
                "Order",
                options=["Descending", "Ascending"],
                index=0,
                key="op_intel_sort_order",
                label_visibility="collapsed",
            )

        pending_filter_sig = _operational_filter_signature(
            "",
            list(st.session_state.get("op_intel_emails", [])),
            list(st.session_state.get("op_intel_emotions", [])),
            list(st.session_state.get("op_intel_statuses", [])),
            list(st.session_state.get("op_intel_topics", [])),
            st.session_state.get("op_intel_sort", "Urgency"),
            st.session_state.get("op_intel_sort_order", "Descending") == "Ascending",
        )
        applied_filter_sig = _operational_filter_signature(
            "",
            applied["emails"],
            applied["emotions"],
            applied["statuses"],
            applied["topics"],
            applied["sort"],
            applied["sort_ascending"],
        )
        filters_pending = pending_filter_sig != applied_filter_sig

        applied_sig = _operational_filter_signature(
            applied["ticket_search"],
            applied["emails"],
            applied["emotions"],
            applied["statuses"],
            applied["topics"],
            applied["sort"],
            applied["sort_ascending"],
        )

        if st.button(
            "Apply filters",
            key="op_intel_apply",
            type="primary",
            use_container_width=False,
        ):
            st.session_state["op_intel_applied"] = {
                "ticket_search": str(
                    st.session_state.get("op_intel_ticket_search", "")
                ).strip(),
                "emails": list(st.session_state.get("op_intel_emails", [])),
                "emotions": list(st.session_state.get("op_intel_emotions", [])),
                "statuses": list(st.session_state.get("op_intel_statuses", [])),
                "topics": list(st.session_state.get("op_intel_topics", [])),
                "sort": st.session_state.get("op_intel_sort", "Urgency"),
                "sort_ascending": (
                    st.session_state.get("op_intel_sort_order", "Descending")
                    == "Ascending"
                ),
            }
            st.session_state[page_key] = 1
            st.session_state[sig_key] = None
            st.rerun()

        if filters_pending:
            st.caption(
                "Selections changed — click **Apply filters** to refresh the table."
            )

        filter_sig = applied_sig
        if st.session_state.get(sig_key) != filter_sig:
            st.session_state[page_key] = 1
        st.session_state[sig_key] = filter_sig

        scoped_df = filter_by_ticket_number(tickets_df, applied["ticket_search"])
        filtered_df = apply_operational_filters(
            scoped_df,
            applied["emails"],
            applied["emotions"],
            applied["statuses"],
            applied["topics"],
        )
        filtered_df = sort_operational_dataframe(
            filtered_df,
            applied["sort"],
            applied["sort_ascending"],
        )

        total_rows = len(filtered_df)
        total_pages = max(
            1, (total_rows + OPERATIONAL_PAGE_SIZE - 1) // OPERATIONAL_PAGE_SIZE
        )
        current_page = int(st.session_state[page_key])
        if current_page > total_pages:
            current_page = total_pages
            st.session_state[page_key] = current_page
        if current_page < 1:
            current_page = 1
            st.session_state[page_key] = current_page

        start_idx = (current_page - 1) * OPERATIONAL_PAGE_SIZE
        page_df = filtered_df.iloc[start_idx : start_idx + OPERATIONAL_PAGE_SIZE]

        render_html(
            '<div class="op-intel-table-panel">'
            + build_operational_table_html(page_df, applied["ticket_search"])
            + "</div>"
        )

        if total_rows > 0:
            showing_from = start_idx + 1
            showing_to = min(start_idx + OPERATIONAL_PAGE_SIZE, total_rows)
            count_line = (
                f"Showing {showing_from}–{showing_to} of {total_rows} tickets"
            )
        else:
            count_line = f"Showing 0 of {total_rows} tickets"

        st.markdown(
            f'<div class="op-intel-count">{count_line}</div>',
            unsafe_allow_html=True,
        )

        if total_rows > 0:
            st.markdown(
                f'<div class="op-intel-page-info">Page {current_page} of {total_pages}</div>',
                unsafe_allow_html=True,
            )
            _, nav_center, _ = st.columns([1, 2, 1])
            with nav_center:
                prev_btn, next_btn = st.columns(2)
                with prev_btn:
                    if st.button(
                        "← Previous",
                        key="op_intel_prev",
                        disabled=current_page <= 1,
                        use_container_width=True,
                    ):
                        st.session_state[page_key] = current_page - 1
                        st.rerun()
                with next_btn:
                    if st.button(
                        "Next →",
                        key="op_intel_next",
                        disabled=current_page >= total_pages,
                        use_container_width=True,
                    ):
                        st.session_state[page_key] = current_page + 1
                        st.rerun()


URGENCY_RISK_THRESHOLD = 0.7

EMOTION_PALETTE = {
    "neutral": {
        "chart": "#5b8fd9",
        "bg": "#1e3a5f",
        "text": "#dbeafe",
        "border": "#3b82f6",
    },
    "anxious": {
        "chart": "#38bdf8",
        "bg": "#0c4a6e",
        "text": "#bae6fd",
        "border": "#0284c7",
    },
    "frustrated": {
        "chart": "#f97316",
        "bg": "#431407",
        "text": "#fed7aa",
        "border": "#ea580c",
    },
    "frustration": {
        "chart": "#fb923c",
        "bg": "#422006",
        "text": "#fde68a",
        "border": "#d97706",
    },
    "confused": {
        "chart": "#a78bfa",
        "bg": "#2e1065",
        "text": "#ddd6fe",
        "border": "#7c3aed",
    },
    "angry": {
        "chart": "#ef4444",
        "bg": "#450a0a",
        "text": "#fecaca",
        "border": "#dc2626",
    },
    "grateful": {
        "chart": "#34d399",
        "bg": "#052e16",
        "text": "#a7f3d0",
        "border": "#059669",
    },
    "satisfied": {
        "chart": "#10b981",
        "bg": "#022c22",
        "text": "#6ee7b7",
        "border": "#047857",
    },
    "urgent": {
        "chart": "#f43f5e",
        "bg": "#4c0519",
        "text": "#fda4af",
        "border": "#e11d48",
    },
}

_DEFAULT_EMOTION_STYLE = {
    "chart": "#94a3b8",
    "bg": "#1f2937",
    "text": "#d1d5db",
    "border": "#4b5563",
}

_STATUS_COLOR_POOL = [
    ("#422006", "#fde68a", "#d97706"),
    ("#052e16", "#6ee7b7", "#059669"),
    ("#1e293b", "#bfdbfe", "#2563eb"),
    ("#2b1a45", "#ddd6fe", "#7c3aed"),
]

STATUS_PALETTE = {}


def refresh_status_palette(data: pd.DataFrame) -> None:
    STATUS_PALETTE.clear()
    STATUS_PALETTE.update(
        build_status_palette_from_data(data["ticket_status"].tolist())
    )


def _emotion_key(emotion: str) -> str:
    return str(emotion).strip().lower()


def build_status_palette_from_data(statuses) -> dict:
    palette = {}
    unique = sorted(
        {str(s).strip().upper() for s in statuses if s is not None and str(s).strip()}
    )
    for idx, status in enumerate(unique):
        bg, text, border = _STATUS_COLOR_POOL[idx % len(_STATUS_COLOR_POOL)]
        palette[status] = {"bg": bg, "text": text, "border": border}
    return palette


def _default_chip_style() -> dict:
    return {"bg": "#1f2937", "text": "#d1d5db", "border": "#4b5563"}


def emotion_chart_color(emotion: str) -> str:
    return EMOTION_PALETTE.get(_emotion_key(emotion), _DEFAULT_EMOTION_STYLE)["chart"]


def emotion_color_map_for_series(series) -> dict:
    mapping = {}
    for value in series.dropna().unique():
        mapping[value] = emotion_chart_color(value)
    return mapping


def style_dashboard_bar_chart(
    fig,
    *,
    height: int = 400,
    horizontal: bool = True,
    show_legend: bool = False,
    category_count: int = 6,
    grouped_vertical: bool = False,
) -> None:
    """Medium bar thickness and larger typography for dashboard charts."""
    if horizontal:
        bar_width = 0.72
        bargap = 0.28
        bargroupgap = 0.0
        textposition = "outside"
        bar_label_size = 15
    elif grouped_vertical:
        bar_width = 0.26
        bargap = 0.3
        bargroupgap = 0.08
        textposition = "outside"
        bar_label_size = 14
    else:
        bar_width = 0.75
        bargap = 0.22
        bargroupgap = 0.0
        textposition = "inside"
        bar_label_size = 14

    chart_height = max(height, category_count * 54) if horizontal else height

    fig.update_traces(
        width=bar_width,
        textfont=dict(size=bar_label_size, color="#f3f4f6"),
        textposition=textposition,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1b1d22",
        plot_bgcolor="#1b1d22",
        font=dict(color="#e5e7eb", size=15),
        margin=dict(l=32, r=32, t=44 if grouped_vertical else 24, b=32),
        height=chart_height,
        showlegend=show_legend,
        bargap=bargap,
        bargroupgap=bargroupgap,
        legend=dict(
            font=dict(size=14, color="#e5e7eb"),
            bgcolor="rgba(27, 29, 34, 0.9)",
            bordercolor="#334155",
            borderwidth=1,
        ),
        xaxis=dict(
            title_font=dict(size=16, color="#d1d5db"),
            tickfont=dict(size=14, color="#cbd5e1"),
            gridcolor="#334155",
            linecolor="#475569",
            zerolinecolor="#475569",
        ),
        yaxis=dict(
            title_font=dict(size=16, color="#d1d5db"),
            tickfont=dict(size=14, color="#cbd5e1"),
            gridcolor="#334155",
            linecolor="#475569",
            zerolinecolor="#475569",
        ),
    )


def emotion_style(emotion: str) -> dict:
    style = EMOTION_PALETTE.get(_emotion_key(emotion), _DEFAULT_EMOTION_STYLE)
    return {"bg": style["bg"], "text": style["text"], "border": style["border"]}


def status_style(status: str) -> dict:
    key = str(status).strip().upper()
    return STATUS_PALETTE.get(key, _default_chip_style())


def table_card_html(title: str, subtitle: str, table_html: str) -> str:
    return (
        '<div style="background:#1b1d22;border:1px solid #2f3642;border-radius:12px;'
        'padding:12px 12px 10px 12px;margin-top:8px;">'
        f'<div style="font-size:15px;font-weight:700;color:#f3f4f6;">{title}</div>'
        f'<div style="font-size:11px;color:#9ca3af;margin:2px 0 10px 0;">{subtitle}</div>'
        f"{table_html}</div>"
    )


def _ticket_date_bounds(df: pd.DataFrame) -> tuple[date, date]:
    if df.empty:
        today = datetime.now().date()
        return today, today
    return (
        df["ticket_created_at"].min().date(),
        df["ticket_created_at"].max().date(),
    )


def filter_dataframe_by_period(
    df: pd.DataFrame, start_date: date, end_date: date
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    ticket_dates = pd.to_datetime(df["ticket_created_at"]).dt.date
    mask = (ticket_dates >= start_date) & (ticket_dates <= end_date)
    return df.loc[mask].copy()


def format_period_label(start_date: date, end_date: date) -> str:
    if start_date == end_date:
        return start_date.strftime("%b %d, %Y")
    return (
        f"{start_date.strftime('%b %d, %Y')} – "
        f"{end_date.strftime('%b %d, %Y')}"
    )


def resolve_period_dates(preset: str, data_min: date, data_max: date) -> tuple[date, date]:
    if preset == "All time":
        return data_min, data_max

    anchor_end = min(datetime.now().date(), data_max)
    days_map = {
        "Last 7 days": 6,
        "Last 30 days": 29,
        "Last 90 days": 89,
    }
    if preset in days_map:
        start = anchor_end - timedelta(days=days_map[preset])
        return max(start, data_min), anchor_end

    return data_min, data_max


def init_admin_period_session_state(data_min: date, data_max: date) -> None:
    if "time_range_preset" not in st.session_state:
        st.session_state["time_range_preset"] = "Last 7 days"
    if "custom_period_start" not in st.session_state:
        st.session_state["custom_period_start"] = data_min
    if "custom_period_end" not in st.session_state:
        st.session_state["custom_period_end"] = data_max


def admin_can_change_period(admin_password: str) -> bool:
    if not admin_password:
        return True
    return bool(st.session_state.get("admin_authenticated"))


def _session_state_date(value, fallback: date) -> date:
    if value is None:
        return fallback
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return fallback


def resolve_admin_period(
    data_min: date,
    data_max: date,
    admin_password: str,
) -> tuple[date, date, str]:
    """Read period bounds from session state (set by compact admin controls)."""
    init_admin_period_session_state(data_min, data_max)

    if not admin_can_change_period(admin_password):
        return (
            data_min,
            data_max,
            f"All time · {format_period_label(data_min, data_max)}",
        )

    preset = str(st.session_state.get("time_range_preset", "Last 7 days"))
    if preset == "Custom range":
        period_start = _session_state_date(
            st.session_state.get("custom_period_start"),
            data_min,
        )
        period_end = _session_state_date(
            st.session_state.get("custom_period_end"),
            data_max,
        )
    else:
        period_start, period_end = resolve_period_dates(preset, data_min, data_max)

    if period_start > period_end:
        period_start, period_end = period_end, period_start

    period_label = (
        f"{preset} · {format_period_label(period_start, period_end)}"
        if preset != "All time"
        else f"All time · {format_period_label(period_start, period_end)}"
    )
    return period_start, period_end, period_label


def render_dashboard_header_toolbar(
    *,
    total_tickets: int,
    status_summary: str,
    date_window: str,
    last_refreshed: str,
    data_min: date,
    data_max: date,
    calendar_max: date,
    admin_password: str,
    urgency_high: int,
    urgency_medium: int,
    urgency_low: int,
) -> None:
    """Dashboard title, urgency strip, and aligned toolbar."""
    render_html('<div class="dashboard-page-top-marker"></div>')

    header_left, header_right = st.columns([2.35, 1], gap="large")

    with header_left:
        render_html(
            f"""
            <div class="dashboard-header-wrap">
                <div class="dashboard-header-left">
                    <div class="dashboard-kicker">INTERNAL OPS · WORKFORCE INTELLIGENCE</div>
                    <div class="dashboard-title">Sentiment Intelligence Dashboard</div>
                    <div class="dashboard-subtitle">
                        AI-analyzed ticketing signals · {_html.escape(str(total_tickets))} tickets
                        ({_html.escape(status_summary)}) · {_html.escape(date_window)}
                    </div>
                </div>
            </div>
            """
        )
        render_urgency_metric_strip(urgency_high, urgency_medium, urgency_low)

    can_filter = admin_can_change_period(admin_password)

    with header_right:
        render_html(
            f'<div class="dashboard-refreshed">Refreshed: {_html.escape(last_refreshed)}</div>'
        )
        render_html('<div class="dashboard-toolbar-marker"></div>')

        range_col, refresh_col = st.columns(
            [1.15, 1],
            gap="small",
            vertical_alignment="bottom",
        )

        with range_col:
            if can_filter:
                st.selectbox(
                    "Time range",
                    [
                        "All time",
                        "Last 7 days",
                        "Last 30 days",
                        "Last 90 days",
                        "Custom range",
                    ],
                    key="time_range_preset",
                )
            else:
                st.selectbox(
                    "Time range",
                    ["All time"],
                    index=0,
                    disabled=True,
                    key="time_range_preset_locked",
                )

        with refresh_col:
            render_html('<div class="dashboard-toolbar-refresh-marker"></div>')
            if st.button(
                "Refresh Dashboard",
                key="dashboard_refresh",
                use_container_width=True,
            ):
                st.session_state["refresh_started_at"] = time.time()
                st.cache_data.clear()
                st.rerun()

        if admin_password and not st.session_state.get("admin_authenticated"):
            auth_cols = st.columns([1.4, 0.8], gap="small")
            with auth_cols[0]:
                entered = st.text_input(
                    "Admin password",
                    type="password",
                    key="admin_password",
                    placeholder="Password to unlock filters",
                )
            with auth_cols[1]:
                if st.button("Unlock", key="admin_unlock", use_container_width=True):
                    if entered == admin_password:
                        st.session_state["admin_authenticated"] = True
                        st.rerun()
                    else:
                        st.error("Invalid password.")
        elif admin_password:
            if st.button("Lock filters", key="admin_lock", use_container_width=True):
                st.session_state["admin_authenticated"] = False
                st.rerun()

        render_signed_in_user_controls()

        if not can_filter:
            st.caption("Enter admin password to change the time range.")

    if can_filter and st.session_state.get("time_range_preset") == "Custom range":
        date_cols = st.columns([1, 1, 2.35], gap="medium")
        with date_cols[0]:
            st.date_input(
                "Start date",
                min_value=data_min,
                max_value=calendar_max,
                format="DD/MM/YYYY",
                key="custom_period_start",
            )
        with date_cols[1]:
            st.date_input(
                "End date",
                min_value=data_min,
                max_value=calendar_max,
                format="DD/MM/YYYY",
                key="custom_period_end",
            )
        with date_cols[2]:
            st.caption(
                f"Data available: {format_period_label(data_min, data_max)}"
            )

    render_html(
        '<div class="kpi-section-label dashboard-fade-in">Key metrics</div>'
        '<div class="kpi-section-desc">Ticket counts and sentiment signals for the selected period</div>'
    )


def _pct(part: int, whole: int) -> float:
    if whole <= 0:
        return 0.0
    return round((part / whole) * 100, 1)


def build_executive_briefing(
    *,
    total_tickets: int,
    overall_sentiment: str,
    distressed_tickets: int,
    critical_tickets: int,
    repeat_complaints: int,
    open_tickets: int,
    closed_tickets: int,
    avg_closing_display: str,
    top_critical_area: str,
    dominant_emotion: str,
    max_urgency: float,
    emotion_counts: pd.DataFrame,
    support_area: pd.DataFrame,
    date_window: str,
    urgency_threshold: float,
) -> tuple[str, list[str]]:
    """Derive leadership summary and prioritized actions from dashboard metrics."""
    negative_pct = _pct(distressed_tickets, total_tickets)
    critical_pct = _pct(critical_tickets, total_tickets)
    repeat_pct = _pct(repeat_complaints, total_tickets)

    top_emotion = (
        str(emotion_counts.iloc[0]["Emotion"])
        if not emotion_counts.empty
        else "unknown"
    )
    top_emotion_share = (
        float(emotion_counts.iloc[0]["Percentage"])
        if not emotion_counts.empty
        else 0.0
    )
    top_support = (
        str(support_area.iloc[0]["Support Area"])
        if not support_area.empty
        else "multiple areas"
    )
    top_support_count = (
        int(support_area.iloc[0]["Tickets"])
        if not support_area.empty
        else 0
    )
    support_share = _pct(top_support_count, total_tickets)

    summary = (
        f"For {date_window}, {total_tickets} tickets were analyzed with "
        f"{overall_sentiment.lower()} as the dominant polarity. "
        f"{negative_pct}% carry negative sentiment ({distressed_tickets} tickets), "
        f"while {critical_pct}% exceed the urgency threshold "
        f"({critical_tickets} tickets, max score {max_urgency}). "
        f"{top_emotion.title()} is the leading emotion signal ({top_emotion_share}% of volume), "
        f"and {top_support} accounts for {support_share}% of tickets "
        f"({top_support_count} in period). "
        f"The queue shows {open_tickets} open and {closed_tickets} closed tickets; "
        f"average resolution time is {avg_closing_display}."
    )
    if critical_tickets > 0:
        summary += (
            f" Highest-risk work clusters in {top_critical_area} with "
            f"{dominant_emotion.lower()} as the prevailing critical-ticket emotion."
        )

    actions: list[str] = []

    if critical_tickets > 0:
        actions.append(
            f"Hold a same-day leadership review on {critical_tickets} critical tickets "
            f"(urgency > {urgency_threshold}) in {top_critical_area}; assign an executive "
            f"owner and 4-hour response SLA for each ticket until backlog clears."
        )

    if distressed_tickets > 0:
        actions.append(
            f"Launch a negative-sentiment recovery sprint for {distressed_tickets} tickets "
            f"({negative_pct}% of volume): require empathetic first-response templates, "
            f"supervisor sign-off before closure, and daily sentiment re-check until polarity improves."
        )

    if repeat_complaints > 0:
        actions.append(
            f"Audit {repeat_complaints} repeat complaints ({repeat_pct}% of volume) for "
            f"root cause in {top_support}; publish a fix-or-escalation playbook and track "
            f"repeat rate weekly until it drops below 5%."
        )

    if open_tickets > 0 and (closed_tickets == 0 or open_tickets >= closed_tickets):
        actions.append(
            f"Rebalance capacity against {open_tickets} open tickets: add temporary "
            f"routing to {top_support}, cap new intake during peak hours, and report "
            f"open-to-closed ratio daily until backlog trends down."
        )

    if top_emotion_share >= 25 and str(top_emotion).lower() in {
        "anxious",
        "frustrated",
        "angry",
        "disappointed",
    }:
        actions.append(
            f"Address the {top_emotion.lower()} emotion cluster ({top_emotion_share}% of tickets) "
            f"with proactive status updates and plain-language ETA messaging on "
            f"{top_support} workflows before agents reply."
        )

    if avg_closing_display not in ("N/A", "—") and open_tickets > 0:
        actions.append(
            f"Target faster closure (current average {avg_closing_display}): set team-level "
            f"targets for first-response and resolution times, and escalate any ticket open "
            f">48h with negative or critical sentiment."
        )

    if not actions:
        actions.append(
            "Maintain weekly sentiment reviews with support leads; keep response playbooks "
            "and escalation paths current as volume grows."
        )

    return summary, actions[:5]


def render_executive_briefing_section(summary: str, actions: list[str]) -> None:
    """Executive briefing block at the bottom of the dashboard."""
    if actions:
        action_cards = "".join(
            f'<div class="exec-action-card">'
            f'<div class="exec-action-index">{idx}</div>'
            f'<div class="exec-action-text">{_html.escape(text)}</div>'
            f"</div>"
            for idx, text in enumerate(actions, start=1)
        )
    else:
        action_cards = (
            '<div class="exec-action-empty">No priority actions for this period.</div>'
        )

    render_html(
        f"""
        <div class="panel-title dashboard-fade-in">Executive briefing</div>
        <div class="panel-subtitle">
            Leadership summary and recommended actions from current dashboard signals
        </div>
        <div class="exec-briefing-grid">
            <div class="exec-briefing-panel">
                <div class="exec-briefing-label">Period summary</div>
                <div class="exec-briefing-body">{_html.escape(summary)}</div>
                <div class="exec-briefing-meta">Generated from live ticket sentiment data</div>
            </div>
            <div class="exec-actions-panel">
                <div class="exec-briefing-label">Priority actions for leadership</div>
                {action_cards}
            </div>
        </div>
        """
    )


# ============================================================
# LOAD ENV
# ============================================================

DB_HOST = os.getenv("DB_HOST", "")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_USER = os.getenv("DB_USER", "")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "")

DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{quote_plus(DB_PASSWORD)}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ============================================================
# DATABASE ENGINE
# ============================================================

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=3600
)


def format_status_summary(status_counts: pd.Series) -> str:
    if status_counts.empty:
        return "no status data"
    return " · ".join(
        f"{int(count)} {str(label).lower()}"
        for label, count in status_counts.items()
    )


# ============================================================
# CUSTOM CSS
# ============================================================


def inject_dashboard_css() -> None:
    """Load app.css from the same folder as app.py; bust browser cache on file changes."""
    css_path = _APP_DIR / "app.css"
    build_id = dashboard_build_id()
    try:
        css = css_path.read_text(encoding="utf-8")
        css_version = int(css_path.stat().st_mtime)
    except OSError:
        logger.warning("app.css not found at %s; dashboard styles skipped.", css_path)
        st.error(
            f"Dashboard CSS missing at `{css_path}`. "
            "Run Streamlit from the project folder: "
            "`./venv/bin/streamlit run app.py`"
        )
        return
    st.markdown(
        f'<style id="dashboard-css-{build_id}-{css_version}">\n{css}\n</style>',
        unsafe_allow_html=True,
    )


if "dashboard_boot_logged" not in st.session_state:
    st.session_state["dashboard_boot_logged"] = True
    logger.info(
        "Dashboard boot build=%s app_dir=%s",
        dashboard_build_id(),
        _APP_DIR,
    )

inject_dashboard_css()
require_google_login()

# ============================================================
# LOAD DATA
# ============================================================

# Columns referenced by the dashboard that may not exist on older schemas.
_OPTIONAL_TICKET_COLUMNS = {
    "ticket_status": "UPPER(TRIM(ticket_status)) AS ticket_status",
    "ticket_closing_time_hrs": "ticket_closing_time_hrs",
    "ticket_submitter_email": "ticket_submitter_email AS submitter_email",
}


def _ticket_link_select_expr(available_columns: frozenset[str]) -> str | None:
    if "ticket_link" in available_columns:
        return "ticket_link"
    if "ticket_links" in available_columns:
        return "ticket_links AS ticket_link"
    return None


@st.cache_data(ttl=300, show_spinner=False)
def _ticket_sentiments_column_names() -> frozenset[str]:
    """Return lowercase column names present on ticket_sentiments."""
    schema_query = """
    SELECT LOWER(COLUMN_NAME) AS column_name
    FROM information_schema.COLUMNS
    WHERE TABLE_SCHEMA = DATABASE()
      AND TABLE_NAME = 'ticket_sentiments'
    """
    rows = pd.read_sql(schema_query, engine)
    return frozenset(rows["column_name"].tolist())


def _build_ticket_sentiments_query(available_columns: frozenset[str]) -> str:
    base_select = """
        id,
        ticket_number,
        subject,
        help_topic,
        first_message,
        ticket_created_at,
        primary_emotion,
        sentiment_polarity,
        sentiment_score,
        intensity_level,
        frustration_score,
        anger_score,
        appreciation_score,
        anxiety_score,
        urgency_score,
        confusion_score,
        tone,
        language_intensity,
        contains_profanity,
        is_repeat_complaint
    """
    optional_parts = [
        expr
        for column, expr in _OPTIONAL_TICKET_COLUMNS.items()
        if column in available_columns
    ]
    link_expr = _ticket_link_select_expr(available_columns)
    if link_expr:
        optional_parts.append(link_expr)
    select_clause = base_select
    if optional_parts:
        select_clause = f"{base_select},\n        " + ",\n        ".join(optional_parts)

    return f"""
    SELECT
        {select_clause}
    FROM ticket_sentiments
    WHERE sentiment_polarity IS NOT NULL
    AND processing_failed = 0
    """


@st.cache_data(ttl=30, show_spinner=False)
def load_data():
    available_columns = _ticket_sentiments_column_names()
    query = _build_ticket_sentiments_query(available_columns)
    df = pd.read_sql(query, engine)

    if not df.empty:
        df["ticket_created_at"] = pd.to_datetime(df["ticket_created_at"])
        df["sentiment_polarity"] = (
            df["sentiment_polarity"].astype(str).str.strip().str.lower()
        )
        df["primary_emotion"] = df["primary_emotion"].astype(str).str.strip()

    if "ticket_link" not in df.columns:
        df["ticket_link"] = ""
    else:
        df["ticket_link"] = df["ticket_link"].astype(str)

    if "ticket_status" not in df.columns:
        df["ticket_status"] = pd.NA
    else:
        df["ticket_status"] = df["ticket_status"].astype(str).str.strip().str.upper()

    if "ticket_closing_time_hrs" not in df.columns:
        df["ticket_closing_time_hrs"] = pd.NA
    else:
        df["ticket_closing_time_hrs"] = pd.to_numeric(
            df["ticket_closing_time_hrs"], errors="coerce"
        )

    if "submitter_email" not in df.columns:
        df["submitter_email"] = ""
    else:
        df["submitter_email"] = df["submitter_email"].astype(str).str.strip()

    return df

# ============================================================
# LOAD DATAFRAME
# ============================================================

df_raw = load_data()

if df_raw.empty:
    st.warning("No sentiment data available.")
    st.stop()

data_min, data_max = _ticket_date_bounds(df_raw)
calendar_max = max(data_max, datetime.now().date())
admin_password = os.getenv("DASHBOARD_ADMIN_PASSWORD", "").strip()

period_start, period_end, period_label = resolve_admin_period(
    data_min, data_max, admin_password
)

if "refresh_started_at" in st.session_state:
    elapsed = int(time.time() - st.session_state["refresh_started_at"])
    if elapsed < 12:
        st.markdown(
            f"""
            <div style="
                background:#111827;
                border:1px solid #334155;
                color:#cbd5e1;
                padding:8px 12px;
                border-radius:10px;
                margin:8px 0 12px 0;
                font-size:12px;
                font-weight:600;
            ">
                Refreshing dashboard insights... {elapsed}s
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        del st.session_state["refresh_started_at"]

df = filter_dataframe_by_period(df_raw, period_start, period_end)

if df.empty:
    st.warning(
        f"No tickets found for the selected period "
        f"({format_period_label(period_start, period_end)})."
    )
    st.stop()

date_window = period_label

refresh_status_palette(df)

# ============================================================
# KPI CALCULATIONS (all values derived from ticket_sentiments rows)
# ============================================================

total_tickets = int(df["id"].nunique())

if df["sentiment_polarity"].notna().any():
    overall_sentiment = (
        str(df["sentiment_polarity"].mode().iloc[0]).strip().title()
    )
else:
    overall_sentiment = "N/A"

distressed_tickets = int(
    df[df["sentiment_polarity"] == "negative"]["id"].nunique()
)

critical_tickets = int(
    df[df["urgency_score"] > URGENCY_RISK_THRESHOLD]["id"].nunique()
)

repeat_complaints = int(df[df["is_repeat_complaint"] == 1]["id"].nunique())

status_counts = (
    df["ticket_status"]
    .replace("", pd.NA)
    .dropna()
    .astype(str)
    .str.upper()
    .value_counts()
)
status_summary = format_status_summary(status_counts)
open_tickets = int(status_counts.get("OPEN", 0))
closed_tickets = int(status_counts.get("CLOSED", 0))

closed_with_time = df[
    df["ticket_closing_time_hrs"].notna()
    & (df["ticket_closing_time_hrs"] > 0)
]
if not closed_with_time.empty:
    avg_closing_hrs = float(closed_with_time["ticket_closing_time_hrs"].mean())
    avg_closing_display = format_closing_time(avg_closing_hrs, "CLOSED")
else:
    avg_closing_display = "N/A"

# ============================================================
# HIGH RISK DATA
# ============================================================

high_risk_df = prepare_ticket_display_df(
    df[df["urgency_score"] > URGENCY_RISK_THRESHOLD]
)

top_critical_area = (
    str(high_risk_df["help_topic"].mode().iloc[0])
    if not high_risk_df["help_topic"].mode().empty
    else "N/A"
)

dominant_emotion = (
    str(high_risk_df["primary_emotion"].mode().iloc[0])
    if not high_risk_df["primary_emotion"].mode().empty
    else "N/A"
)

max_urgency = (
    round(high_risk_df["urgency_score"].max(), 2)
    if not high_risk_df.empty
    else 0
)

# ============================================================
# EMOTION DISTRIBUTION
# ============================================================

emotion_counts = (
    df["primary_emotion"]
    .replace("", pd.NA)
    .dropna()
    .value_counts()
    .reset_index()
)

emotion_counts.columns = [
    "Emotion",
    "Tickets"
]

emotion_counts["Percentage"] = round(
    (
        emotion_counts["Tickets"]
        / total_tickets
    ) * 100,
    1
)

# ============================================================
# SUPPORT AREA DISTRIBUTION
# ============================================================

support_area = (
    df["help_topic"]
    .replace("", pd.NA)
    .dropna()
    .value_counts()
    .reset_index()
)

support_area.columns = [
    "Support Area",
    "Tickets"
]

if "refresh_started_at" in st.session_state:
    del st.session_state["refresh_started_at"]

last_refreshed = datetime.now().strftime("%b %d, %Y · %H:%M")

# ============================================================
# HEADER + TOOLBAR
# ============================================================

urgency_high, urgency_medium, urgency_low = compute_urgency_tier_counts(df)

render_dashboard_header_toolbar(
    total_tickets=total_tickets,
    status_summary=status_summary,
    date_window=date_window,
    last_refreshed=last_refreshed,
    data_min=data_min,
    data_max=data_max,
    calendar_max=calendar_max,
    admin_password=admin_password,
    urgency_high=urgency_high,
    urgency_medium=urgency_medium,
    urgency_low=urgency_low,
)

# ============================================================
# KPI CARDS
# ============================================================

primary_kpis = [
    ("Total tickets", total_tickets, "Ticket count in selected period", "#1b1d22"),
    ("Overall sentiment", overall_sentiment, "Dominant polarity across tickets", "#1b1d22"),
    (
        "Negative sentiment",
        distressed_tickets,
        "Tickets with negative polarity",
        "#5a4715",
    ),
    (
        "Critical risk tickets",
        critical_tickets,
        f"Tickets with urgency score > {URGENCY_RISK_THRESHOLD}",
        "#6c252b",
    ),
    (
        "Repeat complaints",
        repeat_complaints,
        "Tickets flagged as repeat complaints",
        "#3b2f4a",
    ),
]

status_row = [
    ("Closed tickets", closed_tickets, "Ticket count · closed", "#052e24"),
    ("Open tickets", open_tickets, "Ticket count · open", "#422006"),
    (
        "Avg closing time",
        avg_closing_display,
        "Tickets with recorded closing hours",
        "#1b1d22",
    ),
]
render_kpi_metrics_section(primary_kpis, status_row)

# ============================================================
# EXECUTIVE INTELLIGENCE GRID
# ============================================================

left, right = st.columns(2)

# ============================================================
# EMOTION BREAKDOWN
# ============================================================

with left:
    st.markdown(
        '<div class="panel-title dashboard-fade-in">Emotion breakdown</div>'
        '<div class="panel-subtitle">Number of tickets per emotion (selected period)</div>',
        unsafe_allow_html=True,
    )

    emotion_colors = emotion_color_map_for_series(emotion_counts["Emotion"])

    fig_emotions = px.bar(
        emotion_counts,
        x="Percentage",
        y="Emotion",
        orientation="h",
        text="Tickets",
        color="Emotion",
        color_discrete_map=emotion_colors,
    )

    style_dashboard_bar_chart(
        fig_emotions,
        height=440,
        horizontal=True,
        category_count=len(emotion_counts),
    )
    fig_emotions.update_layout(
        yaxis=dict(categoryorder="total ascending"),
    )

    st.plotly_chart(fig_emotions, width="stretch")

# ============================================================
# SUPPORT AREA DISTRIBUTION
# ============================================================

with right:
    st.markdown(
        '<div class="panel-title dashboard-fade-in">Volume by support area</div>'
        '<div class="panel-subtitle">Number of tickets per support area</div>',
        unsafe_allow_html=True,
    )

    fig_support = px.bar(
        support_area,
        x="Tickets",
        y="Support Area",
        orientation="h",
        color="Tickets"
    )

    style_dashboard_bar_chart(
        fig_support,
        height=440,
        horizontal=True,
        category_count=len(support_area),
    )
    fig_support.update_layout(
        yaxis=dict(categoryorder="total ascending"),
    )

    st.plotly_chart(fig_support, width="stretch")

# ============================================================
# ORGANIZATIONAL HEALTH TREND
# ============================================================

with st.container(key=f"org_health_{ORG_HEALTH_UI_REVISION}"):
    render_monthly_trend_section(df)

# ============================================================
# OPERATIONAL TICKET INTELLIGENCE
# ============================================================

render_operational_ticket_intelligence_section(df)

# ============================================================
# EXECUTIVE BRIEFING
# ============================================================

briefing_summary, briefing_actions = build_executive_briefing(
    total_tickets=total_tickets,
    overall_sentiment=overall_sentiment,
    distressed_tickets=distressed_tickets,
    critical_tickets=critical_tickets,
    repeat_complaints=repeat_complaints,
    open_tickets=open_tickets,
    closed_tickets=closed_tickets,
    avg_closing_display=avg_closing_display,
    top_critical_area=top_critical_area,
    dominant_emotion=dominant_emotion,
    max_urgency=max_urgency,
    emotion_counts=emotion_counts,
    support_area=support_area,
    date_window=date_window,
    urgency_threshold=URGENCY_RISK_THRESHOLD,
)
render_executive_briefing_section(briefing_summary, briefing_actions)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    f"""
    <p style='color:#6b7280;font-size:12px;'>
    Last refreshed:
    {last_refreshed}
    </p>
    """,
    unsafe_allow_html=True
)

