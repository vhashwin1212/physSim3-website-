"""Shared UI helpers, restrained dark/light design tokens, and matplotlib styling for PhysSim."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------------------------
# Theme & Color System (Restrained single-accent engineering palette)
# ---------------------------------------------------------------------------
DARK_PALETTE = {
    "mode": "dark",
    "bg": "#0E1117",
    "surface": "#161B26",
    "surface_alt": "#1C2333",
    "border": "#263042",
    "text": "#E6EDF3",
    "muted": "#94A3B8",
    "dim": "#64748B",
    "primary": "#4C8BF5",
    "primary_soft": "rgba(76, 139, 245, 0.14)",
    "accent_warm": "#F59E0B",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "grid": "#263042",
    "exact": "#94A3B8",
    "approx": "#4C8BF5",
    "highlight": "#F59E0B",
}

LIGHT_PALETTE = {
    "mode": "light",
    "bg": "#FFFFFF",
    "surface": "#FFFFFF",
    "surface_alt": "#F1F5F9",
    "border": "#E2E8F0",
    "text": "#1E293B",
    "muted": "#475569",
    "dim": "#64748B",
    "primary": "#2563EB",
    "primary_soft": "rgba(37, 99, 235, 0.08)",
    "accent_warm": "#D97706",
    "success": "#16A34A",
    "warning": "#EA580C",
    "grid": "#E2E8F0",
    "exact": "#475569",
    "approx": "#2563EB",
    "highlight": "#D97706",
}

# Backward-compatible constants exported for existing simulation pages
C_HEAD = "#E6EDF3"
C_PANEL = "#161B26"

# Subtle, low-saturation badge definitions replacing emoji categories:
# level -> (dot_or_icon, accent_hex, bg_rgba, text_hex, border_rgba)
LEVELS = {
    "Input": ("#94A3B8", "rgba(148, 163, 184, 0.12)", "#CBD5E1", "rgba(148, 163, 184, 0.28)"),
    "Essential": ("#4C8BF5", "rgba(76, 139, 245, 0.16)", "#93C5FD", "rgba(76, 139, 245, 0.35)"),
    "Important": ("#F59E0B", "rgba(245, 158, 11, 0.14)", "#FCD34D", "rgba(245, 158, 11, 0.32)"),
    "Core": ("#4C8BF5", "rgba(76, 139, 245, 0.12)", "#93C5FD", "rgba(76, 139, 245, 0.28)"),
    "Supporting": ("#9CA3AF", "rgba(156, 163, 175, 0.12)", "#D1D5DB", "rgba(156, 163, 175, 0.25)"),
    "Advanced": ("#A855F7", "rgba(168, 85, 247, 0.14)", "#D8B4FE", "rgba(168, 85, 247, 0.30)"),
    "Optional": ("#64748B", "rgba(100, 116, 139, 0.10)", "#94A3B8", "rgba(100, 116, 139, 0.22)"),
}

# Light-mode badges: the saturated palette of the original design
# (red / orange / blue / green / purple), tuned for white surfaces
LEVELS_LIGHT = {
    "Input": ("#CA8A04", "rgba(202, 138, 4, 0.10)", "#92620A", "rgba(202, 138, 4, 0.30)"),
    "Essential": ("#DC2626", "rgba(220, 38, 38, 0.10)", "#B91C1C", "rgba(220, 38, 38, 0.30)"),
    "Important": ("#EA580C", "rgba(234, 88, 12, 0.10)", "#C2410C", "rgba(234, 88, 12, 0.30)"),
    "Core": ("#2563EB", "rgba(37, 99, 235, 0.10)", "#1D4ED8", "rgba(37, 99, 235, 0.28)"),
    "Supporting": ("#16A34A", "rgba(22, 163, 74, 0.10)", "#15803D", "rgba(22, 163, 74, 0.28)"),
    "Advanced": ("#7C3AED", "rgba(124, 58, 237, 0.10)", "#6D28D9", "rgba(124, 58, 237, 0.26)"),
    "Optional": ("#64748B", "rgba(100, 116, 139, 0.10)", "#475569", "rgba(100, 116, 139, 0.24)"),
}


# One shared widget key for the dark/light toggle across every page.
# Because the key is identical everywhere, the toggle keeps its state when the
# user navigates between pages, and there is a single source of truth.
THEME_WIDGET_KEY = "ps_theme_widget"


def get_theme() -> str:
    """Return active theme ('dark' or 'light').

    The shared toggle widget's session-state entry is authoritative: Streamlit
    writes the clicked value into session state BEFORE the script reruns, so
    pages that read the palette near the top of the file still observe the
    freshly selected mode on the very same rerun (no one-click lag).
    """
    v = st.session_state.get(THEME_WIDGET_KEY)
    if isinstance(v, bool):
        return "dark" if v else "light"
    return st.session_state.get("physsim_theme", "dark")


def get_palette() -> dict[str, str]:
    """Return the active color palette dictionary."""
    return DARK_PALETTE if get_theme() == "dark" else LIGHT_PALETTE


def theme_toggle(key: str = "physsim_theme_toggle") -> str:
    """Render a compact dark/light theme toggle and return the active mode.

    The `key` parameter is kept for call-site compatibility but ignored: the
    widget always uses the shared THEME_WIDGET_KEY so every page stays in sync.
    """
    is_dark = st.toggle(
        "Dark mode",
        value=(get_theme() == "dark"),
        key=THEME_WIDGET_KEY,
        help="Switch chart and card surfaces between dark and light palettes.",
    )
    mode = "dark" if is_dark else "light"
    st.session_state["physsim_theme"] = mode
    return mode


def badge_html(label: str, level: str = "Input") -> str:
    """Return a subtle, low-saturation pill badge HTML string."""
    table = LEVELS if get_theme() == "dark" else LEVELS_LIGHT
    accent, bg, text, border = table.get(level, table["Input"])
    return (
        f"<span class='ps-badge' style='background:{bg};color:{text};"
        f"border:1px solid {border};'>"
        f"<span class='ps-dot' style='background:{accent};'></span>{label}</span>"
    )


def _build_css(p: dict[str, str]) -> str:
    light_overrides = ""
    if p["mode"] == "light":
        light_overrides = """
        /* ===== PhysSim light theme (classic engineering look) ============ */
        .stApp {
            background-color: #FFFFFF;
            color: #1E293B;
        }
        /* ---- Sidebar: white with strong dark text ---- */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] * { color: #1E293B !important; }
        [data-testid="stSidebar"] [aria-current="page"],
        [data-testid="stSidebar"] .stPageLink-active {
            background-color: #EFF6FF !important;
            border: 1px solid #BFDBFE !important;
        }
        [data-testid="stSidebar"] [aria-current="page"] *,
        [data-testid="stSidebar"] .stPageLink-active * { color: #1D4ED8 !important; }
        /* ---- Expander headers: white bars with slate text ---- */
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] > div:first-child {
            background-color: #FFFFFF !important;
            border-color: #E2E8F0 !important;
        }
        [data-testid="stExpander"] summary * { color: #1E293B !important; }
        [data-testid="stExpander"] details > div { background-color: transparent; }
        /* ---- Inputs: white fields, slate borders ---- */
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        [data-testid="stNumberInputContainer"],
        [data-testid="stTextInputContainer"],
        [data-testid="stNumberInput"] > div,
        [data-testid="stTextArea"] textarea {
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
        }
        [data-baseweb="input"] input,
        [data-baseweb="base-input"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stWidgetLabel"] p {
            color: #1E293B !important;
        }
        [data-testid="stNumberInput"] button {
            color: #475569 !important;
            background-color: transparent !important;
        }
        /* ---- Segmented control / radio filter ---- */
        [data-baseweb="segmented-control"] {
            background-color: #F1F5F9 !important;
            border-color: #E2E8F0 !important;
        }
        [data-baseweb="segmented-control"] * { color: #334155 !important; }
        [data-testid="stRadio"] label p { color: #1E293B !important; }
        [data-testid="stRadio"] label:has(input:not(:checked)) > div > div:first-child {
            background-color: transparent !important;
            border-color: #94A3B8 !important;
        }
        [data-testid="stRadio"] label:has(input:checked) > div > div:first-child {
            background-color: transparent !important;
            border-color: #2563EB !important;
        }
        [data-testid="stRadio"] label:has(input:checked) > div > div:first-child > div {
            background-color: #2563EB !important;
        }
        [data-testid="stRadio"] [role="radiogroup"] {
            gap: 1.2rem;
        }
        /* ---- Buttons: white secondary, blue primary ---- */
        .stButton > button, .stForm > div > button, .stDownloadButton > button {
            color: #1E293B;
            border-color: #CBD5E1;
            background-color: #FFFFFF;
        }
        .stButton > button[kind="primary"], .stForm > div > button[kind="primary"] {
            color: #FFFFFF;
            background-color: #2563EB;
            border-color: #2563EB;
        }
        /* ---- Markdown body, captions ---- */
        [data-testid="stMarkdownContainer"] p { color: #334155; }
        .stCaption, [data-testid="stCaptionContainer"] { color: #475569; }
        /* ---- Toggle widget ---- */
        [data-baseweb="checkbox"] { background-color: transparent !important; }
        /* ---- Cards get the classic soft shadow ---- */
        .res-card, .sec-head, [data-testid="stExpander"] {
            box-shadow: 0 1px 6px rgba(15, 23, 42, 0.06);
        }
        /* ---- Signature: dark-slate table header with white text ---- */
        .res-table th {
            background: #1E293B !important;
            color: #FFFFFF !important;
        }
        .res-table tr.key td {
            background: #EFF6FF !important;
            color: #1E40AF !important;
        }
        """
    return f"""
    <style>
    {light_overrides}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }}
    /* Subtle category & metadata badges */
    .ps-badge {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        border-radius: 999px;
        padding: 2px 9px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        vertical-align: middle;
        line-height: 1.4;
    }}
    .ps-dot {{
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }}
    /* Page header */
    .ps-page-head {{
        margin-bottom: 1.1rem;
    }}
    .ps-page-title {{
        font-size: 1.85rem;
        font-weight: 700;
        color: {p['text']};
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }}
    .ps-page-sub {{
        font-size: 0.98rem;
        color: {p['muted']};
        margin: 0;
        line-height: 1.45;
    }}
    /* Section headers (for backward-compatible section() calls) */
    .sec-head {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 8px;
        padding: 8px 12px;
        margin: 10px 0 4px 0;
    }}
    .sec-title {{
        font-weight: 600;
        font-size: 0.98rem;
        color: {p['text']};
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }}
    .sec-brief {{
        font-size: 0.87rem;
        color: {p['muted']};
        margin-top: 3px;
        line-height: 1.4;
    }}
    /* Data tables */
    .res-card {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 10px;
        padding: 12px 14px;
        overflow-x: auto;
        margin-bottom: 0.75rem;
    }}
    .res-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.94rem;
    }}
    .res-table th {{
        background: {p['surface_alt']};
        color: {p['text']};
        padding: 9px 12px;
        text-align: left;
        font-size: 0.86rem;
        font-weight: 600;
        border-bottom: 1px solid {p['border']};
        white-space: nowrap;
    }}
    .res-table th.num {{
        text-align: right;
    }}
    .res-table td {{
        padding: 8px 12px;
        border-bottom: 1px solid {p['border']};
        color: {p['text']};
    }}
    .res-table td.num {{
        text-align: right;
        font-variant-numeric: tabular-nums;
        font-weight: 500;
    }}
    .res-table tr.key td {{
        background: {p['primary_soft']};
        font-weight: 700;
        color: {p['primary']};
    }}
    .check-pass {{
        color: {p['success']};
        font-weight: 700;
    }}
    .check-warn {{
        color: {p['warning']};
        font-weight: 700;
    }}
    div[data-testid="stExpander"] {{
        margin-top: 2px;
    }}
    /* Footer */
    .ps-footer {{
        margin-top: 2.5rem;
        padding-top: 1.1rem;
        border-top: 1px solid {p['border']};
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        font-size: 0.84rem;
        color: {p['muted']};
    }}
    .ps-footer a {{
        color: {p['primary']};
        text-decoration: none;
    }}
    .ps-footer a:hover {{
        text-decoration: underline;
    }}
    @media (max-width: 640px) {{
        .res-table {{ font-size: 0.86rem; }}
        .res-table td, .res-table th {{ padding: 7px 8px; }}
        .ps-page-title {{ font-size: 1.5rem; }}
    }}
    </style>
    """


def apply_css(extra: str = "") -> None:
    """Inject the PhysSim design-system CSS plus any page-specific CSS."""
    p = get_palette()
    st.markdown(_build_css(p) + extra, unsafe_allow_html=True)


def page_header(
    title: str,
    purpose: str,
    topic: str | None = None,
    difficulty: str | None = None,
) -> None:
    """Render a clean, consistent page header with title, one-line purpose, and tags."""
    tags = ""
    if topic:
        tags += badge_html(topic, "Core") + " "
    if difficulty:
        level_map = {
            "Beginner": "Supporting",
            "Intermediate": "Important",
            "Advanced": "Advanced",
        }
        tags += badge_html(difficulty, level_map.get(difficulty, "Input"))
    tag_block = f"<div style='margin-bottom:0.45rem;'>{tags}</div>" if tags else ""
    st.markdown(
        f"<div class='ps-page-head'>{tag_block}"
        f"<h1 class='ps-page-title'>{title}</h1>"
        f"<p class='ps-page-sub'>{purpose}</p></div>",
        unsafe_allow_html=True,
    )


def section(title: str, level: str, desc: str, expanded: bool = False):
    """Render a clean section header with a subtle badge and return an expander."""
    table = LEVELS if get_theme() == "dark" else LEVELS_LIGHT
    accent, _, _, _ = table.get(level, table["Input"])
    badge = badge_html(level, level)
    st.markdown(
        f"<div class='sec-head' style='border-left:3px solid {accent};'>"
        f"<div class='sec-title'><span>{title}</span>{badge}</div>"
        f"<div class='sec-brief'>{desc}</div></div>",
        unsafe_allow_html=True,
    )
    return st.expander(f"Open: {title}", expanded=expanded)


def results_table(headers, rows) -> str:
    """Return a styled HTML table wrapped in a .res-card container."""
    ths = "".join(
        ("<th class='num'>" if i > 0 else "<th>") + f"{h}</th>"
        for i, h in enumerate(headers)
    )
    trs = []
    for label, cells, is_key in rows:
        cls = " class='key'" if is_key else ""
        tds = f"<td>{label}</td>" + "".join(f"<td class='num'>{c}</td>" for c in cells)
        trs.append(f"<tr{cls}>{tds}</tr>")
    return (
        "<div class='res-card'><table class='res-table'>"
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></div>"
    )


def style_ax(ax, xlabel: str, ylabel: str, title: str | None = None, title_size: float = 12.5) -> None:
    """Apply consistent dark/light theme styling, gridlines, and typography to an axis."""
    p = get_palette()
    fig = ax.get_figure()
    if fig is not None:
        fig.patch.set_facecolor(p["bg"])
    ax.set_facecolor(p["surface"])
    ax.set_xlabel(xlabel, fontsize=11, color=p["muted"], labelpad=6)
    ax.set_ylabel(ylabel, fontsize=11, color=p["muted"], labelpad=6)
    if title:
        ax.set_title(title, fontsize=title_size, fontweight="bold", color=p["text"], pad=10, loc="left")
    ax.tick_params(colors=p["muted"], labelsize=10)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color(p["border"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color=p["grid"], alpha=0.85)
    ax.set_axisbelow(True)


def show(fig) -> None:
    """Render a matplotlib figure responsively and close it cleanly."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def off_msg(name: str) -> None:
    """Display an informative note when a plot is hidden in settings."""
    st.info(f"'{name}' is turned off in Plot settings. Enable it there to view this chart.")


def fmt(v, nd: int = 3) -> str:
    """Format a finite float cleanly or return an em-dash."""
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def check_mark(ok: bool) -> str:
    """Return a themed PASS / REVIEW HTML span."""
    return "<span class='check-pass'>PASS</span>" if ok else "<span class='check-warn'>REVIEW</span>"


def trap(y, x) -> float:
    """NumPy-version-independent trapezoidal integral."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def synced_input(label, key, lo, hi, default, step, fmt_str, help_text) -> float:
    """Render paired number_input and slider synchronized via session_state."""
    num_key = f"{key}_num"
    sl_key = f"{key}_sl"
    if num_key not in st.session_state:
        st.session_state[num_key] = default
    if sl_key not in st.session_state:
        st.session_state[sl_key] = default

    def from_num():
        st.session_state[sl_key] = st.session_state[num_key]

    def from_sl():
        st.session_state[num_key] = st.session_state[sl_key]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.number_input(
            label,
            min_value=lo,
            max_value=hi,
            step=step,
            format=fmt_str,
            key=num_key,
            on_change=from_num,
            help=help_text,
        )
    with c2:
        st.slider(
            label,
            min_value=lo,
            max_value=hi,
            step=step,
            key=sl_key,
            on_change=from_sl,
            label_visibility="collapsed",
        )
    return float(st.session_state[num_key])


def render_footer(last_updated: str = "December 2026") -> None:
    """Render a restrained, credible PhysSim footer with IIT Bombay & GitHub links."""
    st.markdown(
        '<div class="ps-footer">'
        '<div><strong>PhysSim</strong> &middot; Interactive Physics Simulations &middot; IIT Bombay</div>'
        '<div><a href="https://github.com/vhashwin1212/projectile-sim" target="_blank" rel="noopener">GitHub Repository</a>'
        f' &middot; <span>Last updated: {last_updated}</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def badge_legend() -> None:
    """Render a compact horizontal legend of the colour-coded section levels."""
    levels = ["Input", "Essential", "Important", "Core", "Supporting", "Advanced", "Optional"]
    chips = " ".join(badge_html(lv, lv) for lv in levels)
    st.markdown(
        f"<div style='display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0.25rem 0 0.75rem 0;'>"
        f"<span style='font-size:0.84rem;opacity:0.75;margin-right:4px;'>Section guide:</span>{chips}</div>",
        unsafe_allow_html=True,
    )


def style_legend(ax, **kwargs):
    """Apply theme-aware legend styling."""
    p = get_palette()
    defaults = dict(
        frameon=True,
        facecolor=p["surface_alt"],
        edgecolor=p["border"],
        labelcolor=p["text"],
    )
    defaults.update(kwargs)
    return ax.legend(**defaults)
