"""Shared UI helpers, restrained dark/light design tokens, and matplotlib styling for PhysSim."""

from __future__ import annotations

import io
import re
from urllib.parse import urlencode

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------------------------
# Theme & Color System (Restrained single-accent engineering palette)
# ---------------------------------------------------------------------------
DARK_PALETTE = {
    "mode": "dark",
    "bg": "#0B1120",
    "surface": "#111827",
    "surface_alt": "#0F172A",
    "border": "#1E293B",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "dim": "#64748B",
    "primary": "#38BDF8",
    "primary_soft": "rgba(56, 189, 248, 0.14)",
    "accent_warm": "#F59E0B",
    "success": "#10B981",
    "warning": "#F59E0B",
    "grid": "#1E293B",
    "exact": "#94A3B8",
    "approx": "#38BDF8",
    "highlight": "#F59E0B",
}

LIGHT_PALETTE = {
    "mode": "light",
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "surface_alt": "#F1F5F9",
    "border": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#475569",
    "dim": "#64748B",
    "primary": "#0284C7",
    "primary_soft": "rgba(2, 132, 199, 0.12)",
    "accent_warm": "#D97706",
    "success": "#059669",
    "warning": "#D97706",
    "grid": "#E2E8F0",
    "exact": "#475569",
    "approx": "#0284C7",
    "highlight": "#D97706",
}

C_HEAD = "#E2E8F0"
C_PANEL = "#111827"

LEVELS = {
    "Input": ("#94A3B8", "rgba(148, 163, 184, 0.14)", "#CBD5E1", "rgba(148, 163, 184, 0.30)"),
    "Essential": ("#38BDF8", "rgba(56, 189, 248, 0.14)", "#38BDF8", "rgba(56, 189, 248, 0.32)"),
    "Important": ("#F59E0B", "rgba(245, 158, 11, 0.14)", "#FCD34D", "rgba(245, 158, 11, 0.32)"),
    "Core": ("#38BDF8", "rgba(56, 189, 248, 0.14)", "#7DD3FC", "rgba(56, 189, 248, 0.32)"),
    "Supporting": ("#10B981", "rgba(16, 185, 129, 0.14)", "#6EE7B7", "rgba(16, 185, 129, 0.30)"),
    "Advanced": ("#A78BFA", "rgba(167, 139, 250, 0.14)", "#C4B5FD", "rgba(167, 139, 250, 0.32)"),
    "Optional": ("#64748B", "rgba(100, 116, 139, 0.12)", "#94A3B8", "rgba(100, 116, 139, 0.24)"),
}

LEVELS_LIGHT = {
    "Input": ("#475569", "#F1F5F9", "#334155", "#CBD5E1"),
    "Essential": ("#2563EB", "#EFF6FF", "#1D4ED8", "#93C5FD"),
    "Important": ("#D97706", "#FFFBEB", "#B45309", "#FCD34D"),
    "Core": ("#2563EB", "#EFF6FF", "#1E40AF", "#93C5FD"),
    "Supporting": ("#475569", "#F1F5F9", "#334155", "#CBD5E1"),
    "Advanced": ("#7C3AED", "#F5F3FF", "#6D28D9", "#C4B5FD"),
    "Optional": ("#64748B", "#F8FAFC", "#475569", "#CBD5E1"),
}


def get_theme() -> str:
    """Return active theme ('dark' or 'light') from session state."""
    return st.session_state.get("physsim_theme", "dark")


def get_palette() -> dict[str, str]:
    """Return the active color palette dictionary."""
    return DARK_PALETTE if get_theme() == "dark" else LIGHT_PALETTE


def theme_toggle(key: str = "physsim_theme_toggle") -> str:
    """Render a clearly visible Liquid Glass light/dark mode button."""
    current = get_theme()
    label = "☀️  Switch to light" if current == "dark" else "🌙  Switch to dark"
    st.markdown("<div class='ps-theme-control-label'>APPEARANCE</div>", unsafe_allow_html=True)
    if st.button(label, key=key, use_container_width=True, help="Switch between dark and light themes."):
        st.session_state["physsim_theme"] = "light" if current == "dark" else "dark"
        st.rerun()
    return get_theme()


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
    is_light = p["mode"] == "light"
    sidebar_btn_bg = "#F1F5F9" if is_light else "#0F172A"
    sidebar_btn_fg = "#0F172A" if is_light else "#E6EDF3"
    sidebar_btn_bd = "#CBD5E1" if is_light else "#334155"

    glass_background = (
        "radial-gradient(ellipse at 12% 8%, rgba(56, 189, 248, 0.14), transparent 38%), "
        "radial-gradient(ellipse at 88% 24%, rgba(167, 139, 250, 0.10), transparent 34%), "
        "radial-gradient(ellipse at 52% 100%, rgba(56, 189, 248, 0.07), transparent 42%)"
        if not is_light else
        "radial-gradient(ellipse at 12% 8%, rgba(2, 132, 199, 0.10), transparent 38%), "
        "radial-gradient(ellipse at 88% 24%, rgba(124, 58, 237, 0.07), transparent 34%), "
        "radial-gradient(ellipse at 52% 100%, rgba(2, 132, 199, 0.05), transparent 42%)"
    )

    mode_overrides = ""
    if is_light:
        mode_overrides = """
        :root, .stApp {
            --background-color: #FFFFFF;
            --secondary-background-color: #F8FAFC;
            --text-color: #0F172A;
            --primary-color: #2563EB;
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div:first-child {
            background-color: #F8FAFC !important;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] a,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] p {
            color: #0F172A !important;
        }
        /* Crisp readable text everywhere in light mode */
        .stApp p, .stApp li, .stApp label,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMetricValue"],
        .katex, .katex span {
            color: #0F172A !important;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-testid="stMetricLabel"] p,
        [data-testid="stWidgetLabel"] p {
            color: #334155 !important;
        }
        /* Fix st.info / st.success / st.warning / st.error inner containers in light mode */
        [data-testid="stAlert"],
        [data-testid="stAlert"] > div,
        [data-testid="stAlertContainer"],
        [data-baseweb="notification"],
        div[role="alert"],
        div[role="alert"] > div {
            background-color: #F1F5F9 !important;
            border-color: #CBD5E1 !important;
            color: #0F172A !important;
        }
        [data-testid="stAlert"] p, [data-testid="stAlert"] span,
        div[role="alert"] p, div[role="alert"] span {
            color: #0F172A !important;
        }
        [data-testid="stAlert"] svg,
        div[role="alert"] svg {
            color: #2563EB !important;
            fill: #2563EB !important;
        }
        /* Expanders, forms, and bordered containers */
        [data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary p {
            color: #0F172A !important;
            background-color: #F8FAFC !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stForm"] {
            border-color: #CBD5E1 !important;
            background-color: #FFFFFF !important;
        }
        /* Inputs, selects, tabs, and buttons */
        .stTextInput input, .stNumberInput input,
        [data-testid="stNumberInputContainer"],
        [data-testid="stNumberInputContainer"] > div,
        [data-baseweb="select"],
        [data-baseweb="select"] > div,
        [data-baseweb="select"] > div > div,
        [data-baseweb="input"],
        [data-baseweb="input"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg {
            color: #0F172A !important;
            fill: #0F172A !important;
        }
        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"] {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-testid="stNumberInputStepDown"] svg,
        [data-testid="stNumberInputStepUp"] svg {
            fill: #0F172A !important;
            color: #0F172A !important;
        }
        button[kind="secondary"],
        [data-testid="baseButton-secondary"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
        }
        button[kind="secondary"]:hover,
        [data-testid="baseButton-secondary"]:hover {
            background-color: #F1F5F9 !important;
            border-color: #94A3B8 !important;
        }
        button[kind="primary"],
        [data-testid="baseButton-primary"] {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border-color: #2563EB !important;
        }
        button[kind="primary"] p,
        [data-testid="baseButton-primary"] p {
            color: #FFFFFF !important;
        }
        [data-baseweb="tab-list"] {
            border-bottom: 1px solid #CBD5E1 !important;
        }
        [data-baseweb="tab"] {
            color: #475569 !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            color: #2563EB !important;
        }
        [data-baseweb="tab"] p {
            color: inherit !important;
        }
        """

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
    html, body, .stApp {{
        font-family: "Inter", system-ui, -apple-system, sans-serif !important;
    }}
    code, pre, [data-testid="stNumberInput"] input, .res-table td.num {{
        font-family: "JetBrains Mono", ui-monospace, monospace !important;
    }}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background-color: {p['bg']} !important;
        color: {p['text']} !important;
    }}
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {{
        background-color: {p['surface']} !important;
        border-right: 1px solid {p['border']} !important;
    }}
    [data-testid="stExpander"] {{
        background: {p['surface']} !important;
        border: 1px solid {p['border']} !important;
        border-radius: 14px !important;
        overflow: hidden;
    }}
    /* Clearly visible coloured liquid-glass summary cards across all simulations. */
    [data-testid="stMetric"] {{
        position: relative;
        isolation: isolate;
        background: linear-gradient(145deg, rgba(56, 189, 248, 0.28), rgba(56, 189, 248, 0.11)) !important;
        border: 1px solid rgba(56, 189, 248, 0.52) !important;
        border-radius: 14px !important;
        padding: 12px 10px !important;
        text-align: center !important;
        backdrop-filter: blur(16px) saturate(160%);
        -webkit-backdrop-filter: blur(16px) saturate(160%);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.22), 0 0 0 1px rgba(56,189,248,0.08), 0 8px 22px rgba(2, 8, 23, 0.14);
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
        overflow: hidden;
    }}
    [data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(1) [data-testid="stMetric"] {{
        background: linear-gradient(145deg, rgba(56, 189, 248, 0.28), rgba(56, 189, 248, 0.11)) !important;
        border-color: rgba(56, 189, 248, 0.52) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.22), 0 0 0 1px rgba(56,189,248,0.10), 0 8px 22px rgba(2,8,23,0.14);
    }}
    [data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(2) [data-testid="stMetric"] {{
        background: linear-gradient(145deg, rgba(167, 139, 250, 0.30), rgba(167, 139, 250, 0.12)) !important;
        border-color: rgba(167, 139, 250, 0.56) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.22), 0 0 0 1px rgba(167,139,250,0.10), 0 8px 22px rgba(2,8,23,0.14);
    }}
    [data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(3) [data-testid="stMetric"] {{
        background: linear-gradient(145deg, rgba(245, 158, 11, 0.30), rgba(245, 158, 11, 0.12)) !important;
        border-color: rgba(245, 158, 11, 0.56) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.22), 0 0 0 1px rgba(245,158,11,0.10), 0 8px 22px rgba(2,8,23,0.14);
    }}
    [data-testid="stHorizontalBlock"] [data-testid="column"]:nth-child(4) [data-testid="stMetric"] {{
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.28), rgba(16, 185, 129, 0.11)) !important;
        border-color: rgba(16, 185, 129, 0.54) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.22), 0 0 0 1px rgba(16,185,129,0.10), 0 8px 22px rgba(2,8,23,0.14);
    }}
    [data-testid="stMetric"]:hover {{
        transform: translateY(-2px);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.26), 0 12px 28px rgba(2, 8, 23, 0.20);
    }}
    @media (prefers-reduced-motion: reduce) {{
        [data-testid="stMetric"] {{ transition: none; }}
        [data-testid="stMetric"]:hover {{ transform: none; }}
    }}
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {{
        font-size: clamp(0.66rem, 0.82vw, 0.74rem) !important;
        color: {p['muted']} !important;
        justify-content: center !important;
        white-space: normal !important;
        line-height: 1.2 !important;
        text-align: center !important;
    }}
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {{
        font-size: clamp(0.88rem, 1.15vw, 1.15rem) !important;
        font-weight: 600 !important;
        font-family: "JetBrains Mono", ui-monospace, monospace !important;
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.3 !important;
    }}
    .ps-in-lbl {{
        font-size: clamp(0.74rem, 0.92vw, 0.84rem);
        font-weight: 500;
        line-height: 1.25;
        margin: 0;
        padding: 0;
        white-space: normal;
        overflow-wrap: anywhere;
    }}
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] label p {{
        font-size: clamp(0.72rem, 0.88vw, 0.82rem) !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
        line-height: 1.25 !important;
    }}
    [data-testid="stNumberInput"] input {{
        padding-left: 6px !important;
        padding-right: 6px !important;
        font-size: clamp(0.74rem, 0.88vw, 0.84rem) !important;
        min-width: 0 !important;
    }}
    [data-testid="stNumberInputStepDown"],
    [data-testid="stNumberInputStepUp"] {{
        display: none !important;
    }}
    [data-testid="stNumberInputContainer"],
    [data-testid="stNumberInput"] input {{
        background: {p['surface_alt']} !important;
        border-color: {p['border']} !important;
        border-radius: 8px !important;
        color: {p['text']} !important;
        text-align: right !important;
        font-size: 0.84rem !important;
        min-height: 2.0rem !important;
        height: 2.0rem !important;
    }}
    [data-testid="stSlider"] {{
        padding-top: 0 !important;
        margin-top: -0.60rem !important;
        margin-bottom: 0.05rem !important;
    }}
    [data-testid="stSliderThumbValue"] {{
        display: none !important;
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: {p['surface']} !important;
        border: 1px solid {p['border']} !important;
        border-radius: 14px !important;
        padding: 14px 16px !important;
    }}
        [data-baseweb="tab-list"] {{
        gap: 6px !important;
        border-bottom: none !important;
    }}
    [data-baseweb="tab"] {{
        border-radius: 8px !important;
        padding: 6px 13px !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        border: 1px solid transparent !important;
    }}
    [data-baseweb="tab"][aria-selected="true"] {{
        background: {p['primary_soft']} !important;
        color: {p['primary']} !important;
        border-color: {p['border']} !important;
    }}
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"] {{
        display: none !important;
        height: 0 !important;
        background: transparent !important;
    }}
    [data-testid="stDownloadButton"] button {{
        background: {p['surface_alt']} !important;
        border: 1px solid {p['border']} !important;
        border-radius: 8px !important;
        color: {p['text']} !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        padding: 4px 12px !important;
        min-height: 1.95rem !important;
        height: 1.95rem !important;
        min-width: fit-content !important;
        width: auto !important;
        white-space: nowrap !important;
        overflow: visible !important;
    }}
    [data-testid="stDownloadButton"] button:hover {{
        border-color: {p['primary']} !important;
        background: {p['primary_soft']} !important;
    }}
    button[kind="secondary"],
    [data-testid="baseButton-secondary"] {{
        background: {p['surface_alt']} !important;
        border: 1px solid {p['border']} !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        transition: border-color 0.15s, background 0.15s !important;
    }}
    button[kind="secondary"]:hover,
    [data-testid="baseButton-secondary"]:hover {{
        border-color: {p['primary']} !important;
        background: {p['primary_soft']} !important;
    }}
    {mode_overrides}
    /* Pixel Mode Switch styling for section tabs */
    [data-baseweb="tab-list"] {{
        display: flex !important;
        align-items: center !important;
        flex-wrap: wrap !important;
        gap: 4px !important;
        width: fit-content !important;
        max-width: 100% !important;
        padding: 5px !important;
        margin: 0 0 1rem 0 !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        border-radius: 14px !important;
        background: rgba(100, 116, 139, 0.10) !important;
        -webkit-backdrop-filter: blur(14px) saturate(125%) !important;
        backdrop-filter: blur(14px) saturate(125%) !important;
    }}
    [data-baseweb="tab"] {{
        position: relative !important;
        isolation: isolate !important;
        overflow: hidden !important;
        flex: 0 1 auto !important;
        min-height: 36px !important;
        padding: 7px 13px !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        background: transparent !important;
        color: {p['muted']} !important;
        transition: color 160ms ease, background 160ms ease,
                    border-color 160ms ease, box-shadow 160ms ease !important;
    }}
    [data-baseweb="tab"]::after {{
        content: "" !important;
        position: absolute !important;
        z-index: -1 !important;
        inset: 0 !important;
        pointer-events: none !important;
        opacity: 0 !important;
        background-image:
            linear-gradient(rgba(255,255,255,0.12) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,0.12) 1px, transparent 1px) !important;
        background-size: 5px 5px !important;
    }}
    [data-baseweb="tab"][aria-selected="true"] {{
        color: {p['primary']} !important;
        background: {p['primary_soft']} !important;
        border-color: rgba(56, 189, 248, 0.28) !important;
        box-shadow:
            inset 0 1px 0 rgba(255,255,255,0.12),
            0 2px 10px rgba(0,0,0,0.10) !important;
    }}
    [data-baseweb="tab"][aria-selected="true"]::after {{
        opacity: 1 !important;
        animation: ps-pixel-switch-reveal 360ms steps(8, end) both !important;
    }}
    [data-baseweb="tab"] p {{
        position: relative !important;
        z-index: 1 !important;
        color: inherit !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
    }}
    [data-baseweb="tab-highlight"],
    [data-baseweb="tab-border"] {{
        display: none !important;
    }}
    @keyframes ps-pixel-switch-reveal {{
        0% {{ clip-path: inset(0 100% 0 0); opacity: 0.15; }}
        100% {{ clip-path: inset(0 0 0 0); opacity: 1; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
        [data-baseweb="tab"][aria-selected="true"]::after {{
            animation: none !important;
        }}
    }}
    /* Liquid Glass ambient page background */
    .stApp {{
        background-image: {glass_background} !important;
        background-attachment: fixed !important;
    }}
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {{
        background: transparent !important;
    }}
    /* High-visibility sidebar collapse/expand toggle in BOTH dark and light modes */
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stExpandSidebarButton"] {{
        background-color: {sidebar_btn_bg} !important;
        color: {sidebar_btn_fg} !important;
        border: 1px solid {sidebar_btn_bd} !important;
        border-radius: 8px !important;
        opacity: 1 !important;
    }}
    [data-testid="collapsedControl"] svg, [data-testid="collapsedControl"] span,
    [data-testid="stSidebarCollapseButton"] svg, [data-testid="stSidebarCollapseButton"] span,
    [data-testid="stExpandSidebarButton"] svg, [data-testid="stExpandSidebarButton"] span,
    [data-testid="stExpandSidebarButton"] span,
    [data-testid="stSidebarCollapseButton"] span,
    [data-testid="stIconMaterial"] {{
        color: {sidebar_btn_fg} !important;
        fill: {sidebar_btn_fg} !important;
        stroke: {sidebar_btn_fg} !important;
        opacity: 1 !important;
    }}
    [data-testid="stSidebarNav"] a,
    [data-testid="stSidebarNav"] span,
    [data-testid="stSidebarNavItems"] a,
    [data-testid="stSidebarNavItems"] span,
    [data-testid="stSidebarNavLink"],
    [data-testid="stSidebarNavLink"] span {{
        text-transform: capitalize !important;
    }}
    footer {{visibility: hidden;}}
    .block-container {{
        padding-top: 4.0rem;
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
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        vertical-align: middle;
        line-height: 1.4;
    }}
    .ps-dot {{
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }}
    /* Page header (card style matching preview) */
    .ps-page-head {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 14px;
        padding: 16px 20px;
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
    /* Section headers */
    .sec-head {{
        background: {p['surface']};
        border: 1px solid {p['border']};
        border-radius: 12px;
        padding: 9px 14px;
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
        border-radius: 14px;
        padding: 12px 16px;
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
        color: {p['muted']};
        padding: 9px 12px;
        text-align: left;
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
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
    
    /* Subtle Liquid Glass treatment for interactive buttons only. */
    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {{
        position: relative;
        overflow: hidden;
        -webkit-backdrop-filter: blur(10px) saturate(115%);
        backdrop-filter: blur(10px) saturate(115%);
        border: 1px solid rgba(255,255,255,0.22) !important;
        border-top-color: rgba(255,255,255,0.42) !important;
        background-image: linear-gradient(
            145deg,
            rgba(255,255,255,0.13) 0%,
            rgba(255,255,255,0.035) 42%,
            rgba(255,255,255,0.015) 100%
        ) !important;
        box-shadow:
            inset 0 1px 0 rgba(255,255,255,0.16),
            0 2px 7px rgba(0,0,0,0.08);
        transition: transform 180ms ease, box-shadow 180ms ease,
                    border-color 180ms ease, filter 180ms ease !important;
    }}
    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {{
        transform: translateY(-1px);
        filter: brightness(1.045);
        border-color: rgba(255,255,255,0.38) !important;
        box-shadow:
            inset 0 1px 0 rgba(255,255,255,0.22),
            0 5px 13px rgba(0,0,0,0.13);
    }}
    [data-testid="stButton"] button:active,
    [data-testid="stDownloadButton"] button:active {{
        transform: translateY(0);
        filter: brightness(0.99);
    }}
    @media (prefers-reduced-motion: reduce) {{
        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button {{
            transition: none !important;
        }}
    }}

    /* Liquid Glass appearance switch */
    .ps-theme-control-label {{
        color: {p['muted']};
        font: 600 0.68rem/1.2 "JetBrains Mono", monospace;
        letter-spacing: .10em;
        text-transform: uppercase;
        margin: 0 0 .3rem .1rem;
    }}
    [data-testid="stToggle"] [role="switch"] {{
        border: 1px solid rgba(148,163,184,.42) !important;
        background: rgba(100,116,139,.20) !important;
        box-shadow: inset 0 1px 2px rgba(255,255,255,.16), 0 3px 12px rgba(0,0,0,.12) !important;
        -webkit-backdrop-filter: blur(14px) saturate(140%) !important;
        backdrop-filter: blur(14px) saturate(140%) !important;
        transition: background .22s ease, box-shadow .22s ease !important;
    }}
    [data-testid="stToggle"] [role="switch"][aria-checked="true"] {{
        background: linear-gradient(135deg, {p['primary_soft']}, rgba(255,255,255,.16)) !important;
        border-color: {p['primary']} !important;
        box-shadow: inset 0 1px 2px rgba(255,255,255,.28), 0 0 14px {p['primary_soft']} !important;
    }}
    [data-testid="stToggle"] [role="switch"] > div {{
        background: linear-gradient(145deg, rgba(255,255,255,.98), rgba(203,213,225,.76)) !important;
        box-shadow: 0 1px 4px rgba(0,0,0,.24), inset 0 1px 1px rgba(255,255,255,.8) !important;
    }}

    /* Pixel sliders: style BaseWeb's actual slider root, track, fill and thumb.
       The native Streamlit input remains in place, so keyboard and simulation updates work. */
    [data-testid="stSlider"] [data-baseweb="slider"] {{
        padding: 8px 0 10px !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"],
    [data-testid="stSlider"] [role="slider"] {{
        width: 18px !important;
        height: 18px !important;
        min-width: 18px !important;
        min-height: 18px !important;
        border-radius: 2px !important;
        border: 2px solid {p['surface']} !important;
        background: linear-gradient(135deg, {p['primary']} 0 68%, {p['accent_warm']} 68% 100%) !important;
        box-shadow: 0 0 0 1px {p['primary']}, 0 0 12px {p['primary_soft']} !important;
        transform: translate(-50%, -50%) !important;
    }}
    /* BaseWeb uses nested divs for the unfilled rail and the active range.
       Apply the segmented pattern to both levels to survive DOM variations. */
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div,
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {{
        border-radius: 0 !important;
        background-image: repeating-linear-gradient(
            90deg,
            {p['primary']} 0 7px,
            {p['accent_warm']} 7px 9px,
            transparent 9px 13px
        ) !important;
        background-size: 13px 100% !important;
        background-repeat: repeat-x !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child,
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child {{
        background-image: repeating-linear-gradient(
            90deg,
            {p['dim']} 0 7px,
            transparent 7px 13px
        ) !important;
        opacity: .72 !important;
    }}
    [data-testid="stSlider"] [role="slider"]:focus {{
        box-shadow: 0 0 0 4px {p['primary_soft']}, 0 0 14px {p['primary']} !important;
    }}
    [data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
        display: none !important;
    }}

    /* Pixelated page transition for Streamlit multipage navigation (supported browsers) */
    @view-transition {{
        navigation: auto;
    }}
    ::view-transition-old(root) {{
        animation: ps-page-pixel-out 160ms steps(5, end) both;
    }}
    ::view-transition-new(root) {{
        animation: ps-page-pixel-in 620ms steps(10, end) both;
    }}
    @keyframes ps-page-pixel-out {{
        to {{ opacity: .25; filter: blur(3px) saturate(.4); }}
    }}
    @keyframes ps-page-pixel-in {{
        0% {{ opacity: 0; clip-path: inset(0 0 92% 0); filter: blur(5px); }}
        25% {{ opacity: .4; clip-path: inset(0 0 66% 0); }}
        50% {{ opacity: .7; clip-path: inset(0 0 38% 0); }}
        75% {{ opacity: .9; clip-path: inset(0 0 12% 0); }}
        100% {{ opacity: 1; clip-path: inset(0 0 0 0); filter: blur(0); }}
    }}

    /* Page-specific simulation logo and contour-style glow reveal */
    .ps-page-mark-row {{
        display: flex;
        align-items: center;
        gap: 15px;
    }}
    .ps-page-heading {{ min-width: 0; flex: 1; }}
    .ps-sim-mark {{
        flex: 0 0 66px;
        width: 66px;
        height: 66px;
        display: grid;
        place-items: center;
        border-radius: 16px;
        background: linear-gradient(145deg, rgba(255,255,255,.20), {p['primary_soft']});
        border: 1px solid rgba(148,163,184,.48);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.32), 0 0 24px {p['primary_soft']};
        overflow: visible;
    }}
    .ps-sim-mark svg {{ display:block; width: 56px; height: 56px; overflow: visible; }}
    .ps-sim-mark svg path {{
        fill: none !important;
        stroke-width: 3 !important;
        stroke-linecap: square !important;
        stroke-linejoin: round !important;
        stroke-dasharray: 240 !important;
        stroke-dashoffset: 240;
        animation: ps-logo-draw 1.25s ease-out forwards, ps-logo-glow 2s ease-in-out 1.25s infinite alternate !important;
    }}
    .ps-sim-mark svg path:first-of-type {{ stroke: {p['primary']} !important; }}
    .ps-sim-mark svg path:last-of-type {{ stroke: {p['accent_warm']} !important; animation-delay: .15s, 1.4s !important; }}
    .ps-logo-trace {{
        fill: none;
        stroke: {p['primary']};
        stroke-width: 2.3;
        stroke-linecap: square;
        stroke-linejoin: round;
        stroke-dasharray: 180;
        stroke-dashoffset: 180;
        filter: drop-shadow(0 0 3px {p['primary']});
        animation: ps-logo-draw 1.45s ease-out forwards, ps-logo-glow 2.8s ease-in-out 1.45s infinite alternate;
    }}
    .ps-logo-trace-b {{
        stroke: {p['accent_warm']};
        stroke-width: 1.6;
        animation-delay: .18s, 1.63s;
    }}
    .ps-logo-core {{
        opacity: 0;
        filter: drop-shadow(0 0 5px {p['accent_warm']});
        animation: ps-logo-core-in .55s ease-out .95s forwards;
    }}
    @keyframes ps-logo-draw {{
        to {{ stroke-dashoffset: 0; }}
    }}
    @keyframes ps-logo-glow {{
        from {{ opacity: .78; filter: drop-shadow(0 0 2px {p['primary']}); }}
        to {{ opacity: 1; filter: drop-shadow(0 0 7px {p['primary']}); }}
    }}
    @keyframes ps-logo-core-in {{
        to {{ opacity: 1; }}
    }}
    @media (max-width: 640px) {{
        .ps-page-mark-row {{ align-items: flex-start; gap: 10px; }}
        .ps-sim-mark {{ flex-basis: 46px; width: 46px; height: 46px; }}
        .ps-sim-mark svg {{ width: 38px; height: 38px; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
        [data-testid="stTabContent"], [data-baseweb="tab"][aria-selected="true"]::after,
        .ps-logo-trace, .ps-logo-core {{
            animation: none !important;
            stroke-dashoffset: 0 !important;
            opacity: 1 !important;
        }}
    }}
</style>
    """


def apply_css(extra: str = "") -> None:
    """Inject the PhysSim design-system CSS plus any page-specific CSS."""
    p = get_palette()
    raw = re.sub(r"/\*.*?\*/", "", _build_css(p) + extra, flags=re.S)
    compact = re.sub(r"\s+", " ", raw).strip()
    if hasattr(st, "html"):
        st.html(compact)
    else:
        st.markdown(compact, unsafe_allow_html=True)


def _simulation_mark(title: str, p: dict[str, str]) -> str:
    """Return a page-specific SVG mark with a restrained glowing contour reveal."""
    name = title.lower()
    marks = [
        (("van der waals", "real gas"), "M7 25 C10 7 18 7 22 25 S34 43 39 25 S50 7 57 25", "M32 8 L32 42 M18 25 L46 25"),
        (("wave", "string", "sound"), "M5 25 C12 5 18 5 25 25 S38 45 45 25 S58 5 63 25", "M5 25 H63"),
        (("nuclear",), "M32 7 C47 7 57 17 57 32 S47 57 32 57 S7 47 7 32 S17 7 32 7", "M14 14 L50 50 M50 14 L14 50"),
        (("fourier",), "M5 32 C10 32 10 10 16 10 S22 54 28 54 S34 10 40 10 S46 54 52 54 S58 32 63 32", "M5 32 H63"),
        (("collision",), "M8 32 H26 M38 32 H56", "M25 23 L34 32 L25 41 M39 23 L30 32 L39 41"),
        (("projectile",), "M7 48 Q32 -2 57 48", "M7 48 H57"),
        (("pendulum",), "M32 8 L52 45", "M32 8 A37 37 0 0 0 5 45 M52 45 A37 37 0 0 0 32 8"),
        (("heat", "wall"), "M10 10 V54 M22 10 V54 M34 10 V54 M46 10 V54", "M5 32 H57"),
        (("double-slit", "optics"), "M7 32 Q19 8 32 32 T57 32", "M19 8 V56 M45 8 V56"),
    ]
    path_a, path_b = marks[0][1], marks[0][2]
    for keys, first, second in marks:
        if any(key in name for key in keys):
            path_a, path_b = first, second
            break
    return (
        f"<div class='ps-sim-mark' aria-hidden='true'>"
        f"<svg viewBox='0 0 64 64' role='presentation' xmlns='http://www.w3.org/2000/svg'>"
        f"<circle cx='32' cy='32' r='29' fill='{p['primary_soft']}' stroke='{p['primary']}' stroke-opacity='.38'/>"
        f"<path class='ps-logo-trace ps-logo-trace-a' d='{path_a}'/>"
        f"<path class='ps-logo-trace ps-logo-trace-b' d='{path_b}'/>"
        f"<circle class='ps-logo-core' cx='32' cy='32' r='3.2' fill='{p['accent_warm']}'/>"
        f"</svg></div>"
    )


def page_header(
    title: str,
    purpose: str,
    topic: str | None = None,
    difficulty: str | None = None,
) -> None:
    """Render a simulation-specific glowing logo and a consistent page header."""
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
    mark = _simulation_mark(title, get_palette())
    st.markdown(
        f"<div class='ps-page-head'><div class='ps-page-mark-row'>{mark}<div class='ps-page-heading'>{tag_block}"
        f"<h1 class='ps-page-title'>{title}</h1>"
        f"<p class='ps-page-sub'>{purpose}</p></div></div></div>",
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
    return st.expander("View", expanded=expanded)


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
    plot_bg = "#070C17" if p["mode"] == "dark" else "#FFFFFF"
    if fig is not None:
        fig.patch.set_facecolor(p["surface"])
    ax.set_facecolor(plot_bg)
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


def show(fig, download_name: str | None = None, dpi: int = 160) -> None:
    """Render a matplotlib figure responsively with a compact right-aligned PNG button."""
    if download_name:
        _sp, _btn = st.columns([4.2, 1.8], vertical_alignment="center")
        with _btn:
            add_download(fig=fig, name=download_name, key_prefix=download_name, dpi=dpi, png_label="⬇ PNG")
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


def synced_input(label, key, lo, hi, default, step, fmt_str, help_text, swatch: str | None = None) -> float:
    """Render preview-style compact label + numeric box above a full-width slider."""
    lo = float(lo)
    hi = float(hi)
    default = float(default)
    step = float(step)
    num_key = f"{key}_num"
    sl_key = f"{key}_sl"
    if num_key not in st.session_state:
        st.session_state[num_key] = default
    else:
        st.session_state[num_key] = float(st.session_state[num_key])
    if sl_key not in st.session_state:
        st.session_state[sl_key] = default
    else:
        st.session_state[sl_key] = float(st.session_state[sl_key])

    def from_num():
        st.session_state[sl_key] = st.session_state[num_key]

    def from_sl():
        st.session_state[num_key] = st.session_state[sl_key]

    p = get_palette()
    safe_help = (help_text or "").replace('"', "&quot;")
    row_l, row_r = st.columns([1.45, 1.05], vertical_alignment="center")
    with row_l:
        dot = (
            f"<span style='display:inline-block;width:9px;height:9px;border-radius:999px;"
            f"background:{swatch};margin-left:6px;border:1px solid rgba(255,255,255,0.35);"
            f"vertical-align:middle;'></span>"
            if swatch else ""
        )
        st.markdown(
            f"<div class='ps-in-lbl' title=\"{safe_help}\" style='color:{p['text']};'>"
            f"{label}{dot}</div>",
            unsafe_allow_html=True,
        )
    with row_r:
        st.number_input(
            label,
            min_value=lo,
            max_value=hi,
            step=step,
            format=fmt_str,
            key=num_key,
            on_change=from_num,
            label_visibility="collapsed",
            help=help_text,
        )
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
    """Bottom footer disabled for a clean finish."""
    return None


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


# ---------------------------------------------------------------------------
# Shareable URL Query-Parameter Helpers
# ---------------------------------------------------------------------------
def _to_bool(raw: str, default: bool) -> bool:
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def read_param(name: str, default, cast=float, min_val=None, max_val=None):
    """Read a typed parameter from st.query_params with safe fallback to default."""
    raw = st.query_params.get(name)
    if raw is None or raw == "":
        return default
    try:
        if cast is bool:
            return _to_bool(raw, bool(default))
        val = cast(raw)
    except (TypeError, ValueError):
        return default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if not np.isfinite(val):
            return default
        if min_val is not None and val < min_val:
            return default
        if max_val is not None and val > max_val:
            return default
    return val


def _format_param_value(val) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.6g}"
    return str(val)


def write_params(params: dict[str, object]) -> str:
    """Sync input parameters to st.query_params and return the encoded query string."""
    encoded = {k: _format_param_value(v) for k, v in params.items()}
    for k, v in encoded.items():
        if st.query_params.get(k) != v:
            st.query_params[k] = v
    return urlencode(encoded)


def share_link_bar(params: dict[str, object], label: str = "Share this scenario", key: str = "share_link") -> None:
    """Write inputs to URL query params and display a compact preview-style share bar."""
    qs = write_params(params)
    url_fragment = f"?{qs}"
    p = get_palette()
    st.markdown(
        f"<div style='background:{p['surface']};border:1px solid {p['border']};"
        f"border-radius:12px;padding:8px 14px;margin:6px 0 12px 0;"
        f"display:flex;align-items:center;gap:10px;flex-wrap:wrap;'>"
        f"<span style='font-size:0.70rem;font-weight:700;letter-spacing:0.06em;"
        f"text-transform:uppercase;color:{p['muted']};white-space:nowrap;'>SHARE LINK</span>"
        f"<code style='font-size:0.78rem;color:{p['primary']};background:transparent;"
        f"padding:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;'>"
        f"{url_fragment}</code></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Export Helpers (PNG for Matplotlib / Plotly, CSV for DataFrames)
# ---------------------------------------------------------------------------
def add_download(
    fig=None,
    df=None,
    name: str = "export",
    key_prefix: str | None = None,
    dpi: int = 200,
    png_label: str = "⬇ PNG",
    csv_label: str = "⬇ CSV",
) -> None:
    """Render PNG (Matplotlib/Plotly) and/or CSV (DataFrame) download buttons."""
    prefix = key_prefix or name
    cols = []
    if fig is not None:
        cols.append("png")
    if df is not None:
        cols.append("csv")
    if not cols:
        return

    ui_cols = st.columns(len(cols)) if len(cols) > 1 else [st]
    idx = 0

    if fig is not None:
        png_bytes = None
        if hasattr(fig, "savefig"):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            png_bytes = buf.getvalue()
        elif hasattr(fig, "to_image"):
            png_bytes = fig.to_image(format="png")
        if png_bytes is not None:
            ui_cols[idx].download_button(
                png_label,
                data=png_bytes,
                file_name=f"{name}.png",
                mime="image/png",
                key=f"dl_png_{prefix}",
            )
        idx += 1

    if df is not None:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        ui_cols[idx].download_button(
            csv_label,
            data=csv_bytes,
            file_name=f"{name}.csv",
            mime="text/csv",
            key=f"dl_csv_{prefix}",
        )


def rows_to_df(headers, rows):
    """Convert results_table(headers, rows) inputs into a clean pandas DataFrame (HTML stripped)."""
    import pandas as pd
    _tag_re = re.compile(r"<[^>]+>")
    clean = lambda s: _tag_re.sub("", str(s)).replace("&nbsp;", " ").strip()
    recs = []
    for label, cells, _ in rows:
        vals = [clean(label)] + [clean(c) for c in cells]
        recs.append({clean(h): vals[i] if i < len(vals) else "" for i, h in enumerate(headers)})
    return pd.DataFrame(recs)
