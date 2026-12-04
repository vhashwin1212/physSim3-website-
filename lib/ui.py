"""Shared UI kit for all simulation pages.

Every page imports its section cards, tables, plots and synced inputs from
here so the whole site has one identical look and behaviour.
"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ------------------------------------------------------------------
# Shared colours
# ------------------------------------------------------------------
C_HEAD = "#1E293B"   # headings / table header background
C_PANEL = "#F8FAFC"  # plot background panel

# Section importance levels: (marker, badge colour)
LEVELS = {
    "Essential": ("\U0001F534", "#DC2626"),
    "Important": ("\U0001F7E0", "#EA580C"),
    "Core": ("\U0001F535", "#2563EB"),
    "Supporting": ("\U0001F7E2", "#16A34A"),
    "Advanced": ("\U0001F7E3", "#7C3AED"),
    "Optional": ("\u26AA", "#64748B"),
    "Input": ("\U0001F7E1", "#CA8A04"),
}

PAGE_CSS = """
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.res-card {background:#F8FAFC; border-radius:12px; padding:14px 16px;
           box-shadow:0 1px 6px rgba(15,23,42,0.06); border:1px solid #E2E8F0;
           overflow-x:auto;}
.res-table {width:100%; border-collapse:collapse; font-size:1.05rem;}
.res-table th {background:#1E293B; color:white; text-align:left; padding:10px 12px;
               font-size:1rem; white-space:nowrap;}
.res-table th.num {text-align:right;}
.res-table td {padding:9px 12px; border-bottom:1px solid #E2E8F0; color:#1E293B;}
.res-table td.num {text-align:right; font-variant-numeric:tabular-nums; font-weight:600;}
.res-table tr.key td {background:#EFF6FF; font-weight:700; color:#1E40AF;}
.sec-head {background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;
           padding:6px 10px; margin-top:8px; margin-bottom:2px;
           box-shadow:0 1px 3px rgba(15,23,42,0.05);}
.sec-title {font-weight:700; font-size:1.0rem; color:#1E293B;}
.sec-brief {font-size:0.9rem; color:#475569; margin-top:2px; line-height:1.35;}
.sec-tag {display:inline-block; color:white; padding:1px 8px; border-radius:999px;
          font-size:0.72rem; font-weight:700; margin-left:6px; vertical-align:middle;}
.check-pass {color:#16A34A; font-weight:700;}
.check-warn {color:#EA580C; font-weight:700;}
div[data-testid="stExpander"] {margin-top:-4px;}
@media (max-width: 640px) {
  .res-table {font-size:0.92rem;}
  .res-table th, .res-table td {padding:7px 8px;}
  .sec-title {font-size:0.95rem;}
  .sec-brief {font-size:0.85rem;}
}
</style>
"""


def apply_css(extra=""):
    """Inject the shared page CSS, plus any page-specific extra CSS."""
    st.markdown(PAGE_CSS + extra, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Section cards
# ------------------------------------------------------------------
def section(title, level, desc, expanded=False):
    """Visible header card (title, importance badge, brief) followed by an expander."""
    icon, col = LEVELS[level]
    st.markdown(
        f"<div class='sec-head' style='border-left:6px solid {col};'>"
        f"<div class='sec-title'>{icon} {title}"
        f"<span class='sec-tag' style='background:{col};'>{level}</span></div>"
        f"<div class='sec-brief'>{desc}</div></div>",
        unsafe_allow_html=True)
    return st.expander(f"Open: {title}", expanded=expanded)


# ------------------------------------------------------------------
# Tables, plots, toggles
# ------------------------------------------------------------------
def results_table(headers, rows):
    """Styled HTML table in a scrollable card. Rows are (label, [cells], is_key)."""
    head = "".join(
        f"<th>{h}</th>" if i == 0 else f"<th class='num'>{h}</th>"
        for i, h in enumerate(headers))
    body = ""
    for label, cells, key in rows:
        cls = " class='key'" if key else ""
        tds = f"<td>{label}</td>" + "".join(f"<td class='num'>{c}</td>" for c in cells)
        body += f"<tr{cls}>{tds}</tr>"
    return ("<div class='res-card'><table class='res-table'><thead><tr>"
            + head + "</tr></thead><tbody>" + body + "</tbody></table></div>")


def style_ax(ax, xlabel, ylabel, title=None, title_size=13):
    ax.set_facecolor(C_PANEL)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    if title:
        ax.set_title(title, fontsize=title_size, fontweight="bold", color=C_HEAD)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def off_msg(name):
    st.info(f"'{name}' is turned off in Plot settings. Tick it there and press "
            f"Apply plot settings to show this plot.")


def fmt(v, nd=3):
    if v is None or not np.isfinite(v):
        return "\u2014"
    return f"{v:.{nd}f}"


def check_mark(ok):
    """Coloured verdict tag for check tables."""
    return ("<span class='check-pass'>PASS</span>" if ok
            else "<span class='check-warn'>REVIEW</span>")


def trap(y, x):
    """Trapezoidal integral (independent of numpy version)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


# ------------------------------------------------------------------
# Synced number + slider input
# ------------------------------------------------------------------
def synced_input(label, key, lo, hi, default, step, fmt_str, help_text):
    """A number box and a slider that always show the same value."""
    num_key, sl_key = f"{key}_num", f"{key}_sl"
    if num_key not in st.session_state:
        st.session_state[num_key] = default
        st.session_state[sl_key] = default

    def from_num():
        st.session_state[sl_key] = st.session_state[num_key]

    def from_sl():
        st.session_state[num_key] = st.session_state[sl_key]

    b1, b2 = st.columns([1, 2])
    b1.number_input(label, min_value=float(lo), max_value=float(hi), step=float(step),
                    format=fmt_str, key=num_key, on_change=from_num, help=help_text)
    b2.slider(label, min_value=float(lo), max_value=float(hi), step=float(step),
              format=fmt_str, key=sl_key, on_change=from_sl,
              label_visibility="collapsed", help=help_text)
    return float(st.session_state[num_key])
