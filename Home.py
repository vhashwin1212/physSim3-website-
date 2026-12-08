"""PhysSim — Physics Simulations Lab home page with visual simulation catalog."""

from __future__ import annotations

import streamlit as st
from lib.ui import apply_css, badge_html, get_palette, render_footer, theme_toggle

st.set_page_config(
    page_title="PhysSim — Physics Simulations Lab",
    page_icon="〰️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Brand Monogram & Catalog Metadata
# ---------------------------------------------------------------------------
MONOGRAM_SVG = (
    '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="36" height="36" rx="9" fill="#4C8BF5" fill-opacity="0.14" stroke="#4C8BF5" stroke-opacity="0.4" stroke-width="1.2"/>'
    '<path d="M6 18C9 10 12 10 15 18C18 26 21 26 24 18C26 12.5 28.5 12.5 30 18" stroke="#4C8BF5" stroke-width="2.2" stroke-linecap="round"/>'
    '<circle cx="24" cy="18" r="2.2" fill="#F59E0B"/>'
    '</svg>'
)

SIMS = [
    {
        "title": "Fourier Series",
        "icon": "〰️",
        "topic": "Signals",
        "difficulty": "Intermediate",
        "desc": "Build periodic signals from harmonics, animate convergence, and inspect amplitude and phase spectra.",
        "file": "pages/fourier.py",
        "featured": False,
    },
    {
        "title": "Projectile Lab",
        "icon": "🎯",
        "topic": "Mechanics",
        "difficulty": "Beginner",
        "desc": "Simulate bouncing trajectories under gravity, wind, and linear or quadratic air drag.",
        "file": "pages/projectile.py",
        "featured": False,
    },
    {
        "title": "Collisions: 1D & 2D",
        "icon": "⚛️",
        "topic": "Mechanics",
        "difficulty": "Intermediate",
        "desc": "Track up to six colliding particles with momentum, energy, and centre-of-mass views.",
        "file": "pages/collisions.py",
        "featured": False,
    },
    {
        "title": "Simple Pendulum",
        "icon": "🕰️",
        "topic": "Mechanics",
        "difficulty": "Beginner",
        "desc": "Explore large-angle oscillations, damping, phase snapshots, and energy exchange.",
        "file": "pages/pendulum.py",
        "featured": False,
    },
    {
        "title": "Heat Through a Wall",
        "icon": "🔥",
        "topic": "Heat",
        "difficulty": "Beginner",
        "desc": "Compute steady-state conduction, thermal resistance, and temperature profiles across materials.",
        "file": "pages/heat_through_wall.py",
        "featured": False,
    },
    {
        "title": "Van der Waals Gas",
        "icon": "🧪",
        "topic": "Gases",
        "difficulty": "Advanced",
        "desc": "Compare real-gas isotherms, critical points, and Maxwell constructions across 8 presets, with 21 thermodynamic analyses.",
        "file": "pages/van_der_Waals_gas.py",
        "featured": True,
    },
]

DIFFICULTY_LEVEL = {
    "Beginner": "Supporting",
    "Intermediate": "Important",
    "Advanced": "Advanced",
}

p = get_palette()
HOME_CSS = f"""
<style>
.ps-brand-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.35rem;
}}
.ps-brand-name {{
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: {p['text']};
    margin: 0;
}}
.ps-hero-sub {{
    font-size: 1.02rem;
    color: {p['muted']};
    max-width: 680px;
    line-height: 1.5;
    margin: 0 0 1.25rem 0;
}}
.ps-card-title {{
    font-size: 1.08rem;
    font-weight: 600;
    color: {p['text']};
    margin: 0.15rem 0 0.35rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}}
.ps-card-desc {{
    font-size: 0.91rem;
    color: {p['muted']};
    line-height: 1.45;
    min-height: 2.75rem;
    margin: 0 0 0.75rem 0;
}}
.ps-card-tags {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 0.85rem;
}}
.ps-h2 {{
    font-size: 1.3rem;
    font-weight: 700;
    color: {p['text']};
    margin: 0.4rem 0 0.1rem 0;
}}
.ps-stat {{
    background: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    padding: 12px 16px;
    text-align: center;
    box-shadow: 0 1px 6px rgba(15, 23, 42, 0.06);
}}
.ps-stat .num {{
    font-size: 1.6rem;
    font-weight: 800;
    color: {p['text']};
}}
.ps-stat .lbl {{
    font-size: 0.85rem;
    color: {p['dim']};
}}
@media (max-width: 640px) {{
    .ps-stat .num {{ font-size: 1.3rem; }}
}}
</style>
"""
apply_css(HOME_CSS)

# ---------------------------------------------------------------------------
# Header & Theme Toggle
# ---------------------------------------------------------------------------
top_left, top_right = st.columns([5, 1], vertical_alignment="center")
with top_left:
    st.markdown(
        f'<div class="ps-brand-row">{MONOGRAM_SVG}<h1 class="ps-brand-name">PhysSim</h1></div>'
        '<p class="ps-hero-sub">Interactive physics simulations for signals, mechanics, heat transfer, and real gases. '
        'Adjust parameters, inspect live plots, and verify the underlying equations.</p>',
        unsafe_allow_html=True,
    )
with top_right:
    theme_toggle(key="home_theme_toggle")

# ---------------------------------------------------------------------------
# Filter Bar
# ---------------------------------------------------------------------------
topics = ["All", "Signals", "Mechanics", "Heat", "Gases"]
selected_topic = st.radio(
    "Filter by topic",
    options=topics,
    horizontal=True,
    label_visibility="collapsed",
)

filtered_sims = [
    s for s in SIMS if selected_topic in (None, "All") or s["topic"] == selected_topic
]

# Quick facts about the site
q1, q2, q3, q4 = st.columns(4)
for col, num, lbl in [
    (q1, "6", "simulation pages"),
    (q2, "6", "max balls in collisions"),
    (q3, "3", "drag models in projectiles"),
    (q4, "50", "max harmonics in Fourier"),
]:
    col.markdown(f"<div class='ps-stat'><div class='num'>{num}</div>"
                 f"<div class='lbl'>{lbl}</div></div>", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Simulation Catalog Grid (3-column card layout)
# ---------------------------------------------------------------------------
st.markdown("<div class='ps-h2'>Choose a simulation</div>", unsafe_allow_html=True)
st.caption("Click a card's button to open that simulation. The Van der Waals gas page is the flagship simulation.")

cols_per_row = 3
for row_start in range(0, len(filtered_sims), cols_per_row):
    row_sims = filtered_sims[row_start : row_start + cols_per_row]
    cols = st.columns(cols_per_row, gap="medium")
    for col, sim in zip(cols, row_sims):
        with col:
            with st.container(border=True):
                topic_badge = badge_html(sim["topic"], "Core")
                diff_badge = badge_html(
                    sim["difficulty"], DIFFICULTY_LEVEL.get(sim["difficulty"], "Input")
                )
                st.markdown(
                    f'<div class="ps-card-title"><span>{sim["icon"]}</span><span>{sim["title"]}</span></div>'
                    f'<p class="ps-card-desc">{sim["desc"]}</p>'
                    f'<div class="ps-card-tags">{topic_badge}{diff_badge}</div>',
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Open simulation" + (" — flagship" if sim["featured"] else ""),
                    key=f"open_{sim['file']}",
                    type="primary" if sim["featured"] else "secondary",
                    width="stretch",
                ):
                    st.switch_page(sim["file"])

st.write("")

# ---------------------------------------------------------------------------
# Compact Reference Guide (collapsed by default to preserve whitespace)
# ---------------------------------------------------------------------------
with st.expander("How to use PhysSim & simulation limits", expanded=False):
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        st.markdown(
            "**1. Set inputs**\n\n"
            "Adjust sliders or type exact numbers in the top control card on any page."
        )
        st.markdown(
            "**2. Inspect plots & metrics**\n\n"
            "Read the primary visualization first, then check key metrics directly below."
        )
        st.markdown(
            "**3. Explore tabs & equations**\n\n"
            "Open detailed tables, convergence checks, and step-by-step equations in tabs."
        )
    with g2:
        st.markdown("**Speed tips**")
        st.markdown(
            "- The first load of a page can take a few seconds.\n"
            "- The projectile angle scan is the slowest part. Tick it only when needed.\n"
            "- Number boxes and sliders stay in sync — type an exact value or drag, whichever is quicker.\n"
            "- Use the Dark mode toggle (top right) anytime; charts re-colour instantly."
        )
    with g3:
        st.markdown("**Limits of the models**")
        st.markdown(
            "- Balls are rigid, the ground is flat, and friction is ignored except for drag.\n"
            "- The 1D collision diagram draws balls larger than their true size; the model treats them as points.\n"
            "- The heat page assumes steady state and constant conductivity.\n"
            "- Results are for learning and checking hand calculations."
        )

st.caption("Use the sidebar to move between pages at any time.")
render_footer()
