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
MONOGRAM_SVG = """
<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="36" height="36" rx="9" fill="#4C8BF5" fill-opacity="0.14" stroke="#4C8BF5" stroke-opacity="0.4" stroke-width="1.2"/>
  <path d="M6 18C9 10 12 10 15 18C18 26 21 26 24 18C26 12.5 28.5 12.5 30 18" stroke="#4C8BF5" stroke-width="2.2" stroke-linecap="round"/>
  <circle cx="24" cy="18" r="2.2" fill="#F59E0B"/>
</svg>
"""

SIMS = [
    {
        "title": "Fourier Series",
        "icon": "〰️",
        "topic": "Signals",
        "difficulty": "Intermediate",
        "desc": "Build periodic signals from harmonics, animate convergence, and inspect amplitude and phase spectra.",
        "file": "pages/fourier.py",
        "featured": True,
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
        "desc": "Compare real-gas isotherms, critical points, and Maxwell constructions across 8 presets.",
        "file": "pages/van_der_Waals_gas.py",
        "featured": False,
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
</style>
"""
apply_css(HOME_CSS)

# ---------------------------------------------------------------------------
# Header & Theme Toggle
# ---------------------------------------------------------------------------
top_left, top_right = st.columns([5, 1], vertical_alignment="center")
with top_left:
    st.markdown(
        f"""
        <div class="ps-brand-row">
          {MONOGRAM_SVG}
          <h1 class="ps-brand-name">PhysSim</h1>
        </div>
        <p class="ps-hero-sub">
          Interactive physics simulations for signals, mechanics, heat transfer, and real gases.
          Adjust parameters, inspect live plots, and verify the underlying equations.
        </p>
        """,
        unsafe_allow_html=True,
    )
with top_right:
    theme_toggle(key="home_theme_toggle")

# ---------------------------------------------------------------------------
# Filter Bar
# ---------------------------------------------------------------------------
topics = ["All", "Signals", "Mechanics", "Heat", "Gases"]
selected_topic = st.segmented_control(
    "Filter by topic",
    options=topics,
    default="All",
    label_visibility="collapsed",
)

filtered_sims = [
    s for s in SIMS if selected_topic in (None, "All") or s["topic"] == selected_topic
]

st.write("")

# ---------------------------------------------------------------------------
# Simulation Catalog Grid (3-column card layout)
# ---------------------------------------------------------------------------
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
                    f"""
                    <div class="ps-card-title">
                      <span>{sim['icon']}</span>
                      <span>{sim['title']}</span>
                    </div>
                    <p class="ps-card-desc">{sim['desc']}</p>
                    <div class="ps-card-tags">
                      {topic_badge}
                      {diff_badge}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Open simulation",
                    key=f"open_{sim['file']}",
                    type="primary" if sim["featured"] else "secondary",
                    use_container_width=True,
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
    with g2:
        st.markdown(
            "**2. Inspect plots & metrics**\n\n"
            "Read the primary visualization first, then check key metrics directly below."
        )
    with g3:
        st.markdown(
            "**3. Explore tabs & equations**\n\n"
            "Open detailed tables, convergence checks, and step-by-step equations in tabs."
        )

render_footer()
