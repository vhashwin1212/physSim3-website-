import streamlit as st

st.set_page_config(page_title="Physics Simulations Lab", layout="wide")

C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"

PAGE_CSS = """
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(120deg, #1E3A8A 0%, #0F766E 100%);
       color: white; border-radius: 16px; padding: 26px 30px; margin-bottom: 10px;
       box-shadow: 0 4px 16px rgba(15,23,42,0.15);}
.hero h1 {color: white; margin: 0 0 6px 0; font-size: 2.1rem; line-height: 1.2;}
.hero p {color: #E0F2FE; margin: 0; font-size: 1.04rem;}
.feat {background: linear-gradient(120deg, #0F766E 0%, #134E4A 55%, #1E3A8A 100%);
       color: white; border-radius: 16px; padding: 22px 28px; margin-bottom: 8px;
       box-shadow: 0 4px 16px rgba(15,23,42,0.18);}
.feat .badge {display: inline-block; background: rgba(255,255,255,0.16);
              border: 1px solid rgba(255,255,255,0.4); padding: 2px 12px;
              border-radius: 999px; font-size: 0.76rem; font-weight: 700;
              letter-spacing: 0.6px; color: #CCFBF1;}
.feat h2 {color: white; margin: 10px 0 6px 0; font-size: 1.65rem; line-height: 1.2;}
.feat .why {color: #99F6E4; margin: 0 0 10px 0; font-size: 1.0rem;}
.feat ul {margin: 0; padding-left: 20px; color: #E6FFFA; font-size: 0.97rem;
          line-height: 1.7; columns: 2; column-gap: 32px;}
.feat ul li {break-inside: avoid;}
.feat .meta {margin-top: 12px; font-size: 0.85rem; color: #A5F3FC;}
@media (max-width: 720px) {
  .feat ul {columns: 1;}
  .feat h2 {font-size: 1.3rem;}
}
.stat {background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px;
       padding: 12px 14px; text-align: center;}
.stat .num {font-size: 1.6rem; font-weight: 800; color: #1E293B;}
.stat .lbl {font-size: 0.85rem; color: #64748B;}
.sim-top {border-left: 6px solid var(--accent); border-radius: 10px;
          padding: 10px 14px 4px 14px; background: #FFFFFF;}
.sim-icon {font-size: 1.8rem; line-height: 1;}
.sim-title {font-weight: 800; font-size: 1.25rem; color: #1E293B; margin-top: 4px;}
.sim-sub {color: #64748B; font-size: 0.95rem; margin-bottom: 6px;}
.sim-list {margin: 0 0 6px 0; padding-left: 18px; color: #334155; font-size: 0.95rem;
           line-height: 1.6;}
.step {background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px;
       padding: 14px 16px; height: 100%;}
.step .n {display: inline-block; width: 28px; height: 28px; line-height: 28px;
          text-align: center; border-radius: 50%; background: #1E3A8A; color: white;
          font-weight: 700; margin-bottom: 6px;}
.step .t {font-weight: 700; color: #1E293B; margin-bottom: 2px;}
.step .d {color: #475569; font-size: 0.93rem;}
.h2 {font-size: 1.3rem; font-weight: 800; color: #1E293B; margin: 6px 0 8px 0;}
@media (max-width: 640px) {
  .hero h1 {font-size: 1.6rem;}
  .stat .num {font-size: 1.3rem;}
}
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Hero
# ------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>Physics Simulations Lab</h1>
  <p>Interactive simulations for mechanics, waves and heat. Enter values, press
  <b>Simulate</b>, then read the diagrams, tables and equations.</p>
</div>
""", unsafe_allow_html=True)

# Quick facts about the site
s1, s2, s3, s4 = st.columns(4)
for col, num, lbl in [
    (s1, "6", "simulation pages"),
    (s2, "6", "max balls in collisions"),
    (s3, "3", "drag models in projectiles"),
    (s4, "50", "max harmonics in Fourier"),
]:
    col.markdown(f"<div class='stat'><div class='num'>{num}</div>"
                 f"<div class='lbl'>{lbl}</div></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Featured simulation — the deepest simulation on the site
# ------------------------------------------------------------------
st.markdown("""
<div class="feat">
  <span class="badge">★ FEATURED SIMULATION</span>
  <h2>🧪 Van der Waals gas — our most in-depth simulation</h2>
  <p class="why">Why do gases liquefy, and why does a spray can get cold? Twenty-one analysis
  sections take the ideal-gas law apart and rebuild it as a real gas.</p>
  <ul>
    <li>Ideal vs real gas, liquid–vapour transition and the Maxwell equal-area construction</li>
    <li>P–T phase diagram with triple points and a critical-point explorer</li>
    <li>Piston experiment, particle-level gas box and the Joule–Thomson effect</li>
    <li>Carnot and Otto cycles, isothermal work, entropy and heat capacities</li>
    <li>8 preset gases (CO₂, N₂, O₂, H₂, He, Ar, H₂O, NH₃) or your own a and b</li>
    <li>Compare with Redlich–Kwong, Peng–Robinson and measured data</li>
  </ul>
  <div class="meta">21 analysis sections · every one opens separately with its own brief and equations</div>
</div>
""", unsafe_allow_html=True)
f1, f2, f3 = st.columns([1.5, 1, 1.5])
with f2:
    if st.button("Open Van der Waals gas  →", key="open_feat",
                 width="stretch", type="primary"):
        st.switch_page("pages/van_der_Waals_gas.py")

# ------------------------------------------------------------------
# Simulation cards (each opens its page when the button is pressed)
# ------------------------------------------------------------------
st.divider()
st.markdown("<div class='h2'>Choose a simulation</div>", unsafe_allow_html=True)
st.caption("Click a card's button to open that simulation.")

SIMS = [
    {
        "title": "Projectile Lab",
        "sub": "Bouncing projectile with drag and wind",
        "icon": "🚀",
        "accent": "#16A34A",
        "file": "pages/projectile.py",
        "points": [
            "Speed, angle, gravity, restitution, drag and wind",
            "No drag, linear drag and quadratic drag compared",
            "Summary cards, results table and trajectory plots",
            "Optional best-angle scan",
        ],
    },
    {
        "title": "Collisions: 1D and 2D",
        "sub": "Two to six balls colliding on a line or in a plane",
        "icon": "⚪",
        "accent": "#2563EB",
        "file": "pages/collisions.py",
        "points": [
            "Mass, position and velocity of each ball in one table",
            "Start, inspect and end diagrams with a time slider",
            "Optional square walls and centre-of-mass view",
            "Collision log with CSV download",
        ],
    },
    {
        "title": "Simple pendulum",
        "sub": "Swinging pendulum with optional damping",
        "icon": "🕰️",
        "accent": "#9333EA",
        "file": "pages/pendulum.py",
        "points": [
            "Length, starting angle, gravity and damping",
            "Diagrams at 0, T/4, T/2 and 3T/4 with velocity arrows",
            "Angle and energy over time",
            "Measured period against the small-angle period",
        ],
    },
    {
        "title": "Fourier series",
        "sub": "Build a periodic wave from its harmonics",
        "icon": "〰️",
        "accent": "#EA580C",
        "file": "pages/fourier.py",
        "points": [
            "Square, sawtooth, triangle, or custom segments",
            "Add up to 50 harmonics and watch the sum converge",
            "Amplitude and phase spectrum",
            "Full equation with your values",
        ],
    },
    {
        "title": "Heat through a wall",
        "sub": "Steady heat flow through a flat wall",
        "icon": "🧱",
        "accent": "#DC2626",
        "file": "pages/heat_through_wall.py",
        "points": [
            "Material presets or your own conductivity",
            "Wall drawn to scale with heat-flow arrows",
            "Temperature profile and thermal resistance",
            "Equations explained step by step",
        ],
    },
]

cols = st.columns(2)
for i, sim in enumerate(SIMS):
    with cols[i % 2]:
        with st.container(border=True):
            items = "".join(f"<li>{p}</li>" for p in sim["points"])
            st.markdown(
                f"""<div class="sim-top" style="--accent:{sim['accent']};">
  <div class="sim-icon">{sim['icon']}</div>
  <div class="sim-title">{sim['title']}</div>
  <div class="sim-sub">{sim['sub']}</div>
  <ul class="sim-list">{items}</ul>
</div>""",
                unsafe_allow_html=True)
            if st.button(f"Open {sim['title']}  →", key=f"open_{i}",
                         width="stretch", type="primary"):
                st.switch_page(sim["file"])

# ------------------------------------------------------------------
# How to use
# ------------------------------------------------------------------
st.divider()
st.markdown("<div class='h2'>How to use any page</div>", unsafe_allow_html=True)
steps = [
    ("Pick a simulation", "Click its card above, or use the sidebar menu."),
    ("Set the inputs", "Type values in the boxes. Each box takes two decimal places."),
    ("Press Simulate", "Nothing is recalculated until you press the button."),
    ("Read the results", "Summary cards, diagrams and tables update together."),
    ("Open the extras", "Equations, logs and extra graphs are collapsed by default."),
]
step_cols = st.columns(len(steps))
for idx, (title, desc) in enumerate(steps):
    with step_cols[idx]:
        st.markdown(
            f"<div class='step'><span class='n'>{idx + 1}</span>"
            f"<div class='t'>{title}</div><div class='d'>{desc}</div></div>",
            unsafe_allow_html=True)

# ------------------------------------------------------------------
# Tips and limits
# ------------------------------------------------------------------
st.divider()
t1, t2 = st.columns(2)
with t1:
    with st.container(border=True):
        st.markdown("**Speed tips**")
        st.markdown(
            "- The first load of a page can take a few seconds.\n"
            "- The projectile angle scan is the slowest part. Tick it only when needed.\n"
            "- Press Simulate again after changing any value."
        )
with t2:
    with st.container(border=True):
        st.markdown("**Limits of the models**")
        st.markdown(
            "- Balls are rigid, the ground is flat, and friction is ignored except for drag.\n"
            "- The 1D collision diagram draws balls larger than their true size; the model treats them as points.\n"
            "- The heat page assumes steady state and constant conductivity.\n"
            "- Results are for learning and checking hand calculations."
        )

st.caption("Use the sidebar to move between pages at any time.")
