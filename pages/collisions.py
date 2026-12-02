import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Collisions", layout="wide")
st.title("One-dimensional collision of two balls")

C1 = "#1f77b4"      # ball 1: blue
C2 = "#ff7f0e"      # ball 2: orange
C_IMPACT = "#d62728"

# ------------------------------------------------------------------
# Preset scenarios: each one sets all the sliders
# ------------------------------------------------------------------
PRESETS = {
    "Custom (use sliders)": None,
    "Equal masses, elastic (e = 1)": dict(
        m1=1.0, m2=1.0, x1=-5.0, x2=5.0, u1=3.0, u2=-1.0, e=1.0, t_end=10.0),
    "Heavy ball hits light ball": dict(
        m1=5.0, m2=1.0, x1=-5.0, x2=0.0, u1=3.0, u2=0.0, e=0.8, t_end=10.0),
    "Perfectly inelastic (e = 0)": dict(
        m1=2.0, m2=1.0, x1=-5.0, x2=5.0, u1=4.0, u2=-2.0, e=0.0, t_end=10.0),
    "Both moving toward each other": dict(
        m1=1.0, m2=1.0, x1=-6.0, x2=6.0, u1=2.0, u2=-2.0, e=0.5, t_end=10.0),
}

DEFAULTS = dict(m1=2.0, m2=1.0, x1=-5.0, x2=5.0, u1=4.0, u2=-2.0,
                e=0.8, t_end=10.0)
for key, val in DEFAULTS.items():
    st.session_state.setdefault(key, val)


def apply_preset():
    """Copy a preset's values into the slider settings."""
    p = PRESETS[st.session_state["preset"]]
    if p is not None:
        for key, val in p.items():
            st.session_state[key] = val


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Scenario")
    st.selectbox("Preset scenario", list(PRESETS.keys()),
                 key="preset", on_change=apply_preset)
    st.header("Inputs")
    m1 = st.slider("Mass of ball 1, m₁ (kg)", 0.1, 10.0, step=0.1, key="m1")
    m2 = st.slider("Mass of ball 2, m₂ (kg)", 0.1, 10.0, step=0.1, key="m2")
    x1_0 = st.slider("Start position of ball 1, x₁ (m)", -10.0, 10.0,
                     step=0.5, key="x1")
    x2_0 = st.slider("Start position of ball 2, x₂ (m)", -10.0, 10.0,
                     step=0.5, key="x2")
    u1 = st.slider("Velocity of ball 1, u₁ (m/s)", -10.0, 10.0,
                   step=0.5, key="u1")
    u2 = st.slider("Velocity of ball 2, u₂ (m/s)", -10.0, 10.0,
                   step=0.5, key="u2")
    e = st.slider("Restitution e (0 = sticks, 1 = elastic)", 0.0, 1.0,
                  step=0.05, key="e")
    t_end = st.slider("Time to simulate (s)", 1.0, 30.0, step=0.5, key="t_end")

# ------------------------------------------------------------------
# Physics
#   gap          d0 = x2 - x1          (m)
#   closing rate rel = u1 - u2         (m/s)
#   Balls meet when d0 and rel have the same sign.
#   Impact time  tc = d0 / rel
# ------------------------------------------------------------------
d0 = x2_0 - x1_0
rel = u1 - u2
t = np.linspace(0.0, t_end, 1200)

overlap = abs(d0) < 1e-9
approaching = (not overlap) and (d0 * rel > 0)
collide = approaching
tc = d0 / rel if approaching else None
xc = x1_0 + u1 * tc if approaching else None

warning_msg = None
if overlap:
    warning_msg = ("The balls start at the same position, so they are "
                   "overlapping. Move one ball so the gap is not zero.")
    collide = False
elif rel == 0:
    warning_msg = ("Both balls have the same velocity, so the gap never "
                   "closes and they never collide.")
    collide = False
elif not approaching:
    warning_msg = ("The balls are moving apart, so they never collide. "
                   "They must move toward each other.")
    collide = False
elif tc > t_end:
    warning_msg = (f"The impact happens at t = {tc:.2f} s, after the simulated "
                   f"time of {t_end:.1f} s. Increase the time to simulate.")
    collide = False

if collide:
    P = m1 * u1 + m2 * u2
    v1 = (P - m2 * e * rel) / (m1 + m2)
    v2 = v1 + e * rel

    x1 = np.where(t < tc, x1_0 + u1 * t, xc + v1 * (t - tc))
    x2 = np.where(t < tc, x2_0 + u2 * t, xc + v2 * (t - tc))
    KE = np.where(t < tc,
                  0.5 * m1 * u1**2 + 0.5 * m2 * u2**2,
                  0.5 * m1 * v1**2 + 0.5 * m2 * v2**2)
else:
    x1 = x1_0 + u1 * t
    x2 = x2_0 + u2 * t
    KE = np.full_like(t, 0.5 * m1 * u1**2 + 0.5 * m2 * u2**2)


# ------------------------------------------------------------------
# Diagram helper: two balls with mass labels and velocity arrows
# ------------------------------------------------------------------
def draw_state(ax, vels, masses, colors, title):
    """Schematic balls at fixed positions. Arrow length shows speed,
    ball size shows mass. Colours match the plots below."""
    xs = [-1.0, 1.0]
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axhline(0, color="gray", lw=1)
    for idx, (x, v, m, col) in enumerate(zip(xs, vels, masses, colors)):
        r = 0.25 + 0.08 * np.sqrt(m)
        ax.add_patch(plt.Circle((x, r), r, color=col, alpha=0.85))
        ax.text(x, r, f"{idx + 1}", ha="center", va="center",
                color="white", fontsize=13, fontweight="bold")
        ax.text(x, -0.45, f"m{idx + 1} = {m:.2f} kg", ha="center", fontsize=10)

        y_arrow = 2 * r + 0.35
        L = 0.15 * v
        if abs(v) > 1e-9:
            ax.annotate("", xy=(x + L, y_arrow), xytext=(x, y_arrow),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.5))
        ax.text(x + L / 2, y_arrow + 0.25, f"u = {v:+.2f} m/s"
                if title.startswith("Just before") else f"v = {v:+.2f} m/s",
                ha="center", fontsize=10, color=col, fontweight="bold")

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-0.8, 2.6)
    ax.set_yticks([])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# ------------------------------------------------------------------
# Warnings
# ------------------------------------------------------------------
if warning_msg:
    st.warning(warning_msg)

# ------------------------------------------------------------------
# Diagrams at the top
# ------------------------------------------------------------------
st.subheader("Diagrams")
fig_d, (ax_b, ax_a) = plt.subplots(1, 2, figsize=(12, 3.8))
colors = [C1, C2]

if collide:
    draw_state(ax_b, [u1, u2], [m1, m2], colors,
               "Just before collision (u = velocity before)")
    draw_state(ax_a, [v1, v2], [m1, m2], colors,
               "Just after collision (v = velocity after)")
else:
    draw_state(ax_b, [u1, u2], [m1, m2], colors,
               "Just before (no collision happens)")
    draw_state(ax_a, [u1, u2], [m1, m2], colors,
               "Velocities stay the same")

fig_d.suptitle("Schematic, not to scale. Arrow length = speed, "
               "ball size = mass.", fontsize=10, y=0.02)
fig_d.tight_layout()
st.pyplot(fig_d)
plt.close(fig_d)

# ------------------------------------------------------------------
# Plots with units on every axis
# ------------------------------------------------------------------
st.subheader("Positions and kinetic energy over time")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

ax1.plot(t, x1, color=C1, lw=2, label="ball 1")
ax1.plot(t, x2, color=C2, lw=2, label="ball 2")
if collide:
    ax1.axvline(tc, color="gray", ls=":", lw=1)
    ax1.plot(tc, xc, "o", color=C_IMPACT, ms=9, zorder=5,
             label=f"collision at t = {tc:.2f} s, x = {xc:.2f} m")
ax1.set_ylabel("Position x (m)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=9)

ax2.plot(t, KE, color="black", lw=2, label="total kinetic energy")
if collide:
    ax2.axvline(tc, color="gray", ls=":", lw=1)
ax2.set_xlabel("Time t (s)")
ax2.set_ylabel("Kinetic energy (J)")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=9)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# ------------------------------------------------------------------
# Physics equations, with the current numbers substituted
# ------------------------------------------------------------------
st.subheader("Equations")
st.latex(r"\text{Momentum:}\quad m_1 u_1 + m_2 u_2 = m_1 v_1 + m_2 v_2")
st.latex(r"\text{Restitution:}\quad e = \frac{v_2 - v_1}{u_1 - u_2}")
st.latex(r"\text{Impact time:}\quad t_c = \frac{x_2(0) - x_1(0)}{u_1 - u_2}")

if collide:
    P0 = m1 * u1 + m2 * u2
    st.latex(rf"\text{{Momentum before}} = {m1:.2f}({u1:.2f}) + {m2:.2f}({u2:.2f})"
             rf" = {P0:.2f}\ \mathrm{{kg\,m/s}}")
    st.latex(rf"v_1 = \frac{{m_1 u_1 + m_2 u_2 - m_2 e (u_1 - u_2)}}{{m_1 + m_2}}"
             rf" = {v1:.2f}\ \mathrm{{m/s}}")
    st.latex(rf"v_2 = v_1 + e(u_1 - u_2) = {v2:.2f}\ \mathrm{{m/s}}")
    st.latex(rf"t_c = \frac{{{d0:.2f}}}{{{rel:.2f}}} = {tc:.2f}\ \mathrm{{s}}")

# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------
if collide:
    P1 = m1 * v1 + m2 * v2
    K0 = 0.5 * m1 * u1**2 + 0.5 * m2 * u2**2
    K1 = 0.5 * m1 * v1**2 + 0.5 * m2 * v2**2
    closing_after = v2 - v1
    closing_before = rel
    loss_pct = 100 * (1 - K1 / K0) if K0 > 0 else 0.0

    st.subheader("Results")
    st.table([
        {"Quantity": "Momentum (kg·m/s)", "Before": f"{P0:.2f}",
         "After": f"{P1:.2f}"},
        {"Quantity": "Kinetic energy (J)", "Before": f"{K0:.2f}",
         "After": f"{K1:.2f}"},
        {"Quantity": "Ball 1 velocity (m/s)", "Before": f"{u1:.2f}",
         "After": f"{v1:.2f}"},
        {"Quantity": "Ball 2 velocity (m/s)", "Before": f"{u2:.2f}",
         "After": f"{v2:.2f}"},
    ])

    c1, c2, c3 = st.columns(3)
    c1.metric("Collision time (s)", f"{tc:.2f}")
    c2.metric("Kinetic energy lost (%)", f"{loss_pct:.2f}")
    c3.metric("Restitution check, (v₂−v₁)/(u₁−u₂)",
              f"{closing_after / closing_before:.2f}")

    st.caption(f"Momentum change = {P1 - P0:.2f} kg·m/s (should be 0). The "
               f"restitution check should equal e = {e:.2f}. With e = 1 no "
               "energy is lost; with e = 0 the balls stick together.")
