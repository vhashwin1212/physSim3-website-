import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Pendulum simulator", layout="wide")
st.title("Simple pendulum")

with st.sidebar:
    st.header("Inputs")
    L = st.slider("Length L (m)", 0.1, 5.0, 1.0, 0.05)
    theta0 = st.slider("Starting angle (degrees)", 1.0, 90.0, 20.0, 1.0)
    g_mult = st.slider("Gravity (multiple of Earth g)", 0.1, 3.0, 1.0, 0.01)
    damping = st.slider("Damping b (1/s)", 0.0, 1.0, 0.0, 0.01)
    t_end = st.slider("Time to simulate (s)", 5.0, 60.0, 20.0, 1.0)

g = g_mult * 9.81
th0 = np.radians(theta0)

# Equation of motion: theta'' = -(g/L) sin(theta) - b theta'
# Solved with RK4 (small fixed time step).
dt = 0.001
n = int(t_end / dt)
t = np.linspace(0.0, t_end, n + 1)
theta = np.zeros(n + 1)
omega = np.zeros(n + 1)
theta[0], omega[0] = th0, 0.0


def accel(th, om):
    return -(g / L) * np.sin(th) - damping * om


for i in range(n):
    th, om = theta[i], omega[i]
    k1t, k1w = om, accel(th, om)
    k2t, k2w = om + 0.5 * dt * k1w, accel(th + 0.5 * dt * k1t, om + 0.5 * dt * k1w)
    k3t, k3w = om + 0.5 * dt * k2w, accel(th + 0.5 * dt * k2t, om + 0.5 * dt * k2w)
    k4t, k4w = om + dt * k3w, accel(th + dt * k3t, om + dt * k3w)
    theta[i + 1] = th + dt / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
    omega[i + 1] = om + dt / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)

# Energy per kg (height measured from the lowest point)
v = L * omega
h = L * (1 - np.cos(theta))
E_kin = 0.5 * v**2
E_pot = g * h
E_tot = E_kin + E_pot

# Period: time between successive upward zero-crossings of theta
crossings = np.where((theta[:-1] < 0) & (theta[1:] >= 0))[0]
if len(crossings) >= 2:
    period = float(np.mean(np.diff(t[crossings])))
else:
    period = None

T_small = 2 * np.pi * np.sqrt(L / g)
T_used = period if period is not None else T_small

# Largest speed in the run, used to scale the velocity arrows
v_max = float(np.max(np.abs(v))) if np.max(np.abs(v)) > 0 else 1.0


# ------------------------------------------------------------------
# Diagrams of the pendulum at 0, T/4, T/2, 3T/4
# ------------------------------------------------------------------
def state_at(time_s):
    """Angle (rad) and angular speed (rad/s) at a given time."""
    idx = int(np.clip(round(time_s / dt), 0, n))
    return theta[idx], omega[idx]


def draw_pendulum(ax, th, om, label):
    """Draw pivot, string, bob, angle arc and velocity arrow.
    th = 0 means hanging straight down."""
    bob = (L * np.sin(th), -L * np.cos(th))
    ax.plot([0, 0], [0, -L * 1.15], color="lightgray", lw=1, ls="--")
    ax.plot([0, bob[0]], [0, bob[1]], color="black", lw=2.5)
    ax.plot(0, 0, "ko", ms=6)
    r = 0.08 * max(L, 0.5)
    ax.add_patch(plt.Circle(bob, r, color="tab:blue", zorder=3))

    # Arc showing the angle from the vertical
    arc_t = np.linspace(0, th, 40)
    arc_r = 0.3 * L
    ax.plot(arc_r * np.sin(arc_t), -arc_r * np.cos(arc_t),
            color="tab:red", lw=1.2)
    ax.text(arc_r * np.sin(th / 2) * 1.6, -arc_r * np.cos(th / 2) * 1.6,
            f"{np.degrees(th):.1f}°", color="tab:red", fontsize=11,
            ha="center", va="center")

    # Velocity arrow: tangent to the path, length proportional to speed.
    # Direction of motion is (cos th, sin th) times the signed speed L*om.
    v_t = L * om
    length = 0.6 * L * (v_t / v_max)
    dx, dy = np.cos(th), np.sin(th)
    if abs(length) > 1e-6:
        tip = (bob[0] + length * dx, bob[1] + length * dy)
        ax.annotate("", xy=tip, xytext=bob,
                    arrowprops=dict(arrowstyle="-|>", color="tab:green", lw=2.5))
        ax.text(tip[0] + 0.05 * L, tip[1] + 0.05 * L,
                f"v = {v_t:+.2f} m/s", color="tab:green",
                fontsize=11, ha="left", va="bottom")
    else:
        ax.text(bob[0] + 0.1 * L, bob[1] + 0.1 * L, "v = 0 m/s",
                color="tab:green", fontsize=11, ha="left", va="bottom")

    lim = 1.7 * L
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-1.5 * L, 0.5 * L)
    ax.set_aspect("equal")
    ax.set_title(label, fontsize=12.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


st.subheader("Pendulum at four moments")
moments = [
    (0.0, "t = 0"),
    (T_used / 4, "t = T/4"),
    (T_used / 2, "t = T/2"),
    (3 * T_used / 4, "t = 3T/4"),
]
fig_d, axes = plt.subplots(1, 4, figsize=(17.5, 4.5))   # 25% larger than before
for ax, (tm, lab) in zip(axes, moments):
    th_m, om_m = state_at(tm)
    draw_pendulum(ax, th_m, om_m, f"{lab} = {tm:.2f} s")
fig_d.tight_layout()
st.pyplot(fig_d)

if period is None:
    st.caption("Not enough swings were found in the simulated time, so the "
               "small-angle period is used for T. Increase the time to simulate.")
else:
    st.caption(f"T is the measured period, {period:.3f} s. The green arrow is the "
               "bob's velocity, tangent to the path, and its length is proportional "
               "to speed.")

# Table of the numbers shown in the diagrams
rows = []
for tm, lab in moments:
    th_m, om_m = state_at(tm)
    rows.append({"Moment": lab, "Time (s)": round(tm, 3),
                 "Angle (deg)": round(float(np.degrees(th_m)), 2),
                 "Speed (m/s)": round(float(L * om_m), 3)})
st.table(rows)

# ------------------------------------------------------------------
# Angle and energy over time
# ------------------------------------------------------------------
st.subheader("Angle and energy over time")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax1.plot(t, np.degrees(theta), color="tab:blue")
ax1.set_ylabel("Angle (degrees)")
ax1.axhline(0, color="gray", lw=0.8)
ax1.grid(alpha=0.3)

ax2.plot(t, E_kin, label="kinetic per kg", color="tab:red")
ax2.plot(t, E_pot, label="potential per kg", color="tab:green")
ax2.plot(t, E_tot, label="total per kg", color="black", lw=1.5)
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Energy per kg (J/kg)")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8)
fig.tight_layout()
st.pyplot(fig)

c1, c2 = st.columns(2)
if period is not None:
    c1.metric("Measured period (s)", f"{period:.3f}")
else:
    c1.metric("Measured period (s)", "not enough swings")
c2.metric("Small-angle period (s)", f"{T_small:.3f}")

st.caption("With damping = 0 the total energy stays flat. Large starting angles "
           "make the period longer than the small-angle value.")
st.divider()
with st.expander("Show the equations (optional)"):
    st.latex(r"\ddot\theta = -\frac{g}{L}\sin\theta - b\,\dot\theta"
             r"\quad \text{(equation of motion with damping } b\text{)}")
    st.latex(r"\sin\theta \approx \theta \;\Rightarrow\; \ddot\theta = -\frac{g}{L}\,\theta"
             r"\quad \text{(small angle)}")
    st.latex(r"T_0 = 2\pi\sqrt{\frac{L}{g}}")
    st.latex(rf"T_0 = 2\pi\sqrt{{\frac{{{L:.2f}}}{{{g:.2f}}}}} = {T_small:.3f}\ \mathrm{{s}}")
    st.latex(r"v = L\,\dot\theta, \qquad h = L(1-\cos\theta)")
    st.latex(r"E_k = \tfrac{1}{2}v^2, \qquad E_p = g\,h, \qquad E_{\text{total}} = E_k + E_p")
    st.latex(r"\text{Solved numerically with RK4, step } \Delta t = 0.001\ \mathrm{s}")
