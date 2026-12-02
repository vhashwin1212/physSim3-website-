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
# Solved with RK4 (small fixed time step), which is accurate for this problem.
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

# Energy per kg: kinetic + potential (height measured from lowest point)
v = L * omega
h = L * (1 - np.cos(theta))
E_kin = 0.5 * v**2
E_pot = g * h
E_tot = E_kin + E_pot

# Period estimate: time between successive upward zero-crossings of theta
crossings = np.where((theta[:-1] < 0) & (theta[1:] >= 0))[0]
if len(crossings) >= 2:
    period = np.mean(np.diff(t[crossings]))
else:
    period = None

# Small-angle period for comparison
T_small = 2 * np.pi * np.sqrt(L / g)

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
