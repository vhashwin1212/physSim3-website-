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


# ------------------------------------------------------------------
# Diagrams of the pendulum at 0, T/4, T/2, 3T/4
# ------------------------------------------------------------------
def theta_at(time_s):
    """Angle (rad) at a given time, read from the simulated series."""
    idx = int(np.clip(round(time_s / dt), 0, n))
    return theta[idx]


def draw_pendulum(ax, th, label):
    """Draw the pivot, string and bob at angle th (0 = hanging straight down)."""
    pivot = (0.0, 0.0)
    bob = (L * np.sin(th), -L * np.cos(th))
    ax.plot([0, 0], [0, -L * 1.15], color="lightgray", lw=1, ls="--")  # vertical ref
