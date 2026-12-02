import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Collisions", layout="wide")
st.title("One-dimensional collision of two balls")

with st.sidebar:
    st.header("Inputs")
    m1 = st.slider("Mass of ball 1 (kg)", 0.1, 10.0, 2.0, 0.1)
    m2 = st.slider("Mass of ball 2 (kg)", 0.1, 10.0, 1.0, 0.1)
    x1_0 = st.slider("Start position of ball 1 (m)", -10.0, 10.0, -5.0, 0.5)
    x2_0 = st.slider("Start position of ball 2 (m)", -10.0, 10.0, 5.0, 0.5)
    u1 = st.slider("Velocity of ball 1 (m/s)", -10.0, 10.0, 4.0, 0.5)
    u2 = st.slider("Velocity of ball 2 (m/s)", -10.0, 10.0, -2.0, 0.5)
    e = st.slider("Restitution e (0 = sticks, 1 = elastic)", 0.0, 1.0, 0.8, 0.05)
    t_end = st.slider("Time to simulate (s)", 1.0, 30.0, 10.0, 0.5)

# ------------------------------------------------------------------
# Collision time: ball 1 must be moving toward ball 2 and start behind it
# ------------------------------------------------------------------
rel = u1 - u2                          # closing speed (positive = approaching)
collide = (rel > 0) and (x2_0 > x1_0)
t = np.linspace(0.0, t_end, 1200)

if collide:
    tc = (x2_0 - x1_0) / rel           # time when the two positions match
    xc = x1_0 + u1 * tc                # position of the collision

    # Momentum is conserved: m1*v1 + m2*v2 = P
    # Restitution: v2 - v1 = e * (u1 - u2)
    P = m1 * u1 + m2 * u2
    v1 = (P - m2 * e * rel) / (m1 + m2)
    v2 = v1 + e * rel

    x1 = np.where(t < tc, x1_0 + u1 * t, xc + v1 * (t - tc))
    x2 = np.where(t < tc, x2_0 + u2 * t, xc + v2 * (t - tc))
    KE = np.where(t < tc,
                  0.5 * m1 * u1**2 + 0.5 * m2 * u2**2,
                  0.5 * m1 * v1**2 + 0.5 * m2 * v2**2)
else:
    tc = None
    x1 = x1_0 + u1 * t
    x2 = x2_0 + u2 * t
    KE = np.full_like(t, 0.5 * m1 * u1**2 + 0.5 * m2 * u2**2)

# ------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------
st.subheader("Positions and kinetic energy over time")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

ax1.plot(t, x1, color="tab:blue", lw=2, label="ball 1")
ax1.plot(t, x2, color="tab:orange", lw=2, label="ball 2")
if collide:
    ax1.axvline(tc, color="gray", ls=":", lw=1)
    ax1.plot(tc, xc, "ro", ms=8, label="collision")
ax1.set_ylabel("Position (m)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=9)

ax2.plot(t, KE, color="black", lw=2)
if collide:
    ax2.axvline(tc, color="gray", ls=":", lw=1)
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Total kinetic energy (J)")
ax2.grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)

# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------
if not collide:
    st.info("The balls do not collide with these settings. Ball 1 must be "
            "behind ball 2 and moving faster toward it.")
else:
    P0 = m1 * u1 + m2 * u2
    P1 = m1 * v1 + m2 * v2
    K0 = 0.5 * m1 * u1**2 + 0.5 * m2 * u2**2
    K1 = 0.5 * m1 * v1**2 + 0.5 * m2 * v2**2
    closing_after = v2 - v1
    closing_before = u1 - u2

    st.subheader("Results")
    st.table([
        {"Quantity": "Momentum (kg m/s)", "Before": round(P0, 3),
         "After": round(P1, 3)},
        {"Quantity": "Kinetic energy (J)", "Before": round(K0, 3),
         "After": round(K1, 3)},
        {"Quantity": "Ball 1 velocity (m/s)", "Before": round(u1, 3),
         "After": round(v1, 3)},
        {"Quantity": "Ball 2 velocity (m/s)", "Before": round(u2, 3),
         "After": round(v2, 3)},
    ])

    c1, c2, c3 = st.columns(3)
    c1.metric("Collision time (s)", f"{tc:.3f}")
    c2.metric("Energy lost (%)", f"{100 * (1 - K1 / K0):.1f}" if K0 > 0 else "0.0")
    c3.metric("Restitution check", f"{closing_after / closing_before:.3f}")

    st.caption("Momentum stays the same in every case. The restitution check "
               "should equal the slider value e. With e = 1 no energy is lost; "
               "with e = 0 the balls stick together.")
