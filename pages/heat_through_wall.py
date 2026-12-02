import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Heat conduction", layout="wide")
st.title("Steady heat conduction through a flat wall")

with st.sidebar:
    st.header("Inputs")
    L = st.slider("Wall thickness L (m)", 0.05, 1.0, 0.2, 0.01)
    k = st.slider("Thermal conductivity k (W/m·K)", 0.02, 400.0, 0.8, 0.02)
    A = st.slider("Wall area A (m²)", 0.5, 50.0, 10.0, 0.5)
    T_hot = st.slider("Hot face temperature (°C)", 0.0, 200.0, 25.0, 0.5)
    T_cold = st.slider("Cold face temperature (°C)", -20.0, 50.0, 20.0, 0.5)
    materials = {
        "Custom (use sliders)": None,
        "Brick (k ≈ 0.7)": 0.7,
        "Concrete (k ≈ 1.4)": 1.4,
        "Glass (k ≈ 1.0)": 1.0,
        "Wood (k ≈ 0.15)": 0.15,
        "Fibreglass insulation (k ≈ 0.04)": 0.04,
        "Aluminium (k ≈ 205)": 205.0,
    }
    st.caption("Pick a material to see its typical conductivity. "
               "Use the k slider for a custom value.")
    choice = st.selectbox("Material preset", list(materials.keys()))
    if materials[choice] is not None:
        k = materials[choice]
        st.write(f"Using k = {k:g} W/m·K from the preset.")

# ------------------------------------------------------------------
# Physics: Fourier's law, steady state, no heat generation
#   q = k * A * (T_hot - T_cold) / L      (heat flow, W)
#   T(x) = T_hot - (T_hot - T_cold) * x / L   (linear profile)
#   R = L / (k * A)                       (thermal resistance, K/W)
# ------------------------------------------------------------------
dT = T_hot - T_cold
R_th = L / (k * A)
q = dT / R_th                       # same as k*A*dT/L
x = np.linspace(0.0, L, 200)
T_profile = T_hot - dT * x / L

# Heat flux per unit area and R-value (imperial-style insulation rating, m²K/W)
flux = q / A
R_value = L / k

# ------------------------------------------------------------------
# Plot: temperature profile through the wall
# ------------------------------------------------------------------
st.subheader("Temperature profile through the wall")
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(x * 100, T_profile, color="tab:red", lw=2.5, label="temperature T(x)")
ax.axvline(0, color="gray", lw=1)
ax.axvline(L * 100, color="gray", lw=1)
ax.fill_between([0, L * 100], min(T_cold, T_hot) - 5, max(T_cold, T_hot) + 5,
                color="lightgray", alpha=0.25)
ax.text(0, T_hot, f"  hot face {T_hot:g} °C", va="bottom", fontsize=10)
ax.text(L * 100, T_cold, f"cold face {T_cold:g} °C  ", ha="right",
        va="bottom", fontsize=10)
ax.set_xlabel("Distance through the wall x (cm)")
ax.set_ylabel("Temperature (°C)")
ax.set_ylim(min(T_cold, T_hot) - 5, max(T_cold, T_hot) + 8)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="best")
fig.tight_layout()
st.pyplot(fig)

# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Heat flow q (W)", f"{q:,.1f}")
c2.metric("Heat flux q/A (W/m²)", f"{flux:,.1f}")
c3.metric("Thermal resistance R (K/W)", f"{R_th:.4f}")

st.subheader("Equations used")
st.latex(r"q = \frac{k\,A\,(T_{hot} - T_{cold})}{L}")
st.latex(r"T(x) = T_{hot} - \frac{(T_{hot} - T_{cold})}{L}\,x")
st.latex(r"R_{th} = \frac{L}{k\,A}")
st.latex(rf"q = \frac{{{k:g}\times{A:g}\times({dT:g})}}{{{L:g}}} = {q:,.2f}\ \mathrm{{W}}")

st.caption(f"R-value of this wall (L/k) = {R_value:.3f} m²·K/W. "
           "A higher R-value means better insulation. The temperature drops "
           "in a straight line only when k is constant and there is no heat "
           "generated inside the wall.")
