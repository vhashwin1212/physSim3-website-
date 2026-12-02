import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import streamlit as st

st.set_page_config(page_title="Heat conduction", layout="wide")
st.title("Steady heat conduction through a multilayer wall")

MATERIALS = {
    "Custom": None,
    "Brick": 0.7,
    "Concrete": 1.4,
    "Glass": 1.0,
    "Wood": 0.15,
    "Fibreglass insulation": 0.04,
    "Aluminium": 205.0,
}

LAYER_COLORS = [
    "#f4a261", "#90be6d", "#4d908e", "#577590",
    "#f9c74f", "#c97bde", "#81c784", "#ef476f",
]

with st.sidebar:
    st.header("Boundary conditions")

    T_left = st.slider("Left-face temperature (°C)", -40.0, 250.0, 100.0, 1.0)
    T_right = st.slider("Right-face temperature (°C)", -40.0, 250.0, 25.0, 1.0)
    A = st.slider("Cross-sectional area A (m²)", 0.1, 100.0, 10.0, 0.1)

    st.header("Wall layers")
    n_layers = st.slider("Number of layers", 1, 8, 3)

    layers = []

    for i in range(n_layers):
        st.divider()
        st.subheader(f"Layer {i + 1}")

        material = st.selectbox(
            "Material",
            list(MATERIALS.keys()),
            key=f"material_{i}",
            index=1 if i == 0 else 0,
        )

        default_k = MATERIALS[material] if MATERIALS[material] is not None else 0.8
        k = st.slider(
            "Thermal conductivity k (W/m·K)",
            0.01, 400.0, float(default_k), 0.01,
            key=f"k_{i}",
        )

        thickness_cm = st.slider(
            "Thickness (cm)",
            0.5, 100.0, 10.0, 0.5,
            key=f"L_{i}",
        )

        layers.append({
            "name": material if material != "Custom" else f"Custom layer {i + 1}",
            "k": k,
            "L": thickness_cm / 100.0,
        })

# ------------------------------------------------------------------
# Physics
# ------------------------------------------------------------------
L_total = sum(layer["L"] for layer in layers)

if L_total <= 0:
    st.error("Total wall thickness must be greater than zero.")
    st.stop()

# Thermal resistance of each layer: R_i = L_i / (k_i A)
R_layers = np.array([layer["L"] / (layer["k"] * A) for layer in layers])
R_total = R_layers.sum()

dT = T_left - T_right
q = dT / R_total
flux = q / A

# Temperature at the start of each layer
T_interfaces = [T_left]
for R_layer in R_layers:
    T_interfaces.append(T_interfaces[-1] - q * R_layer)

# Piecewise-linear temperature profile
x_points = np.cumsum([0.0] + [layer["L"] for layer in layers])
T_points = np.array(T_interfaces)

x_fine = np.linspace(0.0, L_total, 1000)
T_fine = np.interp(x_fine, x_points, T_points)

R_value = L_total / (
    sum(layer["L"] for layer in layers) /
    sum(layer["L"] / layer["k"] for layer in layers)
)

# ------------------------------------------------------------------
# Layered wall diagram
# ------------------------------------------------------------------
def draw_multilayer_wall(ax):
    Tmin = min(T_left, T_right)
    Tmax = max(T_left, T_right)

    if abs(Tmax - Tmin) < 1e-6:
        Tmax = Tmin + 1.0

    x_start = 0.0

    for i, layer in enumerate(layers):
        width = layer["L"]
        color = LAYER_COLORS[i % len(LAYER_COLORS)]

        ax.add_patch(Rectangle(
            (x_start, 0), width, 1,
            facecolor=color,
            edgecolor="black",
            linewidth=1.5,
            alpha=0.85,
        ))

        ax.text(
            x_start + width / 2, 0.5,
            f"{layer['name']}\n"
            f"L = {layer['L'] * 100:.1f} cm\n"
            f"k = {layer['k']:g} W/m·K",
            ha="center", va="center",
            fontsize=8.5,
            color="black",
            wrap=True,
        )

        x_start += width

    # Heat-flow arrows
    direction = 1 if q >= 0 else -1
    arrow_start = -0.15 if direction > 0 else L_total + 0.15
    arrow_end = L_total + 0.15 if direction > 0 else -0.15

    for y in (0.25, 0.5, 0.75):
        ax.annotate(
            "", xy=(arrow_end, y), xytext=(arrow_start, y),
            arrowprops=dict(arrowstyle="-|>", lw=2.5, color="black"),
        )

    # Interface temperatures
    for x_val, T_val in zip(x_points, T_interfaces):
        ax.plot(x_val, 1.08, marker="o", color="black", markersize=4)
        ax.text(
            x_val, 1.13,
            f"{T_val:.1f} °C",
            ha="center", va="bottom",
            fontsize=9,
        )

    ax.text(
        L_total / 2, -0.16,
        f"Heat flow q = {q:,.1f} W",
        ha="center", va="top",
        fontsize=12,
        fontweight="bold",
        color="darkred",
    )

    ax.set_xlim(-0.35, L_total + 0.35)
    ax.set_ylim(-0.35, 1.35)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(
        "Multilayer wall (not to vertical scale; layer widths are to scale)",
        fontsize=11,
    )


st.subheader("Layered wall diagram")
fig_wall, ax_wall = plt.subplots(figsize=(11, 4.5))
draw_multilayer_wall(ax_wall)
fig_wall.tight_layout()
st.pyplot(fig_wall)

st.caption(
    "Each layer has its own thermal resistance. The same heat flow passes "
    "through every layer in steady state, but the temperature drop is larger "
    "across layers with higher thermal resistance."
)

# ------------------------------------------------------------------
# Temperature profile
# ------------------------------------------------------------------
st.subheader("Temperature profile through the wall")

fig_T, ax_T = plt.subplots(figsize=(10, 4.8))

ax_T.plot(
    x_fine * 100, T_fine,
    color="tab:red", linewidth=2.8,
    label="Temperature T(x)",
)

# Layer boundaries
for x_val in x_points[1:-1]:
    ax_T.axvline(
        x_val * 100,
        color="gray", linestyle="--", linewidth=1,
    )

# Interface temperature markers
ax_T.plot(
    x_points * 100, T_points,
    "o", color="black", markersize=5,
    label="Layer interfaces",
)

ax_T.set_xlabel("Distance through wall x (cm)")
ax_T.set_ylabel("Temperature (°C)")
ax_T.grid(alpha=0.3)
ax_T.legend(fontsize=9)

fig_T.tight_layout()
st.pyplot(fig_T)

st.caption(
    "The temperature is linear within each layer, but its slope changes at "
    "each interface because each material has a different thermal conductivity."
)

# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------
st.subheader("Results")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total heat flow q", f"{q:,.1f} W")
c2.metric("Heat flux q/A", f"{flux:,.2f} W/m²")
c3.metric("Total thermal resistance", f"{R_total:.4f} K/W")
c4.metric("Total wall thickness", f"{L_total * 100:.1f} cm")

st.subheader("Layer-by-layer breakdown")

layer_data = []

for i, layer in enumerate(layers):
    layer_data.append({
        "Layer": i + 1,
        "Material": layer["name"],
        "Thickness (cm)": layer["L"] * 100,
        "k (W/m·K)": layer["k"],
        "Thermal resistance (K/W)": R_layers[i],
        "Temperature drop (°C)": abs(q * R_layers[i]),
        "Left interface (°C)": T_interfaces[i],
        "Right interface (°C)": T_interfaces[i + 1],
    })

st.dataframe(layer_data, use_container_width=True)

st.subheader("Equations used")

st.latex(r"R_i = \frac{L_i}{k_i A}")
st.latex(r"R_{\mathrm{total}} = \sum_{i=1}^{N} R_i")
st.latex(r"q = \frac{T_{\mathrm{left}} - T_{\mathrm{right}}}{R_{\mathrm{total}}}")
st.latex(r"\Delta T_i = qR_i")
st.latex(r"T(x) \text{ is linear within each layer}")

st.caption(
    "In a series wall, the heat flow is the same through every layer. "
    "The layer with the largest thermal resistance causes the largest "
    "temperature drop and therefore limits heat transfer the most."
)
