import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Rectangle

st.set_page_config(page_title="Heat conduction through a wall", layout="wide")

C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"
C_HOT = "#DC2626"
C_COLD = "#2563EB"

PAGE_CSS = """
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.res-card {background:#F8FAFC; border-radius:12px; padding:14px 16px;
           box-shadow:0 1px 6px rgba(15,23,42,0.06); border:1px solid #E2E8F0;
           overflow-x:auto;}
.res-table {width:100%; border-collapse:collapse; font-size:1.02rem;}
.res-table th {background:HEAD; color:white; text-align:left; padding:10px 12px;
               font-size:0.98rem; white-space:nowrap;}
.res-table th.num {text-align:right;}
.res-table td {padding:9px 12px; border-bottom:1px solid #E2E8F0; color:#1E293B;}
.res-table td.num {text-align:right; font-variant-numeric:tabular-nums; font-weight:600;
                   white-space:nowrap;}
.res-table tr.key td {background:#FEF2F2; font-weight:700; color:#991B1B;}
@media (max-width: 640px) {
  .res-table {font-size:0.9rem;}
  .res-table th, .res-table td {padding:7px 8px;}
}
</style>
""".replace("HEAD", C_HEAD)
st.markdown(PAGE_CSS, unsafe_allow_html=True)

# Material presets (thermal conductivity, W/m·K). None = use the k box.
MATERIALS = {
    "Custom (use the k box)": None,
    "Brick (k ≈ 0.7)": 0.7,
    "Concrete (k ≈ 1.4)": 1.4,
    "Glass (k ≈ 1.0)": 1.0,
    "Wood (k ≈ 0.15)": 0.15,
    "Fibreglass insulation (k ≈ 0.04)": 0.04,
    "Aluminium (k ≈ 205)": 205.0,
}


def results_table(headers, rows):
    """Styled HTML table in a scrollable card. Rows are (label, [cells], is_key)."""
    head = "".join(
        f"<th>{h}</th>" if i == 0 else f"<th class='num'>{h}</th>"
        for i, h in enumerate(headers))
    body = ""
    for label, cells, key in rows:
        cls = " class='key'" if key else ""
        tds = f"<td>{label}</td>" + "".join(
            f"<td class='num'>{c}</td>" for c in cells)
        body += f"<tr{cls}>{tds}</tr>"
    return ("<div class='res-card'><table class='res-table'><thead><tr>"
            + head + "</tr></thead><tbody>" + body + "</tbody></table></div>")


def draw_wall(ax, L, T_hot, T_cold, q):
    """Wall drawn to true thickness, shaded from hot to cold, with the heat flow arrows."""
    ax.set_facecolor(C_PANEL)
    lo, hi = min(T_hot, T_cold), max(T_hot, T_cold)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    grad = np.linspace(T_hot, T_cold, 300).reshape(1, -1)
    ax.imshow(grad, extent=[0, L, 0, 1], cmap="RdBu_r", vmin=lo, vmax=hi,
              aspect="auto", origin="lower", zorder=1)
    ax.add_patch(Rectangle((0, 0), L, 1, fill=False, edgecolor=C_HEAD, lw=2.0, zorder=2))

    pad = max(L, 0.1) * 0.5
    ax.set_xlim(-pad * 1.6, L + pad * 1.6)
    ax.set_ylim(-0.75, 1.3)

    d = 1 if q >= 0 else -1
    x_from = -pad * 0.6 if d > 0 else L + pad * 0.6
    x_to = L + pad * 0.6 if d > 0 else -pad * 0.6
    for y in (0.25, 0.5, 0.75):
        ax.annotate("", xy=(x_to, y), xytext=(x_from, y),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.4",
                                    color=C_HEAD, lw=2.6, shrinkA=0, shrinkB=0),
                    zorder=3)

    ax.text(L / 2, 1.1, f"Heat flow q = {q:,.1f} W", ha="center", va="bottom",
            fontsize=14, fontweight="bold", color=C_HEAD)

    ax.text(0, -0.06, f"Hot face\n{T_hot:g} °C", ha="center", va="top",
            fontsize=12, fontweight="bold", color=C_HOT)
    ax.text(L, -0.06, f"Cold face\n{T_cold:g} °C", ha="center", va="top",
            fontsize=12, fontweight="bold", color=C_COLD)

    ax.annotate("", xy=(L, -0.5), xytext=(0, -0.5),
                arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.2))
    ax.text(L / 2, -0.53, f"L = {L * 100:.1f} cm", ha="center", va="top",
            fontsize=11, color="#334155")

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Wall drawn to scale", fontsize=13, fontweight="bold",
                 color=C_HEAD, pad=8)


def draw_profile(ax, L, T_hot, T_cold):
    """Straight temperature line through the wall."""
    ax.set_facecolor(C_PANEL)
    x = np.linspace(0.0, L, 200)
    T_prof = T_hot - (T_hot - T_cold) * x / L
    ax.axvspan(0, L * 100, color="#E2E8F0", alpha=0.6, zorder=0)
    ax.plot(x * 100, T_prof, color=C_HEAD, lw=2.5, zorder=3)
    ax.plot([0, L * 100], [T_hot, T_cold], "o", color=C_HOT, ms=7, zorder=4)
    ax.text(0, T_hot, f"  {T_hot:g} °C", va="bottom", ha="left",
            fontsize=11, color=C_HOT, fontweight="bold")
    ax.text(L * 100, T_cold, f"{T_cold:g} °C  ", va="bottom", ha="right",
            fontsize=11, color=C_COLD, fontweight="bold")
    lo, hi = min(T_hot, T_cold), max(T_hot, T_cold)
    pad = max(1.0, 0.15 * (hi - lo))
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(0, L * 100)
    ax.set_xlabel("Distance through the wall x (cm)", fontsize=11)
    ax.set_ylabel("Temperature T (°C)", fontsize=11)
    ax.set_title("Temperature profile (steady state)", fontsize=12,
                 fontweight="bold", color=C_HEAD)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ------------------------------------------------------------------
# Page header
# ------------------------------------------------------------------
st.title("Steady heat conduction through a flat wall")
st.caption("Fourier's law for a flat wall: heat flows from the hot face to the cold face.")

# ------------------------------------------------------------------
# Inputs: grouped boxes, submitted together with one Simulate button
# ------------------------------------------------------------------
with st.form("heat_form"):
    with st.container(border=True):
        st.markdown("**Wall**")
        c1, c2, c3, c4 = st.columns(4)
        material = c1.selectbox("Material preset", list(MATERIALS), key="h_mat")
        k_custom = c2.number_input("Conductivity k (W/m·K)", min_value=0.01,
                                   max_value=400.0, value=0.80, step=0.01,
                                   key="h_k")
        L = c3.number_input("Thickness L (m)", min_value=0.01, max_value=2.0,
                            value=0.20, step=0.01, key="h_L")
        A = c4.number_input("Wall area A (m²)", min_value=0.1, max_value=100.0,
                            value=10.0, step=0.01, key="h_A")

    with st.container(border=True):
        st.markdown("**Face temperatures**")
        t1, t2 = st.columns(2)
        T_hot = t1.number_input("Hot face temperature (°C)", min_value=-50.0,
                                max_value=300.0, value=25.0, step=0.01, key="h_th")
        T_cold = t2.number_input("Cold face temperature (°C)", min_value=-50.0,
                                 max_value=300.0, value=20.0, step=0.01, key="h_tc")

    submitted = st.form_submit_button("▶ Simulate", type="primary",
                                      use_container_width=True)

# ------------------------------------------------------------------
# Physics (unchanged)
#   q = k A (T_hot - T_cold) / L        heat flow (W)
#   R = L / (k A)                       thermal resistance (K/W)
#   R-value = L / k                     (m²·K/W)
# ------------------------------------------------------------------
k = MATERIALS[material] if MATERIALS[material] is not None else k_custom
dT = T_hot - T_cold
R_th = L / (k * A)
q = dT / R_th
flux = q / A
R_value = L / k

st.caption(f"Last run: k = {k:g} W/m·K, L = {L:g} m, A = {A:g} m², "
           f"T_hot = {T_hot:g} °C, T_cold = {T_cold:g} °C.")

# ------------------------------------------------------------------
# Summary cards
# ------------------------------------------------------------------
st.divider()
st.subheader("Summary")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Heat flow q (W)", f"{q:,.2f}")
m2.metric("Heat flux q/A (W/m²)", f"{flux:,.2f}")
m3.metric("Thermal resistance R (K/W)", f"{R_th:.4f}")
m4.metric("R-value L/k (m²·K/W)", f"{R_value:.3f}")
if q < 0:
    st.caption("q is negative, so the heat flows from right to left (the cold face is hotter).")
else:
    st.caption("q is positive, so the heat flows from left to right.")

# ------------------------------------------------------------------
# Diagrams: wall to scale, then the temperature profile
# ------------------------------------------------------------------
st.divider()
st.subheader("Diagrams")

with st.container(border=True):
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
    draw_wall(ax, L, T_hot, T_cold, q)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with st.container(border=True):
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=120)
    draw_profile(ax, L, T_hot, T_cold)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ------------------------------------------------------------------
# Results table
# ------------------------------------------------------------------
st.divider()
st.subheader("Results")
rows = [
    ("Heat flow q (W)", [f"{q:,.2f}"], True),
    ("Heat flux q/A (W/m²)", [f"{flux:,.2f}"], True),
    ("Temperature difference ΔT (K)", [f"{dT:,.2f}"], False),
    ("Thermal resistance R = L/(kA) (K/W)", [f"{R_th:.4f}"], False),
    ("R-value L/k (m²·K/W)", [f"{R_value:.4f}"], False),
    ("Conductivity k (W/m·K)", [f"{k:g}"], False),
    ("Thickness L (m)", [f"{L:g}"], False),
    ("Area A (m²)", [f"{A:g}"], False),
]
st.markdown(results_table(["Quantity", "Value"], rows), unsafe_allow_html=True)
st.caption("Valid for steady state, a flat wall, constant k, and no heat generated inside the wall.")

# ------------------------------------------------------------------
# Equations, collapsed by default. Each step shows the symbols and,
# where useful, the numbers used in this run.
# ------------------------------------------------------------------
st.divider()
with st.expander("Show the equations (optional)"):
    st.markdown("**1. Fourier's law (heat conduction)**")
    st.latex(r"q = -kA\frac{dT}{dx}")
    st.markdown(
        "where $q$ is the heat flow (W), $k$ the thermal conductivity (W/m·K), "
        "$A$ the area (m²), and $dT/dx$ the temperature gradient (K/m). "
        "The minus sign means heat flows towards lower temperature."
    )

    st.markdown("**2. Steady state with no heat generation**")
    st.markdown(
        "In steady state the heat flow is the same at every cross-section, so "
        "$q$ is constant. Integrating Fourier's law across the wall gives:"
    )
    st.latex(r"q = \frac{k\,A\,(T_{hot} - T_{cold})}{L}")
    st.latex(rf"q = \frac{{{k:g}\times{A:g}\times({dT:g})}}{{{L:g}}} = {q:,.2f}\ \mathrm{{W}}")

    st.markdown("**3. Temperature profile**")
    st.markdown("Because $k$ is constant, the temperature falls in a straight line:")
    st.latex(r"T(x) = T_{hot} - \frac{T_{hot} - T_{cold}}{L}\,x, \qquad 0 \le x \le L")

    st.markdown("**4. Thermal resistance**")
    st.markdown(
        "Heat flow has the form $q = \\Delta T / R_{th}$, like Ohm's law with "
        "temperature difference in place of voltage and heat flow in place of current."
    )
    st.latex(r"R_{th} = \frac{L}{k\,A}, \qquad q = \frac{\Delta T}{R_{th}}")
    st.latex(rf"R_{{th}} = \frac{{{L:g}}}{{{k:g}\times{A:g}}} = {R_th:.4f}\ \mathrm{{K/W}}")

    st.markdown("**5. R-value (insulation rating per unit area)**")
    st.latex(r"R_{\text{value}} = \frac{L}{k} \quad \text{(m}^2\text{K/W)}")
    st.markdown(
        "A larger R-value means better insulation. Doubling the thickness doubles "
        "the R-value and halves the heat flow for the same temperatures."
    )

    st.markdown("**6. Composite wall (layers in series)**")
    st.markdown(
        "For several layers with thicknesses $L_i$ and conductivities $k_i$, the "
        "resistances add, so the same heat flow passes through every layer:"
    )
    st.latex(r"R_{total} = \sum_i \frac{L_i}{k_i A}, \qquad q = \frac{T_{hot} - T_{cold}}{R_{total}}")

    st.markdown("**Symbols used**")
    st.markdown(
        "| Symbol | Meaning | Unit |\n"
        "|---|---|---|\n"
        "| $q$ | heat flow | W |\n"
        "| $k$ | thermal conductivity | W/(m·K) |\n"
        "| $A$ | wall area | m² |\n"
        "| $L$ | wall thickness | m |\n"
        "| $T_{hot}, T_{cold}$ | face temperatures | °C (or K) |\n"
        "| $R_{th}$ | thermal resistance | K/W |\n"
    )
