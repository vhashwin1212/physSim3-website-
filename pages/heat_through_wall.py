"""Steady 1-D heat conduction through a flat wall."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import streamlit as st

from lib.ui import (
    apply_css,
    check_mark,
    fmt,
    get_palette,
    off_msg,
    page_header,
    render_footer,
    results_table,
    show,
    style_ax,
    synced_input,
    theme_toggle,
)

st.set_page_config(
    page_title="Heat Through a Wall — PhysSim",
    page_icon="🔥",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants & Material Presets
# ---------------------------------------------------------------------------
MATERIALS = {
    "Custom (use the k box)": None,
    "Brick (k ≈ 0.7)": 0.7,
    "Concrete (k ≈ 1.4)": 1.4,
    "Glass (k ≈ 1.0)": 1.0,
    "Wood (k ≈ 0.15)": 0.15,
    "Fibreglass insulation (k ≈ 0.04)": 0.04,
    "Aluminium (k ≈ 205)": 205.0,
}

HELP_K = "Thermal conductivity k in W/(m·K)."
HELP_L = "Wall thickness L in metres."
HELP_A = "Cross-sectional wall area A in m²."
HELP_TH = "Hot-side surface temperature in °C."
HELP_TC = "Cold-side surface temperature in °C."

# ---------------------------------------------------------------------------
# Header & Theme
# ---------------------------------------------------------------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="heat_theme_toggle")

p = get_palette()
apply_css()

with top_l:
    page_header(
        "Heat Conduction Through a Wall",
        "Compute steady-state 1-D heat flow, thermal resistance, and linear temperature profiles across materials.",
        topic="Heat",
        difficulty="Beginner",
    )

# ---------------------------------------------------------------------------
# 1. Top Control Card
# ---------------------------------------------------------------------------
def _on_material_change():
    val = MATERIALS.get(st.session_state["h_mat"])
    if val is not None:
        st.session_state["h_k_num"] = float(val)
        st.session_state["h_k_sl"] = float(val)


with st.container(border=True):
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.markdown("**Wall properties**")
        mat = st.selectbox(
            "Material preset",
            list(MATERIALS.keys()),
            index=1,
            key="h_mat",
            on_change=_on_material_change,
        )
        default_k = MATERIALS[mat] if MATERIALS[mat] is not None else 0.7
        k = synced_input("Conductivity k (W/m·K)", "h_k", 0.01, 400.0, float(default_k), 0.05, "%.2f", HELP_K)
        L = synced_input("Thickness L (m)", "h_L", 0.01, 2.0, 0.20, 0.01, "%.2f", HELP_L)

    with c_right:
        st.markdown("**Area & face temperatures**")
        A = synced_input("Wall area A (m²)", "h_A", 0.1, 100.0, 10.0, 0.5, "%.1f", HELP_A)
        T_hot = synced_input("Hot face T_hot (°C)", "h_th", -50.0, 300.0, 25.0, 1.0, "%.1f", HELP_TH)
        T_cold = synced_input("Cold face T_cold (°C)", "h_tc", -50.0, 300.0, 20.0, 1.0, "%.1f", HELP_TC)

    with st.form("heat_plots_form"):
        pf1, pf2, pf3, pf4 = st.columns([1, 1, 1, 1], vertical_alignment="center")
        pl_wall = pf1.checkbox("Wall diagram", value=True, key="pl_wall")
        pl_profile = pf2.checkbox("Temperature profile", value=True, key="pl_profile")
        pl_table = pf3.checkbox("Results table", value=True, key="pl_table")
        pf4.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Physics Calculation
# ---------------------------------------------------------------------------
dT = T_hot - T_cold
R_th = L / (k * A)
q = dT / R_th
flux = q / A
r_val = L / k

# Numerical 1-D finite-difference check (d²T/dx² = 0, 201 nodes)
N_nodes = 201
x_fd = np.linspace(0.0, L, N_nodes)
dx = x_fd[1] - x_fd[0]
A_mat = np.zeros((N_nodes, N_nodes))
b_vec = np.zeros(N_nodes)
A_mat[0, 0] = 1.0
b_vec[0] = T_hot
A_mat[-1, -1] = 1.0
b_vec[-1] = T_cold
for i in range(1, N_nodes - 1):
    A_mat[i, i - 1] = 1.0
    A_mat[i, i] = -2.0
    A_mat[i, i + 1] = 1.0
T_fd = np.linalg.solve(A_mat, b_vec)
T_exact_fd = T_hot - dT * (x_fd / L)
max_fd_err = float(np.max(np.abs(T_fd - T_exact_fd)))
q_fd = -k * A * float((T_fd[1] - T_fd[0]) / dx)
energy_ok = abs(q_fd - q) <= 1e-6 * max(abs(q), 1.0)

# ---------------------------------------------------------------------------
# 2. Main Visualization (Wall Diagram + Temperature Profile)
# ---------------------------------------------------------------------------
def draw_wall(ax, L_val, Th, Tc, q_val):
    grad = np.linspace(1.0, 0.0, 256).reshape(1, -1)
    ax.imshow(
        grad,
        extent=[0.0, L_val * 100.0, 0.0, 1.0],
        aspect="auto",
        cmap="RdBu_r",
        alpha=0.88,
        zorder=2,
    )
    rect = Rectangle(
        (0.0, 0.0),
        L_val * 100.0,
        1.0,
        fill=False,
        edgecolor=p["text"],
        linewidth=1.6,
        zorder=3,
    )
    ax.add_patch(rect)
    direction = 1.0 if q_val >= 0 else -1.0
    x_start = L_val * 100.0 * (0.2 if direction > 0 else 0.8)
    dx_arr = L_val * 100.0 * 0.6 * direction
    for y_pos in (0.25, 0.50, 0.75):
        ax.annotate(
            "",
            xy=(x_start + dx_arr, y_pos),
            xytext=(x_start, y_pos),
            arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=2.0),
            zorder=4,
        )
    ax.text(
        L_val * 100.0 * 0.04,
        0.90,
        f"T_hot = {Th:.1f} °C",
        color="#FFFFFF",
        fontsize=9.5,
        fontweight="bold",
        zorder=5,
    )
    ax.text(
        L_val * 100.0 * 0.96,
        0.90,
        f"T_cold = {Tc:.1f} °C",
        color="#FFFFFF",
        fontsize=9.5,
        fontweight="bold",
        ha="right",
        zorder=5,
    )
    ax.set_xlim(-L_val * 10.0, L_val * 110.0)
    ax.set_ylim(-0.08, 1.08)
    ax.set_yticks([])
    style_ax(ax, "Position through wall x (cm)", "", "Wall Cross-Section & Heat-Flow Direction")


def draw_profile(ax, L_val, Th, Tc):
    x_cm = np.linspace(0.0, L_val * 100.0, 200)
    T_line = Th - (Th - Tc) * (x_cm / (L_val * 100.0))
    ax.plot(x_cm, T_line, color=p["approx"], lw=2.5, label="Steady-state T(x)", zorder=3)
    ax.scatter(
        [0.0, L_val * 100.0],
        [Th, Tc],
        color=[p["highlight"], p["approx"]],
        s=55,
        zorder=4,
    )
    style_ax(ax, "Position x (cm)", "Temperature T (°C)", "Linear Temperature Profile T(x)")
    ax.legend(
        loc="best",
        frameon=True,
        facecolor=p["surface_alt"],
        edgecolor=p["border"],
        labelcolor=p["text"],
        fontsize=9.5,
    )


if pl_wall or pl_profile:
    with st.container(border=True):
        if pl_wall and pl_profile:
            vc1, vc2 = st.columns(2, gap="large")
            with vc1:
                fig1, ax1 = plt.subplots(figsize=(6.2, 4.0), dpi=130)
                draw_wall(ax1, L, T_hot, T_cold, q)
                fig1.tight_layout()
                show(fig1)
            with vc2:
                fig2, ax2 = plt.subplots(figsize=(6.2, 4.0), dpi=130)
                draw_profile(ax2, L, T_hot, T_cold)
                fig2.tight_layout()
                show(fig2)
        elif pl_wall:
            fig1, ax1 = plt.subplots(figsize=(10.5, 4.0), dpi=130)
            draw_wall(ax1, L, T_hot, T_cold, q)
            fig1.tight_layout()
            show(fig1)
        else:
            fig2, ax2 = plt.subplots(figsize=(10.5, 4.0), dpi=130)
            draw_profile(ax2, L, T_hot, T_cold)
            fig2.tight_layout()
            show(fig2)
else:
    off_msg("Wall diagram & Temperature profile")

# ---------------------------------------------------------------------------
# 3. Four Key Metric Cards
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("Heat flow q (W)", fmt(q, 2))
m2.metric("Heat flux q/A (W/m²)", fmt(flux, 2))
m3.metric("Thermal resistance R (K/W)", fmt(R_th, 4))
m4.metric("R-value L/k (m²·K/W)", fmt(r_val, 4))

st.write("")

# ---------------------------------------------------------------------------
# 4. Detailed Analysis Tabs
# ---------------------------------------------------------------------------
tab_res, tab_checks, tab_eq = st.tabs(["Results table", "Energy balance & checks", "Equations"])

with tab_res:
    if pl_table:
        rows = [
            ("Temperature difference ΔT", [f"{fmt(dT, 2)} °C"], False),
            ("Thermal conductivity k", [f"{fmt(k, 3)} W/(m·K)"], False),
            ("Wall thickness L", [f"{fmt(L, 3)} m"], False),
            ("Wall area A", [f"{fmt(A, 2)} m²"], False),
            ("Thermal resistance R_th", [f"{fmt(R_th, 5)} K/W"], False),
            ("R-value (L/k)", [f"{fmt(r_val, 4)} m²·K/W"], False),
            ("Heat flux q/A", [f"{fmt(flux, 2)} W/m²"], False),
            ("Total heat flow q", [f"{fmt(q, 2)} W"], True),
        ]
        st.markdown(results_table(["Quantity", "Value"], rows), unsafe_allow_html=True)
    else:
        off_msg("Results table")

with tab_checks:
    chk_rows = [
        ("201-node FD vs analytical T(x)", [f"{max_fd_err:.2e} °C", check_mark(max_fd_err < 1e-8)], False),
        ("FD flux vs Fourier's law q", [f"{fmt(q_fd, 3)} vs {fmt(q, 3)} W", check_mark(energy_ok)], True),
    ]
    st.markdown(results_table(["Verification check", "Comparison", "Status"], chk_rows), unsafe_allow_html=True)

with tab_eq:
    st.markdown("**Fourier's Law of Heat Conduction (1-D Steady State)**")
    st.latex(r"q = -k A \frac{dT}{dx} = k A \frac{T_{\text{hot}} - T_{\text{cold}}}{L}")
    st.markdown("**Thermal Resistance & R-Value**")
    st.latex(r"R_{\text{th}} = \frac{L}{k A}, \qquad R\text{-value} = \frac{L}{k}, \qquad q = \frac{\Delta T}{R_{\text{th}}}")
    st.markdown("**Linear Temperature Profile**")
    st.latex(r"T(x) = T_{\text{hot}} - (T_{\text{hot}} - T_{\text{cold}})\frac{x}{L}")

render_footer()
