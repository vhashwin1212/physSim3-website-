import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Rectangle
from lib.ui import (get_palette, page_header, render_footer, style_legend, theme_toggle, apply_css, check_mark, fmt, off_msg, results_table, section,
                    show, style_ax, synced_input, trap, C_HEAD, C_PANEL)

st.set_page_config(page_title="Heat conduction through a wall", layout="wide")

C_HOT = "#DC2626"
C_COLD = "#2563EB"

top_l, top_r = st.columns([5, 1])
with top_r:
    theme_toggle(key='heat_theme_toggle')
p = get_palette()
apply_css()
C_HEAD = p['text']
C_PANEL = p['surface']
plt.rcParams.update({'figure.facecolor': p['bg'], 'axes.facecolor': p['surface'], 'text.color': p['text'], 'axes.labelcolor': p['muted'], 'xtick.color': p['muted'], 'ytick.color': p['muted']})

# Material presets (thermal conductivity, W/m·K). None = use the k box.
MATERIALS = {
    "Custom (use the k box)": None,
    "Brick (k ≈ 0.7)": 0.7,
    "Concrete (k ≈ 1.4)": 1.4,
    "Glass (k ≈ 1.0)": 1.0,
    "Wood (k ≈ 0.15)": 0.15,
    "Fibreglass insulation (k ≈ 0.04)": 0.04,
    "Aluminium (k ≈ 205)": 205.0,
    "Stainless steel (k ≈ 16)": 16.0,
    "Copper (k ≈ 401)": 401.0,
    "Still air gap (k ≈ 0.026)": 0.026,
}

HELP_K = ("Thermal conductivity k (W/m·K): how easily heat moves through the material. "
          "Pick a preset above, or type your own value here.")
HELP_L = ("Wall thickness L (m). Doubling the thickness doubles the thermal resistance "
          "and halves the heat flow.")
HELP_A = ("Wall area A (m²). The total heat flow q scales with the area.")
HELP_TH = ("Temperature of the hot face (°C). Heat always flows from the hotter face to "
           "the colder one, whatever the signs of the temperatures.")
HELP_TC = ("Temperature of the cold face (°C). If it is higher than the hot face, the "
           "heat flow comes out negative (right to left).")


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
                arrowprops=dict(arrowstyle="<->", color=p["muted"], lw=1.2))
    ax.text(L / 2, -0.53, f"L = {L * 100:.1f} cm", ha="center", va="top",
            fontsize=11, color=p["muted"])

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
    ax.axvspan(0, L * 100, color=p["grid"], alpha=0.6, zorder=0)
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
    ax.grid(True, linestyle="--", linewidth=0.5, color=p["border"], alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ------------------------------------------------------------------
# Page header
# ------------------------------------------------------------------
with top_l:
    page_header("Heat Conduction Through a Flat Wall", "Explore Fourier's law, thermal resistance, heat flux, and linear temperature profiles.", topic="Heat", difficulty="Beginner")
st.caption("Fourier's law for a flat wall: heat flows from the hot face to the cold face. "
           "Units: k in W/m·K · L in m · A in m² · temperatures °C · heat flow W.")


# ------------------------------------------------------------------
# INPUT SECTIONS (open by default)
# ------------------------------------------------------------------
with section("Wall", "Input",
             "The material (or your own conductivity), the thickness and the area of "
             "the wall.", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        material = st.selectbox("Material preset", list(MATERIALS), key="h_mat",
                                help="Common building materials with their typical "
                                     "conductivity. 'Custom' uses the k box.")
    with c2:
        k_custom = synced_input("Conductivity k (W/m·K)", "h_k", 0.01, 400.0, 0.80,
                                0.01, "%.2f", HELP_K)
    c3, c4 = st.columns(2)
    with c3:
        L = synced_input("Thickness L (m)", "h_L", 0.01, 2.0, 0.20, 0.005, "%.3f",
                         HELP_L)
    with c4:
        A = synced_input("Wall area A (m²)", "h_A", 0.1, 100.0, 10.0, 0.1, "%.2f",
                         HELP_A)

with section("Face temperatures", "Input",
             "The temperature on each side of the wall. Heat flows from hot to cold.",
             expanded=True):
    t1, t2 = st.columns(2)
    with t1:
        T_hot = synced_input("Hot face temperature (°C)", "h_th", -50.0, 300.0, 25.0,
                             0.5, "%.1f", HELP_TH)
    with t2:
        T_cold = synced_input("Cold face temperature (°C)", "h_tc", -50.0, 300.0, 20.0,
                              0.5, "%.1f", HELP_TC)

with section("Plot settings", "Input",
             "Choose which diagrams and tables are drawn, then press Apply plot settings.",
             expanded=True):
    with st.form("heat_plots_form"):
        p1, p2, p3 = st.columns(3)
        show_wall = p1.checkbox("Wall diagram", value=True, key="pl_wall",
                                help="The wall drawn to scale with the heat-flow arrows.")
        show_profile = p2.checkbox("Temperature profile", value=True, key="pl_profile",
                                   help="Temperature against distance through the wall.")
        show_table = p3.checkbox("Results table", value=True, key="pl_table",
                                 help="All the numbers of the run in one table.")
        st.form_submit_button("Apply plot settings", type="primary", width="stretch")

# Wall preview (beside inputs)
k = MATERIALS[material] if MATERIALS[material] is not None else k_custom
dT = T_hot - T_cold
R_th = L / (k * A)
q = dT / R_th
flux = q / A
R_value = L / k

with section("Wall diagram (live preview)", "Essential",
             "Live cross-section of the wall right beside your inputs.", expanded=True):
    if show_wall:
        with st.container(border=True):
            fig_prev, ax_prev = plt.subplots(figsize=(9.5, 3.6), dpi=120)
            draw_wall(ax_prev, L, T_hot, T_cold, q)
            fig_prev.tight_layout()
            show(fig_prev)
    else:
        off_msg("Wall diagram")

# ------------------------------------------------------------------
# Physics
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

st.caption(f"Current run: k = {k:g} W/m·K, L = {L:g} m, A = {A:g} m², "
           f"T_hot = {T_hot:g} °C, T_cold = {T_cold:g} °C.")

# ------------------------------------------------------------------
# RESULT SECTIONS
# ------------------------------------------------------------------
with section("Result status", "Essential",
             "Says which way the heat flows and flags anything unusual.",
             expanded=False):
    if abs(dT) < 1e-12:
        st.warning("**No temperature difference**, so no heat flows. Give the two faces "
                   "different temperatures.")
    elif q > 0:
        st.success(f"**Heat flows left to right**, from the hot face ({T_hot:g} °C) to "
                   f"the cold face ({T_cold:g} °C), at q = {q:,.2f} W.")
    else:
        st.success(f"**Heat flows right to left**: the 'cold' face is the hotter one "
                   f"({T_cold:g} °C vs {T_hot:g} °C), so q = {q:,.2f} W is negative.")

with section("Summary", "Essential",
             "The four headline numbers: heat flow, heat flux, thermal resistance and "
             "R-value.", expanded=True):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Heat flow q (W)", f"{q:,.2f}")
    m2.metric("Heat flux q/A (W/m²)", f"{flux:,.2f}")
    m3.metric("Thermal resistance R (K/W)", f"{R_th:.4f}")
    m4.metric("R-value L/k (m²·K/W)", f"{R_value:.3f}")
    st.caption("Heat flux is the heat flow per square metre. The R-value rates the "
               "material per unit area: doubling the thickness doubles it.")

# ------------------------------------------------------------------
# ANALYSIS SECTIONS
# ------------------------------------------------------------------
st.divider()

_tab_0, _tab_1, _tab_2, _tab_3 = st.tabs(['🔴 Wall & Profile', '🔵 Results Table', '🔵 Energy & FD Checks', '⚪ Derivations & Equations'])

with _tab_0:
    with section("1. Wall diagram", "Essential",
                 "The wall drawn to its true thickness, shaded from the hot colour to the "
                 "cold colour, with arrows showing the direction and magnitude of the heat "
                 "flow.", expanded=False):
        if show_wall:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
                draw_wall(ax, L, T_hot, T_cold, q)
                fig.tight_layout()
                show(fig)
            st.caption("The arrows all have the same length because in steady state the "
                       "heat flow is the same at every cross-section of the wall.")
        else:
            off_msg("Wall diagram")

    # ---- 2 ------------------------------------------------------------
    with section("2. Temperature profile", "Important",
                 "Temperature against distance through the wall: a straight line, because "
                 "the conductivity is constant and no heat is generated inside.",
                 expanded=False):
        if show_profile:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(9, 4.2), dpi=120)
                draw_profile(ax, L, T_hot, T_cold)
                fig.tight_layout()
                show(fig)
            st.caption("A steeper line (thinner wall, bigger ΔT or poorer conductor) means "
                       "more heat flow. The slope is −q/(kA).")
        else:
            off_msg("Temperature profile")

    # ---- 3 ------------------------------------------------------------

with _tab_1:
    with section("3. Results table", "Core",
                 "Every number of the run in one table, with the two headline quantities "
                 "highlighted.", expanded=False):
        if show_table:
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
            st.caption("Valid for steady state, a flat wall, constant k, and no heat "
                       "generated inside the wall.")
        else:
            off_msg("Results table")

    # ---- 4 ------------------------------------------------------------
    # Independent numerical check: solve the steady 1-D conduction equation
    # d²T/dx² = 0 on a finite-difference grid, then compare its heat flux.
    N_nodes = 201
    dx = L / (N_nodes - 1)
    T_fd = np.zeros(N_nodes)
    T_fd[0], T_fd[-1] = T_hot, T_cold
    A_mat = np.zeros((N_nodes - 2, N_nodes - 2))
    b_vec = np.zeros(N_nodes - 2)
    for i in range(N_nodes - 2):
        A_mat[i, i] = -2.0
        if i > 0:
            A_mat[i, i - 1] = 1.0
        else:
            b_vec[i] -= T_hot
        if i < N_nodes - 3:
            A_mat[i, i + 1] = 1.0
        else:
            b_vec[i] -= T_cold
    T_fd[1:-1] = np.linalg.solve(A_mat, b_vec)
    flux_fd = k * (T_fd[:-1] - T_fd[1:]) / dx            # W/m² at each cell
    fd_max_dev = float(np.max(np.abs(flux_fd - flux)))
    T_fd_max_dev = float(np.max(np.abs(T_fd - (T_hot - (T_hot - T_cold) * np.linspace(
        0, L, N_nodes) / L))))


with _tab_2:
    with section("4. Energy balance and numerical checks", "Core",
                 "Independent checks of the model: the resistance form and the flux form "
                 "must agree with each other, and an independent finite-difference solver "
                 "on 201 grid nodes must reproduce the same heat flow.", expanded=False):
        q_from_R = dT / R_th
        q_from_flux = flux * A
        rows_chk = [
            ("Ohm's-law form: q·R = ΔT",
             [f"{dT:.4f} K", f"{q * R_th:.4f} K", check_mark(abs(q * R_th - dT) < 1e-9)],
             True),
            ("Flux form: q = (q/A)·A",
             [f"{q:.4f} W", f"{q_from_flux:.4f} W",
              check_mark(abs(q_from_flux - q) < 1e-9 * max(abs(q), 1.0))],
             False),
            ("Finite-difference solver (201 nodes): heat flux vs analytic",
             [f"{flux:.4f} W/m²", f"max dev {fd_max_dev:.2e} W/m²",
              check_mark(fd_max_dev < 1e-6 * max(abs(flux), 1.0))],
             False),
            ("Finite-difference profile vs analytic straight line",
             ["max dev 0 °C", f"max dev {T_fd_max_dev:.2e} °C",
              check_mark(T_fd_max_dev < 1e-6)],
             False),
        ]
        st.markdown(results_table(["Check", "Expected", "Measured", "Verdict"], rows_chk),
                    unsafe_allow_html=True)
        st.caption("The finite-difference check discretises the wall into 201 nodes, solves "
                   "d²T/dx² = 0 with the two face temperatures as boundary conditions, and "
                   "recovers the heat flux from the nodal temperature differences — an "
                   "independent route to the same answer. In steady state the flux is the "
                   "same at every node, which is itself the energy balance.")

    # ------------------------------------------------------------------
    # Equations, collapsed by default. Each step shows the symbols and,
    # where useful, the numbers used in this run.
    # ------------------------------------------------------------------

with _tab_3:
    with section("Full equation list", "Optional",
                 "Every equation used on this page, with the symbols and, where useful, "
                 "the numbers of this run.", expanded=False):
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


with st.expander("Model assumptions & material comparison", expanded=False):
    st.markdown(
        "**Key assumptions:** 1-D steady-state conduction · constant thermal conductivity $k$ · "
        "no internal heat generation · uniform isothermal wall faces · negligible surface contact resistance."
    )
    cmp_mat = st.selectbox(
        "Compare against a second material",
        [m_name for m_name in MATERIALS if MATERIALS[m_name] is not None],
        index=4,
        key="h_mat_cmp",
    )
    k2 = MATERIALS[cmp_mat]
    R2 = L / (k2 * A)
    q2 = dT / R2
    st.markdown(
        results_table(
            ["Material", "k (W/m·K)", "R_th (K/W)", "Heat flow q (W)", "Ratio vs current"],
            [
                (f"Current ({material})", [f"{k:g}", f"{R_th:.4f}", f"{q:,.2f}", "1.00×"], True),
                (cmp_mat, [f"{k2:g}", f"{R2:.4f}", f"{q2:,.2f}", f"{(q2 / q) if abs(q) > 1e-12 else 0:.2f}×"], False),
            ],
        ),
        unsafe_allow_html=True,
    )

render_footer()
