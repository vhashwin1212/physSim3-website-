"""Nonlinear simple pendulum simulator with optional viscous damping."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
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
    trap,
)

st.set_page_config(
    page_title="Simple Pendulum — PhysSim",
    page_icon="🕰️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DT = 0.001
G_EARTH = 9.81

HELP_L = "Pendulum length L in metres (0.1–5.0 m)."
HELP_G = "Gravity expressed as a multiple of Earth's g = 9.81 m/s²."
HELP_TH = "Initial release angle θ₀ in degrees (1°–90°)."
HELP_B = "Linear viscous damping coefficient b (1/s)."
HELP_TEND = "Total simulation duration in seconds."


# ---------------------------------------------------------------------------
# Physics Solver (RK4)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def simulate(L: float, g: float, th0_deg: float, damping: float, t_end: float):
    """Integrate d²θ/dt² = -(g/L) sin(θ) - b dθ/dt with fixed-step RK4."""
    n_steps = max(int(round(t_end / DT)), 10)
    t = np.linspace(0.0, n_steps * DT, n_steps + 1)
    theta = np.zeros(n_steps + 1)
    omega = np.zeros(n_steps + 1)
    theta[0] = np.radians(th0_deg)

    g_over_L = g / L

    def deriv(th, om):
        return om, -g_over_L * np.sin(th) - damping * om

    for i in range(n_steps):
        th, om = theta[i], omega[i]
        k1_th, k1_om = deriv(th, om)
        k2_th, k2_om = deriv(th + 0.5 * DT * k1_th, om + 0.5 * DT * k1_om)
        k3_th, k3_om = deriv(th + 0.5 * DT * k2_th, om + 0.5 * DT * k2_om)
        k4_th, k4_om = deriv(th + DT * k3_th, om + DT * k3_om)
        theta[i + 1] = th + (DT / 6.0) * (k1_th + 2 * k2_th + 2 * k3_th + k4_th)
        omega[i + 1] = om + (DT / 6.0) * (k1_om + 2 * k2_om + 2 * k3_om + k4_om)

    return t, theta, omega


# ---------------------------------------------------------------------------
# Header & Theme
# ---------------------------------------------------------------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="pen_theme_toggle")

p = get_palette()
apply_css()

with top_l:
    page_header(
        "Simple Pendulum Simulator",
        "Explore large-angle oscillations, viscous damping, phase snapshots, and energy conservation.",
        topic="Mechanics",
        difficulty="Beginner",
    )

# ---------------------------------------------------------------------------
# 1. Top Control Card
# ---------------------------------------------------------------------------
with st.container(border=True):
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Pendulum properties**")
        L = synced_input("Length L (m)", "pen_L", 0.1, 5.0, 1.0, 0.1, "%.2f", HELP_L)
        g_mult = synced_input("Gravity (× g_Earth)", "pen_g", 0.1, 3.0, 1.0, 0.1, "%.2f", HELP_G)
        t_end = synced_input("Simulation time (s)", "pen_tend", 5.0, 60.0, 20.0, 1.0, "%.1f", HELP_TEND)
    with c2:
        st.markdown("**Initial conditions & damping**")
        th0_deg = synced_input("Starting angle θ₀ (deg)", "pen_th", 1.0, 90.0, 20.0, 1.0, "%.1f", HELP_TH)
        b = synced_input("Damping b (1/s)", "pen_b", 0.0, 1.0, 0.0, 0.02, "%.2f", HELP_B)

    with st.form("plots_form"):
        pf1, pf2, pf3, pf4, pf5 = st.columns(5, vertical_alignment="center")
        pl_moments = pf1.checkbox("Four-moment diagrams", value=True, key="pl_moments")
        pl_table = pf2.checkbox("Moments table", value=True, key="pl_table")
        pl_energy = pf3.checkbox("Angle & energy plots", value=True, key="pl_energy")
        pl_curve = pf4.checkbox("Period vs amplitude", value=True, key="pl_curve")
        pf5.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Run Simulation & Derived Metrics
# ---------------------------------------------------------------------------
g = g_mult * G_EARTH
t, theta, omega = simulate(L, g, th0_deg, b, t_end)

v = L * omega
h = L * (1.0 - np.cos(theta))
E_kin = 0.5 * v**2
E_pot = g * h
E_tot = E_kin + E_pot

T0 = 2.0 * np.pi * np.sqrt(L / g)
th0_rad = np.radians(th0_deg)
T_series = T0 * (1.0 + (th0_rad**2) / 16.0 + (11.0 * th0_rad**4) / 3072.0)

# Measure period from downward zero-crossings
crossings = []
for i in range(len(theta) - 1):
    if theta[i] >= 0.0 and theta[i + 1] < 0.0:
        frac = theta[i] / (theta[i] - theta[i + 1])
        crossings.append(t[i] + frac * DT)
period = float(np.mean(np.diff(crossings))) if len(crossings) >= 2 else T_series

b_crit = 2.0 * np.sqrt(g / L)
regime = "Undamped" if b == 0 else ("Underdamped" if b < b_crit else ("Critically damped" if abs(b - b_crit) < 1e-3 else "Overdamped"))
half_life = (2.0 * np.log(2.0) / b) if b > 0 else None
e_change_pct = 100.0 * (E_tot[-1] - E_tot[0]) / max(E_tot[0], 1e-12)
e_diss = trap(b * v**2, t) if b > 0 else 0.0


def state_at(time_s: float):
    idx = int(np.argmin(np.abs(t - time_s)))
    return float(theta[idx]), float(omega[idx]), float(t[idx])


# ---------------------------------------------------------------------------
# 2. Main Visualization: Angle & Energy Time Series
# ---------------------------------------------------------------------------
if pl_energy:
    with st.container(border=True):
        fig_ts, (ax_a, ax_e) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, dpi=130)
        ax_a.plot(t, np.degrees(theta), color=p["approx"], lw=2.0, label="Angle θ(t)")
        ax_a.axhline(0, color=p["border"], lw=0.9)
        style_ax(ax_a, "", "Angle θ (deg)", "Angular Displacement & Energy per Unit Mass")
        ax_a.legend(
            loc="upper right",
            frameon=True,
            facecolor=p["surface_alt"],
            edgecolor=p["border"],
            labelcolor=p["text"],
            fontsize=9,
        )

        ax_e.plot(t, E_kin, color=p["approx"], lw=1.6, label="Kinetic energy")
        ax_e.plot(t, E_pot, color=p["highlight"], lw=1.6, label="Potential energy")
        ax_e.plot(t, E_tot, color=p["exact"], lw=2.0, linestyle="--", label="Total energy")
        style_ax(ax_e, "Time t (s)", "Energy per kg (J/kg)")
        ax_e.legend(
            loc="upper right",
            frameon=True,
            facecolor=p["surface_alt"],
            edgecolor=p["border"],
            labelcolor=p["text"],
            fontsize=9,
        )
        fig_ts.tight_layout()
        show(fig_ts)
else:
    off_msg("Angle & energy plots")

# ---------------------------------------------------------------------------
# 3. Four Key Metric Cards
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("Measured period T (s)", fmt(period, 4))
m2.metric("Small-angle T₀ (s)", fmt(T0, 4), delta=f"Ratio {fmt(period / T0, 4)}", delta_color="off")
m3.metric("Damping regime", regime, delta=f"b_crit = {fmt(b_crit, 2)} /s", delta_color="off")
m4.metric("Energy change (%)", f"{fmt(e_change_pct, 2)} %", help=f"Half-life: {fmt(half_life, 2)} s" if half_life else "Undamped")

st.write("")

# ---------------------------------------------------------------------------
# 4. Detailed Analysis Tabs
# ---------------------------------------------------------------------------
tab_mom, tab_amp, tab_chk, tab_eq = st.tabs(
    ["Four-moment snapshots", "Period vs amplitude", "Checks & moments table", "Equations"]
)

with tab_mom:
    if pl_moments:
        T_ref = period if np.isfinite(period) else T0
        moments = [("t = 0", 0.0), ("t = T/4", 0.25 * T_ref), ("t = T/2", 0.5 * T_ref), ("t = 3T/4", 0.75 * T_ref)]
        v_max = max(float(np.max(np.abs(v))), 1e-6)
        with st.container(border=True):
            fig_m, axes = plt.subplots(1, 4, figsize=(11.2, 3.2), dpi=130)
            for ax_m, (lbl, t_q) in zip(axes, moments):
                th_q, om_q, _ = state_at(t_q)
                bx, by = L * np.sin(th_q), -L * np.cos(th_q)
                ax_m.plot([0, 0], [0, -L * 1.05], color=p["border"], ls="--", lw=1.0)
                ax_m.plot([0, bx], [0, by], color=p["exact"], lw=2.0)
                ax_m.scatter([0], [0], color=p["muted"], s=25, zorder=4)
                ax_m.scatter([bx], [by], color=p["approx"], s=110, zorder=5)
                vx_q = L * om_q * np.cos(th_q)
                vy_q = L * om_q * np.sin(th_q)
                scale = 0.35 * L / v_max
                if abs(om_q) > 1e-4:
                    ax_m.annotate(
                        "",
                        xy=(bx + vx_q * scale, by + vy_q * scale),
                        xytext=(bx, by),
                        arrowprops=dict(arrowstyle="->", color=p["highlight"], lw=2.0),
                        zorder=6,
                    )
                ax_m.set_xlim(-L * 1.2, L * 1.2)
                ax_m.set_ylim(-L * 1.25, L * 0.25)
                ax_m.set_aspect("equal")
                style_ax(ax_m, "x (m)", "y (m)", f"{lbl} (θ={np.degrees(th_q):.1f}°)", title_size=10.5)
            fig_m.tight_layout()
            show(fig_m)
    else:
        off_msg("Four-moment diagrams")

with tab_amp:
    if pl_curve:
        with st.container(border=True):
            angs = np.linspace(1.0, 90.0, 120)
            rads = np.radians(angs)
            T_curve = T0 * (1.0 + (rads**2) / 16.0 + (11.0 * rads**4) / 3072.0)
            fig_c, ax_c = plt.subplots(figsize=(10.5, 4.0), dpi=130)
            ax_c.plot(angs, T_curve, color=p["approx"], lw=2.2, label="Nonlinear series period T(θ₀)")
            ax_c.axhline(T0, color=p["exact"], ls="--", lw=1.4, label=f"Small-angle T₀ = {T0:.3f} s")
            ax_c.scatter([th0_deg], [period], color=p["highlight"], s=70, zorder=5, label=f"Current θ₀ = {th0_deg:.1f}°")
            style_ax(ax_c, "Starting angle θ₀ (deg)", "Period T (s)", "Period Dependence on Oscillation Amplitude")
            ax_c.legend(
                loc="upper left",
                frameon=True,
                facecolor=p["surface_alt"],
                edgecolor=p["border"],
                labelcolor=p["text"],
                fontsize=9.5,
            )
            fig_c.tight_layout()
            show(fig_c)
    else:
        off_msg("Period against amplitude")

with tab_chk:
    if pl_table:
        T_ref = period if np.isfinite(period) else T0
        mom_rows = []
        for lbl, t_q in [("0", 0.0), ("T/4", 0.25 * T_ref), ("T/2", 0.5 * T_ref), ("3T/4", 0.75 * T_ref)]:
            th_q, om_q, t_act = state_at(t_q)
            mom_rows.append(
                (lbl, [fmt(t_act, 3), fmt(np.degrees(th_q), 2), fmt(om_q, 3), fmt(L * om_q, 3)], False)
            )
        st.markdown(
            results_table(["Moment", "t (s)", "θ (deg)", "ω (rad/s)", "Speed v (m/s)"], mom_rows),
            unsafe_allow_html=True,
        )
    else:
        off_msg("Moments table")

    e_bal_err = abs((E_tot[-1] - E_tot[0]) + e_diss)
    chk_rows = [
        ("Period vs series approximation", [f"{fmt(period, 4)} vs {fmt(T_series, 4)} s", check_mark(abs(period - T_series) < 0.05 * T0 or b > 0)], False),
        ("Energy balance (ΔE + E_dissipated)", [f"{e_bal_err:.2e} J/kg", check_mark(e_bal_err < 1e-3 * max(E_tot[0], 1e-6))], True),
    ]
    st.markdown(results_table(["Check", "Value", "Status"], chk_rows), unsafe_allow_html=True)

with tab_eq:
    st.markdown("**Equation of Motion & Energy**")
    st.latex(r"\frac{d^2\theta}{dt^2} + b\frac{d\theta}{dt} + \frac{g}{L}\sin\theta = 0")
    st.latex(r"E_{\text{kin}} = \frac{1}{2}(L\dot{\theta})^2, \qquad E_{\text{pot}} = gL(1 - \cos\theta)")
    st.markdown("**Period & Critical Damping**")
    st.latex(r"T_0 = 2\pi\sqrt{\frac{L}{g}}, \qquad T(\theta_0) \approx T_0\left(1 + \frac{\theta_0^2}{16} + \frac{11\theta_0^4}{3072}\right), \qquad b_{\text{crit}} = 2\sqrt{\frac{g}{L}}")

render_footer()
