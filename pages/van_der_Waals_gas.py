"""Van der Waals real-gas explorer: isotherms, Maxwell construction, phase diagram, and EOS comparison."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from lib.ui import (
    apply_css,
    check_mark,
    fmt,
    get_palette,
    page_header,
    render_footer,
    results_table,
    show,
    style_ax,
    synced_input,
    theme_toggle,
)

st.set_page_config(
    page_title="Van der Waals Gas — PhysSim",
    page_icon="🧪",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------
R = 0.08314       # L·bar / (mol·K)
RJ = 8.314        # J / (mol·K)
ZC = 3.0 / 8.0

GASES = {
    "Custom (use the boxes)": None,
    "Carbon dioxide (CO₂)": (3.640, 0.04267, 44.01),
    "Nitrogen (N₂)": (1.370, 0.03870, 28.01),
    "Oxygen (O₂)": (1.378, 0.03183, 32.00),
    "Hydrogen (H₂)": (0.2452, 0.02661, 2.016),
    "Helium (He)": (0.0346, 0.02370, 4.003),
    "Argon (Ar)": (1.355, 0.03201, 39.95),
    "Water vapour (H₂O)": (5.536, 0.03049, 18.02),
    "Ammonia (NH₃)": (4.225, 0.03707, 17.03),
}

TRIPLE = {
    "Carbon dioxide (CO₂)": (216.58, 5.18),
    "Nitrogen (N₂)": (63.15, 0.1253),
    "Oxygen (O₂)": (54.36, 0.00152),
    "Hydrogen (H₂)": (13.80, 0.0704),
    "Argon (Ar)": (83.80, 0.689),
    "Water vapour (H₂O)": (273.16, 0.00612),
    "Ammonia (NH₃)": (195.4, 0.0608),
}

ISO_OPTIONS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]


# ---------------------------------------------------------------------------
# Physics Functions
# ---------------------------------------------------------------------------
def crit(a: float, b: float):
    Tc = 8.0 * a / (27.0 * R * b)
    Pc = a / (27.0 * b * b)
    Vc = 3.0 * b
    return Tc, Pc, Vc


def p_vdw(V, T: float, a: float, b: float):
    return R * T / (V - b) - a / (V * V)


def p_ideal(V, T: float):
    return R * T / V


def pr_iso(Vr, Tr: float):
    return 8.0 * Tr / (3.0 * Vr - 1.0) - 3.0 / (Vr * Vr)


def cubic_roots_reduced(Pr: float, Tr: float):
    coeffs = [3.0 * Pr, -(Pr + 8.0 * Tr), 9.0, -3.0]
    roots = np.roots(coeffs)
    real_r = sorted([float(z.real) for z in roots if abs(z.imag) < 1e-8 and z.real > 1.0 / 3.0])
    return real_r


def cubic_roots_dim(P: float, T: float, a: float, b: float):
    coeffs = [P, -(P * b + R * T), a, -a * b]
    roots = np.roots(coeffs)
    return sorted([float(z.real) for z in roots if abs(z.imag) < 1e-8 and z.real > b])


@st.cache_data(show_spinner=False)
def psat_reduced(Tr: float):
    if Tr >= 1.0:
        return 1.0, 1.0, 1.0
    # Spinodal extrema of pr_iso(Vr, Tr)
    vr_grid = np.linspace(0.35, 6.0, 6000)
    dp = -24.0 * Tr / ((3.0 * vr_grid - 1.0) ** 2) + 6.0 / (vr_grid**3)
    idx = np.where(np.diff(np.sign(dp)) != 0)[0]
    p_lo = max(1e-6, float(pr_iso(vr_grid[idx[0]], Tr))) if len(idx) >= 1 else 1e-6
    p_hi = min(0.9999, float(pr_iso(vr_grid[idx[1]], Tr))) if len(idx) >= 2 else 0.9999

    def area_diff(Pr_val: float) -> float:
        rts = cubic_roots_reduced(Pr_val, Tr)
        if len(rts) < 3:
            return 0.0
        vl, vg = rts[0], rts[-1]
        v_seg = np.linspace(vl, vg, 400)
        return float(np.trapezoid(pr_iso(v_seg, Tr) - Pr_val, v_seg))

    lo, hi = p_lo, p_hi
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if area_diff(mid) > 0:
            lo = mid
        else:
            hi = mid
    p_sat = 0.5 * (lo + hi)
    rts = cubic_roots_reduced(p_sat, Tr)
    return float(p_sat), float(rts[0]), float(rts[-1])


def sat_props(T: float, a: float, b: float):
    Tc, Pc, Vc = crit(a, b)
    pr, vrl, vrg = psat_reduced(T / Tc)
    return pr * Pc, vrl * Vc, vrg * Vc


def eos_Z(model: str, P: float, T: float, a: float, b: float, omega: float = 0.225):
    if model == "Ideal":
        return 1.0
    Tc, Pc, _ = crit(a, b)
    if model == "vdW":
        rts = cubic_roots_dim(P, T, a, b)
        Vm = rts[-1] if P < Pc and len(rts) == 3 and T < Tc and P < sat_props(T, a, b)[0] else rts[0]
        return P * Vm / (R * T)
    if model == "RK":
        a_rk = 0.42748 * (R**2) * (Tc**2.5) / Pc
        b_rk = 0.08664 * R * Tc / Pc
        A = a_rk * P / ((R**2) * (T**2.5))
        B = b_rk * P / (R * T)
        rts = np.roots([1.0, -1.0, A - B - B * B, -A * B])
        real_z = sorted([float(z.real) for z in rts if abs(z.imag) < 1e-8 and z.real > B])
        return real_z[-1] if real_z else 1.0
    # Peng-Robinson
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * (omega**2)
    alpha = (1.0 + kappa * (1.0 - np.sqrt(T / Tc))) ** 2
    a_pr = 0.45724 * (R**2) * (Tc**2) / Pc * alpha
    b_pr = 0.07780 * R * Tc / Pc
    A = a_pr * P / ((R**2) * (T**2))
    B = b_pr * P / (R * T)
    rts = np.roots([1.0, -(1.0 - B), A - 3 * B * B - 2 * B, -(A * B - B * B - B**3)])
    real_z = sorted([float(z.real) for z in rts if abs(z.imag) < 1e-8 and z.real > B])
    return real_z[-1] if real_z else 1.0


# ---------------------------------------------------------------------------
# Header & Theme
# ---------------------------------------------------------------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="vdw_theme_toggle")

p = get_palette()
apply_css()

with top_l:
    page_header(
        "Van der Waals Real Gas",
        "Compare real-gas isotherms, Maxwell coexistence, P-T phase diagrams, and cubic equations of state.",
        topic="Gases",
        difficulty="Advanced",
    )


def apply_gas():
    g_val = GASES.get(st.session_state["vdw_gas"])
    if g_val is not None:
        st.session_state["vdw_a_num"] = float(g_val[0])
        st.session_state["vdw_a_sl"] = float(g_val[0])
        st.session_state["vdw_b_num"] = float(g_val[1])
        st.session_state["vdw_b_sl"] = float(g_val[1])


# ---------------------------------------------------------------------------
# 1. Top Control Card
# ---------------------------------------------------------------------------
with st.container(border=True):
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Gas properties**")
        gas_name = st.selectbox("Gas preset", list(GASES.keys()), index=1, key="vdw_gas", on_change=apply_gas)
        a_def, b_def = (GASES[gas_name][0], GASES[gas_name][1]) if GASES[gas_name] else (3.64, 0.04267)
        a = synced_input("Attraction a (bar·L²/mol²)", "vdw_a", 0.01, 10.0, float(a_def), 0.05, "%.3f", "van der Waals attraction.")
        b = synced_input("Excluded volume b (L/mol)", "vdw_b", 0.005, 0.15, float(b_def), 0.002, "%.4f", "van der Waals co-volume.")
    with c2:
        st.markdown("**Thermodynamic state**")
        T = synced_input("Temperature T (K)", "vdw_T", 50.0, 900.0, 290.0, 5.0, "%.1f", "Gas temperature in Kelvin.")
        P = synced_input("Pressure P (bar)", "vdw_P", 0.5, 250.0, 40.0, 1.0, "%.2f", "System pressure in bar.")
        x_vap = st.slider("Vapour quality x (two-phase)", 0.0, 1.0, 0.5, 0.05, key="vdw_x")

    with st.form("plots_form"):
        pf1, pf2, pf3, pf4, pf5 = st.columns(5, vertical_alignment="center")
        pl_ideal = pf1.checkbox("Real vs Ideal", value=True, key="pl_ideal")
        pl_dome = pf2.checkbox("Coexistence dome", value=True, key="pl_dome")
        pl_max = pf3.checkbox("Maxwell construction", value=True, key="pl_max")
        pl_pt = pf4.checkbox("P-T phase diagram", value=True, key="pl_pt")
        pf5.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

Tc, Pc, Vc = crit(a, b)
Tr, Pr = T / Tc, P / Pc
if T < Tc:
    Psat, Vl, Vg = sat_props(T, a, b)
    if abs(P - Psat) / max(Psat, 1e-6) < 0.03:
        phase = "Two-phase coexistence"
        Vm = (1.0 - x_vap) * Vl + x_vap * Vg
    elif P > Psat:
        phase = "Compressed liquid"
        Vm = cubic_roots_dim(P, T, a, b)[0]
    else:
        phase = "Gas / vapour"
        Vm = cubic_roots_dim(P, T, a, b)[-1]
else:
    Psat, Vl, Vg = None, None, None
    phase = "Supercritical fluid" if P >= Pc else "Supercritical gas"
    Vm = cubic_roots_dim(P, T, a, b)[0]

Vr = Vm / Vc
Z_state = P * Vm / (R * T)

# ---------------------------------------------------------------------------
# 2. Main Visualization: Real vs Ideal Isotherm + Coexistence Dome
# ---------------------------------------------------------------------------
with st.container(border=True):
    vc1, vc2 = st.columns(2, gap="large")
    with vc1:
        fig1, ax1 = plt.subplots(figsize=(6.2, 4.2), dpi=130)
        V_grid = np.linspace(b * 1.18, max(Vm * 2.5, Vc * 4.5), 400)
        ax1.plot(V_grid, p_vdw(V_grid, T, a, b), color=p["approx"], lw=2.3, label=f"van der Waals (T={T:.0f} K)")
        if pl_ideal:
            ax1.plot(V_grid, p_ideal(V_grid, T), color=p["exact"], ls="--", lw=1.6, label="Ideal gas")
        if Psat is not None and pl_max:
            ax1.plot([Vl, Vg], [Psat, Psat], color=p["highlight"], lw=2.4, label=f"Maxwell P_sat={Psat:.1f} bar")
        ax1.scatter([Vm], [P], color=p["highlight"], s=65, zorder=5, label=f"State ({Vm:.3f} L/mol, {P:.1f} bar)")
        ax1.set_ylim(0, max(Pc * 2.2, P * 1.4, 10.0))
        style_ax(ax1, "Molar volume V_m (L/mol)", "Pressure P (bar)", f"Isotherm at T = {T:.0f} K ({phase})")
        ax1.legend(loc="upper right", frameon=True, facecolor=p["surface_alt"], edgecolor=p["border"], labelcolor=p["text"], fontsize=8.5)
        fig1.tight_layout()
        show(fig1)

    with vc2:
        fig2, ax2 = plt.subplots(figsize=(6.2, 4.2), dpi=130)
        if pl_dome:
            trs = np.linspace(0.65, 0.996, 40)
            dome_vl, dome_vg, dome_p = [], [], []
            for tr_i in trs:
                pr_i, vrl_i, vrg_i = psat_reduced(float(tr_i))
                dome_vl.append(vrl_i)
                dome_vg.append(vrg_i)
                dome_p.append(pr_i)
            ax2.plot(dome_vl + dome_vg[::-1], dome_p + dome_p[::-1], color=p["highlight"], lw=2.2, label="Coexistence dome")
        vr_g = np.linspace(0.45, 4.0, 300)
        for tr_line in (0.85, 0.95, 1.0, 1.15):
            ax2.plot(vr_g, pr_iso(vr_g, tr_line), lw=1.5, ls="-" if tr_line == 1.0 else "--", alpha=0.85, label=f"T_r = {tr_line:.2f}")
        ax2.scatter([1.0], [1.0], color=p["highlight"], s=65, zorder=5, label="Critical point (1, 1)")
        ax2.set_ylim(0, 2.2)
        style_ax(ax2, "Reduced volume V_r = V_m / V_c", "Reduced pressure P_r = P / P_c", "Reduced Isotherms & Coexistence Dome")
        ax2.legend(loc="upper right", frameon=True, facecolor=p["surface_alt"], edgecolor=p["border"], labelcolor=p["text"], fontsize=8.5)
        fig2.tight_layout()
        show(fig2)

# ---------------------------------------------------------------------------
# 3. Four Key Metric Cards
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("Critical T_c (K)", fmt(Tc, 1), delta=f"T_r = {fmt(Tr, 3)}", delta_color="off")
m2.metric("Critical P_c (bar)", fmt(Pc, 1), delta=f"P_r = {fmt(Pr, 3)}", delta_color="off")
m3.metric("Compressibility Z", fmt(Z_state, 4), delta=phase, delta_color="off")
m4.metric("Saturation P_sat (bar)", fmt(Psat, 2) if Psat else "Supercritical", delta=f"V_m = {fmt(Vm, 3)} L/mol", delta_color="off")

st.write("")

# ---------------------------------------------------------------------------
# 4. Detailed Analysis Tabs
# ---------------------------------------------------------------------------
tab_pt, tab_eos, tab_props, tab_eq = st.tabs(
    ["P-T phase diagram", "EOS comparison (vdW / RK / PR)", "State & roots", "Equations"]
)

with tab_pt:
    if pl_pt:
        with st.container(border=True):
            fig_pt, ax_pt = plt.subplots(figsize=(10.5, 4.0), dpi=130)
            t_curve = np.linspace(0.55 * Tc, Tc, 60)
            p_curve = [sat_props(float(ti), a, b)[0] for ti in t_curve]
            ax_pt.semilogy(t_curve, p_curve, color=p["approx"], lw=2.4, label="Liquid–vapour coexistence")
            ax_pt.scatter([Tc], [Pc], color=p["highlight"], s=80, zorder=5, label=f"Critical point ({Tc:.1f} K, {Pc:.1f} bar)")
            ax_pt.scatter([T], [P], color=p["text"], s=60, marker="x", zorder=6, label=f"Current state ({T:.0f} K, {P:.1f} bar)")
            if gas_name in TRIPLE:
                tt, pt = TRIPLE[gas_name]
                ax_pt.scatter([tt], [pt], color=p["exact"], s=60, zorder=5, label=f"Triple point ({tt:.1f} K, {pt:.3f} bar)")
            style_ax(ax_pt, "Temperature T (K)", "Pressure P (bar, log scale)", "P–T Phase Diagram")
            ax_pt.legend(loc="lower right", frameon=True, facecolor=p["surface_alt"], edgecolor=p["border"], labelcolor=p["text"], fontsize=9)
            fig_pt.tight_layout()
            show(fig_pt)
    else:
        st.info("Enable **P-T phase diagram** in the top control card to view this chart.")

with tab_eos:
    omega = st.slider("Acentric factor ω (Peng–Robinson)", 0.0, 0.5, 0.225, 0.01, key="eos_w")
    p_sweep = np.linspace(1.0, max(Pc * 2.5, 120.0), 80)
    with st.container(border=True):
        fig_eos, ax_eos = plt.subplots(figsize=(10.5, 4.0), dpi=130)
        for mod, col_m, ls_m in [("vdW", p["approx"], "-"), ("RK", p["highlight"], "-."), ("PR", p["success"], "-")]:
            zs = [eos_Z(mod, float(pi), T, a, b, omega) for pi in p_sweep]
            ax_eos.plot(p_sweep, zs, color=col_m, ls=ls_m, lw=2.0, label=mod)
        ax_eos.axhline(1.0, color=p["exact"], ls="--", lw=1.2, label="Ideal gas (Z = 1)")
        style_ax(ax_eos, "Pressure P (bar)", "Compressibility Z", f"Compressibility Factor Z(P) at T = {T:.0f} K")
        ax_eos.legend(loc="best", frameon=True, facecolor=p["surface_alt"], edgecolor=p["border"], labelcolor=p["text"], fontsize=9)
        fig_eos.tight_layout()
        show(fig_eos)

with tab_props:
    rts = cubic_roots_dim(P, T, a, b)
    rows = [
        ("Phase classification", [phase], True),
        ("Molar volume V_m (L/mol)", [fmt(Vm, 4)], False),
        ("Compressibility factor Z", [fmt(Z_state, 4)], False),
        ("Ideal-gas V_m = RT/P (L/mol)", [fmt(R * T / P, 4)], False),
        ("Real cubic roots V_m > b", [", ".join(fmt(r_i, 4) for r_i in rts)], False),
        ("Critical compressibility Z_c", [f"{ZC:.3f} (3/8)"], False),
    ]
    st.markdown(results_table(["Property", "Value"], rows), unsafe_allow_html=True)

with tab_eq:
    st.markdown("**Van der Waals Equation of State**")
    st.latex(r"\left(P + \frac{a}{V_m^2}\right)(V_m - b) = RT")
    st.markdown("**Critical Constants & Reduced Form**")
    st.latex(r"T_c = \frac{8a}{27Rb}, \qquad P_c = \frac{a}{27b^2}, \qquad V_c = 3b, \qquad Z_c = \frac{3}{8}")
    st.latex(r"\left(P_r + \frac{3}{V_r^2}\right)(3V_r - 1) = 8T_r")

render_footer()
