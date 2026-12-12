
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.patches import Rectangle, Circle
from lib.ui import (get_palette, page_header, render_footer, style_legend, theme_toggle, apply_css, check_mark, fmt, off_msg, results_table, section,
                    show, style_ax, synced_input, trap, C_HEAD, C_PANEL)

st.set_page_config(page_title="Van der Waals gas", layout="wide")

# Units: P in bar, T in K, molar volume in L/mol, a in bar·L²/mol², b in L/mol
R = 0.08314           # L·bar/(mol·K)
RJ = 8.314            # J/(mol·K)
BAR_L_TO_J = 100.0    # 1 L·bar = 100 J
ZC = 3.0 / 8.0

C_VDW = "#2563EB"
C_IDEAL = "#64748B"
C_CRIT = "#DC2626"
C_DOME = "#0F766E"
C_USER = "#E6EDF3"
C_GREEN = "#16A34A"
C_RED = "#DC2626"
C_ORANGE = "#EA580C"
ISO_COLORS = plt.cm.viridis(np.linspace(0.05, 0.95, 8))

# Section importance levels: (marker, badge colour)
# Literature constants: a [bar·L²/mol²], b [L/mol], molar mass [g/mol]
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
PRESET_NAMES = [k for k, v in GASES.items() if v is not None]

HELP_A = ("a measures attraction between molecules. A larger a means the gas liquefies more "
          "easily. Units: bar·L²/mol². CO₂ ≈ 3.64, N₂ ≈ 1.37, He ≈ 0.035.")
HELP_B = ("b is the excluded volume per mole, the volume taken by the molecules themselves. "
          "Units: L/mol. CO₂ ≈ 0.0427. The molar volume cannot fall below b.")
HELP_T = "Absolute temperature in kelvin. Must be above 0 K."
HELP_P = "Pressure in bar (1 bar ≈ 0.987 atm)."
HELP_Z = ("Compressibility factor Z = P·V_m/(R·T). Z = 1 for an ideal gas. Z < 1 means "
          "attraction dominates; Z > 1 means repulsion dominates.")
HELP_RED = ("Reduced variables scale each property by its critical value: Tᵣ = T/T_c, "
            "P_r = P/P_c, V_r = Vₘ/V_c. All van der Waals gases share the same reduced curves.")
HELP_CRIT = ("Critical point: above T꜀, liquid and gas cannot be told apart. "
             "T_c = 8a/(27Rb), P_c = a/(27b²), V_c = 3b.")
HELP_SAT = ("Saturation pressure Pₛₐₜ: the pressure at which liquid and vapour coexist at "
            "temperature T. It exists only below T꜀.")
HELP_Q = ("Vapour quality x = (Vₘ − V_l)/(V_g − V_l): the mole fraction of vapour inside "
          "the coexistence region. 0 = all liquid, 1 = all vapour.")
HELP_INV = ("Inversion temperature T_inv = 2a/(Rb). Below it a gas cools when throttled "
            "(Joule–Thomson effect); above it the gas warms.")

top_l, top_r = st.columns([4.2, 1.1])
with top_r:
    theme_toggle(key='vdw_theme_toggle')
p = get_palette()
C_USER = p["text"]
apply_css()
C_HEAD = p['text']
C_PANEL = p['surface']
plt.rcParams.update({'figure.facecolor': p['bg'], 'axes.facecolor': p['surface'], 'text.color': p['text'], 'axes.labelcolor': p['muted'], 'xtick.color': p['muted'], 'ytick.color': p['muted']})

# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------
def crit(a, b):
    """Critical constants: T꜀ [K], P_c [bar], V_c [L/mol]."""
    return 8.0 * a / (27.0 * R * b), a / (27.0 * b * b), 3.0 * b


# ----------------------------------------------------------------
# Physics (dimensional: bar, L/mol, K)
# ----------------------------------------------------------------
def p_vdw(V, T, a, b):
    return R * T / (V - b) - a / V**2


def p_ideal(V, T):
    return R * T / V


def adiabat_P(V, Ts, Vs, a, b, kk):
    """Reversible adiabat T (V-b)^kk = const, kk = R/Cv, starting at (Ts, Vs)."""
    T = Ts * ((Vs - b) / (V - b)) ** kk
    return R * T / (V - b) - a / V**2


def cubic_roots_dim(P, T, a, b):
    """Real roots Vₘ [L/mol] of P V³ − (Pb + RT) V² + aV − ab = 0, keeping V > b."""
    r = np.roots([P, -(P * b + R * T), a, -a * b])
    vals = [z.real for z in r if abs(z.imag) <= 1e-7 * max(1.0, abs(z))]
    return sorted(v for v in vals if v > b * (1 + 1e-9))


def pr_iso(Vr, Tr):
    """Reduced van der Waals isotherm: P_r = 8T_r/(3V_r − 1) − 3/V_r²."""
    return 8.0 * Tr / (3.0 * Vr - 1.0) - 3.0 / Vr**2


def cubic_roots_reduced(Pr, Tr):
    r = np.roots([3.0 * Pr, -(Pr + 8.0 * Tr), 9.0, -3.0])
    vals = np.sort(np.array([z.real for z in r if abs(z.imag) <= 1e-7 * max(1.0, abs(z))]))
    return vals[vals > 1.0 / 3.0 + 1e-9]


@st.cache_data(show_spinner=False)
def psat_reduced(Tr):
    """Equal-area (Maxwell) saturation pressure at reduced Tᵣ < 1.
    Returns (P_r_sat, V_r,liquid, V_r,vapour); NaN if no solution."""
    nan3 = (float("nan"), float("nan"), float("nan"))
    if not (0.0 < Tr < 1.0):
        return nan3
    Va = np.linspace(1.0 / 3.0 + 1e-4, 1.0, 4000)
    Vb = np.linspace(1.0, 10.0, 8000)
    lo = float(pr_iso(Va, Tr).min())
    hi = float(pr_iso(Vb, Tr).max())

    def area(Pr):
        rr = cubic_roots_reduced(Pr, Tr)
        if rr.size < 3:
            return float("nan")
        Vl, Vg = rr[0], rr[-1]
        I = (8.0 * Tr / 3.0) * np.log((3 * Vg - 1) / (3 * Vl - 1)) \
            + 3.0 * (1.0 / Vg - 1.0 / Vl)
        return I - Pr * (Vg - Vl)

    a_, b_ = lo + 1e-4 * (hi - lo), hi - 1e-4 * (hi - lo)
    fa = area(a_)
    if not np.isfinite(fa):
        return nan3
    for _ in range(80):
        m = 0.5 * (a_ + b_)
        fm = area(m)
        if not np.isfinite(fm):
            break
        if np.sign(fm) == np.sign(fa):
            a_, fa = m, fm
        else:
            b_ = m
    Pr_s = 0.5 * (a_ + b_)
    rr = cubic_roots_reduced(Pr_s, Tr)
    if rr.size < 3:
        return nan3
    return float(Pr_s), float(rr[0]), float(rr[-1])


def sat_props(T, a, b):
    """Saturation pressure [bar], liquid and vapour molar volumes [L/mol]."""
    Tc, Pc, Vc = crit(a, b)
    Tr = T / Tc
    if not (0.0 < Tr < 1.0):
        return float("nan"), float("nan"), float("nan")
    Pr_s, Vl_r, Vg_r = psat_reduced(Tr)
    if not np.isfinite(Pr_s):
        return float("nan"), float("nan"), float("nan")
    return Pr_s * Pc, Vl_r * Vc, Vg_r * Vc


def classify(T, P, a, b, x):
    Tc, Pc, Vc = crit(a, b)
    S = dict(phase="", stab="", Vm=None, roots=[], note=[], dome=False,
             Psat=float("nan"), Vl=float("nan"), Vg=float("nan"), error=None)
    roots = cubic_roots_dim(P, T, a, b)
    S["roots"] = roots
    if not roots:
        S["error"] = ("No real positive-volume solution exists for these inputs. Check that T "
                      "and P are positive, and that a and b are realistic for the gas.")
        return S
    if T >= Tc:
        S.update(phase="Supercritical fluid (single phase)", stab="Stable", Vm=roots[0])
        S["note"].append("T is above T꜀, so no liquid–vapour coexistence occurs at any pressure.")
        return S

    Psat, Vl, Vg = sat_props(T, a, b)
    S.update(Psat=Psat, Vl=Vl, Vg=Vg)
    if not np.isfinite(Psat):
        S["error"] = ("The saturation pressure could not be found at this temperature. "
                      "Try a temperature further from T꜀.")
        return S

    if abs(P - Psat) <= 0.002 * Psat:
        S.update(phase="Two-phase coexistence (liquid + vapour)",
                 stab="Stable on the Maxwell line", dome=True)
        S["Vm"] = Vl + x * (Vg - Vl)
        S["note"].append(f"P equals Pₛₐₜ, so the state is inside the coexistence region. "
                         f"Quality x = {x:.2f} gives Vₘ = {S['Vm']:.4f} L/mol.")
        return S

    if P > Psat:
        S.update(phase="Compressed liquid", Vm=roots[0], stab="Stable (liquid branch)")
        if len(roots) >= 3:
            S["note"].append(f"Metastable branch: the gas-like root Vₘ = {roots[-1]:.4f} L/mol "
                             f"is a supersaturated vapour.")
    else:
        S.update(phase="Gas (vapour)", Vm=roots[-1], stab="Stable (vapour branch)")
        if len(roots) >= 3:
            S["note"].append(f"Metastable branch: the liquid-like root Vₘ = {roots[0]:.4f} L/mol "
                             f"is a superheated liquid.")
    S["note"].append(f"T is below T꜀, but P differs from Pₛₐₜ = {Psat:.3f} bar by "
                     f"{P - Psat:+.3f} bar. Coexistence needs P = Pₛₐₜ (within 0.2%), so use "
                     f"the 'Set P to saturation pressure' button.")
    return S


def z_stable_curve(Tr_i, Pr_arr):
    """Compressibility Z = (3/8) P_r V_r / Tᵣ on the stable branch of each isotherm."""
    Psr = psat_reduced(Tr_i)[0] if Tr_i < 1 else float("nan")
    out = []
    for pr in Pr_arr:
        rr = cubic_roots_reduced(pr, Tr_i)
        if rr.size == 0:
            out.append(np.nan)
            continue
        if np.isfinite(Psr):
            v_ = rr[-1] if pr < Psr else rr[0]
        else:
            v_ = rr[-1]
        out.append(ZC * pr * v_ / Tr_i)
    return np.array(out)


def eos_Z(model, P, T, a, b, omega):
    Tc, Pc, _ = crit(a, b)
    if model == "vdW":
        A = a * P / (R * R * T * T)
        B = b * P / (R * T)
        coeffs = [1.0, -(1.0 + B), A, -A * B]
    elif model == "RK":
        aa = 0.42748 * R * R * Tc**2.5 / Pc
        bb = 0.08664 * R * Tc / Pc
        A = aa * P / (R * R * T**2.5)
        B = bb * P / (R * T)
        coeffs = [1.0, -1.0, A - B - B * B, -A * B]
    else:
        kap = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
        alpha = (1 + kap * (1 - math.sqrt(T / Tc))) ** 2
        aa = 0.45724 * R * R * Tc * Tc / Pc * alpha
        bb = 0.07780 * R * Tc / Pc
        A = aa * P / (R * R * T * T)
        B = bb * P / (R * T)
        coeffs = [1.0, -(1.0 - B), A - 3 * B * B - 2 * B, -(A * B - B * B - B**3)]
    r = np.roots(coeffs)
    real = [z.real for z in r if abs(z.imag) < 1e-9]
    return max(real) if real else float("nan")


# ----------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------
def apply_gas():
    vals = GASES[st.session_state["vdw_gas"]]
    if vals is None:
        return
    a_, b_, _ = vals
    st.session_state["vdw_a_num"] = a_
    st.session_state["vdw_a_sl"] = a_
    st.session_state["vdw_b_num"] = b_
    st.session_state["vdw_b_sl"] = b_


def set_P_to_psat():
    T_ = st.session_state.get("vdw_T_num", 300.0)
    a_ = st.session_state.get("vdw_a_num", 3.64)
    b_ = st.session_state.get("vdw_b_num", 0.04267)
    if T_ <= 0 or a_ <= 0 or b_ <= 0:
        return
    Psat, _, _ = sat_props(T_, a_, b_)
    if np.isfinite(Psat):
        val = float(min(max(Psat, 0.0), 500.0))
        st.session_state["vdw_P_num"] = val
        st.session_state["vdw_P_sl"] = val


# ----------------------------------------------------------------
# Page header
# ----------------------------------------------------------------
with top_l:
    page_header("Van der Waals Real Gas", "Explore real-gas isotherms, Maxwell equal-area construction, phase diagrams, and 21 thermodynamic analyses.", topic="Gases", difficulty="Advanced")
st.caption("Units: P in bar · T in K · molar volume Vₘ in L/mol · a in bar·L²/mol² · "
           "b in L/mol · R = 0.08314 L·bar/(mol·K). Total volume V = n·V_m (in litres).")
st.markdown(
    "**Section colours:** 🟡 Input · 🔴 Essential · 🟠 Important · 🔵 Core · "
    "🟢 Supporting · 🟣 Advanced · ⚪ Optional. Every section starts closed; open the ones you need.")

# ----------------------------------------------------------------
# INPUT SECTIONS
# ----------------------------------------------------------------
with section("Gas properties", "Input",
             "Choose a gas preset or type your own van der Waals constants a and b."):
    st.selectbox("Gas preset (fills a and b)", list(GASES), index=1, key="vdw_gas",
                 on_change=apply_gas,
                 help="Literature van der Waals constants. Choose 'Custom' to type your own a and b.")
    g1, g2 = st.columns(2)
    with g1:
        a_bar = synced_input("a (bar·L²/mol²)", "vdw_a", 0.0, 20.0, 3.640, 0.001, "%.3f", HELP_A)
    with g2:
        b_L = synced_input("b (L/mol)", "vdw_b", 0.0, 0.5, 0.04267, 0.00001, "%.5f", HELP_B)

with section("State", "Input",
             "Set the amount of gas, its temperature and pressure, and the vapour quality used "
             "inside the coexistence region."):
    s1, s2, s3 = st.columns(3)
    with s1:
        n_mol = st.number_input("Amount n (mol)", min_value=0.0, max_value=100.0, value=1.0,
                                step=0.01, format="%.2f", key="vdw_n",
                                help="Total moles. Total volume V = n × Vₘ. Pressure and "
                                     "molar volume do not depend on n.")
    with s2:
        T_K = synced_input("Temperature T (K)", "vdw_T", 0.0, 1000.0, 300.0, 1.0, "%.1f", HELP_T)
    with s3:
        P_bar = synced_input("Pressure P (bar)", "vdw_P", 0.0, 500.0, 40.0, 0.01, "%.2f", HELP_P)
    q1, q2 = st.columns([2, 1])
    with q1:
        x_q = st.slider("Vapour quality x (used only inside the coexistence region)",
                        0.0, 1.0, 0.5, 0.01, key="vdw_x", help=HELP_Q)
    with q2:
        st.write("")
        st.button("Set P to saturation pressure", on_click=set_P_to_psat,
                  help=HELP_SAT + " Click to move the state into the coexistence region.")

ISO_OPTIONS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]
with section("Plot settings", "Input",
             "Choose which plots are drawn and which reduced isotherms appear (updates immediately)."):
    iso_sel = st.multiselect("Reduced isotherms to draw (Tᵣ = T/T꜀)", ISO_OPTIONS,
                                 default=[0.85, 0.9, 0.95, 1.0, 1.1, 1.5], key="pl_iso",
                                 help=HELP_RED)
    c_a, c_b, c_c, c_d, c_e = st.columns(5)
    show_ideal = c_a.checkbox("Real vs ideal P–V", value=True, key="pl_ideal",
                              help="Compare the van der Waals isotherm with the ideal-gas curve P = RT/Vₘ.")
    show_max = c_b.checkbox("Maxwell construction", value=True, key="pl_max",
                            help="Tie line at Pₛₐₜ with equal areas above and below it. Below T꜀ only.")
    show_dome = c_c.checkbox("Coexistence dome", value=True, key="pl_dome",
                             help="Liquid–vapour coexistence curve and spinodal, in reduced variables.")
    show_pt = c_d.checkbox("P–T diagram", value=True, key="pl_pt",
                           help="Vapour-pressure curve with the critical and triple points.")
    show_z = c_e.checkbox("Z vs reduced pressure", value=True, key="pl_z",
                          help="Compressibility factor for several reduced temperatures.")

# ----------------------------------------------------------------
# Validation
# ----------------------------------------------------------------
errors = []
if n_mol <= 0:
    errors.append("Amount n must be above 0 mol. Enter n = 1 mol or more.")
if T_K <= 0:
    errors.append("Temperature must be above 0 K. Enter T in kelvin, for example 300 K.")
if P_bar <= 0:
    errors.append("Pressure must be above 0 bar. Enter P, for example 40 bar.")
if a_bar <= 0:
    errors.append("a must be above 0 bar·L²/mol². For CO₂ use about 3.64.")
if b_L <= 0:
    errors.append("b must be above 0 L/mol. For CO₂ use about 0.0427.")
if errors:
    for msg_ in errors:
        st.error(msg_)
    st.stop()

a, b = a_bar, b_L
Tc, Pc, Vc = crit(a, b)
Tr = T_K / Tc
Pr = P_bar / Pc
S = classify(T_K, P_bar, a, b, x_q)
if S["error"]:
    st.error(S["error"])
    st.stop()

Vm = S["Vm"]
Z = P_bar * Vm / (R * T_K)
Vr = Vm / Vc
V_tot = n_mol * Vm
T_inv = 2 * a / (R * b)
T_boyle = a / (R * b)
dpdv_state = -R * T_K / (Vm - b) ** 2 + 2 * a / Vm**3
Psat, Vl, Vg = S["Psat"], S["Vl"], S["Vg"]
choice_name = st.session_state["vdw_gas"]

# ----------------------------------------------------------------
# RESULT SECTIONS
# ----------------------------------------------------------------
with section("Result status", "Essential",
             "Says whether the current state is single-phase, compressed liquid, gas or in the "
             "two-phase region, and whether it is stable or metastable."):
    if S["dome"]:
        st.warning(f"**{S['phase']}** at T = {T_K:.2f} K and P = {P_bar:.3f} bar. "
                   f"Stability: {S['stab']}.")
    elif any("Metastable" in n_ for n_ in S["note"]):
        st.warning(f"**{S['phase']}**. Stability: {S['stab']}.")
    else:
        st.success(f"**{S['phase']}**. Stability: {S['stab']}.")
    for note_ in S["note"]:
        st.caption(note_)

with section("Summary values", "Essential",
             "Critical constants, reduced variables, and the saturation values for the current "
             "temperature at a glance.", expanded=True):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Critical temperature T꜀ (K)", fmt(Tc, 2), help=HELP_CRIT)
    k2.metric("Critical pressure P_c (bar)", fmt(Pc, 2), help=HELP_CRIT)
    k3.metric("Critical molar volume V_c (L/mol)", fmt(Vc, 4), help=HELP_CRIT)
    k4.metric("Critical compressibility Z_c", "0.375 (3/8)",
              help="Z_c = P_c·V_c/(R·T_c) = 3/8 for every van der Waals gas.")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Reduced temperature Tᵣ", fmt(Tr, 3), help=HELP_RED)
    j2.metric("Reduced pressure P_r", fmt(Pr, 3), help=HELP_RED)
    j3.metric("Reduced molar volume V_r", fmt(Vr, 3), help=HELP_RED)
    j4.metric("Compressibility Z of the state", fmt(Z, 4), help=HELP_Z)
    if T_K < Tc:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Saturation pressure Pₛₐₜ (bar)", fmt(Psat, 4), help=HELP_SAT)
        m2.metric("Saturated liquid V_l (L/mol)", fmt(Vl, 4))
        m3.metric("Saturated vapour V_g (L/mol)", fmt(Vg, 4))
        m4.metric("Vapour quality x", fmt(x_q, 2) if S["dome"] else "not in dome", help=HELP_Q)
    else:
        st.info(f"T = {T_K:.2f} K is at or above T꜀ = {Tc:.2f} K, so there is no saturation "
                f"pressure and no coexistence.")

with section("Properties and roots", "Essential",
             "Full table of the state properties and all real roots of the van der Waals cubic, "
             "with the mechanical stability of each root."):
    state_rows = [
        ("Phase", [S["phase"]], True),
        ("Stability", [S["stab"]], True),
        ("Molar volume Vₘ (L/mol)", [fmt(Vm, 4)], True),
        ("Total volume V = n·V_m (L)", [fmt(V_tot, 4)], False),
        ("Ideal-gas molar volume RT/P (L/mol)", [fmt(R * T_K / P_bar, 4)], False),
        ("Compressibility Z = P·V_m/(R·T)", [fmt(Z, 4)], True),
        ("Reduced Tᵣ, P_r, V_r", [f"{Tr:.4f}, {Pr:.4f}, {Vr:.4f}"], False),
        ("Saturation pressure Pₛₐₜ (bar)", [fmt(Psat, 4)], False),
        ("Saturated liquid molar volume V_l (L/mol)", [fmt(Vl, 4)], False),
        ("Saturated vapour molar volume V_g (L/mol)", [fmt(Vg, 4)], False),
        ("Vapour quality x", [fmt(x_q, 2) if S["dome"] else "—"], False),
        ("dP/dV_m at the state (bar·mol/L)", [f"{dpdv_state:.4f}"], False),
        ("Boyle temperature T_B = a/(Rb) (K)", [fmt(T_boyle, 2)], False),
        ("Inversion temperature T_inv = 2a/(Rb) (K)", [fmt(T_inv, 2)], False),
    ]
    st.markdown(results_table(["Property", "Value"], state_rows), unsafe_allow_html=True)
    st.markdown("**All real roots of the cubic in Vₘ (only roots above b are physical)**")
    root_rows = []
    for i, v in enumerate(S["roots"]):
        dpv = -R * T_K / (v - b) ** 2 + 2 * a / v**3
        tag = "mechanically stable" if dpv < 0 else "unstable (spinodal region)"
        root_rows.append((f"Root {i + 1}", [f"{v:.4f}", f"{dpv:+.4f}", tag], False))
    st.markdown(results_table(["Root", "V_m (L/mol)", "dP/dV_m (bar·mol/L)", "Mechanical stability"],
                              root_rows), unsafe_allow_html=True)
    if len(S["roots"]) == 3:
        st.caption("Three real roots: the smallest and largest are the liquid-like and gas-like "
                   "branches, and the middle root is unstable.")

with section("Key equations", "Core",
             "The governing equations and definitions used on this page, with the critical "
             "constants and reduced variables."):
    st.latex(r"\left(P+\frac{a}{V_m^2}\right)(V_m-b)=RT \qquad\text{(van der Waals equation, per mole)}")
    st.latex(r"P V_m^3-(Pb+RT)V_m^2+aV_m-ab=0 \qquad\text{(cubic in } V_m\text{)}")
    st.latex(r"T_c = \frac{8a}{27Rb}, \quad P_c = \frac{a}{27b^2}, \quad V_c = 3b, \quad Z_c = \frac{3}{8}")
    st.latex(r"T_r = \frac{T}{T_c}, \quad P_r = \frac{P}{P_c}, \quad V_r = \frac{V_m}{V_c}")
    st.latex(r"P_r = \frac{8T_r}{3V_r - 1} - \frac{3}{V_r^2}")
    st.latex(r"Z = \frac{PV_m}{RT} = \frac{3}{8}\frac{P_r V_r}{T_r}")
    st.latex(r"V = n V_m")
    st.latex(r"x = \frac{V_m - V_l}{V_g - V_l}")

# ----------------------------------------------------------------
# ANALYSIS SECTIONS (21 in total, all closed by default)
# ----------------------------------------------------------------
st.divider()

_tab_0, _tab_1, _tab_2, _tab_3, _tab_4 = st.tabs(['🔴 Phase & Maxwell (1–5)', '🔵 Piston & Gas Box (6–8)', '🟢 Cycles & Thermo (9–14)', '🟣 Stability & EOS (15–21)', '⚪ Derivations & Equations'])

with _tab_0:
    with section("1. Ideal gas vs real gas", "Core",
                 "Compares the van der Waals isotherm with the ideal-gas curve, and shows how the "
                 "compressibility factor Z departs from 1.", expanded=True):
        st.markdown(
            "An ideal gas has no molecular volume and no attraction. At **high volume** the real gas "
            "is close to ideal. At **small volume** the excluded volume makes the real gas harder to "
            "compress, so its pressure rises above the ideal value. At **moderate volume** the "
            "attraction pulls the pressure below the ideal value.")
        if show_ideal:
            Vgrid = np.linspace(0.6 * Vc, 4.0 * Vc, 800)
            Preal = p_vdw(Vgrid, T_K, a, b)
            Pid = p_ideal(Vgrid, T_K)
            okr = (Preal > 0) & (Preal < 3 * Pc)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
                ax.plot(Vgrid[okr], Preal[okr], color=C_VDW, lw=2.6, label="Real gas (van der Waals)")
                ax.plot(Vgrid, np.minimum(Pid, 3 * Pc), color=C_IDEAL, lw=2.0, ls="--",
                        label="Ideal gas RT/V_m")
                ax.plot(Vm, P_bar, "*", color=C_USER, ms=14, zorder=5, label="Current state")
                ax.set_ylim(0, 3 * Pc)
                style_ax(ax, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                         f"P–V at T = {T_K:.1f} K: real vs ideal")
                ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
                fig.tight_layout()
                show(fig)
        else:
            off_msg("Real vs ideal P–V")
        if show_z:
            Pr_z = np.linspace(0.05, 5.0, 300)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
                for idx, Tr_i in enumerate([0.9, 1.0, 1.2, 1.5, 2.0]):
                    ax.plot(Pr_z, z_stable_curve(Tr_i, Pr_z), color=ISO_COLORS[idx], lw=2.2,
                            label=f"T_r = {Tr_i:g}")
                ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.6, label="Ideal gas (Z = 1)")
                ax.plot(1, ZC, "o", color=C_CRIT, ms=9, label="Critical point (Z = 0.375)")
                ax.plot(Pr, Z, "*", color=C_USER, ms=14, zorder=6,
                        label=f"Current state (Z = {Z:.3f})")
                ax.set_ylim(0, 1.6)
                style_ax(ax, "Reduced pressure P_r", "Compressibility Z = PV_m/(RT)",
                         "Compressibility factor against reduced pressure")
                style_legend(ax, fontsize=8.5)
                fig.tight_layout()
                show(fig)
        else:
            off_msg("Z vs reduced pressure")

    # ---- 2 ------------------------------------------------------------
    with section("2. Liquid–vapour transition", "Important",
                 "Shows isotherms in reduced variables, the coexistence dome where liquid and vapour "
                 "can coexist, and the spinodal limit of stability."):
        st.markdown(
            "Below the critical temperature (Tᵣ < 1) an isotherm has a wiggle. The region inside the "
            "dome is where liquid and vapour can exist together. The dashed curve is the spinodal, "
            "the limit of mechanical stability.")
        if show_dome:
            Vr_grid = np.linspace(0.4, 3.0, 1000)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 6.0), dpi=120)
                for idx, Tr_i in enumerate(sorted(set(iso_sel))):
                    Pr_i = pr_iso(Vr_grid, Tr_i)
                    ok = (Pr_i > 0) & (Pr_i < 2.6)
                    ax.plot(Vr_grid[ok], Pr_i[ok], color=ISO_COLORS[idx % 8], lw=2.0,
                            label=f"T_r = {Tr_i:g}")
                Tr_dome = np.linspace(0.6, 0.995, 60)
                dome = [psat_reduced(float(t_)) for t_ in Tr_dome]
                Pr_d = np.array([d_[0] for d_ in dome])
                Vl_d = np.array([d_[1] for d_ in dome])
                Vg_d = np.array([d_[2] for d_ in dome])
                okd = np.isfinite(Pr_d)
                if okd.any():
                    ax.plot(Vl_d[okd], Pr_d[okd], color=C_DOME, lw=2.2, label="Coexistence curve")
                    ax.plot(Vg_d[okd], Pr_d[okd], color=C_DOME, lw=2.2)
                V_sp = np.linspace(2.0 / 3.0 + 1e-3, 3.0, 800)
                P_sp = (3 * V_sp - 2) / V_sp**3
                oks = (P_sp > 0) & (P_sp < 2.6)
                ax.plot(V_sp[oks], P_sp[oks], ls="--", color="#94A3B8", lw=1.8, label="Spinodal")
                ax.plot(1, 1, "o", color=C_CRIT, ms=11, zorder=6, label="Critical point (1, 1)")
                ax.plot(Vr, Pr, "*", color=C_USER, ms=14, zorder=7, label="Current state")
                ax.set_xlim(0.4, 3.0)
                ax.set_ylim(0, 2.6)
                style_ax(ax, "Reduced molar volume V_r = Vₘ/V_c", "Reduced pressure P_r = P/P_c",
                         "Reduced isotherms with the coexistence dome")
                ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor=p["border"],
                          loc="upper right")
                fig.tight_layout()
                show(fig)
        else:
            off_msg("Coexistence dome")

    # ---- 3 ------------------------------------------------------------
    with section("3. Maxwell equal-area construction", "Essential",
                 "Draws the horizontal tie line at the saturation pressure, with equal areas above and "
                 "below it. This gives Pₛₐₜ and the liquid and vapour molar volumes."):
        st.markdown(
            "The real isotherm is replaced by a flat line at the saturation pressure. The line is "
            "placed so that the area above it equals the area below it. This is the Maxwell "
            "equal-area rule, and it gives the coexistence pressure.")
        st.markdown("**A. At the current temperature**")
        if not show_max:
            off_msg("Maxwell construction")
        elif T_K >= Tc or not np.isfinite(Psat):
            st.info("The Maxwell construction at the current temperature exists only below T꜀. "
                    "Lower the temperature to see the tie line.")
        else:
            Vg_grid = np.linspace(max(0.85 * Vl, 1.02 * b), 1.15 * Vg, 900)
            Pg = p_vdw(Vg_grid, T_K, a, b)
            okg = (Pg > -0.2 * Pc) & (Pg < 2.0 * Pc)
            p_tie = st.slider(
                "Drag trial tie-line pressure P_trial (bar) to test Maxwell equal-area",
                min_value=float(max(0.05 * Pc, 0.2 * Psat)),
                max_value=float(min(1.8 * Pc, 1.8 * Psat)),
                value=float(Psat),
                step=float(max(0.01, 0.005 * Pc)),
                key="vdw_tie_p",
            )
            xg = np.linspace(Vl, Vg, 3000)
            yg = p_vdw(xg, T_K, a, b) - p_tie
            A1 = trap(np.maximum(yg, 0.0), xg)
            A2 = trap(np.maximum(-yg, 0.0), xg)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
                ax.plot(Vg_grid[okg], Pg[okg], color=C_VDW, lw=2.6, label="Van der Waals isotherm")
                ax.axhline(p_tie, color=C_HEAD, lw=2.0, label=f"Trial tie line P = {p_tie:.3f} bar (Pₛₐₜ = {Psat:.3f})")
                ax.fill_between(xg, p_vdw(xg, T_K, a, b), p_tie, where=(yg >= 0),
                                color=C_GREEN, alpha=0.35, label=f"Equal area A₁ = {A1:.4f}")
                ax.fill_between(xg, p_vdw(xg, T_K, a, b), p_tie, where=(yg < 0),
                                color=C_RED, alpha=0.30, label=f"Equal area A₂ = {A2:.4f}")
                ax.plot([Vl, Vg], [Psat, Psat], "o", color=C_DOME, ms=8, zorder=5,
                        label=f"V_l = {Vl:.4f}, V_g = {Vg:.4f} L/mol")
                ax.plot(Vm, P_bar, "*", color=C_USER, ms=14, zorder=6, label="Current state")
                ax.set_ylim(-0.2 * Pc, 2.0 * Pc)
                style_ax(ax, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                         f"Isotherm at T = {T_K:.1f} K with Maxwell construction")
                style_legend(ax, fontsize=8.5)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Maxwell construction", "Value"], [
                ("Saturation pressure Pₛₐₜ (bar)", [f"{Psat:.4f}"], True),
                ("Liquid molar volume V_l (L/mol)", [f"{Vl:.4f}"], True),
                ("Vapour molar volume V_g (L/mol)", [f"{Vg:.4f}"], True),
                ("Area A₁ above the tie line (bar·L/mol)", [f"{A1:.6f}"], False),
                ("Area A₂ below the tie line (bar·L/mol)", [f"{A2:.6f}"], False),
                ("Difference A₁ − A₂ (should be ≈ 0)", [f"{A1 - A2:.2e}"], True),
            ]), unsafe_allow_html=True)

        st.markdown("**B. Reduced construction at a chosen reduced temperature**")
        Tm = st.select_slider("Reduced temperature for the construction (Tᵣ < 1)",
                              options=[0.80, 0.85, 0.90, 0.95], value=0.90, key="vdw_tm")
        Pr_m, Vl_m, Vg_m = psat_reduced(Tm)
        if not np.isfinite(Pr_m):
            st.warning("The equal-area construction could not be solved at this temperature.")
        else:
            Vx = np.linspace(Vl_m * 0.85, Vg_m * 1.15, 800)
            Pxc = pr_iso(Vx, Tm)
            okm = (Pxc > -0.5) & (Pxc < 2.5)
            xg_r = np.linspace(Vl_m, Vg_m, 4000)
            yg_r = pr_iso(xg_r, Tm) - Pr_m
            A_pos = trap(np.maximum(yg_r, 0.0), xg_r)
            A_neg = trap(np.maximum(-yg_r, 0.0), xg_r)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
                ax.plot(Vx[okm], Pxc[okm], color=C_VDW, lw=2.6, label="Van der Waals isotherm")
                ax.axhline(Pr_m, color=C_HEAD, lw=2.0, label=f"Maxwell line, P_r,sat = {Pr_m:.4f}")
                ax.fill_between(xg_r, pr_iso(xg_r, Tm), Pr_m, where=(yg_r >= 0),
                                color=C_GREEN, alpha=0.35, label="Area above the line")
                ax.fill_between(xg_r, pr_iso(xg_r, Tm), Pr_m, where=(yg_r < 0),
                                color=C_RED, alpha=0.35, label="Area below the line")
                ax.plot([Vl_m, Vg_m], [Pr_m, Pr_m], "o", color=C_DOME, ms=8, zorder=5,
                        label="Liquid and vapour ends")
                ax.set_ylim(-0.2, 2.0)
                style_ax(ax, "Reduced volume V_r = Vₘ/V_c", "Reduced pressure P_r = P/P_c",
                         f"Equal-area construction at Tᵣ = {Tm:g}")
                style_legend(ax, fontsize=8.5)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Saturation pressure P_r,sat", [f"{Pr_m:.4f}"], True),
                ("Saturation pressure (bar)", [f"{Pr_m * Pc:.3f}"], True),
                ("Liquid reduced volume V_r,l", [f"{Vl_m:.4f}"], False),
                ("Vapour reduced volume V_r,g", [f"{Vg_m:.4f}"], False),
                ("Liquid molar volume (L/mol)", [f"{Vl_m * Vc:.4f}"], False),
                ("Vapour molar volume (L/mol)", [f"{Vg_m * Vc:.4f}"], False),
                ("Area above the line", [f"{A_pos:.6f}"], False),
                ("Area below the line", [f"{A_neg:.6f}"], False),
                ("Difference (should be ≈ 0)", [f"{A_pos - A_neg:.2e}"], True),
            ]), unsafe_allow_html=True)

    # ---- 4 ------------------------------------------------------------
    with section("4. Phase diagram (P–T)", "Essential",
                 "The vapour-pressure curve on a log scale, with liquid, gas and supercritical "
                 "regions, the critical point, the triple point and the current state."):
        st.markdown(
            "The coexistence curve separates the liquid and gas regions. Above T꜀ there is no "
            "distinct liquid or gas: the supercritical fluid can be compressed into a liquid-like or a "
            "gas-like state without a phase boundary.")
        if show_pt:
            Trg = np.linspace(0.5, 0.999, 120)
            Pg_pt = np.array([psat_reduced(float(t_))[0] * Pc for t_ in Trg])
            Tg_pt = Trg * Tc
            okpt = np.isfinite(Pg_pt) & (Pg_pt > 0)
            tp = TRIPLE.get(choice_name)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
                ax.set_yscale("log")
                top = 3 * Pc
                if okpt.any():
                    bottom = float(Pg_pt[okpt].min()) * 0.5
                    ax.fill_between(Tg_pt[okpt], Pg_pt[okpt], top, color="#BFDBFE", alpha=0.55)
                    ax.fill_between(Tg_pt[okpt], bottom, Pg_pt[okpt], color="#FDE68A", alpha=0.55)
                    xs_sc = np.linspace(Tc, 1.15 * Tc, 60)
                    ax.fill_between(xs_sc, bottom, top, color="#FBCFE8", alpha=0.45)
                    ax.plot(Tg_pt[okpt], Pg_pt[okpt], color=C_DOME, lw=2.6,
                            label="Vapour-pressure curve (coexistence)")
                    ax.text(0.7 * Tc, top * 0.5, "Liquid", fontsize=12, fontweight="bold",
                            color="#1E3A8A")
                    ax.text(0.8 * Tc, bottom * 2.0, "Gas", fontsize=12, fontweight="bold",
                            color="#92400E")
                    ax.text(1.07 * Tc, top * 0.35, "Supercritical\nfluid", fontsize=10,
                            fontweight="bold", color="#9D174D", ha="center")
                ax.plot(Tc, Pc, "o", color=C_CRIT, ms=11, zorder=5,
                        label=f"Critical point ({Tc:.2f} K, {Pc:.2f} bar)")
                if tp:
                    ax.plot(tp[0], tp[1], "s", color=C_ORANGE, ms=9, zorder=5,
                            label=f"Triple point ({tp[0]:.2f} K, {tp[1]:.4g} bar)")
                ax.plot(T_K, P_bar, "*", color=C_USER, ms=14, zorder=6, label="Current state")
                xs_ = [0.5 * Tc, 1.15 * Tc] + ([tp[0] * 0.97] if tp else [])
                ax.set_xlim(min(xs_), max(xs_))
                low_vals = [P_bar, Pc] + ([float(Pg_pt[okpt].min())] if okpt.any() else []) \
                    + ([tp[1]] if tp else [])
                ax.set_ylim(min(low_vals) * 0.5, top)
                style_ax(ax, "Temperature T (K)", "Pressure P (bar, log scale)", "P–T phase diagram")
                ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"],
                          loc="lower right")
                fig.tight_layout()
                show(fig)
            if not tp:
                st.caption("No triple-point data are stored for this gas. Choose CO₂, N₂, O₂, H₂, "
                           "Ar, H₂O or NH₃ to see one.")
        else:
            off_msg("P–T diagram")

    # ---- 5 ------------------------------------------------------------
    with section("5. Critical point explorer", "Supporting",
                 "Compares the critical constants of common gases, and shows that reduced isochores "
                 "all pass through the critical point (1, 1)."):
        st.markdown(
            "Each gas has its own critical point, but in reduced variables all of them map to "
            "(1, 1, 1). The left panels compare the real critical constants of common gases. The "
            "right panel shows isochores: lines of constant reduced volume that all pass through the "
            "critical point. The table lists the critical constants and the inversion temperature of "
            "every preset gas.")
        names_e, Tcs_e, Pcs_e, Vcs_e, Tinv_e = [], [], [], [], []
        for nm in PRESET_NAMES:
            a_g, b_g, _ = GASES[nm]
            Tc_g, Pc_g, Vc_g = crit(a_g, b_g)
            names_e.append(nm.split(" (")[0])
            Tcs_e.append(Tc_g)
            Pcs_e.append(Pc_g)
            Vcs_e.append(Vc_g)
            Tinv_e.append(2 * a_g / (R * b_g))
        Tcs_e, Pcs_e, Vcs_e, Tinv_e = map(np.array, (Tcs_e, Pcs_e, Vcs_e, Tinv_e))
        sel_short = choice_name.split(" (")[0]
        with st.container(border=True):
            fig, (axT, axV) = plt.subplots(1, 2, figsize=(12, 5.0), dpi=120)
            for ax_, ylab, yvals, yuser in ((axT, "Critical pressure P_c (bar)", Pcs_e, Pc),
                                            (axV, "Critical molar volume V_c (L/mol)", Vcs_e, Vc)):
                ax_.scatter(Tcs_e, yvals, s=70, color=C_VDW, zorder=3)
                for nm_, x_, y_ in zip(names_e, Tcs_e, yvals):
                    ax_.annotate(nm_, (x_, y_), textcoords="offset points", xytext=(6, 5), fontsize=8.5)
                if sel_short in names_e:
                    i_sel = names_e.index(sel_short)
                    ax_.scatter([Tcs_e[i_sel]], [yvals[i_sel]], s=160, color=C_CRIT, zorder=4,
                                label=f"Selected: {sel_short}")
                else:
                    ax_.scatter([Tc], [yuser], s=160, marker="*", color=C_USER, zorder=4,
                                label="Your constants")
                style_ax(ax_, "Critical temperature T꜀ (K)", ylab)
                ax_.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor=p["border"])
            axT.set_title("P_c against T꜀", fontsize=11, fontweight="bold", color=C_HEAD)
            axV.set_title("V_c against T꜀", fontsize=11, fontweight="bold", color=C_HEAD)
            fig.tight_layout()
            show(fig)

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            Tr_iso = np.linspace(0.3, 2.0, 300)
            for idx, Vr_i in enumerate([0.5, 0.75, 1.0, 1.5, 2.0]):
                ax.plot(Tr_iso, pr_iso(Vr_i, Tr_iso), color=ISO_COLORS[idx * 2 % 8], lw=2.2,
                        label=f"V_r = {Vr_i:g}")
            ax.axvline(1.0, color=C_CRIT, ls=":", lw=1.4, label="T_r = 1")
            ax.axhline(1.0, color=C_CRIT, ls=":", lw=1.0)
            ax.plot(1, 1, "o", color=C_CRIT, ms=10, zorder=5)
            ax.set_ylim(-0.5, 3.0)
            style_ax(ax, "Reduced temperature Tᵣ = T/T_c", "Reduced pressure P_r = P/P_c",
                     "Reduced isochores (constant V_r) through the critical point")
            style_legend(ax, fontsize=8.5)
            fig.tight_layout()
            show(fig)

        rows_e = [(nm_, [f"{t_:.2f}", f"{p_:.2f}", f"{v_:.4f}", f"{ti_:.1f}"], nm_ == sel_short)
                  for nm_, t_, p_, v_, ti_ in zip(names_e, Tcs_e, Pcs_e, Vcs_e, Tinv_e)]
        st.markdown(results_table(["Gas", "T_c (K)", "P_c (bar)", "V_c (L/mol)", "T_inv (K)"],
                                  rows_e), unsafe_allow_html=True)
        st.caption("The highlighted row is the gas chosen in the Gas box, if it is a preset.")

    # ---- 6 ------------------------------------------------------------

with _tab_1:
    with section("6. Piston and cylinder experiment", "Core",
                 "Move a piston to change the molar volume at constant temperature and watch the "
                 "pressure rise along the isotherm."):
        st.markdown(
            "A gas sits in a cylinder at constant temperature. Pushing the piston down reduces the "
            "volume and raises the pressure. Move the piston with the slider. The right panel shows "
            "where that position sits on the isotherm.")
        Vp_frac = st.slider("Piston position: molar volume in units of V_c",
                            0.60, 4.00, 1.50, 0.01, key="vdw_piston")
        Vp = Vp_frac * Vc
        Pp_bar = p_vdw(Vp, T_K, a, b)
        with st.container(border=True):
            fig, (axc, axi) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=120,
                                           gridspec_kw={"width_ratios": [1, 1.4]})
            H = 1.0
            h_gas = (Vp / (4.0 * Vc)) * H
            axc.add_patch(Rectangle((-0.5, 0.0), 1.0, H * 1.1, fill=False, lw=3, ec=C_HEAD))
            axc.add_patch(Rectangle((-0.5, 0.0), 1.0, h_gas, color="#BFDBFE", zorder=1))
            axc.add_patch(Rectangle((-0.5, h_gas), 1.0, 0.05, color=C_HEAD, zorder=3))
            axc.annotate("", xy=(0.0, H * 1.25), xytext=(0.0, H * 1.6),
                         arrowprops=dict(arrowstyle="-|>", lw=3, color=C_CRIT))
            axc.text(0.0, H * 1.7, f"P = {Pp_bar:.2f} bar", ha="center", fontsize=12,
                     fontweight="bold", color=C_CRIT)
            axc.text(0.0, -0.12, f"V_m = {Vp:.4f} L/mol", ha="center", fontsize=11, color=C_HEAD)
            axc.set_xlim(-1.0, 1.0)
            axc.set_ylim(-0.25, H * 1.9)
            axc.set_aspect("equal")
            axc.set_xticks([])
            axc.set_yticks([])
            for sp in axc.spines.values():
                sp.set_visible(False)
            axc.set_title("Cylinder with piston", fontsize=12, fontweight="bold", color=C_HEAD)

            Vgrid_p = np.linspace(0.6 * Vc, 4.0 * Vc, 600)
            Pgrid_p = p_vdw(Vgrid_p, T_K, a, b)
            okp2 = (Pgrid_p > 0) & (Pgrid_p < 3 * Pc)
            axi.plot(Vgrid_p[okp2], Pgrid_p[okp2], color=C_VDW, lw=2.6,
                     label=f"Isotherm at T = {T_K:.0f} K")
            axi.plot(Vp, Pp_bar, "o", color=C_CRIT, ms=11, zorder=5, label="Piston position")
            axi.set_ylim(0, 3 * Pc)
            style_ax(axi, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                     "Pressure against volume during compression")
            axi.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Piston molar volume Vₘ (L/mol)", [f"{Vp:.4f}"], True),
            ("Pressure on the piston P (bar)", [f"{Pp_bar:.4f}"], True),
            ("Total volume V = n·V_m (L)", [f"{n_mol * Vp:.4f}"], False),
            ("Compressibility Z = PV_m/(RT)", [f"{Pp_bar * Vp / (R * T_K):.4f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("If the pressure on the piston is negative, the gas is under tension, which a "
                   "real gas cannot sustain in equilibrium. Such points are not drawn.")

    # ---- 7 ------------------------------------------------------------
    with section("7. Particle-level gas box", "Core",
                 "Connects the a and b terms to short-range repulsion and longer-range attraction, "
                 "with a qualitative Lennard-Jones curve and a 2D particle sketch."):
        st.markdown(
            "Two effects produce van der Waals behaviour. At **short range** molecules repel each "
            "other strongly, so they cannot overlap. This is the source of the excluded volume b. At "
            "**longer range** they attract weakly, which lowers the pressure. This is the source of "
            "the a term. The curve below is a simple model of this interaction (a Lennard-Jones "
            "potential, drawn only to illustrate the shape).")
        r_rel = np.linspace(0.9, 2.5, 400)
        U_lj = np.clip(4.0 * (r_rel**-12 - r_rel**-6), -1.5, 2.0)
        rng = np.random.default_rng(7)
        N_show = 40
        S_box = 3.0 * np.sqrt(Vr)
        pts = rng.uniform(0.0, S_box, size=(N_show, 2))
        with st.container(border=True):
            fig, (axu, axb) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
            style_ax(axu, "Separation r/σ", "Potential energy U/ε", "Molecular interaction (qualitative)")
            axu.axvspan(0.9, 1.122, color="#FCA5A5", alpha=0.35, label="Repulsion (short range)")
            axu.axvspan(1.122, 2.5, color="#BFDBFE", alpha=0.35, label="Attraction (longer range)")
            axu.plot(r_rel, U_lj, color=C_HEAD, lw=2.6)
            axu.axhline(0, color="gray", lw=1)
            axu.set_ylim(-1.2, 1.5)
            axu.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"], loc="upper right")

            axb.set_facecolor(C_PANEL)
            axb.add_patch(Rectangle((0.0, 0.0), S_box, S_box, fill=False, lw=2.5, ec=C_HEAD))
            for x_, y_ in pts:
                axb.add_patch(Circle((x_, y_), 0.04 * S_box, color=C_VDW, alpha=0.85))
            axb.set_xlim(-0.1 * S_box, 1.1 * S_box)
            axb.set_ylim(-0.1 * S_box, 1.1 * S_box)
            axb.set_aspect("equal")
            axb.set_xticks([])
            axb.set_yticks([])
            axb.set_title(f"Gas box (2D sketch), V_r = {Vr:.2f}", fontsize=12,
                          fontweight="bold", color=C_HEAD)
            fig.tight_layout()
            show(fig)
        st.caption("A smaller V_r means a more crowded box, so molecules feel each other's repulsion "
                   "more often. The sketch is random for illustration only.")

    # ---- 8 ------------------------------------------------------------
    with section("8. Joule–Thomson effect", "Supporting",
                 "Throttling at constant enthalpy cools or heats a gas depending on whether T is "
                 "above or below the inversion temperature."):
        st.markdown(
            "When a gas is forced through a porous plug or valve at constant enthalpy, its temperature "
            "changes. This is the Joule–Thomson effect, the principle behind gas liquefaction and "
            "refrigeration. Above the inversion temperature the gas warms on throttling; below it the "
            "gas cools.")
        st.markdown("**Theory (van der Waals, low-pressure approximation)**")
        st.latex(r"\mu_{JT} = \left(\frac{\partial T}{\partial P}\right)_H \approx \frac{1}{C_{p,m}}\left(\frac{2a}{RT} - b\right)")
        st.latex(r"T_{inv} = \frac{2a}{Rb}, \qquad \Delta T \approx \mu_{JT}\,\Delta P")
        st.caption(HELP_INV)
        Cp_m = 2.5 * R
        Tj = np.linspace(150.0, 1000.0, 500)
        muj = (2.0 * a / (R * Tj) - b) / Cp_m
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            ax.axhline(0, color=C_HEAD, lw=1.2)
            ax.fill_between(Tj, muj, 0, where=(muj > 0), color="#BBF7D0", alpha=0.55,
                            label="Cooling on throttling")
            ax.fill_between(Tj, muj, 0, where=(muj < 0), color="#FECACA", alpha=0.55,
                            label="Heating on throttling")
            ax.plot(Tj, muj, color=C_VDW, lw=2.6)
            ax.axvline(T_inv, color=C_CRIT, ls=":", lw=1.8, label=f"T_inv = {T_inv:.1f} K")
            ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Current T = {T_K:.0f} K")
            style_ax(ax, "Temperature T (K)", "μ_JT (K/bar)", "Joule–Thomson coefficient")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)
        jt_rows, jt_names, jt_tinv, jt_colors = [], [], [], []
        for nm in PRESET_NAMES:
            a_g, b_g, _ = GASES[nm]
            ti_g = 2 * a_g / (R * b_g)
            mu300 = (2.0 * a_g / (R * 300.0) - b_g) / Cp_m
            short = nm.split(" (")[0]
            jt_rows.append((short, [f"{ti_g:.1f}", f"{mu300:.4f}", f"{-10.0 * mu300:+.3f}"],
                            nm == choice_name))
            jt_names.append(short)
            jt_tinv.append(ti_g)
            jt_colors.append(C_CRIT if nm == choice_name else C_VDW)
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
            ax.bar(jt_names, jt_tinv, color=jt_colors, alpha=0.85)
            style_ax(ax, "Gas", "Inversion temperature T_inv (K)", "Inversion temperatures of common gases")
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Gas", "T_inv (K)", "μ_JT at 300 K (K/bar)",
                                   "T change for a 10 bar drop (K)"], jt_rows),
                    unsafe_allow_html=True)
        st.caption("A negative T change means the gas cools when the pressure drops. Values use the "
                   "linear approximation with C_p,m = 5R/2, so they show the trend.")

    # ---- 9 ------------------------------------------------------------

with _tab_2:
    with section("9. Departure functions", "Supporting",
                 "Residual internal energy and enthalpy show how attraction changes the energy "
                 "relative to an ideal gas at the same state."):
        st.markdown(
            "Attraction lowers the internal energy of a van der Waals gas relative to an ideal gas at "
            "the same T and Vₘ. The departure functions measure that difference.")
        st.latex(r"U_{res}=-\frac{a}{V_m},\qquad H_{res}=\frac{RTb}{V_m-b}-\frac{2a}{V_m}")
        Tg9 = np.linspace(100.0, 1000.0, 400)
        Ures = np.full_like(Tg9, -a / Vm * BAR_L_TO_J)
        Hres = (R * Tg9 * b / (Vm - b) - 2 * a / Vm) * BAR_L_TO_J
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
            ax.axhline(0, color=C_IDEAL, lw=1.2)
            ax.plot(Tg9, Ures, color=C_VDW, lw=2.2, label="Residual internal energy U_res")
            ax.plot(Tg9, Hres, color=C_ORANGE, lw=2.2, label="Residual enthalpy H_res")
            ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Current T = {T_K:.0f} K")
            style_ax(ax, "Temperature T (K)", "Residual function (J/mol)",
                     f"Departure functions at Vₘ = {Vm:.4f} L/mol")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)
        U_state = -a / Vm * BAR_L_TO_J
        H_state = (R * T_K * b / (Vm - b) - 2 * a / Vm) * BAR_L_TO_J
        st.markdown(results_table(["Quantity", "Value"], [
            ("Residual internal energy U_res (J/mol)", [f"{U_state:.2f}"], True),
            ("Residual enthalpy H_res (J/mol)", [f"{H_state:.2f}"], True),
            ("Residual PV term PV − RT (J/mol)", [f"{(P_bar * Vm - R * T_K) * BAR_L_TO_J:.2f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("Negative values mean the real gas has less energy than the ideal gas at the same "
                   "state. U_res does not depend on T at fixed Vₘ.")

    # ---- 10 -----------------------------------------------------------
    with section("10. Heat capacities", "Supporting",
                 "The difference C_p − C_v for a van der Waals gas, compared with the ideal value R."):
        st.markdown(
            "For an ideal gas C_p − C_v = R. For a van der Waals gas the difference depends on the "
            "state, because the attraction makes the energy depend on volume. The ratio "
            "(C_p − C_v)/R goes above 1 where attraction dominates.")
        st.latex(r"C_p - C_v = \frac{R}{1 - \dfrac{2a(V_m - b)^2}{RTV_m^3}}")
        Tg10 = np.linspace(100.0, 1000.0, 700)
        den10 = 1.0 - 2 * a * (Vm - b) ** 2 / (R * Tg10 * Vm**3)
        ratio10 = np.where(den10 > 0.02, 1.0 / den10, np.nan)
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
            ax.plot(Tg10, ratio10, color=C_VDW, lw=2.4, label="(C_p − C_v)/R, van der Waals")
            ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.6, label="Ideal gas (= 1)")
            ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Current T = {T_K:.0f} K")
            ax.set_ylim(0.8, 4.0)
            style_ax(ax, "Temperature T (K)", "(C_p − C_v) / R",
                     f"Heat-capacity difference at Vₘ = {Vm:.4f} L/mol")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)
        den_s = 1.0 - 2 * a * (Vm - b) ** 2 / (R * T_K * Vm**3)
        st.markdown(results_table(["Quantity", "Value"], [
            ("(C_p − C_v)/R at the state", [f"{1 / den_s:.4f}" if den_s > 0 else "—"], True),
            ("C_p − C_v at the state (J/(mol·K))", [f"{RJ / den_s:.3f}" if den_s > 0 else "—"], False),
        ]), unsafe_allow_html=True)
        st.caption("Where the denominator is near zero the value is not drawn, because the gas is close "
                   "to its mechanical stability limit.")

    # ---- 11 -----------------------------------------------------------
    with section("11. Isothermal work and entropy", "Core",
                 "Work done by the gas during an isothermal change is the area under the P–V curve; "
                 "the entropy change follows from Vₘ − b."):
        st.markdown(
            "In an isothermal change the gas stays at temperature T. The work done by the gas is the "
            "area under the P–V curve, and the reversible heat is T·ΔS. For a van der Waals gas the "
            "entropy depends on V − b, so the entropy change is R ln((V₂ − b)/(V₁ − b)).")
        st.latex(r"W_{by}=\int_{V_1}^{V_2}P\,dV,\qquad \Delta S=R\ln\frac{V_2-b}{V_1-b},\qquad Q=T\,\Delta S")
        f_iso = st.slider("Final molar volume as a multiple of the state Vₘ",
                          0.30, 3.00, 0.50, 0.01, key="iso_f")
        V1_iso = Vm
        V2_iso = f_iso * Vm
        if V2_iso <= 1.01 * b:
            st.warning("The final molar volume is too close to b. Choose a larger multiple.")
        else:
            Vg11 = np.linspace(min(V1_iso, V2_iso), max(V1_iso, V2_iso), 600)
            Pg11 = p_vdw(Vg11, T_K, a, b)
            sgn = 1.0 if V2_iso > V1_iso else -1.0
            W_by = sgn * trap(Pg11, Vg11) * BAR_L_TO_J
            dS = RJ * math.log((V2_iso - b) / (V1_iso - b))
            Q_in = T_K * dS
            W_id = R * T_K * math.log(V2_iso / V1_iso) * BAR_L_TO_J
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
                Vfull = np.linspace(0.6 * min(V1_iso, V2_iso), 1.4 * max(V1_iso, V2_iso), 600)
                Pfull = p_vdw(Vfull, T_K, a, b)
                okf = Pfull > 0
                ax.plot(Vfull[okf], Pfull[okf], color=C_VDW, lw=2.4, label="Isotherm")
                ax.fill_between(Vg11, 0, Pg11, color=C_ORANGE, alpha=0.35, label="Work area")
                ax.plot([V1_iso, V2_iso],
                        [p_vdw(V1_iso, T_K, a, b), p_vdw(V2_iso, T_K, a, b)],
                        "o", color=C_CRIT, ms=9, label="Start and end points")
                ax.set_ylim(0, float(np.nanmax(Pfull[okf])) * 1.1)
                style_ax(ax, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                         f"Isothermal change at T = {T_K:.0f} K")
                ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Work done by the gas, van der Waals (J/mol)", [f"{W_by:.2f}"], True),
                ("Work done by the gas, ideal gas (J/mol)", [f"{W_id:.2f}"], False),
                ("Entropy change ΔS (J/(mol·K))", [f"{dS:.4f}"], True),
                ("Heat absorbed by the gas Q = TΔS (J/mol)", [f"{Q_in:.2f}"], False),
            ]), unsafe_allow_html=True)
            st.caption("Compression (V₂ < V₁) makes W negative: work is done on the gas and heat leaves "
                       "it, so ΔS is negative.")

    # ---- 12 -----------------------------------------------------------
    with section("12. Adiabatic vs isothermal processes", "Core",
                 "A reversible adiabat (no heat exchange) and an isotherm from the same start, with "
                 "the work and final temperature of each."):
        st.markdown(
            "A reversible adiabatic change has no heat exchange, so the entropy stays constant. For a "
            "van der Waals gas with constant C_v this gives T(V − b)^(R/C_v) = constant. The adiabat "
            "is steeper than the isotherm, so the same volume change needs a different amount of work, "
            "and the temperature changes too.")
        st.latex(r"T\,(V - b)^{R/C_v} = \text{const}, \qquad P = \frac{RT}{V-b} - \frac{a}{V^2}")
        cv_r = st.slider("Heat capacity ratio C_v/R (1.5 = monatomic gas)", 1.5, 3.0, 1.5, 0.01,
                         key="ad_cv")
        f_ad = st.slider("Final molar volume as a multiple of the state Vₘ (adiabatic)",
                         0.30, 3.00, 0.50, 0.01, key="ad_f")
        V1_ad = Vm
        V2_ad = f_ad * Vm
        if V2_ad <= 1.01 * b:
            st.warning("The final molar volume is too close to b.")
        else:
            kk_ad = 1.0 / cv_r
            Vg_iso = np.linspace(min(V1_ad, V2_ad), max(V1_ad, V2_ad), 600)
            Vg_ad = np.linspace(V1_ad, V2_ad, 600)
            P_iso = p_vdw(Vg_iso, T_K, a, b)
            P_ad = adiabat_P(Vg_ad, T_K, V1_ad, a, b, kk_ad)
            W_iso = (1.0 if V2_ad > V1_ad else -1.0) * trap(P_iso, Vg_iso) * BAR_L_TO_J
            W_ad = trap(P_ad, Vg_ad) * BAR_L_TO_J
            T_final_ad = T_K * ((V1_ad - b) / (V2_ad - b)) ** kk_ad
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
                ax.plot(Vg_iso, P_iso, color=C_VDW, lw=2.6, label="Isotherm (T constant)")
                ax.plot(Vg_ad, P_ad, color=C_ORANGE, lw=2.6, label="Reversible adiabat (Q = 0)")
                ax.plot([V1_ad], [P_bar], "o", color=C_USER, ms=9, label="Start")
                ax.set_ylim(0, 3 * Pc)
                style_ax(ax, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                         "Isotherm and adiabat from the same starting state")
                ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Isothermal", "Adiabatic"], [
                ("Final temperature (K)", [f"{T_K:.2f}", f"{T_final_ad:.2f}"], True),
                ("Work done by the gas (J/mol)", [f"{W_iso:.2f}", f"{W_ad:.2f}"], True),
                ("Heat exchanged (J/mol)", ["see Section 11", "0"], False),
            ]), unsafe_allow_html=True)
            st.caption("Adiabatic compression heats the gas, so it needs more work than the isothermal "
                       "path to reach the same volume.")

    # ---- 13 -----------------------------------------------------------
    with section("13. Carnot cycle", "Supporting",
                 "Four reversible stages between two reservoirs. The efficiency depends only on the "
                 "two temperatures, not on the working gas."):
        st.markdown(
            "The Carnot cycle has four reversible stages: isothermal expansion at the hot temperature, "
            "adiabatic expansion, isothermal compression at the cold temperature, and adiabatic "
            "compression back to the start. The efficiency depends only on the two temperatures, "
            "whatever the working gas.")
        st.latex(r"\eta = 1 - \frac{T_c}{T_h}, \qquad \eta = \frac{W_{net}}{Q_h}")
        Tcold = st.slider("Cold reservoir temperature T꜀ (K)", 100.0, 1000.0, 250.0, 1.0,
                          key="car_tc")
        if Tcold >= T_K:
            st.warning("The cold temperature must be below the current T (the hot temperature).")
        else:
            Cv_c = 1.5
            V1c = Vm
            V2c = 1.5 * V1c
            ratio_c = T_K / Tcold
            V3c = b + (V2c - b) * ratio_c ** Cv_c
            V4c = b + (V1c - b) * ratio_c ** Cv_c
            Vg1 = np.linspace(V1c, V2c, 400)
            Vg2 = np.linspace(V2c, V3c, 400)
            Vg3 = np.linspace(V3c, V4c, 400)
            Vg4 = np.linspace(V4c, V1c, 400)
            P1c = p_vdw(Vg1, T_K, a, b)
            P2c = adiabat_P(Vg2, T_K, V2c, a, b, 1.0 / Cv_c)
            P3c = p_vdw(Vg3, Tcold, a, b)
            P4c = adiabat_P(Vg4, Tcold, V4c, a, b, 1.0 / Cv_c)
            W_net_c = (trap(P1c, Vg1) + trap(P2c, Vg2) + trap(P3c, Vg3) + trap(P4c, Vg4)) * BAR_L_TO_J
            Qh_c = T_K * RJ * math.log((V2c - b) / (V1c - b))
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
                ax.plot(Vg1, P1c, color=C_CRIT, lw=2.6, label="1→2 isothermal (T_h)")
                ax.plot(Vg2, P2c, color=C_ORANGE, lw=2.6, label="2→3 adiabatic")
                ax.plot(Vg3, P3c, color=C_VDW, lw=2.6, label="3→4 isothermal (T꜀)")
                ax.plot(Vg4, P4c, color=C_GREEN, lw=2.6, label="4→1 adiabatic")
                for lab, Vs_c, Ts_c in (("1", V1c, T_K), ("2", V2c, T_K),
                                        ("3", V3c, Tcold), ("4", V4c, Tcold)):
                    Ps_c = p_vdw(Vs_c, Ts_c, a, b)
                    ax.plot(Vs_c, Ps_c, "o", color=C_HEAD, ms=7)
                    ax.text(Vs_c, Ps_c, f"  {lab}", fontsize=12, fontweight="bold", color=C_HEAD,
                            va="bottom")
                style_ax(ax, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                         f"Carnot cycle, T_h = {T_K:.0f} K, T꜀ = {Tcold:.0f} K")
                ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Net work per cycle W_net (J/mol)", [f"{W_net_c:.2f}"], True),
                ("Heat absorbed at T_h, Q_h (J/mol)", [f"{Qh_c:.2f}"], False),
                ("Efficiency from the cycle, W_net/Q_h", [f"{W_net_c / Qh_c:.4f}"], True),
                ("Carnot efficiency 1 − T꜀/T_h", [f"{1 - Tcold / T_K:.4f}"], True),
            ]), unsafe_allow_html=True)
            st.caption("The two efficiencies agree, which confirms that the efficiency does not depend "
                       "on the working substance. The gas is assumed to have C_v = 1.5R.")

    # ---- 14 -----------------------------------------------------------
    with section("14. Otto cycle", "Supporting",
                 "The petrol-engine cycle with two adiabatic and two constant-volume steps, using the "
                 "van der Waals gas as the working fluid."):
        st.markdown(
            "The Otto cycle models a petrol engine. It has two adiabatic strokes (compression and "
            "expansion) and two constant-volume steps (heat added at the top of the compression, and "
            "heat removed at the bottom). The ideal-gas efficiency is 1 − r^(1−γ).")
        st.latex(r"\eta_{Otto} = 1 - \frac{1}{r^{\gamma - 1}}, \qquad \gamma = \frac{C_p}{C_v}")
        r_c = st.slider("Compression ratio r = V₁/V₂", 2.0, 12.0, 6.0, 0.1, key="otto_r")
        ratio_T = st.slider("Heat addition T₃ / T₂", 1.0, 5.0, 2.5, 0.05, key="otto_T")
        V1o = Vm
        V2o = V1o / r_c
        if V2o <= 1.01 * b:
            st.warning("The compressed volume is too close to b. Reduce the compression ratio.")
        else:
            kk_o = 1.0 / 1.5
            T2o = T_K * ((V1o - b) / (V2o - b)) ** kk_o
            T3o = ratio_T * T2o
            T4o = T3o * ((V2o - b) / (V1o - b)) ** kk_o
            Vo_a = np.linspace(V1o, V2o, 400)
            Vo_b = np.linspace(V2o, V1o, 400)
            Pa_o = adiabat_P(Vo_a, T_K, V1o, a, b, kk_o)
            Pb_o = adiabat_P(Vo_b, T3o, V2o, a, b, kk_o)
            W_net_o = (trap(Pa_o, Vo_a) + trap(Pb_o, Vo_b)) * BAR_L_TO_J
            Q_in_o = 1.5 * RJ * (T3o - T2o)
            eta_o = W_net_o / Q_in_o
            eta_id = 1.0 - r_c ** (1.0 - 5.0 / 3.0)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
                P2o = p_vdw(V2o, T2o, a, b)
                P3o = p_vdw(V2o, T3o, a, b)
                P1o = p_vdw(V1o, T_K, a, b)
                P4o = p_vdw(V1o, T4o, a, b)
                ax.plot(Vo_a, Pa_o, color=C_VDW, lw=2.6, label="1→2 adiabatic compression")
                ax.plot([V2o, V2o], [P2o, P3o], color=C_CRIT, lw=2.6,
                        label="2→3 heat added (constant V)")
                ax.plot(Vo_b, Pb_o, color=C_ORANGE, lw=2.6, label="3→4 adiabatic expansion")
                ax.plot([V1o, V1o], [P4o, P1o], color=C_GREEN, lw=2.6,
                        label="4→1 heat removed (constant V)")
                for lab, Vs_o, Ps_o in (("1", V1o, P1o), ("2", V2o, P2o),
                                        ("3", V2o, P3o), ("4", V1o, P4o)):
                    ax.plot(Vs_o, Ps_o, "o", color=C_HEAD, ms=7)
                    ax.text(Vs_o, Ps_o, f"  {lab}", fontsize=12, fontweight="bold", color=C_HEAD,
                            va="bottom")
                style_ax(ax, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                         f"Otto cycle, r = {r_c:.1f}, T₃/T₂ = {ratio_T:.2f}")
                ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Temperatures T₁, T₂, T₃, T₄ (K)",
                 [f"{T_K:.1f}, {T2o:.1f}, {T3o:.1f}, {T4o:.1f}"], False),
                ("Heat added Q_in (J/mol)", [f"{Q_in_o:.2f}"], False),
                ("Net work W_net (J/mol)", [f"{W_net_o:.2f}"], True),
                ("Efficiency of this van der Waals cycle", [f"{eta_o:.4f}"], True),
                ("Ideal-gas Otto efficiency (γ = 5/3)", [f"{eta_id:.4f}"], False),
            ]), unsafe_allow_html=True)
            st.caption("The real-gas efficiency differs a little from the ideal value, because the "
                       "excluded volume and attraction change the adiabats.")

    # ---- 15 -----------------------------------------------------------

with _tab_3:
    with section("15. Stability regions", "Important",
                 "Regions where dP/dV_m is negative (stable) or positive (unstable), with the spinodal "
                 "points and the isothermal compressibility."):
        st.markdown(
            "A gas is mechanically stable where pressure falls as volume rises, so (∂P/∂V_m)_T < 0. "
            "Where the slope is positive the isotherm is unstable. The isothermal compressibility κ_T "
            "is positive only in the stable region, and it grows without limit at the critical point.")
        st.latex(r"\left(\frac{\partial P}{\partial V_m}\right)_T=-\frac{RT}{(V_m-b)^2}+\frac{2a}{V_m^3}")
        Vs_ = np.linspace(1.02 * b, 3.0 * Vc, 900)
        Ps_ = p_vdw(Vs_, T_K, a, b)
        ds_ = -R * T_K / (Vs_ - b) ** 2 + 2 * a / Vs_**3
        oks_ = (Ps_ > 0) & (Ps_ < 3 * Pc)
        stb = oks_ & (ds_ < 0)
        unst = oks_ & (ds_ >= 0)
        with st.container(border=True):
            fig, (axs, axk) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
            axs.plot(Vs_[stb], Ps_[stb], "o", ms=2.5, color=C_GREEN, label="Stable (dP/dV < 0)")
            axs.plot(Vs_[unst], Ps_[unst], "o", ms=2.5, color=C_RED, label="Unstable (dP/dV ≥ 0)")
            axs.plot(Vm, P_bar, "*", color=C_USER, ms=14, zorder=5, label="Current state")
            axs.set_ylim(0, 3 * Pc)
            style_ax(axs, "Molar volume Vₘ (L/mol)", "Pressure P (bar)", "Isotherm coloured by stability")
            axs.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor=p["border"])
            kap = np.where(stb, -1.0 / (Vs_ * np.where(stb, ds_, np.nan)), np.nan)
            axk.semilogy(Vs_, kap, color=C_VDW, lw=2.0)
            style_ax(axk, "Molar volume Vₘ (L/mol)", "κ_T (1/bar, log scale)",
                     "Isothermal compressibility in the stable region")
            fig.tight_layout()
            show(fig)
        sp_roots = np.roots([4.0 * Tr, -9.0, 6.0, -1.0]) if Tr > 0 else np.array([])
        sp_vals = sorted(z.real * Vc for z in sp_roots
                         if abs(z.imag) < 1e-7 and z.real > 1.0 / 3.0 + 1e-9)
        sp_txt = (f"{sp_vals[0]:.4f} and {sp_vals[-1]:.4f}"
                  if (T_K < Tc and len(sp_vals) >= 2) else "none (T ≥ T꜀)")
        st.markdown(results_table(["Quantity", "Value"], [
            ("Spinodal molar volumes (L/mol)", [sp_txt], True),
            ("Reduced temperature Tᵣ", [f"{Tr:.4f}"], False),
            ("Stability of the current state", [S["stab"]], True),
        ]), unsafe_allow_html=True)
        st.caption("Spinodal volumes solve 4T_r V_r³ − (3V_r − 1)² = 0. Between them the isotherm "
                   "slopes upward and the gas cannot stay homogeneous.")

    # ---- 16 -----------------------------------------------------------
    with section("16. Critical exponents", "Advanced",
                 "Power-law scaling of the density difference and the saturation pressure near T꜀, "
                 "shown on a log–log plot."):
        st.markdown(
            "Near T꜀ the density difference between liquid and gas and the deviation of the "
            "saturation pressure follow power laws. Mean-field van der Waals theory gives β = 1/2 and "
            "a slope of 1 for the pressure deviation. Real fluids near T꜀ give slightly different "
            "values (β ≈ 0.33 for most fluids).")
        st.latex(r"\rho_l-\rho_g\propto(1-T_r)^{\beta},\qquad |P_{r,sat}-1|\propto(1-T_r)^{\delta_s}")
        rows16 = []
        for ep in np.logspace(-3, -0.7, 14):
            Prs, Vl_r, Vg_r = psat_reduced(float(1.0 - ep))
            if np.isfinite(Prs) and abs(Prs - 1.0) > 0:
                rows16.append((ep, 1.0 / Vl_r - 1.0 / Vg_r, abs(Prs - 1.0)))
        arr16 = np.array(rows16)
        if len(arr16) >= 3:
            s_b = float(np.polyfit(np.log(arr16[:, 0]), np.log(arr16[:, 1]), 1)[0])
            s_d = float(np.polyfit(np.log(arr16[:, 0]), np.log(arr16[:, 2]), 1)[0])
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
                ax.loglog(arr16[:, 0], arr16[:, 1], "o", color=C_VDW, ms=6,
                          label="Density difference (reduced)")
                ax.loglog(arr16[:, 0], arr16[:, 2], "s", color=C_ORANGE, ms=6, label="|P_r,sat − 1|")
                xr = np.logspace(-3, -0.7, 50)
                ax.loglog(xr, 2.0 * xr**0.5, "--", color=C_VDW, lw=1.4, label="Slope 1/2 (reference)")
                ax.loglog(xr, xr, "--", color=C_ORANGE, lw=1.4, label="Slope 1 (reference)")
                style_ax(ax, "1 − Tᵣ", "Quantity (reduced)", "Critical scaling on a log–log plot")
                style_legend(ax, fontsize=8.5)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Exponent", "Fitted slope", "Mean-field value"], [
                ("β (density difference)", [f"{s_b:.3f}"], True),
                ("δ_s (saturation pressure)", [f"{s_d:.3f}"], True),
            ]), unsafe_allow_html=True)
            st.caption("The fitted slopes come from the equal-area construction, so they test the "
                       "model itself, not experimental data.")
        else:
            st.warning("Not enough points to fit the exponents.")

    # ---- 17 -----------------------------------------------------------
    with section("17. Corresponding states", "Supporting",
                 "Gases with different constants collapse onto one curve in reduced variables."):
        st.markdown(
            "Gases with different a and b look different in real units. In reduced variables their "
            "isotherms at the same Tᵣ collapse onto one curve. The left panel shows the real units, "
            "and the right panel shows the reduced units, where the curves collapse.")
        Tr_cs = st.slider("Reduced temperature Tᵣ for the comparison", 0.8, 2.0, 1.2, 0.01,
                          key="cs_tr")
        Vr_cs = np.linspace(0.45, 3.0, 500)
        with st.container(border=True):
            fig, (axd, axr) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=120)
            for idx, nm in enumerate(PRESET_NAMES):
                a_g, b_g, _ = GASES[nm]
                Tc_g, Pc_g, Vc_g = crit(a_g, b_g)
                Pr_cs = pr_iso(Vr_cs, Tr_cs)
                okc = Pr_cs > 0
                axd.plot(Vr_cs[okc] * Vc_g, Pr_cs[okc] * Pc_g, color=ISO_COLORS[idx], lw=2.0,
                         label=nm.split(" (")[0])
                axr.plot(Vr_cs[okc], Pr_cs[okc], color=ISO_COLORS[idx], lw=2.0,
                         label=nm.split(" (")[0])
            style_ax(axd, "Molar volume Vₘ (L/mol)", "Pressure P (bar)", "Real units")
            style_ax(axr, "Reduced volume V_r", "Reduced pressure P_r", "Reduced units: curves collapse")
            axd.set_ylim(0, 400)
            axr.set_ylim(0, 2.6)
            axd.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)
        rows17 = []
        for nm in PRESET_NAMES:
            a_g, b_g, _ = GASES[nm]
            Tc_g, Pc_g, Vc_g = crit(a_g, b_g)
            rows17.append((nm.split(" (")[0], [f"{Tc_g:.2f}", f"{Pc_g:.2f}", f"{Vc_g:.4f}"],
                           nm == choice_name))
        st.markdown(results_table(["Gas", "T_c (K)", "P_c (bar)", "V_c (L/mol)"], rows17),
                    unsafe_allow_html=True)
        st.caption("The collapse is exact for the van der Waals model. Real gases follow it only "
                   "approximately, which is why corresponding-states charts are useful but not exact.")

    # ---- 18 -----------------------------------------------------------
    with section("18. Mixing rules", "Advanced",
                 "Mixture a and b, and the mixture critical temperature, as functions of composition "
                 "and the interaction parameter k₁₂."):
        st.markdown(
            "For a mixture, the van der Waals constants are averaged over the mole fractions. The "
            "cross term a₁₂ = √(a₁a₂)(1 − k₁₂) allows for attraction between unlike molecules. The "
            "parameter k₁₂ is usually small and is fitted to data.")
        st.latex(r"a_{mix}=\sum_i\sum_j x_ix_j a_{ij},\qquad b_{mix}=\sum_i x_ib_i,\qquad a_{ij}=\sqrt{a_ia_j}\,(1-k_{ij})")
        mA = st.selectbox("Gas A", PRESET_NAMES, index=0, key="mix_A")
        mB = st.selectbox("Gas B", PRESET_NAMES, index=1, key="mix_B")
        xA = st.slider("Mole fraction of gas A, x_A", 0.0, 1.0, 0.5, 0.01, key="mix_x")
        k12 = st.slider("Binary interaction parameter k₁₂", 0.0, 0.3, 0.0, 0.01, key="mix_k")
        a1m, b1m, _ = GASES[mA]
        a2m, b2m, _ = GASES[mB]
        xs_m = np.linspace(0.0, 1.0, 201)
        x2_m = 1.0 - xs_m
        a12m = math.sqrt(a1m * a2m) * (1.0 - k12)
        a_mix_arr = xs_m**2 * a1m + 2 * xs_m * x2_m * a12m + x2_m**2 * a2m
        b_mix_arr = xs_m * b1m + x2_m * b2m
        Tc_mix_arr = 8 * a_mix_arr / (27 * R * b_mix_arr)
        x1m, x2m = xA, 1.0 - xA
        a_mix = x1m**2 * a1m + 2 * x1m * x2m * a12m + x2m**2 * a2m
        b_mix = x1m * b1m + x2m * b2m
        Tc_mix, Pc_mix, Vc_mix = crit(a_mix, b_mix)
        with st.container(border=True):
            fig, (axa, axb, axt) = plt.subplots(1, 3, figsize=(14, 4.6), dpi=120)
            style_ax(axa, "Mole fraction of A", "a_mix (bar·L²/mol²)", "Attraction constant")
            axa.plot(xs_m, a_mix_arr, color=C_VDW, lw=2.2)
            axa.plot(xA, a_mix, "o", color=C_CRIT, ms=8)
            style_ax(axb, "Mole fraction of A", "b_mix (L/mol)", "Excluded volume")
            axb.plot(xs_m, b_mix_arr, color=C_ORANGE, lw=2.2)
            axb.plot(xA, b_mix, "o", color=C_CRIT, ms=8)
            style_ax(axt, "Mole fraction of A", "Critical temperature T꜀ (K)", "Mixture T꜀")
            axt.plot(xs_m, Tc_mix_arr, color=C_GREEN, lw=2.2)
            axt.plot(xA, Tc_mix, "o", color=C_CRIT, ms=8)
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Quantity", "Gas A", "Gas B", "Mixture"], [
            ("Mole fraction", [f"{x1m:.2f}", f"{x2m:.2f}", "1.00"], False),
            ("a (bar·L²/mol²)", [f"{a1m:.4f}", f"{a2m:.4f}", f"{a_mix:.4f}"], True),
            ("b (L/mol)", [f"{b1m:.5f}", f"{b2m:.5f}", f"{b_mix:.5f}"], True),
            ("Critical temperature T꜀ (K)",
             [f"{crit(a1m, b1m)[0]:.2f}", f"{crit(a2m, b2m)[0]:.2f}", f"{Tc_mix:.2f}"], False),
            ("Critical pressure P_c (bar)",
             [f"{crit(a1m, b1m)[1]:.2f}", f"{crit(a2m, b2m)[1]:.2f}", f"{Pc_mix:.2f}"], False),
        ]), unsafe_allow_html=True)

    # ---- 19 -----------------------------------------------------------
    with section("19. Redlich–Kwong and Peng–Robinson", "Advanced",
                 "Compares the compressibility from van der Waals with two more accurate cubic "
                 "equations of state."):
        st.markdown(
            "Van der Waals is the simplest cubic equation of state. Redlich–Kwong and Peng–Robinson "
            "add a temperature-dependent attraction term, and they usually match real gases better "
            "near the critical point. All three are solved here for the compressibility factor Z. The "
            "Peng–Robinson acentric factor ω describes how non-spherical the molecule is.")
        st.latex(r"\text{vdW: } Z^3 - (1+B)Z^2 + AZ - AB = 0")
        st.latex(r"\text{RK: } Z^3 - Z^2 + (A - B - B^2)Z - AB = 0")
        st.latex(r"\text{PR: } Z^3 - (1-B)Z^2 + (A - 3B^2 - 2B)Z - (AB - B^2 - B^3) = 0")
        omega = st.slider("Acentric factor ω (CO₂ ≈ 0.225, N₂ ≈ 0.04)", 0.0, 0.5, 0.225, 0.005,
                          key="eos_w")
        Pgrid_e = np.linspace(0.5, 150.0, 300)
        Zv_e = np.array([eos_Z("vdW", p_, T_K, a, b, omega) for p_ in Pgrid_e])
        Zr_e = np.array([eos_Z("RK", p_, T_K, a, b, omega) for p_ in Pgrid_e])
        Zp_e = np.array([eos_Z("PR", p_, T_K, a, b, omega) for p_ in Pgrid_e])
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            ax.plot(Pgrid_e, Zv_e, color=C_VDW, lw=2.4, label="Van der Waals")
            ax.plot(Pgrid_e, Zr_e, color=C_ORANGE, lw=2.4, label="Redlich–Kwong")
            ax.plot(Pgrid_e, Zp_e, color=C_GREEN, lw=2.4, label="Peng–Robinson")
            ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.4, label="Ideal gas (Z = 1)")
            ax.plot(P_bar, Z, "*", color=C_USER, ms=14, zorder=5, label="Current state (vdW)")
            ax.set_ylim(0, 1.6)
            style_ax(ax, "Pressure P (bar)", "Compressibility Z", f"Z against P at T = {T_K:.0f} K")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Model", "Z at the current state"], [
            ("Van der Waals", [f"{eos_Z('vdW', P_bar, T_K, a, b, omega):.4f}"], True),
            ("Redlich–Kwong", [f"{eos_Z('RK', P_bar, T_K, a, b, omega):.4f}"], False),
            ("Peng–Robinson", [f"{eos_Z('PR', P_bar, T_K, a, b, omega):.4f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("Redlich–Kwong and Peng–Robinson use the same critical data for their constants, "
                   "so the comparison shows the shape of the models, not fitted data.")

    # ---- 20 -----------------------------------------------------------
    with section("20. Measured data overlay", "Optional",
                 "Enter measured pressures and molar volumes to compare them with the model and see "
                 "the percentage error."):
        st.markdown(
            "Type measured pressures (bar) and molar volumes (L/mol) at the current temperature. The "
            "page compares each one with the van der Waals prediction. Leave a volume blank to skip "
            "that row.")
        meas_df = pd.DataFrame({"Pressure P (bar)": [20.0, 40.0, 60.0],
                                "Measured molar volume Vₘ (L/mol)": [np.nan, np.nan, np.nan]})
        edited_m = st.data_editor(meas_df, num_rows="dynamic", width="stretch",
                                  key="meas_tbl")
        P_meas = pd.to_numeric(edited_m.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
        Vₘeas = pd.to_numeric(edited_m.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
        rows20, pts_P, pts_V = [], [], []
        for pm, vm in zip(P_meas, Vₘeas):
            if not np.isfinite(pm) or pm <= 0:
                continue
            Vₘodel = cubic_roots_dim(pm, T_K, a, b)
            Vₘodel = Vₘodel[-1] if Vₘodel else float("nan")
            if np.isfinite(vm) and np.isfinite(Vₘodel):
                err = 100 * (vm - Vₘodel) / Vₘodel
                rows20.append((f"P = {pm:.2f} bar", [f"{vm:.4f}", f"{V_model:.4f}", f"{err:+.2f}"], False))
                pts_P.append(pm)
                pts_V.append(vm)
            else:
                rows20.append((f"P = {pm:.2f} bar", ["—", fmt(Vₘodel, 4), "—"], False))
        if rows20:
            st.markdown(results_table(["Point", "Measured Vₘ (L/mol)", "Model Vₘ (L/mol)",
                                       "Error (%)"], rows20), unsafe_allow_html=True)
        else:
            st.info("Enter at least one pressure to see the model prediction.")
        Vgrid20 = np.linspace(0.6 * Vc, 4.0 * Vc, 600)
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            P20 = p_vdw(Vgrid20, T_K, a, b)
            ok20 = (P20 > 0) & (P20 < 3 * Pc)
            ax.plot(Vgrid20[ok20], P20[ok20], color=C_VDW, lw=2.4,
                    label=f"Van der Waals model, T = {T_K:.0f} K")
            if pts_P:
                ax.plot(pts_V, pts_P, "o", color=C_CRIT, ms=9, zorder=5, label="Measured points")
            ax.set_ylim(0, 3 * Pc)
            style_ax(ax, "Molar volume Vₘ (L/mol)", "Pressure P (bar)",
                     "Measured points against the model isotherm")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)

    # ---- 21 -----------------------------------------------------------
    with section("21. Virial expansion", "Advanced",
                 "Z written as a series in 1/V_m, the second virial coefficient B, and its zero at "
                 "the Boyle temperature."):
        st.markdown(
            "Real gases can be written as a power series in 1/V_m: Z = 1 + B/V_m + C/V_m² + …. The "
            "second virial coefficient B measures the net effect of attraction and repulsion between "
            "pairs of molecules. For a van der Waals gas B = b − a/(RT). B is negative at low "
            "temperature (attraction dominates) and positive at high temperature. It is zero at the "
            "Boyle temperature.")
        st.latex(r"Z=1+\frac{B}{V_m}+\frac{C}{V_m^2}+\cdots,\qquad B=b-\frac{a}{RT}")
        B_state = b - a / (R * T_K)
        Z_v1 = 1.0 + B_state / Vm
        err_virial = 100 * (Z_v1 - Z) / Z
        Tg21 = np.linspace(100.0, 1000.0, 400)
        B21 = (b - a / (R * Tg21)) * 1000.0
        Vz21 = np.linspace(1.2 * b, 6.0 * Vc, 500)
        Zex21 = p_vdw(Vz21, T_K, a, b) * Vz21 / (R * T_K)
        Zvi21 = 1.0 + (b - a / (R * T_K)) / Vz21
        ok21 = Zex21 > 0
        with st.container(border=True):
            fig, (axB, axZ) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
            axB.plot(Tg21, B21, color=C_VDW, lw=2.4, label="B(T) = b − a/(RT)")
            axB.axhline(0, color=C_IDEAL, lw=1.2)
            axB.axvline(T_boyle, color=C_CRIT, ls=":", lw=1.6,
                        label=f"Boyle temperature = {T_boyle:.1f} K")
            axB.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Current T = {T_K:.0f} K")
            style_ax(axB, "Temperature T (K)", "B (cm³/mol)", "Second virial coefficient")
            axB.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            axZ.plot(1.0 / Vz21[ok21], Zex21[ok21], color=C_VDW, lw=2.4, label="Exact van der Waals Z")
            axZ.plot(1.0 / Vz21, Zvi21, color=C_ORANGE, lw=2.0, ls="--", label="Virial, first order")
            axZ.axhline(1.0, color=C_IDEAL, lw=1.0)
            axZ.plot(1.0 / Vm, Z, "*", color=C_USER, ms=14, zorder=5, label="Current state")
            axZ.set_ylim(0, 1.6)
            style_ax(axZ, "1 / molar volume (L⁻¹·mol)", "Compressibility Z",
                     f"Z against 1/V_m at T = {T_K:.0f} K")
            axZ.legend(fontsize=9, frameon=True, facecolor="white", edgecolor=p["border"])
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Second virial coefficient B at T (cm³/mol)", [f"{B_state * 1000:.3f}"], True),
            ("Boyle temperature T_B (K), where B = 0", [f"{T_boyle:.2f}"], True),
            ("Z exact (van der Waals)", [f"{Z:.4f}"], False),
            ("Z from first-order virial expansion", [f"{Z_v1:.4f}"], False),
            ("Error of the first-order virial Z (%)", [f"{err_virial:+.2f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("The first-order virial expansion is accurate when the volume is large. Near the "
                   "liquid region higher terms in 1/V_m are needed.")

    # ---- 22 -----------------------------------------------------------
    with section("22. Maxwell–Boltzmann speed distribution", "Core",
                 "Samples molecular speeds for an ideal gas at the current temperature and "
                 "compares the histogram with the analytic Maxwell–Boltzmann curve.",
                 expanded=False):
        st.markdown(
            "In an ideal gas each velocity component is Gaussian with variance RT/M, and the "
            "speed distribution follows from the three components. The a and b constants do not "
            "enter here, because this section ignores molecular volume and attraction. It uses "
            "the same temperature T as the rest of the page.")
        st.latex(r"f(v)=4\pi\left(\frac{M}{2\pi RT}\right)^{3/2}v^2\exp\!\left(-\frac{Mv^2}{2RT}\right)")
        mb1, mb2 = st.columns(2)
        with mb1:
            M_gas = st.number_input("Molar mass M (g/mol)", min_value=1.0, max_value=500.0,
                                    value=28.01, step=0.01, format="%.2f", key="mb_M",
                                    help="Molar mass of the molecules. Examples: H₂ 2.016, "
                                         "N₂ 28.01, CO₂ 44.01.")
        with mb2:
            N_mb = int(st.number_input("Number of sampled molecules", min_value=500,
                                       max_value=200000, value=20000, step=500, key="mb_N",
                                       help="More molecules give a smoother histogram and "
                                            "more accurate sample averages."))

        M_kg = M_gas / 1000.0
        sigma_v = math.sqrt(RJ * T_K / M_kg)                 # per velocity component, m/s
        rng_mb = np.random.default_rng(42)                    # fixed seed: stable on rerun
        speeds = np.linalg.norm(rng_mb.normal(0.0, sigma_v, size=(N_mb, 3)), axis=1)

        v_mp_th = math.sqrt(2 * RJ * T_K / M_kg)              # most probable
        v_mean_th = math.sqrt(8 * RJ * T_K / (math.pi * M_kg))
        v_rms_th = math.sqrt(3 * RJ * T_K / M_kg)

        def f_mb_pdf(v):
            return (4 * math.pi * (M_kg / (2 * math.pi * RJ * T_K)) ** 1.5
                    * v**2 * np.exp(-M_kg * v**2 / (2 * RJ * T_K)))

        v_plot = np.linspace(0.0, 3.0 * v_rms_th, 800)
        v_norm = np.linspace(0.0, 10.0 * v_rms_th, 4000)     # wide grid for normalisation
        norm_mb = trap(f_mb_pdf(v_norm), v_norm)

        mean_s = float(np.mean(speeds))
        rms_s = float(np.sqrt(np.mean(speeds**2)))
        # Statistical tolerance: about 5 standard errors for this sample size.
        tol = max(0.01, 5 * 0.5 / math.sqrt(N_mb))
        ok_mean = abs(mean_s - v_mean_th) / v_mean_th < tol
        ok_rms = abs(rms_s - v_rms_th) / v_rms_th < tol

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            ax.hist(speeds, bins=60, range=(0.0, 3.0 * v_rms_th), density=True,
                    color=C_VDW, alpha=0.45, label=f"Sampled speeds (N = {N_mb})")
            ax.plot(v_plot, f_mb_pdf(v_plot), color=C_CRIT, lw=2.6,
                    label="Maxwell–Boltzmann f(v)")
            for v_line, lab, col in ((v_mp_th, "most probable", C_ORANGE),
                                     (v_mean_th, "mean", C_GREEN),
                                     (v_rms_th, "rms", C_IDEAL)):
                ax.axvline(v_line, color=col, ls="--", lw=1.4, label=f"{lab} = {v_line:.1f} m/s")
            style_ax(ax, "Speed v (m/s)", "Probability density f(v) (s/m)",
                     f"Molecular speeds at T = {T_K:.1f} K, M = {M_gas:.2f} g/mol")
            style_legend(ax, fontsize=8.5)
            fig.tight_layout()
            show(fig)

        rows_mb = [
            ("Most probable speed √(2RT/M) (m/s)", [f"{v_mp_th:.2f}", "—", check_mark(True)], False),
            ("Mean speed √(8RT/πM) (m/s)",
             [f"{v_mean_th:.2f}", f"{mean_s:.2f}", check_mark(ok_mean)], True),
            ("RMS speed √(3RT/M) (m/s)",
             [f"{v_rms_th:.2f}", f"{rms_s:.2f}", check_mark(ok_rms)], True),
            ("Normalisation ∫f(v) dv (should be 1)",
             [f"{norm_mb:.6f}", "—", check_mark(abs(norm_mb - 1.0) < 1e-4)], False),
        ]
        st.markdown(results_table(["Quantity", "Analytic", "Sampled", "Verdict"], rows_mb),
                    unsafe_allow_html=True)
        st.caption(f"The sample tolerance is {tol * 100:.2f} %, set from the sampling error for "
                   f"N = {N_mb}. The random seed is fixed, so the sample does not change on "
                   "each rerun. The speed distribution does not depend on the molecular "
                   "constants a and b, only on T and M.")

    # ----------------------------------------------------------------
    # Full equation list (optional, closed by default)
    # ----------------------------------------------------------------

with _tab_4:
    with section("Full equation list", "Optional",
                 "Every equation used on this page, numbered, with a table of the symbols and units."):
        st.markdown("**1. Van der Waals equation**")
        st.latex(r"\left(P + \frac{a n^2}{V^2}\right)(V - n b) = n R T")
        st.markdown("**2. Critical constants**")
        st.latex(r"T_c = \frac{8a}{27Rb}, \qquad P_c = \frac{a}{27b^2}, \qquad V_c = 3b, \qquad Z_c = \frac{3}{8}")
        st.markdown("**3. Reduced form (critical point at (1, 1, 1))**")
        st.latex(r"P_r = \frac{8T_r}{3V_r - 1} - \frac{3}{V_r^2}")
        st.markdown("**4. Spinodal (where dP/dV = 0)**")
        st.latex(r"T_r = \frac{(3V_r - 1)^2}{4V_r^3}, \qquad P_r = \frac{3V_r - 2}{V_r^3}")
        st.markdown("**5. Maxwell equal-area rule**")
        st.latex(r"\int_{V_l}^{V_g} P\,dV = P_{sat}\,(V_g - V_l)")
        st.markdown("**6. Compressibility factor**")
        st.latex(r"Z = \frac{PV}{RT} = Z_c\,\frac{P_r V_r}{T_r}")
        st.markdown("**7. Joule–Thomson coefficient and inversion temperature**")
        st.latex(r"\mu_{JT} \approx \frac{1}{C_{p,m}}\left(\frac{2a}{RT} - b\right), \qquad T_{inv} = \frac{2a}{Rb}")
        st.markdown("**8. Departure functions and heat capacities**")
        st.latex(r"U_{res} = -\frac{a}{V_m}, \qquad H_{res} = \frac{RTb}{V_m - b} - \frac{2a}{V_m}, \qquad C_p - C_v = \frac{R}{1 - \dfrac{2a(V_m-b)^2}{RTV_m^3}}")
        st.markdown("**9. Isothermal work, entropy and adiabat**")
        st.latex(r"W = \int_{V_1}^{V_2} P\,dV, \qquad \Delta S = R\ln\frac{V_2 - b}{V_1 - b}, \qquad T(V_m - b)^{R/C_v} = \text{const}")
        st.markdown("**10. Carnot and Otto efficiencies**")
        st.latex(r"\eta_{Carnot} = 1 - \frac{T_c}{T_h}, \qquad \eta_{Otto} = 1 - r^{1-\gamma}")
        st.markdown("**11. Stability and compressibility**")
        st.latex(r"\left(\frac{\partial P}{\partial V_m}\right)_T < 0 \;\text{(stable)}, \qquad \kappa_T = -\frac{1}{V}\left(\frac{\partial V}{\partial P}\right)_T")
        st.markdown("**12. Mixing rules**")
        st.latex(r"a_{mix} = \sum_i\sum_j x_i x_j \sqrt{a_i a_j}(1-k_{ij}), \qquad b_{mix} = \sum_i x_i b_i")
        st.markdown("**13. Virial expansion**")
        st.latex(r"Z = 1 + \frac{B}{V_m} + \frac{C}{V_m^2} + \cdots, \qquad B = b - \frac{a}{RT}")
        st.markdown("**14. Symbols and units**")
        st.markdown(
            "| Symbol | Meaning | Unit |\n"
            "|---|---|---|\n"
            "| $P$, $V_m$, $T$ | pressure, molar volume, temperature | bar, L/mol, K |\n"
            "| $a$, $b$ | attraction and excluded-volume constants | bar·L²/mol², L/mol |\n"
            "| $R$ | gas constant | 0.08314 L·bar/(mol·K) |\n"
            "| $P_r$, $V_r$, $T_r$ | reduced pressure, volume, temperature | dimensionless |\n"
            "| $Z$ | compressibility factor | dimensionless |\n"
            "| $B$, $C$ | second and third virial coefficients | L/mol, (L/mol)² |\n"
            "| $\\gamma$ | heat capacity ratio Cp/Cv | dimensionless |\n"
        )


render_footer()
