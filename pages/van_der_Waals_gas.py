import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.patches import Rectangle

st.set_page_config(page_title="Van der Waals gas", layout="wide")

# ----------------------------------------------------------------
# Units: P in bar, T in K, molar volume in L/mol,
#        a in bar·L²/mol², b in L/mol, R = 0.08314 L·bar/(mol·K)
# ----------------------------------------------------------------
R = 0.08314
RJ = 8.314            # J/(mol·K)
BAR_L_TO_J = 100.0    # 1 L·bar = 100 J
ZC = 3.0 / 8.0

C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"
C_VDW = "#2563EB"
C_IDEAL = "#64748B"
C_CRIT = "#DC2626"
C_DOME = "#0F766E"
C_USER = "#111827"
C_GREEN = "#16A34A"
C_RED = "#DC2626"
C_ORANGE = "#EA580C"
ISO_COLORS = plt.cm.viridis(np.linspace(0.05, 0.95, 8))

# Literature van der Waals constants: a [bar·L²/mol²], b [L/mol], molar mass [g/mol]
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
# Triple points (T in K, P in bar), where data are available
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

# Hover explanations
HELP_A = ("a measures attraction between molecules. A larger a means the gas liquefies "
          "more easily. Units: bar·L²/mol². CO₂ ≈ 3.64, N₂ ≈ 1.37, He ≈ 0.035.")
HELP_B = ("b is the excluded volume per mole, the volume taken by the molecules themselves. "
          "Units: L/mol. CO₂ ≈ 0.0427. The molar volume cannot fall below b.")
HELP_T = "Absolute temperature in kelvin. Must be above 0 K."
HELP_P = "Pressure in bar (1 bar ≈ 0.987 atm)."
HELP_Z = ("Compressibility factor Z = P·V_m/(R·T). Z = 1 for an ideal gas. Z < 1 means "
          "attraction dominates; Z > 1 means repulsion dominates.")
HELP_RED = ("Reduced variables scale each property by its critical value: T_r = T/T_c, "
            "P_r = P/P_c, V_r = V_m/V_c. All van der Waals gases share the same reduced curves.")
HELP_CRIT = ("Critical point: above T_c, liquid and gas cannot be told apart. "
             "T_c = 8a/(27Rb), P_c = a/(27b²), V_c = 3b.")
HELP_SAT = ("Saturation pressure P_sat: the pressure at which liquid and vapour coexist at "
            "temperature T. It exists only below T_c.")
HELP_Q = ("Vapour quality x = (V_m − V_l)/(V_g − V_l): the mole fraction of vapour inside "
          "the coexistence region. 0 = all liquid, 1 = all vapour.")
HELP_INV = ("Inversion temperature T_inv = 2a/(Rb). Below it a gas cools when throttled "
            "(Joule–Thomson effect); above it the gas warms.")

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
.res-table td.num {text-align:right; font-variant-numeric:tabular-nums; font-weight:600;}
.res-table tr.key td {background:#EFF6FF; font-weight:700; color:#1E40AF;}
@media (max-width: 640px) {
  .res-table {font-size:0.9rem;}
  .res-table th, .res-table td {padding:7px 8px;}
}
</style>
""".replace("HEAD", C_HEAD)
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------
def results_table(headers, rows):
    head = "".join(
        f"<th>{h}</th>" if i == 0 else f"<th class='num'>{h}</th>"
        for i, h in enumerate(headers))
    body = ""
    for label, cells, key in rows:
        cls = " class='key'" if key else ""
        tds = f"<td>{label}</td>" + "".join(f"<td class='num'>{c}</td>" for c in cells)
        body += f"<tr{cls}>{tds}</tr>"
    return ("<div class='res-card'><table class='res-table'><thead><tr>"
            + head + "</tr></thead><tbody>" + body + "</tbody></table></div>")


def fmt(v, nd=2):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def style_ax(ax, xlabel, ylabel, title=None):
    ax.set_facecolor(C_PANEL)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color=C_HEAD)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def show(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def trap(y, x):
    """Trapezoidal integral. A descending x gives a negative result."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def crit(a, b):
    """Critical constants: T_c [K], P_c [bar], V_c [L/mol]."""
    return 8.0 * a / (27.0 * R * b), a / (27.0 * b * b), 3.0 * b


# ----------------------------------------------------------------
# Physics: dimensional (bar, L/mol, K)
# ----------------------------------------------------------------
def p_vdw(V, T, a, b):
    return R * T / (V - b) - a / V**2


def p_ideal(V, T):
    return R * T / V


def adiabat_P(V, Ts, Vs, a, b, kk):
    """Reversible adiabat T (V-b)^kk = const with kk = R/Cv, starting at (Ts, Vs)."""
    T = Ts * ((Vs - b) / (V - b)) ** kk
    return R * T / (V - b) - a / V**2


def cubic_roots_dim(P, T, a, b):
    """Real roots V_m [L/mol] of P V³ − (Pb + RT) V² + aV − ab = 0, keeping V > b."""
    r = np.roots([P, -(P * b + R * T), a, -a * b])
    vals = [z.real for z in r if abs(z.imag) <= 1e-7 * max(1.0, abs(z))]
    return sorted(v for v in vals if v > b * (1 + 1e-9))


# ----------------------------------------------------------------
# Physics: reduced variables
# ----------------------------------------------------------------
def pr_iso(Vr, Tr):
    return 8.0 * Tr / (3.0 * Vr - 1.0) - 3.0 / Vr**2


def cubic_roots_reduced(Pr, Tr):
    """Real reduced volumes V_r > 1/3 of 3P_r V_r³ − (P_r + 8T_r)V_r² + 9V_r − 3 = 0."""
    r = np.roots([3.0 * Pr, -(Pr + 8.0 * Tr), 9.0, -3.0])
    vals = np.sort(np.array([z.real for z in r if abs(z.imag) <= 1e-7 * max(1.0, abs(z))]))
    return vals[vals > 1.0 / 3.0 + 1e-9]


@st.cache_data(show_spinner=False)
def psat_reduced(Tr):
    """Equal-area (Maxwell) saturation pressure at reduced T_r < 1.
    Returns (P_r_sat, V_r,liquid, V_r,vapour), all NaN if no solution."""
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


def stable_vm(P, T, a, b):
    """Stable molar volume for a single-phase answer (no coexistence logic)."""
    Tc, _, _ = crit(a, b)
    roots = cubic_roots_dim(P, T, a, b)
    if not roots:
        return float("nan")
    if T >= Tc:
        return roots[0]
    Psat, _, _ = sat_props(T, a, b)
    if not np.isfinite(Psat):
        return roots[-1]
    return roots[0] if P > Psat else roots[-1]


def classify(T, P, a, b, x):
    """Phase, stability and molar volume of the state (T, P), with messages."""
    Tc, Pc, Vc = crit(a, b)
    S = dict(phase="", stab="", Vm=None, roots=[], note=[], dome=False,
             Psat=float("nan"), Vl=float("nan"), Vg=float("nan"), error=None)
    roots = cubic_roots_dim(P, T, a, b)
    S["roots"] = roots
    if not roots:
        S["error"] = ("No real positive-volume solution exists for these inputs. Check that "
                      "T and P are positive, and that a and b are realistic for the gas.")
        return S
    if T >= Tc:
        S["phase"] = "Supercritical fluid (single phase)"
        S["stab"] = "Stable"
        S["Vm"] = roots[0]
        S["note"].append("T is above T_c, so no liquid–vapour coexistence occurs at any pressure.")
        return S

    Psat, Vl, Vg = sat_props(T, a, b)
    S.update(Psat=Psat, Vl=Vl, Vg=Vg)
    if not np.isfinite(Psat):
        S["error"] = ("The saturation pressure could not be found at this temperature. "
                      "Try a temperature further from T_c.")
        return S

    if abs(P - Psat) <= 0.002 * Psat:
        S.update(phase="Two-phase coexistence (liquid + vapour)", stab="Stable on the Maxwell line",
                 dome=True)
        S["Vm"] = Vl + x * (Vg - Vl)
        S["note"].append(f"P equals P_sat, so the state is inside the coexistence region. "
                         f"Quality x = {x:.2f} gives V_m = {S['Vm']:.4f} L/mol.")
        return S

    if P > Psat:
        S["phase"] = "Compressed liquid"
        S["Vm"] = roots[0]
        S["stab"] = "Stable (liquid branch)"
        if len(roots) >= 3:
            S["note"].append(f"Metastable branch: the gas-like root V = {roots[-1]:.4f} L/mol "
                             f"is a supersaturated vapour.")
    else:
        S["phase"] = "Gas (vapour)"
        S["Vm"] = roots[-1]
        S["stab"] = "Stable (vapour branch)"
        if len(roots) >= 3:
            S["note"].append(f"Metastable branch: the liquid-like root V = {roots[0]:.4f} L/mol "
                             f"is a superheated liquid.")
    S["note"].append(f"T is below T_c, but P differs from P_sat = {Psat:.3f} bar by "
                     f"{P - Psat:+.3f} bar. Coexistence needs P = P_sat (within 0.2%), so use "
                     f"the 'Set P to saturation pressure' button.")
    return S


def eos_Z(model, P, T, a, b, omega):
    """Largest real compressibility root for van der Waals, Redlich–Kwong or Peng–Robinson."""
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
# Inputs: synced number box and slider (outside any form, so callbacks work)
# ----------------------------------------------------------------
def synced_input(label, key, lo, hi, default, step, fmt_str, help_text):
    num_key, sl_key = f"{key}_num", f"{key}_sl"
    if num_key not in st.session_state:
        st.session_state[num_key] = default
        st.session_state[sl_key] = default

    def from_num():
        st.session_state[sl_key] = st.session_state[num_key]

    def from_sl():
        st.session_state[num_key] = st.session_state[sl_key]

    b1, b2 = st.columns([1, 2])
    b1.number_input(label, min_value=float(lo), max_value=float(hi), step=float(step),
                    format=fmt_str, key=num_key, on_change=from_num, help=help_text)
    b2.slider(label, min_value=float(lo), max_value=float(hi), step=float(step),
              format=fmt_str, key=sl_key, on_change=from_sl,
              label_visibility="collapsed", help=help_text)
    return float(st.session_state[num_key])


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
st.title("Van der Waals gas")
st.caption("Units: P in bar · T in K · molar volume V_m in L/mol · a in bar·L²/mol² · "
           "b in L/mol · R = 0.08314 L·bar/(mol·K). Total volume V = n·V_m (in litres).")

# ----------------------------------------------------------------
# GROUP 1: Gas properties
# ----------------------------------------------------------------
with st.container(border=True):
    st.markdown("### Gas properties")
    st.selectbox("Gas preset (fills a and b)", list(GASES), index=1, key="vdw_gas",
                 on_change=apply_gas,
                 help="Literature van der Waals constants. Choose 'Custom' to type your own a and b.")
    g1, g2 = st.columns(2)
    with g1:
        a_bar = synced_input("a (bar·L²/mol²)", "vdw_a", 0.0, 20.0, 3.640, 0.001, "%.3f", HELP_A)
    with g2:
        b_L = synced_input("b (L/mol)", "vdw_b", 0.0, 0.5, 0.04267, 0.00001, "%.5f", HELP_B)

# ----------------------------------------------------------------
# GROUP 2: State
# ----------------------------------------------------------------
with st.container(border=True):
    st.markdown("### State")
    s1, s2, s3 = st.columns(3)
    with s1:
        n_mol = st.number_input("Amount n (mol)", min_value=0.0, max_value=100.0, value=1.0,
                                step=0.01, format="%.2f", key="vdw_n",
                                help="Total moles. Total volume V = n × V_m. Pressure and "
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

# ----------------------------------------------------------------
# GROUP 3: Plots (form, so the plot options apply with one button)
# ----------------------------------------------------------------
ISO_OPTIONS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]
with st.container(border=True):
    st.markdown("### Plots")
    with st.form("plots_form"):
        iso_sel = st.multiselect("Reduced isotherms to draw (T_r = T/T_c)", ISO_OPTIONS,
                                 default=[0.85, 0.9, 0.95, 1.0, 1.1, 1.5], key="pl_iso",
                                 help=HELP_RED)
        c_a, c_b, c_c, c_d, c_e = st.columns(5)
        show_ideal = c_a.checkbox("Real vs ideal P–V", value=True, key="pl_ideal",
                                  help="Compare the van der Waals isotherm with the ideal-gas curve P = RT/V_m.")
        show_max = c_b.checkbox("Maxwell construction", value=True, key="pl_max",
                                help="Tie line at P_sat with equal areas above and below it. Below T_c only.")
        show_dome = c_c.checkbox("Coexistence dome", value=True, key="pl_dome",
                                 help="Liquid–vapour coexistence curve and spinodal, in reduced variables.")
        show_pt = c_d.checkbox("P–T diagram", value=True, key="pl_pt",
                               help="Vapour-pressure curve with the critical and triple points.")
        show_z = c_e.checkbox("Z vs reduced pressure", value=True, key="pl_z",
                              help="Compressibility factor Z = P·V_m/(R·T) for several reduced temperatures.")
        st.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

# ----------------------------------------------------------------
# Validation with actionable messages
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
# Result status
# ----------------------------------------------------------------
st.divider()
st.markdown("### Result")
if S["dome"]:
    st.warning(f"**{S['phase']}** at T = {T_K:.2f} K and P = {P_bar:.3f} bar. "
               f"Stability: {S['stab']}.")
elif any("Metastable" in n_ for n_ in S["note"]):
    st.warning(f"**{S['phase']}**. Stability: {S['stab']}.")
else:
    st.success(f"**{S['phase']}**. Stability: {S['stab']}.")
for note_ in S["note"]:
    st.caption(note_)

# Summary metrics
k1, k2, k3, k4 = st.columns(4)
k1.metric("Critical temperature T_c (K)", fmt(Tc, 2), help=HELP_CRIT)
k2.metric("Critical pressure P_c (bar)", fmt(Pc, 2), help=HELP_CRIT)
k3.metric("Critical molar volume V_c (L/mol)", fmt(Vc, 4), help=HELP_CRIT)
k4.metric("Critical compressibility Z_c", "0.375 (3/8)",
          help="Z_c = P_c·V_c/(R·T_c) = 3/8 for every van der Waals gas.")
j1, j2, j3, j4 = st.columns(4)
j1.metric("Reduced temperature T_r", fmt(Tr, 3), help=HELP_RED)
j2.metric("Reduced pressure P_r", fmt(Pr, 3), help=HELP_RED)
j3.metric("Reduced molar volume V_r", fmt(Vr, 3), help=HELP_RED)
j4.metric("Compressibility Z of the state", fmt(Z, 4), help=HELP_Z)

if T_K < Tc:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Saturation pressure P_sat (bar)", fmt(Psat, 4), help=HELP_SAT)
    m2.metric("Saturated liquid V_l (L/mol)", fmt(Vl, 4),
              help="Molar volume of the liquid at coexistence.")
    m3.metric("Saturated vapour V_g (L/mol)", fmt(Vg, 4),
              help="Molar volume of the vapour at coexistence.")
    m4.metric("Vapour quality x", fmt(x_q, 2) if S["dome"] else "not in dome", help=HELP_Q)
else:
    st.info(f"T = {T_K:.2f} K is at or above T_c = {Tc:.2f} K, so there is no saturation "
            f"pressure and no coexistence.")

# ----------------------------------------------------------------
# Key equations, shown directly on the page
# ----------------------------------------------------------------
st.markdown("### Key equations")
with st.container(border=True):
    st.latex(r"\left(P+\frac{a}{V_m^2}\right)(V_m-b)=RT \qquad\text{(van der Waals equation, per mole)}")
    st.latex(r"P V_m^3-(Pb+RT)V_m^2+aV_m-ab=0 \qquad\text{(cubic in } V_m\text{)}")
    st.latex(r"T_c=\frac{8a}{27Rb},\qquad P_c=\frac{a}{27b^2},\qquad V_c=3b,\qquad Z_c=\frac{3}{8}")
    st.latex(r"T_r=\frac{T}{T_c},\qquad P_r=\frac{P}{P_c},\qquad V_r=\frac{V_m}{V_c}")
    st.latex(r"P_r=\frac{8T_r}{3V_r-1}-\frac{3}{V_r^2}")
    st.latex(r"Z=\frac{PV_m}{RT}=\frac{3}{8}\,\frac{P_rV_r}{T_r}")
    st.latex(r"V=nV_m \qquad\text{(total volume)},\qquad x=\frac{V_m-V_l}{V_g-V_l}\quad\text{(quality)}")

# ----------------------------------------------------------------
# Results tables
# ----------------------------------------------------------------
st.markdown("### Results")
state_rows = [
    ("Phase", [S["phase"]], True),
    ("Stability", [S["stab"]], True),
    ("Molar volume V_m (L/mol)", [fmt(Vm, 4)], True),
    ("Total volume V = n·V_m (L)", [fmt(V_tot, 4)], False),
    ("Ideal-gas molar volume RT/P (L/mol)", [fmt(R * T_K / P_bar, 4)], False),
    ("Compressibility Z = P·V_m/(R·T)", [fmt(Z, 4)], True),
    ("Reduced T_r, P_r, V_r", [f"{Tr:.4f}, {Pr:.4f}, {Vr:.4f}"], False),
    ("Saturation pressure P_sat (bar)", [fmt(Psat, 4)], False),
    ("Saturated liquid molar volume V_l (L/mol)", [fmt(Vl, 4)], False),
    ("Saturated vapour molar volume V_g (L/mol)", [fmt(Vg, 4)], False),
    ("Vapour quality x", [fmt(x_q, 2) if S["dome"] else "—"], False),
    ("dP/dV_m at the state (bar·mol/L)", [f"{dpdv_state:.4f}"], False),
    ("Boyle temperature T_B = a/(Rb) (K)", [fmt(T_boyle, 2)], False),
    ("Inversion temperature T_inv = 2a/(Rb) (K)", [fmt(T_inv, 2)], False),
]
st.markdown(results_table(["Property", "Value"], state_rows), unsafe_allow_html=True)

st.markdown("**All real roots of the cubic in V_m (only roots above b are physical)**")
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

# ----------------------------------------------------------------
# Plots (controlled by the Plots group)
# ----------------------------------------------------------------
st.markdown("### Plot output")

# Real vs ideal P–V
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
        style_ax(ax, "Molar volume V_m (L/mol)", "Pressure P (bar)",
                 f"P–V at T = {T_K:.1f} K: real vs ideal")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

# Maxwell construction
if show_max or T_K < Tc:
    if T_K >= Tc or not np.isfinite(Psat):
        st.info("The Maxwell construction exists only below T_c. Lower the temperature "
                "to see the tie line.")
    else:
        Vg_grid = np.linspace(max(0.85 * Vl, 1.02 * b), 1.15 * Vg, 900)
        Pg = p_vdw(Vg_grid, T_K, a, b)
        okg = (Pg > -0.2 * Pc) & (Pg < 2.0 * Pc)
        xg = np.linspace(Vl, Vg, 3000)
        yg = p_vdw(xg, T_K, a, b) - Psat
        A1 = trap(np.maximum(yg, 0.0), xg)
        A2 = trap(np.maximum(-yg, 0.0), xg)
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
            ax.plot(Vg_grid[okg], Pg[okg], color=C_VDW, lw=2.6, label="Van der Waals isotherm")
            if show_max:
                ax.axhline(Psat, color=C_HEAD, lw=2.0, label=f"Tie line P_sat = {Psat:.3f} bar")
                ax.fill_between(xg, p_vdw(xg, T_K, a, b), Psat, where=(yg >= 0),
                                color=C_GREEN, alpha=0.35, label=f"Equal area A₁ = {A1:.4f}")
                ax.fill_between(xg, p_vdw(xg, T_K, a, b), Psat, where=(yg < 0),
                                color=C_RED, alpha=0.30, label=f"Equal area A₂ = {A2:.4f}")
                ax.plot([Vl, Vg], [Psat, Psat], "o", color=C_DOME, ms=8, zorder=5,
                        label=f"V_l = {Vl:.4f}, V_g = {Vg:.4f} L/mol")
            ax.plot(Vm, P_bar, "*", color=C_USER, ms=14, zorder=6, label="Current state")
            ax.set_ylim(-0.2 * Pc, 2.0 * Pc)
            style_ax(ax, "Molar volume V_m (L/mol)", "Pressure P (bar)",
                     f"Isotherm at T = {T_K:.1f} K"
                     + (" with Maxwell construction" if show_max else ""))
            ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        if show_max:
            st.markdown(results_table(["Maxwell construction", "Value"], [
                ("Saturation pressure P_sat (bar)", [f"{Psat:.4f}"], True),
                ("Liquid molar volume V_l (L/mol)", [f"{Vl:.4f}"], True),
                ("Vapour molar volume V_g (L/mol)", [f"{Vg:.4f}"], True),
                ("Area A₁ above the tie line (bar·L/mol)", [f"{A1:.6f}"], False),
                ("Area A₂ below the tie line (bar·L/mol)", [f"{A2:.6f}"], False),
                ("Difference A₁ − A₂ (should be ≈ 0)", [f"{A1 - A2:.2e}"], True),
            ]), unsafe_allow_html=True)

# Reduced isotherms and coexistence dome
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
        style_ax(ax, "Reduced molar volume V_r = V_m/V_c", "Reduced pressure P_r = P/P_c",
                 "Reduced isotherms with the coexistence dome")
        ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                  loc="upper right")
        fig.tight_layout()
        show(fig)

# P–T diagram
if show_pt:
    Trg = np.linspace(0.5, 0.999, 120)
    Pg_pt = np.array([psat_reduced(float(t_))[0] * Pc for t_ in Trg])
    Tg_pt = Trg * Tc
    okpt = np.isfinite(Pg_pt) & (Pg_pt > 0)
    tp = TRIPLE.get(choice_name)
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
        ax.set_yscale("log")
        if okpt.any():
            ax.plot(Tg_pt[okpt], Pg_pt[okpt], color=C_DOME, lw=2.6,
                    label="Vapour-pressure curve (coexistence)")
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
        ax.set_ylim(min(low_vals) * 0.5, 3 * Pc)
        style_ax(ax, "Temperature T (K)", "Pressure P (bar, log scale)", "P–T phase diagram")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                  loc="lower right")
        fig.tight_layout()
        show(fig)
    if not tp:
        st.caption("No triple-point data are stored for this gas. Choose CO₂, N₂, O₂, H₂, Ar, "
                   "H₂O or NH₃ to see one.")

# Z against reduced pressure
if show_z:
    Pr_grid = np.linspace(0.02, 3.0, 400)
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
        for idx, Tr_i in enumerate([0.8, 0.9, 1.0, 1.2, 1.5, 2.0]):
            Psr = psat_reduced(Tr_i)[0] if Tr_i < 1 else float("nan")
            Zs = []
            for pr in Pr_grid:
                rr = cubic_roots_reduced(pr, Tr_i)
                if rr.size == 0:
                    Zs.append(np.nan)
                    continue
                if np.isfinite(Psr) and pr < Psr:
                    v_ = rr[-1]
                elif np.isfinite(Psr):
                    v_ = rr[0]
                else:
                    v_ = rr[-1]
                Zs.append(ZC * pr * v_ / Tr_i)
            ax.plot(Pr_grid, Zs, color=ISO_COLORS[idx], lw=2.0, label=f"T_r = {Tr_i:g}")
        ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.4, label="Ideal gas (Z = 1)")
        ax.plot(Pr, Z, "*", color=C_USER, ms=14, zorder=6,
                label=f"Current state (T_r = {Tr:.3f}, Z = {Z:.3f})")
        ax.set_ylim(0, 1.6)
        style_ax(ax, "Reduced pressure P_r = P/P_c", "Compressibility Z",
                 "Z against reduced pressure (stable branch)")
        ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    st.caption("Below T_r = 1 the curve jumps where the stable branch changes from liquid to "
               "vapour. That jump is the phase transition.")

# ----------------------------------------------------------------
# GROUP 4: Advanced analysis
# ----------------------------------------------------------------
st.divider()
st.markdown("## Advanced analysis")
st.caption("Optional sections. Each one opens and closes separately.")

# 1. Stability regions
with st.expander("1. Stability regions and spinodal points"):
    st.markdown("A gas is mechanically stable where pressure falls as volume rises, so "
                "(∂P/∂V_m)_T < 0. Where the slope is positive the isotherm is unstable. The "
                "isothermal compressibility κ_T is positive only in the stable region.")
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
        style_ax(axs, "Molar volume V_m (L/mol)", "Pressure P (bar)", "Isotherm coloured by stability")
        axs.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        kap = np.where(stb, -1.0 / (Vs_ * np.where(stb, ds_, np.nan)), np.nan)
        axk.semilogy(Vs_, kap, color=C_VDW, lw=2.0)
        style_ax(axk, "Molar volume V_m (L/mol)", "κ_T (1/bar, log scale)",
                 "Isothermal compressibility in the stable region")
        fig.tight_layout()
        show(fig)
    sp_roots = np.roots([4.0 * Tr, -9.0, 6.0, -1.0]) if Tr > 0 else np.array([])
    sp_vals = sorted(z.real * Vc for z in sp_roots
                     if abs(z.imag) < 1e-7 and z.real > 1.0 / 3.0 + 1e-9)
    if T_K < Tc and len(sp_vals) >= 2:
        sp_txt = f"{sp_vals[0]:.4f} and {sp_vals[-1]:.4f}"
    else:
        sp_txt = "none (T ≥ T_c)"
    st.markdown(results_table(["Quantity", "Value"], [
        ("Spinodal molar volumes (L/mol)", [sp_txt], True),
        ("Reduced temperature T_r", [f"{Tr:.4f}"], False),
        ("Stability of the current state", [S["stab"]], True),
    ]), unsafe_allow_html=True)
    st.caption("Spinodal volumes solve 4T_r V_r³ − (3V_r − 1)² = 0. Between them the isotherm "
               "slopes upward and the gas cannot stay homogeneous.")

# 2. Critical exponents
with st.expander("2. Critical exponents (scaling near T_c)"):
    st.markdown("Near T_c the density difference between liquid and gas and the deviation of "
                "the saturation pressure follow power laws. Mean-field van der Waals theory "
                "gives β = 1/2 and a slope of 1 for the pressure deviation.")
    st.latex(r"\rho_l-\rho_g\propto(1-T_r)^{\beta},\qquad |P_{r,sat}-1|\propto(1-T_r)^{\delta_s}")
    rows2 = []
    for ep in np.logspace(-3, -0.7, 14):
        Prs, Vl_r, Vg_r = psat_reduced(float(1.0 - ep))
        if np.isfinite(Prs) and abs(Prs - 1.0) > 0:
            rows2.append((ep, 1.0 / Vl_r - 1.0 / Vg_r, abs(Prs - 1.0)))
    arr2 = np.array(rows2)
    if len(arr2) >= 3:
        s_b = float(np.polyfit(np.log(arr2[:, 0]), np.log(arr2[:, 1]), 1)[0])
        s_d = float(np.polyfit(np.log(arr2[:, 0]), np.log(arr2[:, 2]), 1)[0])
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            ax.loglog(arr2[:, 0], arr2[:, 1], "o", color=C_VDW, ms=6, label="Density difference (reduced)")
            ax.loglog(arr2[:, 0], arr2[:, 2], "s", color=C_ORANGE, ms=6, label="|P_r,sat − 1|")
            xr = np.logspace(-3, -0.7, 50)
            ax.loglog(xr, 2.0 * xr**0.5, "--", color=C_VDW, lw=1.4, label="Slope 1/2 (reference)")
            ax.loglog(xr, xr, "--", color=C_ORANGE, lw=1.4, label="Slope 1 (reference)")
            style_ax(ax, "1 − T_r", "Quantity (reduced)", "Critical scaling on a log–log plot")
            ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Exponent", "Fitted slope", "Mean-field value"], [
            ("β (density difference)", [f"{s_b:.3f}"], True),
            ("δ_s (saturation pressure)", [f"{s_d:.3f}"], True),
        ]), unsafe_allow_html=True)
    else:
        st.warning("Not enough points to fit the exponents.")

# 3. Corresponding states
with st.expander("3. Corresponding states"):
    st.markdown("Gases with different a and b look different in real units. In reduced "
                "variables their isotherms at the same T_r should collapse onto one curve.")
    Tr_cs = st.slider("Reduced temperature T_r for the comparison", 0.8, 2.0, 1.2, 0.01,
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
        style_ax(axd, "Molar volume V_m (L/mol)", "Pressure P (bar)", "Real units")
        style_ax(axr, "Reduced volume V_r", "Reduced pressure P_r", "Reduced units: curves collapse")
        axd.set_ylim(0, 400)
        axr.set_ylim(0, 2.6)
        axd.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    rows3 = []
    for nm in PRESET_NAMES:
        a_g, b_g, _ = GASES[nm]
        Tc_g, Pc_g, Vc_g = crit(a_g, b_g)
        rows3.append((nm.split(" (")[0], [f"{Tc_g:.2f}", f"{Pc_g:.2f}", f"{Vc_g:.4f}"],
                      nm == choice_name.split(" (")[0] + " (" + choice_name.split(" (")[1]
                      if " (" in choice_name else False))
    st.markdown(results_table(["Gas", "T_c (K)", "P_c (bar)", "V_c (L/mol)"], rows3),
                unsafe_allow_html=True)

# 4. Departure functions and heat capacity
with st.expander("4. Departure functions and heat capacity"):
    st.markdown("Attraction lowers the internal energy of a van der Waals gas relative to an "
                "ideal gas at the same T and V_m. The departure functions measure that difference.")
    st.latex(r"U_{res}=-\frac{a}{V_m},\qquad H_{res}=\frac{RTb}{V_m-b}-\frac{2a}{V_m}")
    st.latex(r"C_p-C_v=\frac{R}{1-\dfrac{2a(V_m-b)^2}{RTV_m^3}}")
    Tg4 = np.linspace(100.0, 1000.0, 400)
    Ures = np.full_like(Tg4, -a / Vm * BAR_L_TO_J)
    Hres = (R * Tg4 * b / (Vm - b) - 2 * a / Vm) * BAR_L_TO_J
    den4 = 1.0 - 2 * a * (Vm - b) ** 2 / (R * Tg4 * Vm**3)
    ratio4 = np.where(den4 > 0.02, 1.0 / den4, np.nan)
    with st.container(border=True):
        fig, (axu, axc) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
        axu.plot(Tg4, Ures, color=C_VDW, lw=2.2, label="U_res")
        axu.plot(Tg4, Hres, color=C_ORANGE, lw=2.2, label="H_res")
        axu.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Current T = {T_K:.0f} K")
        style_ax(axu, "Temperature T (K)", "Residual function (J/mol)", "Departure functions")
        axu.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        axc.plot(Tg4, ratio4, color=C_VDW, lw=2.2, label="(C_p − C_v)/R")
        axc.axhline(1.0, color=C_IDEAL, ls="--", lw=1.4, label="Ideal gas (= 1)")
        axc.axvline(T_K, color=C_USER, ls="--", lw=1.2)
        axc.set_ylim(0.8, 4.0)
        style_ax(axc, "Temperature T (K)", "(C_p − C_v)/R", "Heat-capacity difference")
        axc.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    den_s = 1.0 - 2 * a * (Vm - b) ** 2 / (R * T_K * Vm**3)
    st.markdown(results_table(["Quantity", "Value"], [
        ("U_res (J/mol)", [f"{-a / Vm * BAR_L_TO_J:.2f}"], True),
        ("H_res (J/mol)", [f"{(R * T_K * b / (Vm - b) - 2 * a / Vm) * BAR_L_TO_J:.2f}"], True),
        ("(C_p − C_v)/R at the state", [f"{1 / den_s:.4f}" if den_s > 0 else "—"], False),
        ("C_p − C_v at the state (J/(mol·K))", [f"{RJ / den_s:.3f}" if den_s > 0 else "—"], False),
    ]), unsafe_allow_html=True)

# 5. Isothermal work, entropy and adiabats
with st.expander("5. Isothermal work, entropy and adiabatic processes"):
    st.markdown("In an isothermal change the gas stays at T. The work is the area under the "
                "P–V curve, and ΔS depends on V_m − b. A reversible adiabat has no heat exchange.")
    st.latex(r"W=\int_{V_1}^{V_2}P\,dV,\qquad \Delta S=R\ln\frac{V_2-b}{V_1-b},\qquad T(V_m-b)^{R/C_v}=\text{const}")
    f_w = st.slider("Final molar volume as a multiple of the state V_m", 0.30, 3.00, 0.50, 0.01,
                    key="w_f")
    cv_r = st.slider("C_v / R (1.5 = monatomic ideal gas)", 1.5, 3.0, 1.5, 0.01, key="w_cv")
    V1w = Vm
    V2w = f_w * Vm
    if V2w <= 1.01 * b:
        st.warning("The final molar volume is too close to b. Choose a larger multiple.")
    else:
        Vw = np.linspace(V1w, V2w, 600)
        Piso_w = p_vdw(Vw, T_K, a, b)
        Pad_w = adiabat_P(Vw, T_K, V1w, a, b, 1.0 / cv_r)
        W_iso = trap(Piso_w, Vw) * BAR_L_TO_J
        W_ad = trap(Pad_w, Vw) * BAR_L_TO_J
        W_id = R * T_K * math.log(V2w / V1w) * BAR_L_TO_J
        T_ad = T_K * ((V1w - b) / (V2w - b)) ** (1.0 / cv_r)
        dS = RJ * math.log((V2w - b) / (V1w - b))
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
            ax.plot(Vw, Piso_w, color=C_VDW, lw=2.6, label="Isotherm (T constant)")
            ax.plot(Vw, Pad_w, color=C_ORANGE, lw=2.6, label="Reversible adiabat (Q = 0)")
            ax.fill_between(Vw, 0, Piso_w, color=C_ORANGE, alpha=0.18, label="Work under the isotherm")
            ax.plot([V1w], [P_bar], "o", color=C_USER, ms=9, label="Start")
            ax.set_ylim(0, 3 * Pc)
            style_ax(ax, "Molar volume V_m (L/mol)", "Pressure P (bar)",
                     "Isotherm and adiabat from the same starting state")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Quantity", "Isothermal", "Adiabatic"], [
            ("Final temperature (K)", [f"{T_K:.2f}", f"{T_ad:.2f}"], True),
            ("Work done by the gas (J/mol)", [f"{W_iso:.2f}", f"{W_ad:.2f}"], True),
            ("Ideal-gas isothermal work (J/mol)", [f"{W_id:.2f}", "—"], False),
            ("Entropy change ΔS (J/(mol·K))", [f"{dS:.4f}", "0 (reversible)"], False),
            ("Heat absorbed Q = TΔS (J/mol)", [f"{T_K * dS:.2f}", "0"], False),
        ]), unsafe_allow_html=True)
        st.caption("Compression (V₂ < V₁) gives negative work by the gas and a negative ΔS.")

# 6. Carnot and Otto cycles
with st.expander("6. Carnot and Otto cycles with a van der Waals gas"):
    st.markdown("The Carnot efficiency depends only on the two reservoir temperatures, whatever "
                "the working gas. The Otto efficiency depends on the compression ratio.")
    st.latex(r"\eta_{Carnot}=1-\frac{T_c}{T_h},\qquad \eta_{Otto}=1-\frac{1}{r^{\gamma-1}}")
    st.markdown("**Carnot cycle** (hot temperature = your T)")
    Tcold = st.slider("Cold reservoir temperature T_c (K)", 100.0, 1000.0, 250.0, 1.0, key="car_tc")
    if Tcold >= T_K:
        st.warning("The cold temperature must be below your T (the hot temperature).")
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
            ax.plot(Vg3, P3c, color=C_VDW, lw=2.6, label="3→4 isothermal (T_c)")
            ax.plot(Vg4, P4c, color=C_GREEN, lw=2.6, label="4→1 adiabatic")
            for lab, Vs_c, Ts_c in (("1", V1c, T_K), ("2", V2c, T_K),
                                    ("3", V3c, Tcold), ("4", V4c, Tcold)):
                Ps_c = p_vdw(Vs_c, Ts_c, a, b)
                ax.plot(Vs_c, Ps_c, "o", color=C_HEAD, ms=7)
                ax.text(Vs_c, Ps_c, f"  {lab}", fontsize=12, fontweight="bold", color=C_HEAD,
                        va="bottom")
            style_ax(ax, "Molar volume V_m (L/mol)", "Pressure P (bar)",
                     f"Carnot cycle, T_h = {T_K:.0f} K, T_c = {Tcold:.0f} K")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Net work per cycle W_net (J/mol)", [f"{W_net_c:.2f}"], True),
            ("Heat absorbed at T_h, Q_h (J/mol)", [f"{Qh_c:.2f}"], False),
            ("Efficiency from the cycle, W_net/Q_h", [f"{W_net_c / Qh_c:.4f}"], True),
            ("Carnot efficiency 1 − T_c/T_h", [f"{1 - Tcold / T_K:.4f}"], True),
        ]), unsafe_allow_html=True)

    st.markdown("**Otto cycle** (starts from your state as point 1)")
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
            ax.plot([V2o, V2o], [P2o, P3o], color=C_CRIT, lw=2.6, label="2→3 heat added (constant V)")
            ax.plot(Vo_b, Pb_o, color=C_ORANGE, lw=2.6, label="3→4 adiabatic expansion")
            ax.plot([V1o, V1o], [P4o, P1o], color=C_GREEN, lw=2.6, label="4→1 heat removed (constant V)")
            for lab, Vs_o, Ps_o in (("1", V1o, P1o), ("2", V2o, P2o), ("3", V2o, P3o), ("4", V1o, P4o)):
                ax.plot(Vs_o, Ps_o, "o", color=C_HEAD, ms=7)
                ax.text(Vs_o, Ps_o, f"  {lab}", fontsize=12, fontweight="bold", color=C_HEAD,
                        va="bottom")
            style_ax(ax, "Molar volume V_m (L/mol)", "Pressure P (bar)",
                     f"Otto cycle, r = {r_c:.1f}, T₃/T₂ = {ratio_T:.2f}")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Temperatures T₁, T₂, T₃, T₄ (K)", [f"{T_K:.1f}, {T2o:.1f}, {T3o:.1f}, {T4o:.1f}"], False),
            ("Heat added Q_in (J/mol)", [f"{Q_in_o:.2f}"], False),
            ("Net work W_net (J/mol)", [f"{W_net_o:.2f}"], True),
            ("Efficiency of this van der Waals cycle", [f"{eta_o:.4f}"], True),
            ("Ideal-gas Otto efficiency (γ = 5/3)", [f"{eta_id:.4f}"], False),
        ]), unsafe_allow_html=True)

# 7. Joule–Thomson effect
with st.expander("7. Joule–Thomson effect"):
    st.markdown("When a gas is throttled through a valve at constant enthalpy its temperature "
                "changes. This is the basis of gas liquefaction and refrigeration.")
    st.latex(r"\mu_{JT}=\left(\frac{\partial T}{\partial P}\right)_H\approx\frac{1}{C_{p,m}}\left(\frac{2a}{RT}-b\right),\qquad T_{inv}=\frac{2a}{Rb}")
    Cp_m = 2.5 * R
    Tj = np.linspace(150.0, 1000.0, 500)
    muj = (2.0 * a / (R * Tj) - b) / Cp_m
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
        ax.axhline(0, color=C_HEAD, lw=1.2)
        ax.fill_between(Tj, muj, 0, where=(muj > 0), color="#BBF7D0", alpha=0.55, label="Cooling on throttling")
        ax.fill_between(Tj, muj, 0, where=(muj < 0), color="#FECACA", alpha=0.55, label="Heating on throttling")
        ax.plot(Tj, muj, color=C_VDW, lw=2.6)
        ax.axvline(T_inv, color=C_CRIT, ls=":", lw=1.8, label=f"T_inv = {T_inv:.1f} K")
        ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Current T = {T_K:.0f} K")
        style_ax(ax, "Temperature T (K)", "μ_JT (K/bar)", "Joule–Thomson coefficient")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    mu_state = (2.0 * a / (R * T_K) - b) / Cp_m
    st.markdown(results_table(["Gas", "T_inv (K)", "μ_JT at 300 K (K/bar)", "T change for a 10 bar drop (K)"],
                              [("Current gas", [f"{T_inv:.1f}", f"{(2 * a / (R * 300.0) - b) / Cp_m:.4f}",
                                                f"{-10.0 * (2 * a / (R * 300.0) - b) / Cp_m:+.3f}"], True)]),
                unsafe_allow_html=True)
    rows7 = []
    for nm in PRESET_NAMES:
        a_g, b_g, _ = GASES[nm]
        mu300 = (2.0 * a_g / (R * 300.0) - b_g) / Cp_m
        rows7.append((nm.split(" (")[0],
                      [f"{2 * a_g / (R * b_g):.1f}", f"{mu300:.4f}", f"{-10.0 * mu300:+.3f}"], False))
    st.markdown(results_table(["Gas", "T_inv (K)", "μ_JT at 300 K (K/bar)", "T change for a 10 bar drop (K)"],
                              rows7), unsafe_allow_html=True)
    st.caption("A negative T change means the gas cools when the pressure drops. Values use "
               "the linear approximation with C_p,m = 5R/2, so they show the trend.")

# 8. Virial expansion
with st.expander("8. Virial expansion and the second virial coefficient"):
    st.markdown("Z = 1 + B/V_m + C/V_m² + …. For a van der Waals gas B = b − a/(RT). B is "
                "negative at low T (attraction dominates) and zero at the Boyle temperature.")
    st.latex(r"Z=1+\frac{B}{V_m}+\frac{C}{V_m^2}+\cdots,\qquad B=b-\frac{a}{RT}")
    B_state = b - a / (R * T_K)
    Z_v1 = 1.0 + B_state / Vm
    Tg8 = np.linspace(100.0, 1000.0, 400)
    B8 = (b - a / (R * Tg8)) * 1000.0      # cm³/mol
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
        ax.plot(Tg8, B8, color=C_VDW, lw=2.4, label="B(T) = b − a/(RT)")
        ax.axhline(0, color=C_IDEAL, lw=1.2)
        ax.axvline(T_boyle, color=C_CRIT, ls=":", lw=1.6, label=f"Boyle temperature = {T_boyle:.1f} K")
        ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Current T = {T_K:.0f} K")
        style_ax(ax, "Temperature T (K)", "B (cm³/mol)", "Second virial coefficient")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    st.markdown(results_table(["Quantity", "Value"], [
        ("Second virial coefficient B at T (cm³/mol)", [f"{B_state * 1000:.3f}"], True),
        ("Boyle temperature T_B (K), where B = 0", [f"{T_boyle:.2f}"], True),
        ("Z exact (van der Waals)", [f"{Z:.4f}"], False),
        ("Z from first-order virial expansion", [f"{Z_v1:.4f}"], False),
    ]), unsafe_allow_html=True)

# 9. Molecular picture
with st.expander("9. Molecular picture: piston and particle box"):
    st.markdown("Short-range repulsion gives the excluded volume b. Longer-range attraction "
                "lowers the pressure, which gives the a term. The curve below is a qualitative "
                "Lennard-Jones shape, drawn only to illustrate the idea.")
    Vp_frac = st.slider("Piston position: molar volume in units of V_c", 0.60, 4.00, 1.50, 0.01,
                        key="pist")
    Vp = Vp_frac * Vc
    Pp = p_vdw(Vp, T_K, a, b)
    r_rel = np.linspace(0.9, 2.5, 400)
    U_lj = np.clip(4.0 * (r_rel**-12 - r_rel**-6), -1.5, 2.0)
    with st.container(border=True):
        fig, (axp, axu) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120,
                                       gridspec_kw={"width_ratios": [1, 1.2]})
        H = 1.0
        h_gas = (Vp / (4.0 * Vc)) * H
        axp.add_patch(Rectangle((-0.5, 0.0), 1.0, H * 1.1, fill=False, lw=3, ec=C_HEAD))
        axp.add_patch(Rectangle((-0.5, 0.0), 1.0, h_gas, color="#BFDBFE", zorder=1))
        axp.add_patch(Rectangle((-0.5, h_gas), 1.0, 0.05, color=C_HEAD, zorder=3))
        axp.text(0.0, H * 1.25, f"P = {Pp:.2f} bar", ha="center", fontsize=12,
                 fontweight="bold", color=C_CRIT)
        axp.text(0.0, -0.12, f"V_m = {Vp:.4f} L/mol", ha="center", fontsize=11, color=C_HEAD)
        axp.set_xlim(-1.0, 1.0)
        axp.set_ylim(-0.25, H * 1.6)
        axp.set_aspect("equal")
        axp.set_xticks([])
        axp.set_yticks([])
        for sp in axp.spines.values():
            sp.set_visible(False)
        axp.set_title("Cylinder with piston (isothermal)", fontsize=12, fontweight="bold", color=C_HEAD)
        axu.axvspan(0.9, 1.122, color="#FCA5A5", alpha=0.35, label="Repulsion (short range)")
        axu.axvspan(1.122, 2.5, color="#BFDBFE", alpha=0.35, label="Attraction (longer range)")
        axu.plot(r_rel, U_lj, color=C_HEAD, lw=2.6)
        axu.axhline(0, color="gray", lw=1)
        axu.set_ylim(-1.2, 1.5)
        style_ax(axu, "Separation r/σ", "Potential energy U/ε", "Molecular interaction (qualitative)")
        axu.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")
        fig.tight_layout()
        show(fig)
    st.caption("Smaller V_m means molecules are closer together and feel repulsion more often. "
               "Negative pressures are not drawn, because a real liquid under such tension "
               "is metastable.")

# 10. Mixtures and other equations of state
with st.expander("10. Mixtures and other equations of state"):
    st.markdown("**Mixing rules for a binary mixture**")
    st.latex(r"a_{mix}=\sum_i\sum_j x_ix_j a_{ij},\qquad b_{mix}=\sum_i x_ib_i,\qquad a_{ij}=\sqrt{a_ia_j}\,(1-k_{ij})")
    mA = st.selectbox("Gas A", PRESET_NAMES, index=0, key="mix_A")
    mB = st.selectbox("Gas B", PRESET_NAMES, index=1, key="mix_B")
    xA = st.slider("Mole fraction of gas A, x_A", 0.0, 1.0, 0.5, 0.01, key="mix_x")
    k12 = st.slider("Binary interaction parameter k₁₂", 0.0, 0.3, 0.0, 0.01, key="mix_k")
    a1m, b1m, _ = GASES[mA]
    a2m, b2m, _ = GASES[mB]
    a12m = math.sqrt(a1m * a2m) * (1.0 - k12)
    x1m, x2m = xA, 1.0 - xA
    a_mix = x1m**2 * a1m + 2 * x1m * x2m * a12m + x2m**2 * a2m
    b_mix = x1m * b1m + x2m * b2m
    Tc_mix, Pc_mix, Vc_mix = crit(a_mix, b_mix)
    st.markdown(results_table(["Quantity", "Gas A", "Gas B", "Mixture"], [
        ("Mole fraction", [f"{x1m:.2f}", f"{x2m:.2f}", "1.00"], False),
        ("a (bar·L²/mol²)", [f"{a1m:.4f}", f"{a2m:.4f}", f"{a_mix:.4f}"], True),
        ("b (L/mol)", [f"{b1m:.5f}", f"{b2m:.5f}", f"{b_mix:.5f}"], True),
        ("Critical temperature T_c (K)", [f"{crit(a1m, b1m)[0]:.2f}", f"{crit(a2m, b2m)[0]:.2f}", f"{Tc_mix:.2f}"], False),
        ("Critical pressure P_c (bar)", [f"{crit(a1m, b1m)[1]:.2f}", f"{crit(a2m, b2m)[1]:.2f}", f"{Pc_mix:.2f}"], False),
    ]), unsafe_allow_html=True)

    st.markdown("**Compressibility of the current gas: van der Waals vs Redlich–Kwong vs Peng–Robinson**")
    omega = st.slider("Acentric factor ω (CO₂ ≈ 0.225, N₂ ≈ 0.04)", 0.0, 0.5, 0.225, 0.005, key="eos_w")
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
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    st.markdown(results_table(["Model", "Z at the current state"], [
        ("Van der Waals", [f"{eos_Z('vdW', P_bar, T_K, a, b, omega):.4f}"], True),
        ("Redlich–Kwong", [f"{eos_Z('RK', P_bar, T_K, a, b, omega):.4f}"], False),
        ("Peng–Robinson", [f"{eos_Z('PR', P_bar, T_K, a, b, omega):.4f}"], False),
    ]), unsafe_allow_html=True)
    st.caption("Redlich–Kwong and Peng–Robinson use the same a and b to find their critical "
               "constants, so the comparison shows the shape of the models, not fitted data.")

# 11. Measured data overlay
with st.expander("11. Measured data overlay"):
    st.markdown("Type measured pressures (bar) and molar volumes (L/mol) at the current "
                "temperature. The page compares each one with the van der Waals prediction. "
                "Leave a volume blank to skip that row.")
    meas_df = pd.DataFrame({"Pressure P (bar)": [20.0, 40.0, 60.0],
                            "Measured molar volume V_m (L/mol)": [np.nan, np.nan, np.nan]})
    edited_m = st.data_editor(meas_df, num_rows="dynamic", use_container_width=True, key="meas_tbl")
    P_meas = pd.to_numeric(edited_m.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    V_meas = pd.to_numeric(edited_m.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
    rows11, pts_P, pts_V = [], [], []
    for pm, vm in zip(P_meas, V_meas):
        if not np.isfinite(pm) or pm <= 0:
            continue
        V_model = stable_vm(pm, T_K, a, b)
        if np.isfinite(vm) and np.isfinite(V_model):
            err = 100 * (vm - V_model) / V_model
            rows11.append((f"P = {pm:.2f} bar", [f"{vm:.4f}", f"{V_model:.4f}", f"{err:+.2f}"], False))
            pts_P.append(pm)
            pts_V.append(vm)
        else:
            rows11.append((f"P = {pm:.2f} bar", ["—", fmt(V_model, 4), "—"], False))
    if rows11:
        st.markdown(results_table(["Point", "Measured V_m (L/mol)", "Model V_m (L/mol)", "Error (%)"],
                                  rows11), unsafe_allow_html=True)
    else:
        st.info("Enter at least one pressure to see the model prediction.")
    Vgrid11 = np.linspace(0.6 * Vc, 4.0 * Vc, 600)
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
        P11 = p_vdw(Vgrid11, T_K, a, b)
        ok11 = (P11 > 0) & (P11 < 3 * Pc)
        ax.plot(Vgrid11[ok11], P11[ok11], color=C_VDW, lw=2.4,
                label=f"Van der Waals model, T = {T_K:.0f} K")
        if pts_P:
            ax.plot(pts_V, pts_P, "o", color=C_CRIT, ms=9, zorder=5, label="Measured points")
        ax.set_ylim(0, 3 * Pc)
        style_ax(ax, "Molar volume V_m (L/mol)", "Pressure P (bar)", "Measured points against the model")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
