import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.patches import Rectangle

st.set_page_config(page_title="Van der Waals gas", layout="wide")

R_GAS = 8.314  # J/(mol·K)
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


def iso_color(i):
    """Colour for the i-th curve. Wraps around, so any index is safe."""
    return ISO_COLORS[i % len(ISO_COLORS)]


# Gas presets: a [Pa·m⁶/mol²], b [m³/mol], molar mass [g/mol]
GASES = {
    "Custom (use the boxes)": None,
    "Carbon dioxide (CO₂)": (0.3640, 4.267e-5, 44.01),
    "Nitrogen (N₂)": (0.1370, 3.870e-5, 28.01),
    "Oxygen (O₂)": (0.1378, 3.183e-5, 32.00),
    "Hydrogen (H₂)": (0.0247, 2.661e-5, 2.016),
    "Helium (He)": (0.00346, 2.370e-5, 4.003),
    "Argon (Ar)": (0.1355, 3.201e-5, 39.95),
    "Water vapour (H₂O)": (0.5536, 3.049e-5, 18.02),
    "Ammonia (NH₃)": (0.4225, 3.707e-5, 17.03),
}
PRESET_NAMES = [k for k, v in GASES.items() if v is not None]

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
.res-table tr.key td {background:#EFF6FF; font-weight:700; color:#1E40AF;}
@media (max-width: 640px) {
  .res-table {font-size:0.9rem;}
  .res-table th, .res-table td {padding:7px 8px;}
}
</style>
""".replace("HEAD", C_HEAD)
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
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


def style_ax(ax, xlabel, ylabel, title=None):
    """Common look for every graph on this page."""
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
    """Trapezoidal integral written out by hand (works on every NumPy version).
    Integrates from x[0] to x[-1], so a descending x gives a negative result."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def fmt_or_dash(v, nd=2):
    return f"{v:.{nd}f}" if v is not None and np.isfinite(v) else "—"


# ------------------------------------------------------------------
# Physics
# ------------------------------------------------------------------
def pr_iso(Vr, Tr):
    """Reduced pressure on the isotherm Tr at reduced volume Vr.
    Reduced van der Waals equation: Pr = 8Tr/(3Vr - 1) - 3/Vr^2."""
    return 8.0 * Tr / (3.0 * Vr - 1.0) - 3.0 / Vr**2


def cubic_roots_real(Pr, Tr):
    """Real roots (sorted) of 3Pr Vr^3 - (Pr + 8Tr) Vr^2 + 9 Vr - 3 = 0."""
    r = np.roots([3.0 * Pr, -(Pr + 8.0 * Tr), 9.0, -3.0])
    keep = np.abs(r.imag) < 1e-6 * (1.0 + np.abs(r))
    return np.sort(r[keep].real)


def gas_root(Pr, Tr):
    """Largest real root (the gas-like reduced volume). NaN if none exists."""
    rr = cubic_roots_real(Pr, Tr)
    return float(rr[-1]) if rr.size else float("nan")


@st.cache_data(show_spinner=False)
def psat_reduced(Tr):
    """Equal-area (Maxwell) saturation pressure at reduced temperature Tr < 1.
    Returns (Pr_sat, Vr_liquid, Vr_vapour); all NaN if Tr >= 1 or no solution."""
    nan3 = (float("nan"), float("nan"), float("nan"))
    if Tr >= 1.0:
        return nan3
    Va = np.linspace(1.0 / 3.0 + 1e-4, 1.0, 4000)
    Vb = np.linspace(1.0, 10.0, 8000)
    lo = float(pr_iso(Va, Tr).min())
    hi = float(pr_iso(Vb, Tr).max())

    def area(Pr):
        rr = cubic_roots_real(Pr, Tr)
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
    rr = cubic_roots_real(Pr_s, Tr)
    if rr.size < 3:
        return nan3
    return float(Pr_s), float(rr[0]), float(rr[-1])


def p_molar(Vm, T, a, b):
    """Van der Waals pressure for one mole [Pa], Vm in m³/mol."""
    return R_GAS * T / (Vm - b) - a / Vm**2


def p_ideal_molar(Vm, T):
    return R_GAS * T / Vm


def adiabat_P(V, Ts, Vs, a, b, kk=2.0 / 3.0):
    """Pressure along a reversible adiabat T (V - b)^(R/Cv) = const, starting at (Ts, Vs).
    kk = R/Cv (2/3 for a monatomic gas)."""
    T = Ts * ((Vs - b) / (V - b)) ** kk
    return R_GAS * T / (V - b) - a / V**2


def largest_real_root(coeffs):
    r = np.roots(coeffs)
    r = r[np.abs(r.imag) < 1e-9].real
    return float(r.max()) if r.size else float("nan")


# ------------------------------------------------------------------
# Input helpers
# ------------------------------------------------------------------
def synced_input(label, key, lo, hi, default, step, fmt):
    """A number box and a slider that always show the same value."""
    num_key, sl_key = f"{key}_num", f"{key}_sl"
    if num_key not in st.session_state:
        st.session_state[num_key] = default
        st.session_state[sl_key] = default

    def from_num():
        st.session_state[sl_key] = st.session_state[num_key]

    def from_sl():
        st.session_state[num_key] = st.session_state[sl_key]

    b1, b2 = st.columns([1, 2])
    b1.number_input(label, min_value=lo, max_value=hi, step=step,
                    format=fmt, key=num_key, on_change=from_num)
    b2.slider(label, min_value=lo, max_value=hi, step=step,
              format=fmt, key=sl_key, on_change=from_sl,
              label_visibility="collapsed")
    return float(st.session_state[num_key])


def apply_gas(key):
    """When a preset is chosen, copy its a and b into the boxes and sliders."""
    vals = GASES[st.session_state[key]]
    if vals is None:
        return
    a_val, b_val, _ = vals
    st.session_state["vdw_a_num"] = a_val * 1e3
    st.session_state["vdw_a_sl"] = a_val * 1e3
    st.session_state["vdw_b_num"] = b_val * 1e5
    st.session_state["vdw_b_sl"] = b_val * 1e5


# ------------------------------------------------------------------
# Page header
# ------------------------------------------------------------------
st.title("Van der Waals gas")
st.caption("Reduced variables Tr = T/Tc, Pr = P/Pc and Vr = V/Vc. Every van der Waals gas "
           "follows the same curves in these variables, and its critical point is at (1, 1, 1).")

# ------------------------------------------------------------------
# Inputs. Gas, state and constants update straight away.
# ------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**Gas**")
    st.selectbox("Gas preset (fills a and b)", list(GASES), key="vdw_gas",
                 on_change=apply_gas, args=("vdw_gas",))

with st.container(border=True):
    st.markdown("**State of the gas**")
    s1, s2, s3 = st.columns(3)
    with s1:
        n_mol = synced_input("Amount n (mol)", "vdw_n", 0.10, 10.0, 1.00, 0.01, "%.2f")
    with s2:
        T_K = synced_input("Temperature T (K)", "vdw_T", 100.0, 1000.0, 300.0, 1.0, "%.0f")
    with s3:
        P_bar = synced_input("Pressure P (bar)", "vdw_P", 0.1, 500.0, 40.0, 0.01, "%.2f")

with st.container(border=True):
    st.markdown("**Van der Waals constants**")
    st.caption("a = attraction between molecules (Pa·m⁶/mol²). "
               "b = excluded volume per mole (m³/mol).")
    c1, c2 = st.columns(2)
    with c1:
        a_pa = synced_input("a (×10⁻³ Pa·m⁶/mol²)", "vdw_a", 0.0, 1000.0, 364.0, 0.01, "%.2f")
    with c2:
        b_1e5 = synced_input("b (×10⁻⁵ m³/mol)", "vdw_b", 0.0, 50.0, 4.267, 0.001, "%.3f")

ISO_OPTIONS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]
with st.form("vdw_form"):
    with st.container(border=True):
        st.markdown("**Isotherms for the liquid–vapour section**")
        iso_sel = st.multiselect("Reduced isotherms to draw (Tr = T/Tc)", ISO_OPTIONS,
                                 default=[0.85, 0.9, 0.95, 1.0, 1.1, 1.2, 1.5],
                                 key="vdw_iso")
    st.form_submit_button("▶ Simulate", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Constants and state
# ------------------------------------------------------------------
a = a_pa * 1e-3          # Pa·m⁶/mol²
b = b_1e5 * 1e-5         # m³/mol
if a <= 0 or b <= 0:
    st.error("Enter positive values for a and b.")
    st.stop()

Tc = 8 * a / (27 * R_GAS * b)
Pc = a / (27 * b**2)     # Pa
Vc = 3 * b               # m³/mol
Zc = 3 / 8
T_boyle = a / (R_GAS * b)
T_inv = 2 * a / (R_GAS * b)

choice = st.session_state.get("vdw_gas", list(GASES)[0])
M_gas = GASES[choice][2] if GASES[choice] else None
rho_c = (M_gas / 1000.0) / Vc if M_gas else None

Tr = T_K / Tc
P_Pa = P_bar * 1e5
Pr = P_Pa / Pc
Vr = gas_root(Pr, Tr)
if not np.isfinite(Vr):
    st.error("No real volume exists for this state. Try a different pressure.")
    st.stop()
V_m = Vr * Vc
Z = P_Pa * V_m / (R_GAS * T_K)
V_ideal = R_GAS * T_K / P_Pa
deviation = 100 * (V_ideal - V_m) / V_ideal

if Tr > 1:
    phase = "Supercritical fluid"
    Psat_bar = None
elif Tr < 1:
    Pr_s, _, _ = psat_reduced(Tr)
    Psat_bar = Pr_s * Pc / 1e5 if np.isfinite(Pr_s) else None
    if Psat_bar is None:
        phase = "Below Tc (phase not resolved)"
    else:
        phase = "Liquid-like (compressed)" if Pr > Pr_s else "Vapour (gas)"
else:
    phase = "At the critical point"
    Psat_bar = Pc / 1e5

st.caption(f"Last run: n = {n_mol:.2f} mol, T = {T_K:.0f} K, P = {P_bar:.2f} bar, "
           f"a = {a_pa:.2f}×10⁻³ Pa·m⁶/mol², b = {b_1e5:.3f}×10⁻⁵ m³/mol.")

# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------
st.divider()
st.subheader("Summary")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Critical temperature Tc (K)", f"{Tc:.2f}")
k2.metric("Critical pressure Pc (bar)", f"{Pc / 1e5:.2f}")
k3.metric("Critical molar volume Vc (L/mol)", f"{Vc * 1e3:.4f}")
k4.metric("Critical compressibility Zc", f"{Zc:.3f}")

k5, k6, k7, k8 = st.columns(4)
k5.metric("Reduced temperature Tr", f"{Tr:.3f}")
k6.metric("Reduced pressure Pr", f"{Pr:.3f}")
k7.metric("Reduced volume Vr", f"{Vr:.3f}")
k8.metric("Compressibility Z of state", f"{Z:.3f}")

# ------------------------------------------------------------------
# Properties table (main result)
# ------------------------------------------------------------------
st.divider()
st.subheader("Properties")
rows = [
    ("Critical temperature Tc (K)", [f"{Tc:.2f}"], True),
    ("Critical pressure Pc (bar)", [f"{Pc / 1e5:.2f}"], True),
    ("Critical molar volume Vc (L/mol)", [f"{Vc * 1e3:.4f}"], True),
    ("Critical compressibility Zc = PcVc/(RTc)", [f"{Zc:.3f}"], True),
    ("Critical density, estimate (kg/m³)", [fmt_or_dash(rho_c, 1)], False),
    ("Boyle temperature T_B = a/(Rb) (K)", [f"{T_boyle:.1f}"], False),
    ("Inversion temperature 2a/(Rb) (K)", [f"{T_inv:.1f}"], False),
    ("Reduced temperature Tr", [f"{Tr:.4f}"], True),
    ("Reduced pressure Pr", [f"{Pr:.4f}"], True),
    ("Reduced volume Vr", [f"{Vr:.4f}"], True),
    ("Molar volume of the state (L/mol)", [f"{V_m * 1e3:.4f}"], False),
    ("Ideal-gas molar volume RT/P (L/mol)", [f"{V_ideal * 1e3:.4f}"], False),
    ("Deviation from ideal gas (%)", [f"{deviation:.2f}"], False),
    ("Compressibility Z = PV/(RT)", [f"{Z:.4f}"], True),
    ("Phase of the state", [phase], False),
    ("Saturation pressure at this T (bar)",
     [fmt_or_dash(Psat_bar, 3) if Tr <= 1 else "—"], False),
    ("Total volume for n mol (L)", [f"{n_mol * V_m * 1e3:.4f}"], False),
]
st.markdown(results_table(["Property", "Value"], rows), unsafe_allow_html=True)
st.caption("Critical values depend only on a and b. The Boyle and inversion temperatures "
           "are van der Waals estimates. The density is estimated from Vc and the molar mass.")

# ==================================================================
# GROUP 1: CORE BEHAVIOUR
# ==================================================================
st.divider()
st.subheader("Core behaviour")

# ---- 1. Ideal vs real gas --------------------------------------
with st.expander("1. Ideal gas vs real gas"):
    st.markdown(
        "An ideal gas has no molecular volume and no attraction. At **high volume** the real gas "
        "is close to ideal. At **small volume** the excluded volume makes the real gas harder to "
        "compress, so its pressure rises above the ideal value. At **moderate volume** the "
        "attraction pulls the pressure below the ideal value."
    )
    Vm_grid = np.linspace(0.6 * Vc, 4.0 * Vc, 800)
    P_real = p_molar(Vm_grid, T_K, a, b) / 1e5
    P_id = p_ideal_molar(Vm_grid, T_K) / 1e5
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
        okr = P_real > 0
        ax.plot(Vm_grid[okr] * 1e3, P_real[okr], color=C_VDW, lw=2.6,
                label="Real gas (van der Waals)")
        ax.plot(Vm_grid * 1e3, P_id, color=C_IDEAL, lw=2.0, ls="--", label="Ideal gas")
        ax.plot(V_m * 1e3, P_bar, "*", color=C_USER, ms=14, zorder=5, label="Your state")
        ax.set_ylim(0, 3 * Pc / 1e5)
        style_ax(ax, "Molar volume V (L/mol)", "Pressure P (bar)",
                 f"P–V at T = {T_K:.0f} K, real vs ideal")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

    Tr_z = [0.9, 1.0, 1.2, 1.5, 2.0]
    Pr_z = np.linspace(0.05, 5.0, 300)
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
        for idx, Tr_i in enumerate(Tr_z):
            Vz = np.array([gas_root(p, Tr_i) for p in Pr_z])
            Zz = Zc * Pr_z * Vz / Tr_i
            ax.plot(Pr_z, Zz, color=iso_color(idx), lw=2.2, label=f"Tr = {Tr_i:g}")
        ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.6, label="Ideal gas (Z = 1)")
        ax.plot(1, Zc, "o", color=C_CRIT, ms=9, label="Critical point (Z = 0.375)")
        ax.set_ylim(0, 1.6)
        style_ax(ax, "Reduced pressure Pr", "Compressibility Z = PV/(RT)",
                 "Compressibility factor against pressure")
        ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

# ---- 2. Liquid–vapour transition --------------------------------
with st.expander("2. Liquid–vapour transition"):
    st.markdown(
        "Below the critical temperature (Tr < 1) an isotherm has a wiggle. The region "
        "inside the dome is where liquid and vapour can exist together. The dashed curve is "
        "the spinodal, the limit of mechanical stability."
    )
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 6.2), dpi=120)
        Vr_grid = np.linspace(0.4, 3.0, 1000)
        for idx, Tr_i in enumerate(sorted(set(iso_sel))):
            Pr_i = pr_iso(Vr_grid, Tr_i)
            ok = (Pr_i > 0) & (Pr_i < 2.6)
            ax.plot(Vr_grid[ok], Pr_i[ok], color=iso_color(idx), lw=2.0,
                    label=f"Tr = {Tr_i:g}")

        Pr_u = pr_iso(Vr_grid, Tr)
        oku = (Pr_u > 0) & (Pr_u < 2.6)
        ax.plot(Vr_grid[oku], Pr_u[oku], color=C_USER, lw=3.0, ls="-.",
                label=f"Your state, Tr = {Tr:.3f}")

        Tr_dome = np.linspace(0.6, 0.995, 60)
        dome = [psat_reduced(float(t_)) for t_ in Tr_dome]
        Pr_d = np.array([d[0] for d in dome])
        Vl_d = np.array([d[1] for d in dome])
        Vg_d = np.array([d[2] for d in dome])
        okd = np.isfinite(Pr_d)
        if okd.any():
            ax.plot(Vl_d[okd], Pr_d[okd], color=C_DOME, lw=2.2,
                    label="Coexistence curve (liquid side)")
            ax.plot(Vg_d[okd], Pr_d[okd], color=C_DOME, lw=2.2,
                    label="Coexistence curve (vapour side)")

        V_sp = np.linspace(2.0 / 3.0 + 1e-3, 3.0, 800)
        P_sp = (3 * V_sp - 2) / V_sp**3
        oks = (P_sp > 0) & (P_sp < 2.6)
        ax.plot(V_sp[oks], P_sp[oks], ls="--", color="#94A3B8", lw=1.8,
                label="Spinodal (stability limit)")

        ax.plot(1, 1, "o", color=C_CRIT, ms=11, zorder=6, label="Critical point (1, 1, 1)")
        ax.plot(Vr, Pr, "*", color=C_USER, ms=14, zorder=7, label="Your state")
        ax.set_xlim(0.4, 3.0)
        ax.set_ylim(0, 2.6)
        style_ax(ax, "Reduced volume Vr = V/Vc", "Reduced pressure Pr = P/Pc",
                 "Reduced isotherms with the coexistence dome")
        ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                  loc="upper right")
        fig.tight_layout()
        show(fig)

# ---- 3. Maxwell equal-area construction -------------------------
with st.expander("3. Maxwell equal-area construction"):
    st.markdown(
        "The real isotherm is replaced by a flat line at the saturation pressure. The line is "
        "placed so that the area above it equals the area below it. This is the Maxwell "
        "equal-area rule, and it gives the coexistence pressure."
    )
    Tm = st.select_slider("Reduced temperature for the construction (Tr < 1)",
                          options=[0.80, 0.85, 0.90, 0.95], value=0.90, key="vdw_tm")
    Pr_m, Vl_m, Vg_m = psat_reduced(Tm)
    if not np.isfinite(Pr_m):
        st.warning("The equal-area construction could not be solved at this temperature.")
    else:
        Vx = np.linspace(Vl_m * 0.85, Vg_m * 1.15, 800)
        Pxc = pr_iso(Vx, Tm)
        okm = (Pxc > -0.5) & (Pxc < 2.5)
        xg = np.linspace(Vl_m, Vg_m, 4000)
        yg = pr_iso(xg, Tm) - Pr_m
        A_pos = trap(np.maximum(yg, 0.0), xg)
        A_neg = trap(np.maximum(-yg, 0.0), xg)

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
            ax.plot(Vx[okm], Pxc[okm], color=C_VDW, lw=2.6, label="Van der Waals isotherm")
            ax.axhline(Pr_m, color=C_HEAD, lw=2.0,
                       label=f"Maxwell line, Pr_sat = {Pr_m:.4f}")
            ax.fill_between(xg, pr_iso(xg, Tm), Pr_m, where=(yg >= 0),
                            color=C_GREEN, alpha=0.35, label="Area above the line")
            ax.fill_between(xg, pr_iso(xg, Tm), Pr_m, where=(yg < 0),
                            color=C_RED, alpha=0.35, label="Area below the line")
            ax.plot([Vl_m, Vg_m], [Pr_m, Pr_m], "o", color=C_DOME, ms=8, zorder=5,
                    label="Liquid and vapour ends")
            ax.set_ylim(-0.2, 2.0)
            style_ax(ax, "Reduced volume Vr = V/Vc", "Reduced pressure Pr = P/Pc",
                     f"Equal-area construction at Tr = {Tm:g}")
            ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)

        rows_m = [
            ("Saturation pressure Pr_sat", [f"{Pr_m:.4f}"], True),
            ("Saturation pressure (bar)", [f"{Pr_m * Pc / 1e5:.3f}"], True),
            ("Liquid reduced volume Vr,l", [f"{Vl_m:.4f}"], False),
            ("Vapour reduced volume Vr,g", [f"{Vg_m:.4f}"], False),
            ("Liquid molar volume (L/mol)", [f"{Vl_m * Vc * 1e3:.4f}"], False),
            ("Vapour molar volume (L/mol)", [f"{Vg_m * Vc * 1e3:.4f}"], False),
            ("Area above the line", [f"{A_pos:.6f}"], False),
            ("Area below the line", [f"{A_neg:.6f}"], False),
            ("Difference (should be ≈ 0)", [f"{A_pos - A_neg:.2e}"], True),
        ]
        st.markdown(results_table(["Quantity", "Value"], rows_m), unsafe_allow_html=True)

# ---- 4. Phase diagram (P–T) -------------------------------------
with st.expander("4. Phase diagram (P–T)"):
    st.markdown(
        "The coexistence curve separates the liquid and gas regions. Above Tc there is no "
        "distinct liquid or gas: the supercritical fluid can be compressed into a liquid-like "
        "or a gas-like state without a phase boundary."
    )
    Tr_pd = np.linspace(0.6, 0.999, 80)
    vals_pd = [psat_reduced(float(t_)) for t_ in Tr_pd]
    Ps_pd = np.array([v[0] for v in vals_pd])
    okp = np.isfinite(Ps_pd)
    T_pd = Tr_pd * Tc
    P_pd = Ps_pd * Pc / 1e5

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.8), dpi=120)
        top = 2.5 * Pc / 1e5
        if okp.any():
            bottom = float(P_pd[okp].min()) * 0.5
            ax.fill_between(T_pd[okp], P_pd[okp], top, color="#BFDBFE", alpha=0.55)
            ax.fill_between(T_pd[okp], bottom, P_pd[okp], color="#FDE68A", alpha=0.55)
            xs_sc = np.linspace(Tc, 1.5 * Tc, 60)
            ax.fill_between(xs_sc, bottom, top, color="#FBCFE8", alpha=0.45)
            ax.plot(T_pd[okp], P_pd[okp], color=C_DOME, lw=2.6,
                    label="Coexistence (vapour-pressure) curve")
            ax.text(0.7 * Tc, top * 0.5, "Liquid", fontsize=12, fontweight="bold",
                    color="#1E3A8A")
            ax.text(0.8 * Tc, bottom * 2.0, "Gas", fontsize=12, fontweight="bold",
                    color="#92400E")
            ax.text(1.2 * Tc, top * 0.4, "Supercritical\nfluid", fontsize=11,
                    fontweight="bold", color="#9D174D", ha="center")
            ax.set_yscale("log")
            ax.set_ylim(bottom, top)
        ax.plot(Tc, Pc / 1e5, "o", color=C_CRIT, ms=11, zorder=5,
                label=f"Critical point ({Tc:.1f} K, {Pc / 1e5:.1f} bar)")
        ax.plot(T_K, P_bar, "*", color=C_USER, ms=14, zorder=6, label="Your state")
        ax.set_xlim(0.6 * Tc, 1.5 * Tc)
        style_ax(ax, "Temperature T (K)", "Pressure P (bar, log scale)", "P–T phase diagram")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                  loc="lower right")
        fig.tight_layout()
        show(fig)

# ---- 5. Critical point explorer ---------------------------------
with st.expander("5. Critical point explorer"):
    st.markdown(
        "Each gas has its own critical point, but in reduced variables all of them map to "
        "(1, 1, 1). The left panels compare the real critical constants of common gases. "
        "The right panel shows isochores: lines of constant reduced volume that all pass "
        "through the critical point."
    )
    names, Tcs, Pcs, Vcs, Tinvs = [], [], [], [], []
    for nm, vals in GASES.items():
        if vals is None:
            continue
        a_g, b_g, _ = vals
        names.append(nm.split(" (")[0])
        Tcs.append(8 * a_g / (27 * R_GAS * b_g))
        Pcs.append(a_g / (27 * b_g**2) / 1e5)
        Vcs.append(3 * b_g * 1e3)
        Tinvs.append(2 * a_g / (R_GAS * b_g))
    Tcs, Pcs, Vcs, Tinvs = map(np.array, (Tcs, Pcs, Vcs, Tinvs))
    sel_short = choice.split(" (")[0]

    with st.container(border=True):
        fig, (axT, axV) = plt.subplots(1, 2, figsize=(12, 5.0), dpi=120)
        for ax_, ylab, yvals, yuser in ((axT, "Critical pressure Pc (bar)", Pcs, Pc / 1e5),
                                        (axV, "Critical molar volume Vc (L/mol)", Vcs, Vc * 1e3)):
            ax_.scatter(Tcs, yvals, s=70, color=C_VDW, zorder=3)
            for nm, x_, y_ in zip(names, Tcs, yvals):
                ax_.annotate(nm, (x_, y_), textcoords="offset points", xytext=(6, 5),
                             fontsize=8.5)
            if sel_short in names:
                i_sel = names.index(sel_short)
                ax_.scatter([Tcs[i_sel]], [yvals[i_sel]], s=160, color=C_CRIT, zorder=4,
                            label=f"Selected: {sel_short}")
            else:
                ax_.scatter([Tc], [yuser], s=160, marker="*", color=C_USER, zorder=4,
                            label="Your constants")
            style_ax(ax_, "Critical temperature Tc (K)", ylab)
            ax_.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        axT.set_title("Pc against Tc", fontsize=11, fontweight="bold", color=C_HEAD)
        axV.set_title("Vc against Tc", fontsize=11, fontweight="bold", color=C_HEAD)
        fig.tight_layout()
        show(fig)

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
        Tr_iso = np.linspace(0.3, 2.0, 300)
        for idx, Vr_i in enumerate([0.5, 0.75, 1.0, 1.5, 2.0]):
            ax.plot(Tr_iso, pr_iso(Vr_i, Tr_iso), color=iso_color(idx), lw=2.2,
                    label=f"Vr = {Vr_i:g}")
        ax.axvline(1.0, color=C_CRIT, ls=":", lw=1.4, label="Tr = 1")
        ax.axhline(1.0, color=C_CRIT, ls=":", lw=1.0)
        ax.plot(1, 1, "o", color=C_CRIT, ms=10, zorder=5)
        ax.set_ylim(-0.5, 3.0)
        style_ax(ax, "Reduced temperature Tr = T/Tc", "Reduced pressure Pr = P/Pc",
                 "Reduced isochores (constant Vr) through the critical point")
        ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

    rows_e = []
    for nm, tc_, pc_, vc_, ti_ in zip(names, Tcs, Pcs, Vcs, Tinvs):
        rows_e.append((nm, [f"{tc_:.1f}", f"{pc_:.2f}", f"{vc_:.4f}", f"{ti_:.1f}"],
                       nm == sel_short))
    st.markdown(results_table(["Gas", "Tc (K)", "Pc (bar)", "Vc (L/mol)", "T_inv (K)"],
                              rows_e), unsafe_allow_html=True)
    st.caption("The highlighted row is the gas chosen in the Gas box, if it is a preset.")

# ---- 6. Piston and cylinder experiment --------------------------
with st.expander("6. Piston and cylinder experiment"):
    st.markdown(
        "A gas sits in a cylinder at constant temperature. Pushing the piston down reduces "
        "the volume and raises the pressure. Move the piston with the slider. The right panel "
        "shows where that position sits on the isotherm."
    )
    Vp_frac = st.slider("Piston position: molar volume in units of Vc",
                        0.60, 4.00, 1.50, 0.01, key="vdw_piston")
    Vp = Vp_frac * Vc
    Pp_bar = p_molar(Vp, T_K, a, b) / 1e5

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
        axc.text(0.0, H * 1.7, f"P = {Pp_bar:.1f} bar", ha="center", fontsize=12,
                 fontweight="bold", color=C_CRIT)
        axc.text(0.0, -0.12, f"V = {Vp * 1e3:.3f} L/mol", ha="center", fontsize=11,
                 color=C_HEAD)
        axc.set_xlim(-1.0, 1.0)
        axc.set_ylim(-0.25, H * 1.9)
        axc.set_aspect("equal")
        axc.set_xticks([])
        axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_visible(False)
        axc.set_title("Cylinder with piston", fontsize=12, fontweight="bold", color=C_HEAD)

        Vgrid_p = np.linspace(0.6 * Vc, 4.0 * Vc, 600)
        Pgrid_p = p_molar(Vgrid_p, T_K, a, b) / 1e5
        okp2 = (Pgrid_p > 0) & (Pgrid_p < 3 * Pc / 1e5)
        axi.plot(Vgrid_p[okp2] * 1e3, Pgrid_p[okp2], color=C_VDW, lw=2.6,
                 label=f"Isotherm at T = {T_K:.0f} K")
        axi.plot(Vp * 1e3, Pp_bar, "o", color=C_CRIT, ms=11, zorder=5,
                 label="Piston position")
        axi.set_ylim(0, 3 * Pc / 1e5)
        style_ax(axi, "Molar volume V (L/mol)", "Pressure P (bar)",
                 "Pressure against volume during compression")
        axi.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    st.caption("If the pressure on the piston is negative, the gas is under tension, which "
               "a real gas cannot sustain in equilibrium. Such points are not drawn.")

# ---- 7. Particle-level gas box ----------------------------------
with st.expander("7. Particle-level gas box (molecular picture)"):
    st.markdown(
        "Two effects produce van der Waals behaviour. At **short range** molecules repel each "
        "other strongly, so they cannot overlap. This is the source of the excluded volume b. "
        "At **longer range** they attract weakly, which lowers the pressure. This is the source "
        "of the a term. The curve below is a simple model of this interaction (a Lennard-Jones "
        "potential, drawn only to illustrate the shape)."
    )
    r_rel = np.linspace(0.9, 2.5, 400)
    U = np.clip(4.0 * (r_rel**-12 - r_rel**-6), -1.5, 2.0)

    with st.container(border=True):
        fig, (axu, axb) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
        style_ax(axu, "Separation r / σ", "Potential energy U / ε",
                 "Molecular interaction (qualitative)")
        axu.axvspan(0.9, 1.122, color="#FCA5A5", alpha=0.35, label="Repulsion (short range)")
        axu.axvspan(1.122, 2.5, color="#BFDBFE", alpha=0.35, label="Attraction (longer range)")
        axu.plot(r_rel, U, color=C_HEAD, lw=2.6)
        axu.axhline(0, color="gray", lw=1)
        axu.set_ylim(-1.2, 1.5)
        axu.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                   loc="upper right")

        rng = np.random.default_rng(7)
        N_show = 40
        S = 3.0 * np.sqrt(Vr)
        pts = rng.uniform(0.0, S, size=(N_show, 2))
        axb.set_facecolor(C_PANEL)
        axb.add_patch(Rectangle((0.0, 0.0), S, S, fill=False, lw=2.5, ec=C_HEAD))
        for x_, y_ in pts:
            axb.add_patch(plt.Circle((x_, y_), 0.04 * S, color=C_VDW, alpha=0.85))
        axb.set_xlim(-0.1 * S, 1.1 * S)
        axb.set_ylim(-0.1 * S, 1.1 * S)
        axb.set_aspect("equal")
        axb.set_xticks([])
        axb.set_yticks([])
        axb.set_title(f"Gas box (2D sketch), Vr = {Vr:.2f}", fontsize=12,
                      fontweight="bold", color=C_HEAD)
        fig.tight_layout()
        show(fig)
    st.caption("A smaller Vr means a more crowded box, so molecules feel each other's "
               "repulsion more often. The sketch is random for illustration only.")

# ---- 8. Joule–Thomson effect ------------------------------------
with st.expander("8. Joule–Thomson effect"):
    st.markdown(
        "When a gas is forced through a porous plug or valve at constant enthalpy, its "
        "temperature changes. This is the Joule–Thomson effect, and it is the principle "
        "behind gas liquefaction and refrigeration."
    )
    st.markdown("**Theory (van der Waals, low-pressure approximation)**")
    st.latex(r"\mu_{JT} = \left(\frac{\partial T}{\partial P}\right)_H \approx \frac{1}{C_{p,m}}\left(\frac{2a}{RT} - b\right)")
    st.latex(r"T_{inv} = \frac{2a}{Rb}, \qquad \Delta T \approx \mu_{JT}\,\Delta P")
    st.markdown(
        "Above the inversion temperature μ_JT is negative, so the gas heats up on throttling. "
        "Below it μ_JT is positive, so the gas cools. This simple model uses C_p,m = 5R/2 and "
        "assumes ΔP is small. Real gases differ in detail."
    )
    Cp_m = 2.5 * R_GAS
    T_grid_jt = np.linspace(150.0, 1000.0, 500)
    mu_K_per_bar = (2.0 * a / (R_GAS * T_grid_jt) - b) / Cp_m * 1e5

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
        ax.axhline(0, color=C_HEAD, lw=1.2)
        ax.fill_between(T_grid_jt, mu_K_per_bar, 0, where=(mu_K_per_bar > 0),
                        color="#BBF7D0", alpha=0.55, label="Cooling on throttling")
        ax.fill_between(T_grid_jt, mu_K_per_bar, 0, where=(mu_K_per_bar < 0),
                        color="#FECACA", alpha=0.55, label="Heating on throttling")
        ax.plot(T_grid_jt, mu_K_per_bar, color=C_VDW, lw=2.6)
        ax.axvline(T_inv, color=C_CRIT, ls=":", lw=1.8,
                   label=f"Inversion temperature = {T_inv:.1f} K")
        ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Your T = {T_K:.0f} K")
        style_ax(ax, "Initial temperature T (K)", "μ_JT (K per bar)",
                 "Joule–Thomson coefficient against temperature")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

    jt_rows = []
    for nm, vals in GASES.items():
        if vals is None:
            continue
        a_g, b_g, _ = vals
        ti_g = 2 * a_g / (R_GAS * b_g)
        mu_300 = (2.0 * a_g / (R_GAS * 300.0) - b_g) / Cp_m * 1e5
        jt_rows.append((nm.split(" (")[0],
                        [f"{ti_g:.1f}", f"{mu_300:.4f}", f"{mu_300 * 10.0:+.3f}"],
                        nm.split(" (")[0] == sel_short))
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
        names_jt = [r_[0] for r_ in jt_rows]
        tinv_jt = [float(r_[1][0]) for r_ in jt_rows]
        cols_jt = [C_CRIT if nm == sel_short else C_VDW for nm in names_jt]
        ax.bar(names_jt, tinv_jt, color=cols_jt, alpha=0.85)
        style_ax(ax, "Gas", "Inversion temperature T_inv (K)",
                 "Inversion temperatures of common gases")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        fig.tight_layout()
        show(fig)

    st.markdown("**Joule–Thomson table (at 300 K, 10 bar throttling drop)**")
    st.markdown(results_table(["Gas", "T_inv (K)", "μ_JT at 300 K (K/bar)",
                               "ΔT for 10 bar drop (K)"], jt_rows), unsafe_allow_html=True)
    st.caption("Positive ΔT means the gas cools. Values use the linear approximation and "
               "C_p,m = 5R/2, so they show the trend rather than exact temperatures.")

# ==================================================================
# GROUP 2: THERMODYNAMIC PROPERTIES
# ==================================================================
st.divider()
st.subheader("Thermodynamic properties")

# ---- 9. Departure functions -------------------------------------
with st.expander("9. Departure (residual) internal energy and enthalpy"):
    st.markdown(
        "Molecules attract each other, so a van der Waals gas stores less internal energy than "
        "an ideal gas at the same T and V. The difference is the departure (residual) function. "
        "The curves below are drawn at the molar volume of your state."
    )
    st.latex(r"U_{res} = -\frac{a}{V_m}, \qquad H_{res} = \frac{RTb}{V_m - b} - \frac{2a}{V_m}")
    Tg9 = np.linspace(100.0, 1000.0, 400)
    U_res = np.full_like(Tg9, -a / V_m) / 1e3
    H_res = (R_GAS * Tg9 * b / (V_m - b) - 2 * a / V_m) / 1e3
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
        ax.axhline(0, color=C_IDEAL, lw=1.2)
        ax.plot(Tg9, U_res, color=C_VDW, lw=2.4, label="Residual internal energy U_res")
        ax.plot(Tg9, H_res, color=C_ORANGE, lw=2.4, label="Residual enthalpy H_res")
        ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Your T = {T_K:.0f} K")
        style_ax(ax, "Temperature T (K)", "Residual function (kJ/mol)",
                 f"Departure functions at V_m = {V_m * 1e3:.3f} L/mol")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    U_state = -a / V_m
    H_state = R_GAS * T_K * b / (V_m - b) - 2 * a / V_m
    st.markdown(results_table(["Quantity", "Value"], [
        ("Residual internal energy U_res (J/mol)", [f"{U_state:.2f}"], True),
        ("Residual enthalpy H_res (J/mol)", [f"{H_state:.2f}"], True),
        ("Residual PV term PV − RT (J/mol)", [f"{P_Pa * V_m - R_GAS * T_K:.2f}"], False),
    ]), unsafe_allow_html=True)
    st.caption("Negative values mean the real gas has less energy than the ideal gas at the "
               "same state. U_res does not depend on T at fixed V.")

# ---- 10. Heat capacities ----------------------------------------
with st.expander("10. Heat capacities: Cp − Cv"):
    st.markdown(
        "For an ideal gas Cp − Cv = R. For a van der Waals gas the difference depends on the "
        "state, because the attraction makes the energy depend on volume. The ratio "
        "(Cp − Cv)/R goes above 1 where attraction dominates."
    )
    st.latex(r"C_p - C_v = \frac{R}{1 - \dfrac{2a(V_m - b)^2}{RTV_m^3}}")
    Tg10 = np.linspace(100.0, 1000.0, 700)
    denom10 = 1.0 - 2 * a * (V_m - b) ** 2 / (R_GAS * Tg10 * V_m**3)
    ratio10 = np.where(denom10 > 0.02, 1.0 / denom10, np.nan)
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
        ax.plot(Tg10, ratio10, color=C_VDW, lw=2.4, label="(Cp − Cv)/R, van der Waals")
        ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.6, label="Ideal gas (= 1)")
        ax.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Your T = {T_K:.0f} K")
        ax.set_ylim(0.8, 4.0)
        style_ax(ax, "Temperature T (K)", "(Cp − Cv) / R",
                 f"Heat-capacity difference at V_m = {V_m * 1e3:.3f} L/mol")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)
    denom_state = 1.0 - 2 * a * (V_m - b) ** 2 / (R_GAS * T_K * V_m**3)
    st.markdown(results_table(["Quantity", "Value"], [
        ("(Cp − Cv)/R at your state", [f"{1 / denom_state:.4f}" if denom_state > 0 else "—"],
         True),
        ("Cp − Cv at your state (J/(mol·K))",
         [f"{R_GAS / denom_state:.3f}" if denom_state > 0 else "—"], False),
    ]), unsafe_allow_html=True)
    st.caption("Where the denominator is near zero the value is not drawn, because the gas is "
               "close to its mechanical stability limit.")

# ---- 11. Isothermal work and entropy ----------------------------
with st.expander("11. Isothermal work and entropy change"):
    st.markdown(
        "In an isothermal change the gas stays at temperature T. The work done by the gas is "
        "the area under the P–V curve, and the reversible heat is T ΔS. For a van der Waals gas "
        "the entropy depends on V − b, so the entropy change is R ln((V₂ − b)/(V₁ − b))."
    )
    st.latex(r"W_{by} = \int_{V_1}^{V_2} P\,dV, \qquad \Delta S = R\ln\frac{V_2 - b}{V_1 - b}, \qquad Q = T\,\Delta S")
    f_iso = st.slider("Final volume as a multiple of the state volume",
                      0.30, 3.00, 0.50, 0.01, key="iso_f")
    V1_iso = V_m
    V2_iso = f_iso * V1_iso
    if V2_iso <= 1.01 * b:
        st.warning("The final volume is too close to the excluded volume b. Choose a larger "
                   "multiple.")
    else:
        Vg11 = np.linspace(min(V1_iso, V2_iso), max(V1_iso, V2_iso), 600)
        Pg11 = p_molar(Vg11, T_K, a, b)
        sgn = 1.0 if V2_iso > V1_iso else -1.0
        W_by = sgn * trap(Pg11, Vg11)
        dS = R_GAS * math.log((V2_iso - b) / (V1_iso - b))
        Q_in = T_K * dS
        W_id = R_GAS * T_K * math.log(V2_iso / V1_iso)

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            Vfull = np.linspace(0.6 * min(V1_iso, V2_iso), 1.4 * max(V1_iso, V2_iso), 600)
            Pfull = p_molar(Vfull, T_K, a, b) / 1e5
            okf = Pfull > 0
            ax.plot(Vfull[okf] * 1e3, Pfull[okf], color=C_VDW, lw=2.4, label="Isotherm")
            ax.fill_between(Vg11 * 1e3, 0, Pg11 / 1e5, color=C_ORANGE, alpha=0.35,
                            label="Work area")
            ax.plot([V1_iso * 1e3, V2_iso * 1e3],
                    [p_molar(V1_iso, T_K, a, b) / 1e5, p_molar(V2_iso, T_K, a, b) / 1e5],
                    "o", color=C_CRIT, ms=9, label="Start and end points")
            ax.set_ylim(0, float(np.nanmax(Pfull[okf])) * 1.1)
            style_ax(ax, "Molar volume V (L/mol)", "Pressure P (bar)",
                     f"Isothermal change at T = {T_K:.0f} K")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)

        st.markdown(results_table(["Quantity", "Value"], [
            ("Work done by the gas, van der Waals (J/mol)", [f"{W_by:.2f}"], True),
            ("Work done by the gas, ideal gas (J/mol)", [f"{W_id:.2f}"], False),
            ("Entropy change ΔS (J/(mol·K))", [f"{dS:.4f}"], True),
            ("Heat absorbed by the gas Q = TΔS (J/mol)", [f"{Q_in:.2f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("Compression (V₂ < V₁) makes W negative: work is done on the gas and heat "
                   "leaves it, so ΔS is negative.")

# ---- 12. Adiabatic vs isothermal --------------------------------
with st.expander("12. Adiabatic vs isothermal processes"):
    st.markdown(
        "A reversible adiabatic change has no heat exchange, so the entropy stays constant. For "
        "a van der Waals gas with constant Cv this gives T (V − b)^(R/Cv) = constant. The "
        "adiabat is steeper than the isotherm, so the same volume change needs more work "
        "in the adiabatic case and the temperature changes too."
    )
    st.latex(r"T\,(V - b)^{R/C_v} = \text{const}, \qquad P = \frac{RT}{V-b} - \frac{a}{V^2}")
    Cv_R = st.slider("Heat capacity ratio Cv/R (1.5 = monatomic gas)", 1.5, 3.0, 1.5, 0.01,
                     key="ad_cv")
    f_ad = st.slider("Final volume as a multiple of the state volume (adiabatic)",
                     0.30, 3.00, 0.50, 0.01, key="ad_f")
    V1_ad = V_m
    V2_ad = f_ad * V1_ad
    if V2_ad <= 1.01 * b:
        st.warning("The final volume is too close to the excluded volume b.")
    else:
        kk_ad = 1.0 / Cv_R
        Vg_iso = np.linspace(min(V1_ad, V2_ad), max(V1_ad, V2_ad), 600)
        Vg_ad = np.linspace(V1_ad, V2_ad, 600)
        P_iso = p_molar(Vg_iso, T_K, a, b)
        P_ad = adiabat_P(Vg_ad, T_K, V1_ad, a, b, kk=kk_ad)
        W_iso = (1.0 if V2_ad > V1_ad else -1.0) * trap(P_iso, Vg_iso)
        W_ad = trap(P_ad, Vg_ad)
        T_final_ad = T_K * ((V1_ad - b) / (V2_ad - b)) ** kk_ad

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
            ax.plot(Vg_iso * 1e3, P_iso / 1e5, color=C_VDW, lw=2.6, label="Isotherm (T constant)")
            ax.plot(Vg_ad * 1e3, P_ad / 1e5, color=C_ORANGE, lw=2.6, label="Adiabat (Q = 0)")
            ax.plot([V1_ad * 1e3], [P_bar], "o", color=C_USER, ms=9, label="Start")
            style_ax(ax, "Molar volume V (L/mol)", "Pressure P (bar)",
                     "Isotherm and adiabat from the same starting state")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)

        st.markdown(results_table(["Quantity", "Isothermal", "Adiabatic"], [
            ("Final temperature (K)", [f"{T_K:.2f}", f"{T_final_ad:.2f}"], True),
            ("Work done by the gas (J/mol)", [f"{W_iso:.2f}", f"{W_ad:.2f}"], True),
            ("Heat exchanged (J/mol)", ["see note", "0"], False),
        ]), unsafe_allow_html=True)
        st.caption("Adiabatic compression heats the gas, so it needs more work than the "
                   "isothermal path. The heat in the isothermal case is the work done, "
                   "since ΔU = 0 apart from the attraction term.")

# ==================================================================
# GROUP 3: CYCLES AND ENGINES
# ==================================================================
st.divider()
st.subheader("Cycles and engines")

# ---- 13. Carnot cycle -------------------------------------------
with st.expander("13. Carnot cycle with a van der Waals gas"):
    st.markdown(
        "The Carnot cycle has four reversible stages: isothermal expansion at the hot "
        "temperature, adiabatic expansion, isothermal compression at the cold temperature, and "
        "adiabatic compression back to the start. The efficiency depends only on the two "
        "temperatures, whatever the working gas."
    )
    st.latex(r"\eta = 1 - \frac{T_c}{T_h}, \qquad \eta = \frac{W_{net}}{Q_h}")
    Th_c = T_K
    Tc_c = st.slider("Cold reservoir temperature Tc (K)", 100.0, 1000.0, 250.0, 1.0,
                     key="car_tc")
    if Tc_c >= Th_c:
        st.warning("The cold temperature must be below the hot temperature (your T).")
    else:
        Cv_c = 1.5
        V1c = V_m
        V2c = 1.5 * V1c
        ratio_c = Th_c / Tc_c
        V3c = b + (V2c - b) * ratio_c ** Cv_c
        V4c = b + (V1c - b) * ratio_c ** Cv_c

        Vg1 = np.linspace(V1c, V2c, 400)
        Vg2 = np.linspace(V2c, V3c, 400)
        Vg3 = np.linspace(V3c, V4c, 400)
        Vg4 = np.linspace(V4c, V1c, 400)
        P1 = p_molar(Vg1, Th_c, a, b)
        P2 = adiabat_P(Vg2, Th_c, V2c, a, b, kk=1.0 / Cv_c)
        P3 = p_molar(Vg3, Tc_c, a, b)
        P4 = adiabat_P(Vg4, Tc_c, V4c, a, b, kk=1.0 / Cv_c)
        W1, W2 = trap(P1, Vg1), trap(P2, Vg2)
        W3, W4 = trap(P3, Vg3), trap(P4, Vg4)
        W_net = W1 + W2 + W3 + W4
        Qh = Th_c * R_GAS * math.log((V2c - b) / (V1c - b))
        eta_num = W_net / Qh
        eta_th = 1.0 - Tc_c / Th_c

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.8), dpi=120)
            ax.plot(Vg1 * 1e3, P1 / 1e5, color=C_CRIT, lw=2.6, label="1→2 isothermal, Th")
            ax.plot(Vg2 * 1e3, P2 / 1e5, color=C_ORANGE, lw=2.6, label="2→3 adiabatic")
            ax.plot(Vg3 * 1e3, P3 / 1e5, color=C_VDW, lw=2.6, label="3→4 isothermal, Tc")
            ax.plot(Vg4 * 1e3, P4 / 1e5, color=C_GREEN, lw=2.6, label="4→1 adiabatic")
            for lab, Vs_, Ts_ in (("1", V1c, Th_c), ("2", V2c, Th_c),
                                  ("3", V3c, Tc_c), ("4", V4c, Tc_c)):
                Ps_ = p_molar(Vs_, Ts_, a, b) / 1e5
                ax.plot(Vs_ * 1e3, Ps_, "o", color=C_HEAD, ms=7)
                ax.text(Vs_ * 1e3, Ps_, f"  {lab}", fontsize=12, fontweight="bold",
                        color=C_HEAD, va="bottom")
            style_ax(ax, "Molar volume V (L/mol)", "Pressure P (bar)",
                     f"Carnot cycle, Th = {Th_c:.0f} K, Tc = {Tc_c:.0f} K")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)

        st.markdown(results_table(["Quantity", "Value"], [
            ("Net work per cycle W_net (J/mol)", [f"{W_net:.2f}"], True),
            ("Heat absorbed at Th, Q_h (J/mol)", [f"{Qh:.2f}"], False),
            ("Efficiency from the cycle, W_net/Q_h", [f"{eta_num:.4f}"], True),
            ("Carnot efficiency 1 − Tc/Th", [f"{eta_th:.4f}"], True),
        ]), unsafe_allow_html=True)
        st.caption("The two efficiencies agree, which confirms that the efficiency does not "
                   "depend on the working substance. The gas is assumed to have Cv = 1.5R.")

# ---- 14. Otto cycle ---------------------------------------------
with st.expander("14. Otto cycle with a van der Waals gas"):
    st.markdown(
        "The Otto cycle models a petrol engine. It has two adiabatic strokes (compression and "
        "expansion) and two constant-volume steps (heat added at the top of the compression, "
        "and heat removed at the bottom). The ideal-gas efficiency is 1 − r^(1−γ)."
    )
    st.latex(r"\eta_{Otto} = 1 - \frac{1}{r^{\gamma - 1}}, \qquad \gamma = \frac{C_p}{C_v}")
    r_c = st.slider("Compression ratio r = V₁/V₂", 2.0, 12.0, 6.0, 0.1, key="otto_r")
    ratio_T = st.slider("Heat addition: T₃ / T₂", 1.0, 5.0, 2.5, 0.05, key="otto_T")
    V1o = V_m
    V2o = V1o / r_c
    if V2o <= 1.01 * b:
        st.warning("The compressed volume is too close to the excluded volume b. "
                   "Reduce the compression ratio.")
    else:
        Cv_o = 1.5 * R_GAS
        kk_o = R_GAS / Cv_o
        T1o = T_K
        T2o = T1o * ((V1o - b) / (V2o - b)) ** kk_o
        T3o = ratio_T * T2o
        T4o = T3o * ((V2o - b) / (V1o - b)) ** kk_o

        Vg_a = np.linspace(V1o, V2o, 400)
        Vg_b = np.linspace(V2o, V1o, 400)
        Pa_c = adiabat_P(Vg_a, T1o, V1o, a, b, kk=kk_o)
        Pb_e = adiabat_P(Vg_b, T3o, V2o, a, b, kk=kk_o)
        W1o = trap(Pa_c, Vg_a)
        W3o = trap(Pb_e, Vg_b)
        W_net_o = W1o + W3o
        Q_in = Cv_o * (T3o - T2o)
        eta_o = W_net_o / Q_in
        gamma_id = 5.0 / 3.0
        eta_id = 1.0 - r_c ** (1.0 - gamma_id)

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
            P2o = p_molar(V2o, T2o, a, b) / 1e5
            P3o = p_molar(V2o, T3o, a, b) / 1e5
            P1o = p_molar(V1o, T1o, a, b) / 1e5
            P4o = p_molar(V1o, T4o, a, b) / 1e5
            ax.plot(Vg_a * 1e3, Pa_c / 1e5, color=C_VDW, lw=2.6, label="1→2 adiabatic compression")
            ax.plot([V2o * 1e3, V2o * 1e3], [P2o, P3o], color=C_CRIT, lw=2.6,
                    label="2→3 heat added (constant V)")
            ax.plot(Vg_b * 1e3, Pb_e / 1e5, color=C_ORANGE, lw=2.6,
                    label="3→4 adiabatic expansion")
            ax.plot([V1o * 1e3, V1o * 1e3], [P4o, P1o], color=C_GREEN, lw=2.6,
                    label="4→1 heat removed (constant V)")
            for lab, Vs_, Ps_ in (("1", V1o, P1o), ("2", V2o, P2o),
                                  ("3", V2o, P3o), ("4", V1o, P4o)):
                ax.plot(Vs_ * 1e3, Ps_, "o", color=C_HEAD, ms=7)
                ax.text(Vs_ * 1e3, Ps_, f"  {lab}", fontsize=12, fontweight="bold",
                        color=C_HEAD, va="bottom")
            style_ax(ax, "Molar volume V (L/mol)", "Pressure P (bar)",
                     f"Otto cycle, r = {r_c:.1f}, T₃/T₂ = {ratio_T:.2f}")
            ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)

        st.markdown(results_table(["Quantity", "Value"], [
            ("Temperatures T₁, T₂, T₃, T₄ (K)",
             [f"{T1o:.1f}, {T2o:.1f}, {T3o:.1f}, {T4o:.1f}"], False),
            ("Heat added Q_in (J/mol)", [f"{Q_in:.2f}"], False),
            ("Net work W_net (J/mol)", [f"{W_net_o:.2f}"], True),
            ("Efficiency of this van der Waals cycle", [f"{eta_o:.4f}"], True),
            ("Ideal-gas Otto efficiency (γ = 5/3)", [f"{eta_id:.4f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("The real-gas efficiency is a little different from the ideal value, "
                   "because the excluded volume and attraction change the adiabats. "
                   "The gas is assumed to have Cv = 1.5R.")

# ==================================================================
# GROUP 4: STABILITY AND CRITICAL BEHAVIOUR
# ==================================================================
st.divider()
st.subheader("Stability and critical behaviour")

# ---- 15. Stability regions --------------------------------------
with st.expander("15. Stability regions"):
    st.markdown(
        "A gas is mechanically stable where pressure falls as volume rises, (∂P/∂V)_T < 0. "
        "Where the slope is positive the gas would separate into two phases. The isothermal "
        "compressibility κ_T = −(1/V)(∂V/∂P)_T is positive only in the stable region, and it "
        "grows without limit at the critical point."
    )
    st.latex(r"\left(\frac{\partial P_r}{\partial V_r}\right)_{T_r} = -\frac{24T_r}{(3V_r-1)^2} + \frac{6}{V_r^3}")
    Vs15 = np.linspace(0.4, 3.0, 1200)
    Ps15 = pr_iso(Vs15, Tr)
    dP15 = -24.0 * Tr / (3.0 * Vs15 - 1.0) ** 2 + 6.0 / Vs15**3
    stable15 = (dP15 < 0) & (Ps15 > 0) & (Ps15 < 2.6)
    unstable15 = (dP15 >= 0) & (Ps15 > 0) & (Ps15 < 2.6)
    with st.container(border=True):
        fig, (axs, axk) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
        axs.plot(Vs15[stable15], Ps15[stable15], "o", ms=2.5, color=C_GREEN,
                 label="Stable: dP/dV < 0")
        axs.plot(Vs15[unstable15], Ps15[unstable15], "o", ms=2.5, color=C_RED,
                 label="Unstable: dP/dV ≥ 0")
        axs.plot(1, 1, "o", color=C_CRIT, ms=10, zorder=5, label="Critical point")
        axs.set_ylim(0, 2.6)
        style_ax(axs, "Reduced volume Vr", "Reduced pressure Pr",
                 f"Stability of the isotherm at Tr = {Tr:.3f}")
        axs.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

        kap = np.where(stable15, -1.0 / np.where(stable15, dP15, np.nan), np.nan)
        axk.plot(Vs15, kap, color=C_VDW, lw=2.2)
        axk.set_yscale("log")
        style_ax(axk, "Reduced volume Vr", "Compressibility κ_T (reduced, log scale)",
                 "Isothermal compressibility in the stable region")
        fig.tight_layout()
        show(fig)

    sp_roots = np.roots([4.0 * Tr, -9.0, 6.0, -1.0]) if Tr > 0 else np.array([])
    sp_real = np.sort(sp_roots[np.abs(sp_roots.imag) < 1e-9].real) if sp_roots.size else []
    sp_text = ", ".join(f"{v:.4f}" for v in sp_real) if len(sp_real) else "none"
    st.markdown(results_table(["Quantity", "Value"], [
        ("Reduced temperature Tr", [f"{Tr:.4f}"], True),
        ("Spinodal reduced volumes (dP/dV = 0)", [sp_text], False),
        ("Stability at your state",
         ["Stable" if dP15[np.argmin(np.abs(Vs15 - Vr))] < 0 else "Unstable"], True),
    ]), unsafe_allow_html=True)
    st.caption("The spinodal volumes solve 4Tr·Vr³ − (3Vr − 1)² = 0. Where two real roots "
               "exist, the isotherm has a region of negative slope.")

# ---- 16. Critical exponents -------------------------------------
with st.expander("16. Critical exponents"):
    st.markdown(
        "Near the critical point, physical quantities follow power laws in (1 − Tr). For the "
        "van der Waals model the density difference between liquid and gas scales as "
        "(1 − Tr)^β with β = 1/2, and the saturation pressure deviation scales as (1 − Tr)^1. "
        "Mean-field theory gives these exponents; real fluids near Tc give slightly different "
        "values (β ≈ 0.33 for most fluids)."
    )
    st.latex(r"\rho_l - \rho_g \propto (1 - T_r)^{\beta}, \qquad \beta_{vdW} = \tfrac{1}{2}")
    eps_list = np.logspace(-3, -0.7, 14)
    rows16 = []
    for ep in eps_list:
        Prs, Vl16, Vg16 = psat_reduced(float(1.0 - ep))
        if np.isfinite(Prs):
            rows16.append((ep, 1.0 / Vl16 - 1.0 / Vg16, abs(Prs - 1.0)))
    arr16 = np.array(rows16)
    if len(arr16) >= 3:
        s_rho = float(np.polyfit(np.log(arr16[:, 0]), np.log(arr16[:, 1]), 1)[0])
        s_P = float(np.polyfit(np.log(arr16[:, 0]), np.log(arr16[:, 2]), 1)[0])
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
            ax.loglog(arr16[:, 0], arr16[:, 1], "o", color=C_VDW, ms=6,
                      label="Liquid − gas density difference (reduced)")
            ax.loglog(arr16[:, 0], arr16[:, 2], "s", color=C_ORANGE, ms=6,
                      label="|Pr_sat − 1|")
            xr = np.logspace(-3, -0.7, 50)
            ax.loglog(xr, 2.0 * xr ** 0.5, "--", color=C_VDW, lw=1.4,
                      label="Slope 1/2 (reference)")
            ax.loglog(xr, 1.0 * xr ** 1.0, "--", color=C_ORANGE, lw=1.4,
                      label="Slope 1 (reference)")
            style_ax(ax, "1 − Tr", "Quantity (reduced)",
                     "Critical scaling on a log–log plot")
            ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Exponent", "Fitted slope", "Mean-field value"], [
            ("β (density difference)", [f"{s_rho:.3f}"], True),
            ("δ-type (saturation pressure, |Pr_sat − 1|)", [f"{s_P:.3f}"], True),
        ]), unsafe_allow_html=True)
    else:
        st.warning("Not enough points to fit the exponents.")
    st.caption("The fitted slopes come from the equal-area construction, so they test the "
               "model itself, not experimental data.")

# ---- 17. Corresponding states -----------------------------------
with st.expander("17. Corresponding states check"):
    st.markdown(
        "Gases with different a and b look different in pressure and volume units. In reduced "
        "variables they should follow the same curve at the same Tr. The left panel shows the "
        "real units, and the right panel shows the reduced units, where the curves collapse."
    )
    Tr_cs = 1.2
    Vr_cs = np.linspace(0.45, 3.0, 500)
    with st.container(border=True):
        fig, (axd, axr) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=120)
        for idx, nm in enumerate(PRESET_NAMES):
            a_g, b_g, _ = GASES[nm]
            Tc_g = 8 * a_g / (27 * R_GAS * b_g)
            Pc_g = a_g / (27 * b_g**2)
            Vc_g = 3 * b_g
            Pr_cs = pr_iso(Vr_cs, Tr_cs)
            okc = Pr_cs > 0
            col_g = iso_color(idx)
            axd.plot(Vr_cs[okc] * Vc_g * 1e3, Pr_cs[okc] * Pc_g / 1e5, color=col_g, lw=2.0,
                     label=nm.split(" (")[0])
            axr.plot(Vr_cs[okc], Pr_cs[okc], color=col_g, lw=2.0,
                     label=nm.split(" (")[0])
        style_ax(axd, "Molar volume V (L/mol)", "Pressure P (bar)",
                 f"Real units at Tr = {Tr_cs}")
        style_ax(axr, "Reduced volume Vr", "Reduced pressure Pr",
                 f"Reduced units at Tr = {Tr_cs}: curves collapse")
        axd.set_ylim(0, 300)
        axr.set_ylim(0, 2.6)
        axd.legend(fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

    rows17 = []
    for nm in PRESET_NAMES:
        a_g, b_g, _ = GASES[nm]
        rows17.append((nm.split(" (")[0],
                       [f"{8 * a_g / (27 * R_GAS * b_g):.1f}",
                        f"{a_g / (27 * b_g**2) / 1e5:.2f}",
                        f"{3 * b_g * 1e3:.4f}"],
                       nm.split(" (")[0] == sel_short))
    st.markdown(results_table(["Gas", "Tc (K)", "Pc (bar)", "Vc (L/mol)"], rows17),
                unsafe_allow_html=True)
    st.caption("The collapse is exact for the van der Waals model. Real gases follow it only "
               "approximately, which is why corresponding-states charts are useful but not exact.")

# ==================================================================
# GROUP 5: MIXTURES AND OTHER EQUATIONS OF STATE
# ==================================================================
st.divider()
st.subheader("Mixtures and other equations of state")

# ---- 18. Mixing rules -------------------------------------------
with st.expander("18. Mixing rules for a binary gas mixture"):
    st.markdown(
        "For a mixture, the van der Waals constants are averaged over the mole fractions. "
        "The cross term a₁₂ = √(a₁a₂)(1 − k₁₂) allows for attraction between unlike molecules. "
        "The parameter k₁₂ is usually small and is fitted to data."
    )
    st.latex(r"a_{mix} = \sum_i\sum_j x_i x_j a_{ij}, \qquad b_{mix} = \sum_i x_i b_i, \qquad a_{ij} = \sqrt{a_i a_j}\,(1 - k_{ij})")
    mA = st.selectbox("Gas A", PRESET_NAMES, index=1, key="mix_A")
    mB = st.selectbox("Gas B", PRESET_NAMES, index=2, key="mix_B")
    xA = st.slider("Mole fraction of gas A, x_A", 0.0, 1.0, 0.5, 0.01, key="mix_x")
    k12 = st.slider("Binary interaction parameter k₁₂", 0.0, 0.3, 0.0, 0.01, key="mix_k")
    a1m, b1m, _ = GASES[mA]
    a2m, b2m, _ = GASES[mB]
    xs_m = np.linspace(0.0, 1.0, 201)
    x2_m = 1.0 - xs_m
    a12m = math.sqrt(a1m * a2m) * (1.0 - k12)
    a_mix_arr = xs_m**2 * a1m + 2 * xs_m * x2_m * a12m + x2_m**2 * a2m
    b_mix_arr = xs_m * b1m + x2_m * b2m
    Tc_mix_arr = 8 * a_mix_arr / (27 * R_GAS * b_mix_arr)
    x1m, x2m = xA, 1.0 - xA
    a_mix = x1m**2 * a1m + 2 * x1m * x2m * a12m + x2m**2 * a2m
    b_mix = x1m * b1m + x2m * b2m
    Tc_mix = 8 * a_mix / (27 * R_GAS * b_mix)
    Pc_mix = a_mix / (27 * b_mix**2)
    Vc_mix = 3 * b_mix

    with st.container(border=True):
        fig, (axa, axb, axt) = plt.subplots(1, 3, figsize=(14, 4.6), dpi=120)
        style_ax(axa, "Mole fraction of A", "a_mix (Pa·m⁶/mol²)", "Attraction constant")
        axa.plot(xs_m, a_mix_arr, color=C_VDW, lw=2.2)
        axa.plot(xA, a_mix, "o", color=C_CRIT, ms=8)
        style_ax(axb, "Mole fraction of A", "b_mix (m³/mol)", "Excluded volume")
        axb.plot(xs_m, b_mix_arr, color=C_ORANGE, lw=2.2)
        axb.plot(xA, b_mix, "o", color=C_CRIT, ms=8)
        style_ax(axt, "Mole fraction of A", "Critical temperature Tc (K)", "Mixture Tc")
        axt.plot(xs_m, Tc_mix_arr, color=C_GREEN, lw=2.2)
        axt.plot(xA, Tc_mix, "o", color=C_CRIT, ms=8)
        fig.tight_layout()
        show(fig)

    st.markdown(results_table(["Quantity", "Gas A", "Gas B", "Mixture"], [
        ("Mole fraction", [f"{x1m:.2f}", f"{x2m:.2f}", "1.00"], False),
        ("a (Pa·m⁶/mol²)", [f"{a1m:.4f}", f"{a2m:.4f}", f"{a_mix:.4f}"], True),
        ("b (m³/mol × 10⁵)", [f"{b1m * 1e5:.3f}", f"{b2m * 1e5:.3f}", f"{b_mix * 1e5:.3f}"],
         True),
        ("Critical temperature Tc (K)", [f"{8 * a1m / (27 * R_GAS * b1m):.2f}",
                                         f"{8 * a2m / (27 * R_GAS * b2m):.2f}",
                                         f"{Tc_mix:.2f}"], False),
        ("Critical pressure Pc (bar)", [f"{a1m / (27 * b1m**2) / 1e5:.2f}",
                                        f"{a2m / (27 * b2m**2) / 1e5:.2f}",
                                        f"{Pc_mix / 1e5:.2f}"], False),
        ("Critical molar volume (L/mol)", [f"{3 * b1m * 1e3:.4f}", f"{3 * b2m * 1e3:.4f}",
                                           f"{Vc_mix * 1e3:.4f}"], False),
    ]), unsafe_allow_html=True)
    st.caption("With k₁₂ = 0 the mixture rule is the geometric mean. The mixture critical "
               "constants are the same van der Waals formulas applied to a_mix and b_mix.")

# ---- 19. Other equations of state -------------------------------
with st.expander("19. Other equations of state: Redlich–Kwong and Peng–Robinson"):
    st.markdown(
        "Van der Waals is the simplest cubic equation of state. Redlich–Kwong and "
        "Peng–Robinson add a temperature-dependent attraction term, and they usually match "
        "real gases better near the critical point. All three are solved here for the "
        "compressibility factor Z at your temperature. Redlich–Kwong and Peng–Robinson use the "
        "critical constants of the van der Waals fit above, so the comparison is a demonstration."
    )
    st.latex(r"\text{vdW: } Z^3 - (1+B)Z^2 + AZ - AB = 0")
    st.latex(r"\text{RK: } Z^3 - Z^2 + (A - B - B^2)Z - AB = 0")
    st.latex(r"\text{PR: } Z^3 - (1-B)Z^2 + (A - 3B^2 - 2B)Z - (AB - B^2 - B^3) = 0")
    omega = st.slider("Acentric factor ω (CO₂ ≈ 0.225, N₂ ≈ 0.04)", 0.0, 0.5, 0.225, 0.005,
                      key="eos_w")

    Tc_e, Pc_e = Tc, Pc

    def Z_vdw(P, T):
        A_ = a * P / (R_GAS**2 * T**2)
        B_ = b * P / (R_GAS * T)
        return largest_real_root([1.0, -(1 + B_), A_, -A_ * B_])

    def Z_rk(P, T):
        aRK = 0.42748 * R_GAS**2 * Tc_e**2.5 / Pc_e
        bRK = 0.08664 * R_GAS * Tc_e / Pc_e
        A_ = aRK * P / (R_GAS**2 * T**2.5)
        B_ = bRK * P / (R_GAS * T)
        return largest_real_root([1.0, -1.0, A_ - B_ - B_ * B_, -A_ * B_])

    def Z_pr(P, T):
        kap = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
        alpha = (1 + kap * (1 - math.sqrt(T / Tc_e))) ** 2
        aPR = 0.45724 * R_GAS**2 * Tc_e**2 / Pc_e * alpha
        bPR = 0.07780 * R_GAS * Tc_e / Pc_e
        A_ = aPR * P / (R_GAS**2 * T**2)
        B_ = bPR * P / (R_GAS * T)
        return largest_real_root([1.0, -(1 - B_), A_ - 3 * B_ * B_ - 2 * B_,
                                  -(A_ * B_ - B_ * B_ - B_**3)])

    Pbar_grid = np.linspace(0.5, 100.0, 300)
    Zv = np.array([Z_vdw(p * 1e5, T_K) for p in Pbar_grid])
    Zr = np.array([Z_rk(p * 1e5, T_K) for p in Pbar_grid])
    Zp = np.array([Z_pr(p * 1e5, T_K) for p in Pbar_grid])
    Z_vdw_s = Z_vdw(P_Pa, T_K)
    Z_rk_s = Z_rk(P_Pa, T_K)
    Z_pr_s = Z_pr(P_Pa, T_K)

    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
        ax.plot(Pbar_grid, Zv, color=C_VDW, lw=2.4, label="Van der Waals")
        ax.plot(Pbar_grid, Zr, color=C_ORANGE, lw=2.4, label="Redlich–Kwong")
        ax.plot(Pbar_grid, Zp, color=C_GREEN, lw=2.4, label="Peng–Robinson")
        ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.4, label="Ideal gas (Z = 1)")
        ax.plot(P_bar, Z, "*", color=C_USER, ms=14, zorder=5, label="Your state (vdW)")
        style_ax(ax, "Pressure P (bar)", "Compressibility Z",
                 f"Compressibility against pressure at T = {T_K:.0f} K")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

    st.markdown(results_table(["Model", "Z at your state"], [
        ("Van der Waals", [f"{Z_vdw_s:.4f}"], True),
        ("Redlich–Kwong", [f"{Z_rk_s:.4f}"], False),
        ("Peng–Robinson", [f"{Z_pr_s:.4f}"], False),
    ]), unsafe_allow_html=True)

# ==================================================================
# GROUP 6: EXPERIMENT AND DATA
# ==================================================================
st.divider()
st.subheader("Experiment and data")

# ---- 20. Measured data overlay ----------------------------------
with st.expander("20. Measured data overlay"):
    st.markdown(
        "Type measured pressure and molar-volume values at your temperature into the table. "
        "The page compares each measurement with the van der Waals prediction and shows the "
        "percentage error. Values can come from a textbook or NIST data at the same T. Leave a "
        "volume blank to skip that row."
    )
    meas_df = pd.DataFrame({
        "Pressure P (bar)": [20.0, 40.0, 60.0],
        "Measured molar volume V (L/mol)": [np.nan, np.nan, np.nan],
    })
    edited_m = st.data_editor(meas_df, num_rows="dynamic", use_container_width=True,
                              key="vdw_meas")
    P_meas = pd.to_numeric(edited_m.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    V_meas = pd.to_numeric(edited_m.iloc[:, 1], errors="coerce").to_numpy(dtype=float)

    rows20 = []
    pts_P, pts_V = [], []
    for pm, vm in zip(P_meas, V_meas):
        if not np.isfinite(pm) or pm <= 0:
            continue
        Vr_m = gas_root(pm * 1e5 / Pc, Tr)
        V_model = Vr_m * Vc * 1e3 if np.isfinite(Vr_m) else float("nan")
        if np.isfinite(vm) and np.isfinite(V_model):
            err = 100 * (vm - V_model) / V_model
            rows20.append((f"P = {pm:.2f} bar",
                           [f"{vm:.4f}", f"{V_model:.4f}", f"{err:+.2f}"], False))
            pts_P.append(pm)
            pts_V.append(vm)
        else:
            rows20.append((f"P = {pm:.2f} bar",
                           ["—", fmt_or_dash(V_model, 4), "—"], False))

    if rows20:
        st.markdown(results_table(["Point", "Measured V (L/mol)", "Model V (L/mol)",
                                   "Error (%)"], rows20), unsafe_allow_html=True)
    else:
        st.info("Enter at least one pressure to see the model prediction.")

    Vgrid20 = np.linspace(0.6 * Vc, 4.0 * Vc, 600)
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
        P20 = p_molar(Vgrid20, T_K, a, b) / 1e5
        ok20 = P20 > 0
        ax.plot(Vgrid20[ok20] * 1e3, P20[ok20], color=C_VDW, lw=2.4,
                label=f"Van der Waals model, T = {T_K:.0f} K")
        if pts_P:
            ax.plot(pts_V, pts_P, "o", color=C_CRIT, ms=9, zorder=5, label="Measured points")
        ax.set_ylim(0, 3 * Pc / 1e5)
        style_ax(ax, "Molar volume V (L/mol)", "Pressure P (bar)",
                 "Measured points against the model isotherm")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

# ---- 21. Virial expansion ---------------------------------------
with st.expander("21. Virial expansion and the second virial coefficient"):
    st.markdown(
        "Real gases can be written as a power series in 1/V: Z = 1 + B/V + C/V² + …. The "
        "second virial coefficient B measures the net effect of attraction and repulsion between "
        "pairs of molecules. For a van der Waals gas B = b − a/(RT). B is negative at low "
        "temperature (attraction dominates) and positive at high temperature (repulsion "
        "dominates). It is zero at the Boyle temperature."
    )
    st.latex(r"Z = 1 + \frac{B}{V_m} + \frac{C}{V_m^2} + \cdots, \qquad B = b - \frac{a}{RT}")
    B_state = b - a / (R_GAS * T_K)
    Z_virial1 = 1.0 + B_state / V_m
    err_virial = 100 * (Z_virial1 - Z) / Z

    Tg21 = np.linspace(100.0, 1000.0, 400)
    B21 = (b - a / (R_GAS * Tg21)) * 1e6        # cm³/mol
    with st.container(border=True):
        fig, (axB, axZ) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
        axB.plot(Tg21, B21, color=C_VDW, lw=2.4, label="B(T) = b − a/(RT)")
        axB.axhline(0, color=C_IDEAL, lw=1.2)
        axB.axvline(T_boyle, color=C_CRIT, ls=":", lw=1.6,
                    label=f"Boyle temperature = {T_boyle:.1f} K")
        axB.axvline(T_K, color=C_USER, ls="--", lw=1.2, label=f"Your T = {T_K:.0f} K")
        style_ax(axB, "Temperature T (K)", "B (cm³/mol)", "Second virial coefficient")
        axB.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")

        Vz21 = np.linspace(1.2 * b, 6.0 * Vc, 500)
        Zex21 = p_molar(Vz21, T_K, a, b) * Vz21 / (R_GAS * T_K)
        Zvi21 = 1.0 + (b - a / (R_GAS * T_K)) / Vz21
        ok21 = Zex21 > 0
        axZ.plot(1.0 / (Vz21[ok21] * 1e3), Zex21[ok21], color=C_VDW, lw=2.4,
                 label="Exact van der Waals Z")
        axZ.plot(1.0 / (Vz21 * 1e3), Zvi21, color=C_ORANGE, lw=2.0, ls="--",
                 label="Virial, first order")
        axZ.axhline(1.0, color=C_IDEAL, lw=1.0)
        axZ.plot(1.0 / (V_m * 1e3), Z, "*", color=C_USER, ms=14, zorder=5,
                 label="Your state")
        axZ.set_ylim(0, 1.6)
        style_ax(axZ, "1 / molar volume (mol/L)", "Compressibility Z",
                 f"Z against 1/V at T = {T_K:.0f} K")
        axZ.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        show(fig)

    st.markdown(results_table(["Quantity", "Value"], [
        ("Second virial coefficient B at your T (cm³/mol)", [f"{B_state * 1e6:.3f}"], True),
        ("Boyle temperature T_B (K), where B = 0", [f"{T_boyle:.2f}"], True),
        ("Z exact (van der Waals)", [f"{Z:.4f}"], False),
        ("Z from first-order virial expansion", [f"{Z_virial1:.4f}"], False),
        ("Error of the first-order virial Z (%)", [f"{err_virial:+.2f}"], False),
    ]), unsafe_allow_html=True)
    st.caption("The first-order virial expansion is accurate when the volume is large. Near "
               "the liquid region higher terms in 1/V are needed.")

# ==================================================================
# Equations, collapsed by default
# ==================================================================
st.divider()
with st.expander("Show the equations (optional)"):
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
    st.markdown("**8. Departure functions**")
    st.latex(r"U_{res} = -\frac{a}{V_m}, \qquad H_{res} = \frac{RTb}{V_m-b} - \frac{2a}{V_m}")
    st.markdown("**9. Heat capacities**")
    st.latex(r"C_p - C_v = \frac{R}{1 - \dfrac{2a(V_m-b)^2}{RTV_m^3}}")
    st.markdown("**10. Isothermal work and entropy**")
    st.latex(r"W_{by} = \int_{V_1}^{V_2} P\,dV, \qquad \Delta S = R\ln\frac{V_2-b}{V_1-b}")
    st.markdown("**11. Reversible adiabat**")
    st.latex(r"T\,(V_m - b)^{R/C_v} = \text{const}")
    st.markdown("**12. Carnot and Otto efficiencies**")
    st.latex(r"\eta_{Carnot} = 1 - \frac{T_c}{T_h}, \qquad \eta_{Otto} = 1 - r^{1-\gamma}")
    st.markdown("**13. Stability**")
    st.latex(r"\left(\frac{\partial P}{\partial V}\right)_T < 0 \quad \text{(stable)}, \qquad \kappa_T = -\frac{1}{V}\left(\frac{\partial V}{\partial P}\right)_T")
    st.markdown("**14. Mixing rules**")
    st.latex(r"a_{mix} = \sum_i\sum_j x_i x_j \sqrt{a_i a_j}(1-k_{ij}), \qquad b_{mix} = \sum_i x_i b_i")
    st.markdown("**15. Virial expansion**")
    st.latex(r"Z = 1 + \frac{B}{V_m} + \frac{C}{V_m^2} + \cdots, \qquad B = b - \frac{a}{RT}")
    st.markdown("**16. Symbols**")
    st.markdown(
        "| Symbol | Meaning | Unit |\n"
        "|---|---|---|\n"
        "| $P$, $V_m$, $T$ | pressure, molar volume, temperature | Pa, m³/mol, K |\n"
        "| $a$, $b$ | attraction and excluded-volume constants | Pa·m⁶/mol², m³/mol |\n"
        "| $R$ | gas constant | 8.314 J/(mol·K) |\n"
        "| $P_r$, $V_r$, $T_r$ | reduced pressure, volume, temperature | dimensionless |\n"
        "| $Z$ | compressibility factor | dimensionless |\n"
        "| $B$, $C$ | second and third virial coefficients | m³/mol, (m³/mol)² |\n"
        "| $\\gamma$ | heat capacity ratio Cp/Cv | dimensionless |\n"
    )
