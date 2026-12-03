import math
import numpy as np
import matplotlib.pyplot as plt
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
    """Trapezoidal integral written out by hand (works on every NumPy version)."""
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
# Section 1: Ideal gas vs real gas
# ==================================================================
st.divider()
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

# ==================================================================
# Section 2: Liquid–vapour transition
# ==================================================================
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

# ==================================================================
# Section 3: Maxwell equal-area construction
# ==================================================================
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

# ==================================================================
# Section 4: Phase diagram (P–T)
# ==================================================================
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
    P_pd = Ps_pd * Pc / 1e5                      # bar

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
        style_ax(ax, "Temperature T (K)", "Pressure P (bar, log scale)",
                 "P–T phase diagram")
        ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                  loc="lower right")
        fig.tight_layout()
        show(fig)

# ==================================================================
# Section 5: Critical point explorer
# ==================================================================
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
        for ax_, ylab, yvals in ((axT, "Critical pressure Pc (bar)", Pcs),
                                 (axV, "Critical molar volume Vc (L/mol)", Vcs)):
            ax_.scatter(Tcs, yvals, s=70, color=C_VDW, zorder=3)
            for nm, x_, y_ in zip(names, Tcs, yvals):
                ax_.annotate(nm, (x_, y_), textcoords="offset points", xytext=(6, 5),
                             fontsize=8.5)
            if sel_short in names:
                i_sel = names.index(sel_short)
                ax_.scatter([Tcs[i_sel]], [yvals[i_sel]], s=160, color=C_CRIT, zorder=4,
                            label=f"Selected: {sel_short}")
            else:
                ax_.scatter([Tc], [Pc / 1e5 if ylab.startswith("Critical pressure")
                                   else Vc * 1e3],
                            s=160, marker="*", color=C_USER, zorder=4,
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

# ==================================================================
# Section 6: Piston and cylinder experiment
# ==================================================================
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

# ==================================================================
# Section 7: Particle-level gas box
# ==================================================================
with st.expander("7. Particle-level gas box (molecular picture)"):
    st.markdown(
        "Two effects produce van der Waals behaviour. At **short range** molecules repel each "
        "other strongly, so they cannot overlap. This is the source of the excluded volume b. "
        "At **longer range** they attract weakly, which lowers the pressure. This is the source "
        "of the a term. The curve below shows a simple model of this interaction (a "
        "Lennard-Jones potential, drawn only to illustrate the shape)."
    )
    r_rel = np.linspace(0.9, 2.5, 400)
    U = 4.0 * (r_rel**-12 - r_rel**-6)
    U = np.clip(U, -1.5, 2.0)

    with st.container(border=True):
        fig, (axu, axb) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=120)
        style_ax(axu, "Separation r / σ", "Potential energy U / ε",
                 "Molecular interaction (qualitative)")
        axu.axvspan(0.9, 1.122, color="#FCA5A5", alpha=0.35,
                    label="Repulsion (short range)")
        axu.axvspan(1.122, 2.5, color="#BFDBFE", alpha=0.35,
                    label="Attraction (longer range)")
        axu.plot(r_rel, U, color=C_HEAD, lw=2.6)
        axu.axhline(0, color="gray", lw=1)
        axu.set_ylim(-1.2, 1.5)
        axu.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                   loc="upper right")

        rng = np.random.default_rng(7)
        N_show = 40
        S = 3.0 * np.sqrt(Vr)                  # box side grows with the reduced volume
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
               "repulsion more often. The sketch is random for illustration only; "
               "molecules here do not move.")

# ==================================================================
# Section 8: Joule–Thomson effect
# ==================================================================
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
        "Below it μ_JT is positive, so the gas cools. This simple model uses the ideal "
        "heat capacity C_p,m = 5R/2 and assumes ΔP is small. Real gases differ in detail."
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
        dT_10 = mu_300 * 10.0
        jt_rows.append((nm.split(" (")[0],
                        [f"{ti_g:.1f}", f"{mu_300:.4f}", f"{dT_10:+.3f}"],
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
                               "ΔT for 10 bar drop (K)"],
                              jt_rows), unsafe_allow_html=True)
    st.caption("Positive ΔT means the gas cools. Values use the linear approximation and "
               "C_p,m = 5R/2, so they show the trend rather than exact temperatures.")

# ------------------------------------------------------------------
# Equations, collapsed by default
# ------------------------------------------------------------------
st.divider()
with st.expander("Show the equations (optional)"):
    st.markdown("**1. Van der Waals equation**")
    st.latex(r"\left(P + \frac{a n^2}{V^2}\right)(V - n b) = n R T")
    st.markdown("**2. Critical constants**")
    st.latex(r"T_c = \frac{8a}{27Rb}, \qquad P_c = \frac{a}{27b^2}, \qquad V_c = 3b, \qquad Z_c = \frac{3}{8}")
    st.markdown("**3. Reduced form (critical point at (1, 1, 1))**")
    st.latex(r"P_r = \frac{P}{P_c}, \quad V_r = \frac{V}{V_c}, \quad T_r = \frac{T}{T_c}")
    st.latex(r"P_r = \frac{8T_r}{3V_r - 1} - \frac{3}{V_r^2}")
    st.markdown("**4. Spinodal (where dP/dV = 0)**")
    st.latex(r"T_r = \frac{(3V_r - 1)^2}{4V_r^3}, \qquad P_r = \frac{3V_r - 2}{V_r^3}")
    st.markdown("**5. Maxwell equal-area rule**")
    st.latex(r"\int_{V_l}^{V_g} P\,dV = P_{sat}\,(V_g - V_l)")
    st.markdown("**6. Compressibility factor**")
    st.latex(r"Z = \frac{PV}{RT} = Z_c\,\frac{P_r V_r}{T_r}")
    st.markdown("**7. Joule–Thomson coefficient and inversion temperature**")
    st.latex(r"\mu_{JT} \approx \frac{1}{C_{p,m}}\left(\frac{2a}{RT} - b\right), \qquad T_{inv} = \frac{2a}{Rb}")
    st.markdown("**8. Symbols**")
    st.markdown(
        "| Symbol | Meaning | Unit |\n"
        "|---|---|---|\n"
        "| $P$, $V$, $T$ | pressure, molar volume, temperature | Pa, m³/mol, K |\n"
        "| $a$, $b$ | attraction and excluded-volume constants | Pa·m⁶/mol², m³/mol |\n"
        "| $R$ | gas constant | 8.314 J/(mol·K) |\n"
        "| $P_r$, $V_r$, $T_r$ | reduced pressure, volume, temperature | dimensionless |\n"
        "| $Z$ | compressibility factor | dimensionless |\n"
        "| $\\mu_{JT}$ | Joule–Thomson coefficient | K/Pa |\n"
    )
