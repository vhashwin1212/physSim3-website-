import math
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Van der Waals gas", layout="wide")

R_GAS = 8.314  # J/(mol·K)
C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"
C_CRIT = "#DC2626"
C_DOME = "#0F766E"
C_USER = "#111827"
ISO_COLORS = plt.cm.viridis(np.linspace(0.05, 0.95, 8))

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


# ------------------------------------------------------------------
# Physics: reduced van der Waals equation
#   Pr = P/Pc, Vr = V/Vc, Tr = T/Tc
#   (Pr + 3/Vr^2)(3Vr - 1) = 8 Tr   ->   Pr = 8Tr/(3Vr - 1) - 3/Vr^2
#   Critical point (1, 1, 1); critical compressibility Zc = 3/8.
# ------------------------------------------------------------------
def pr_iso(Vr, Tr):
    """Reduced pressure on the isotherm Tr at reduced volume Vr."""
    return 8.0 * Tr / (3.0 * Vr - 1.0) - 3.0 / Vr**2


def cubic_roots_real(Pr, Tr):
    """Real roots (sorted) of 3Pr Vr^3 - (Pr + 8Tr) Vr^2 + 9 Vr - 3 = 0."""
    r = np.roots([3.0 * Pr, -(Pr + 8.0 * Tr), 9.0, -3.0])
    keep = np.abs(r.imag) < 1e-6 * (1.0 + np.abs(r))
    return np.sort(r[keep].real)


def gas_root(Pr, Tr):
    """Largest real root (the gas-like volume). NaN if none exists."""
    rr = cubic_roots_real(Pr, Tr)
    return float(rr[-1]) if rr.size else float("nan")


@st.cache_data(show_spinner=False)
def psat_reduced(Tr):
    """Equal-area (Maxwell) saturation pressure at reduced temperature Tr < 1.
    Returns (Pr_sat, Vr_liquid, Vr_vapour), all NaN if Tr >= 1 or no solution."""
    nan3 = (float("nan"), float("nan"), float("nan"))
    if Tr >= 1.0:
        return nan3
    Va = np.linspace(1.0 / 3.0 + 1e-4, 1.0, 4000)
    Vb = np.linspace(1.0, 10.0, 8000)
    lo = float(pr_iso(Va, Tr).min())      # liquid spinodal pressure
    hi = float(pr_iso(Vb, Tr).max())      # vapour spinodal pressure

    def area(Pr):
        rr = cubic_roots_real(Pr, Tr)
        if rr.size < 3:
            return float("nan")
        Vl, Vg = rr[0], rr[-1]
        # Integral of Pr_iso dV from Vl to Vg, minus Pr*(Vg - Vl)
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


def p_ideal(V, n, T):
    return n * R_GAS * T / V


def synced_input(label, key, lo, hi, default, step, fmt):
    """A number box and a slider that always show the same value.
    Used outside any form, so the on_change callbacks are allowed."""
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
st.title("Van der Waals gas in reduced variables")
st.caption("Reduced variables Tr = T/Tc, Pr = P/Pc and Vr = V/Vc. Every van der Waals gas "
           "follows the same curves in these variables, and its critical point is at (1, 1, 1).")

# ------------------------------------------------------------------
# Inputs. Gas, state and constants update straight away (outside the form).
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

# ------------------------------------------------------------------
# Display choices, inside a form with the Simulate button
# ------------------------------------------------------------------
ISO_OPTIONS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]
with st.form("vdw_form"):
    with st.container(border=True):
        st.markdown("**What to show**")
        iso_sel = st.multiselect("Reduced isotherms to draw (Tr = T/Tc)", ISO_OPTIONS,
                                 default=[0.85, 0.9, 0.95, 1.0, 1.1, 1.2, 1.5],
                                 key="vdw_iso")
        o1, o2, o3 = st.columns(3)
        show_dome = o1.checkbox("Coexistence dome and spinodal", value=True, key="vdw_dome")
        show_map = o2.checkbox("Critical points of common gases", value=True, key="vdw_map")
        show_dim = o3.checkbox("Dimensional P–V for this gas", value=False, key="vdw_dim")
    st.form_submit_button("▶ Simulate", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Constants and critical properties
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
rho_c = (M_gas / 1000.0) / Vc if M_gas else None       # kg/m³ (van der Waals estimate)

# State point in reduced variables
Tr = T_K / Tc
P_Pa = P_bar * 1e5
Pr = P_Pa / Pc
Vr = gas_root(Pr, Tr)
if not np.isfinite(Vr):
    st.error("No real volume exists for this state. Try a different pressure.")
    st.stop()
V_m = Vr * Vc                          # m³/mol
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
# Summary: critical constants and the current state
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
# Graph 1: reduced isotherms with the coexistence dome and spinodal
# ------------------------------------------------------------------
st.divider()
st.subheader("Reduced P–V isotherms")
with st.container(border=True):
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=120)
    ax.set_facecolor(C_PANEL)

    Vr_grid = np.linspace(0.4, 3.0, 1000)
    for idx, Tr_i in enumerate(sorted(set(iso_sel))):
        Pr_i = pr_iso(Vr_grid, Tr_i)
        ok = (Pr_i > 0) & (Pr_i < 2.6)
        ax.plot(Vr_grid[ok], Pr_i[ok], color=ISO_COLORS[idx % len(ISO_COLORS)],
                lw=2.0, label=f"Tr = {Tr_i:g}")

    # Your state, drawn in bold
    ax.plot(Vr_grid[(pr_iso(Vr_grid, Tr) > 0) & (pr_iso(Vr_grid, Tr) < 2.6)],
            pr_iso(Vr_grid, Tr)[(pr_iso(Vr_grid, Tr) > 0) & (pr_iso(Vr_grid, Tr) < 2.6)],
            color=C_USER, lw=3.0, ls="-.", label=f"Your state, Tr = {Tr:.3f}")

    if show_dome:
        Tr_dome = np.linspace(0.6, 0.995, 60)
        dome = [psat_reduced(float(t)) for t in Tr_dome]
        Pr_s = np.array([d[0] for d in dome])
        Vl_s = np.array([d[1] for d in dome])
        Vg_s = np.array([d[2] for d in dome])
        okd = np.isfinite(Pr_s)
        if okd.any():
            ax.plot(Vl_s[okd], Pr_s[okd], color=C_DOME, lw=2.2,
                    label="Coexistence curve (liquid side)")
            ax.plot(Vg_s[okd], Pr_s[okd], color=C_DOME, lw=2.2,
                    label="Coexistence curve (vapour side)")

        V_sp = np.linspace(2.0 / 3.0 + 1e-3, 3.0, 800)
        P_sp = (3 * V_sp - 2) / V_sp**3          # spinodal: stability limit
        oks = (P_sp > 0) & (P_sp < 2.6)
        ax.plot(V_sp[oks], P_sp[oks], ls="--", color="#94A3B8", lw=1.8,
                label="Spinodal (stability limit)")

    ax.plot(1, 1, "o", color=C_CRIT, ms=11, zorder=6,
            label="Critical point (1, 1, 1)")
    if np.isfinite(Vr):
        ax.plot(Vr, Pr, "*", color=C_USER, ms=14, zorder=7, label="Your state")

    ax.set_xlim(0.4, 3.0)
    ax.set_ylim(0, 2.6)
    ax.set_xlabel("Reduced volume Vr = V/Vc", fontsize=11)
    ax.set_ylabel("Reduced pressure Pr = P/Pc", fontsize=11)
    ax.set_title("Isotherms in reduced variables (all gases collapse onto this)",
                 fontsize=12, fontweight="bold", color=C_HEAD)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
              loc="upper right")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ------------------------------------------------------------------
# Graph 2: vapour pressure curve in reduced variables
# ------------------------------------------------------------------
st.subheader("Vapour pressure curve (reduced)")
with st.container(border=True):
    Tr_vp = np.linspace(0.6, 0.995, 60)
    vp = [psat_reduced(float(t)) for t in Tr_vp]
    Pr_vp = np.array([d[0] for d in vp])
    okv = np.isfinite(Pr_vp)

    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
    ax.set_facecolor(C_PANEL)
    if okv.any():
        ax.plot(Tr_vp[okv], Pr_vp[okv], color=C_DOME, lw=2.4,
                label="Saturation pressure Pr_sat(Tr)")
    ax.plot(1, 1, "o", color=C_CRIT, ms=10, label="Critical point (1, 1)")
    if Tr < 1 and Psat_bar is not None:
        ax.plot(Tr, Psat_bar * 1e5 / Pc, "*", color=C_USER, ms=14,
                label=f"Your temperature: Psat = {Psat_bar:.2f} bar")
    ax.set_xlim(0.6, 1.02)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Reduced temperature Tr = T/Tc", fontsize=11)
    ax.set_ylabel("Reduced vapour pressure Pr_sat", fontsize=11)
    ax.set_title("Coexistence (vapour pressure) curve, equal-area construction",
                 fontsize=12, fontweight="bold", color=C_HEAD)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ------------------------------------------------------------------
# Graph 3: critical points of common gases
# ------------------------------------------------------------------
if show_map:
    st.subheader("Critical points of common gases")
    names, Tcs, Pcs, Vcs = [], [], [], []
    for nm, vals in GASES.items():
        if vals is None:
            continue
        a_g, b_g, _ = vals
        names.append(nm.split(" (")[0])
        Tcs.append(8 * a_g / (27 * R_GAS * b_g))
        Pcs.append(a_g / (27 * b_g**2) / 1e5)
        Vcs.append(3 * b_g * 1e3)
    Tcs, Pcs, Vcs = np.array(Tcs), np.array(Pcs), np.array(Vcs)

    sel_short = choice.split(" (")[0]
    with st.container(border=True):
        fig, (axT, axV) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=120)
        for ax in (axT, axV):
            ax.set_facecolor(C_PANEL)
            ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        axT.scatter(Tcs, Pcs, s=70, color="#2563EB", zorder=3)
        axV.scatter(Tcs, Vcs, s=70, color="#2563EB", zorder=3)
        for nm, tc_, pc_, vc_ in zip(names, Tcs, Pcs, Vcs):
            axT.annotate(nm, (tc_, pc_), textcoords="offset points", xytext=(6, 5),
                         fontsize=8.5)
            axV.annotate(nm, (tc_, vc_), textcoords="offset points", xytext=(6, 5),
                         fontsize=8.5)
        if sel_short in names:
            i_sel = names.index(sel_short)
            axT.scatter([Tcs[i_sel]], [Pcs[i_sel]], s=160, color=C_CRIT, zorder=4,
                        label=f"Selected: {sel_short}")
            axV.scatter([Tcs[i_sel]], [Vcs[i_sel]], s=160, color=C_CRIT, zorder=4,
                        label=f"Selected: {sel_short}")
        else:
            axT.scatter([Tc], [Pc / 1e5], s=160, marker="*", color=C_USER, zorder=4,
                        label="Your constants")
            axV.scatter([Tc], [Vc * 1e3], s=160, marker="*", color=C_USER, zorder=4,
                        label="Your constants")

        axT.set_xlabel("Critical temperature Tc (K)", fontsize=10)
        axT.set_ylabel("Critical pressure Pc (bar)", fontsize=10)
        axT.set_title("Pc against Tc", fontsize=11, fontweight="bold", color=C_HEAD)
        axV.set_xlabel("Critical temperature Tc (K)", fontsize=10)
        axV.set_ylabel("Critical molar volume Vc (L/mol)", fontsize=10)
        axV.set_title("Vc against Tc", fontsize=11, fontweight="bold", color=C_HEAD)
        axT.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        axV.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    st.caption("Each point is one gas's critical point. In reduced variables all of them "
               "map to (1, 1, 1).")

# ------------------------------------------------------------------
# Results table: critical constants and properties of the state
# ------------------------------------------------------------------
st.divider()
st.subheader("Properties")

def fmt_or_dash(v, nd=2):
    return f"{v:.{nd}f}" if v is not None and np.isfinite(v) else "—"

rows = [
    ("Critical temperature Tc (K)", [f"{Tc:.2f}"], True),
    ("Critical pressure Pc (bar)", [f"{Pc / 1e5:.2f}"], True),
    ("Critical molar volume Vc (L/mol)", [f"{Vc * 1e3:.4f}"], True),
    ("Critical compressibility Zc = PcVc/(RTc)", [f"{Zc:.3f}"], True),
    ("Critical density, estimate (kg/m³)", [fmt_or_dash(rho_c, 1)], False),
    ("Boyle temperature T_B = a/(Rb) (K)", [f"{T_boyle:.1f}"], False),
    ("Boyle temperature / Tc", [f"{T_boyle / Tc:.3f}"], False),
    ("Inversion temperature 2a/(Rb) (K)", [f"{T_inv:.1f}"], False),
    ("Inversion temperature / Tc", [f"{T_inv / Tc:.3f}"], False),
    ("Joule–Thomson effect at this T",
     ["Cooling on throttling" if T_K < T_inv else "Heating on throttling"], False),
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

# ------------------------------------------------------------------
# Graphs between reduced quantities, collapsed by default
# ------------------------------------------------------------------
st.divider()
with st.expander("Graphs between quantities (optional)"):
    # A. Compressibility chart Z against Pr for several Tr
    st.markdown("**Compressibility chart: Z against Pr**")
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=120)
    ax.set_facecolor(C_PANEL)
    Pr_z = np.linspace(0.05, 5.0, 300)
    for idx, Tr_i in enumerate([0.9, 1.0, 1.2, 1.5, 2.0]):
        Vz = np.array([gas_root(p, Tr_i) for p in Pr_z])
        Zz = 0.375 * Pr_z * Vz / Tr_i
        ax.plot(Pr_z, Zz, color=ISO_COLORS[idx * 2], lw=2.0, label=f"Tr = {Tr_i:g}")
    ax.axhline(1.0, color=C_IDEAL, ls="--", lw=1.4, label="Ideal gas (Z = 1)")
    ax.plot(1, 0.375, "o", color=C_CRIT, ms=9, label="Critical point (Z = 0.375)")
    ax.set_xlabel("Reduced pressure Pr", fontsize=10)
    ax.set_ylabel("Compressibility Z", fontsize=10)
    ax.set_ylim(0, 1.6)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # B. Reduced isochores: Pr against Tr at fixed Vr
    st.markdown("**Isochores: Pr against Tr at fixed Vr**")
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=120)
    ax.set_facecolor(C_PANEL)
    Tr_iso = np.linspace(0.3, 2.0, 300)
    for idx, Vr_i in enumerate([0.5, 0.75, 1.0, 1.5, 2.0]):
        Pr_iso = pr_iso(Vr_i, Tr_iso)
        ax.plot(Tr_iso, Pr_iso, color=ISO_COLORS[idx * 2], lw=2.0, label=f"Vr = {Vr_i:g}")
    ax.axvline(1.0, color=C_CRIT, ls=":", lw=1.4, label="Tr = 1")
    ax.axhline(1.0, color=C_CRIT, ls=":", lw=1.0)
    ax.set_xlabel("Reduced temperature Tr", fontsize=10)
    ax.set_ylabel("Reduced pressure Pr", fontsize=10)
    ax.set_ylim(-0.5, 3.0)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # C. Dimensional P–V for this gas, with the ideal-gas curve (optional)
    if show_dim:
        st.markdown("**Dimensional P–V for this gas, with the ideal-gas comparison**")
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=120)
        ax.set_facecolor(C_PANEL)
        Vr_d = np.linspace(0.4, 3.0, 800)
        Vm_L = Vr_d * Vc * 1e3
        P_vdw_bar = Pc * pr_iso(Vr_d, Tr) / 1e5
        P_id_bar = R_GAS * T_K / (Vr_d * Vc) / 1e5
        ok = (P_vdw_bar > 0) & (P_vdw_bar < 3 * P_bar + 10)
        ax.plot(Vm_L[ok], P_vdw_bar[ok], color="#2563EB", lw=2.4, label="Van der Waals")
        ax.plot(Vm_L, np.minimum(P_id_bar, 3 * P_bar + 10), color=C_IDEAL, lw=1.8,
                ls="--", label="Ideal gas")
        ax.set_xlabel("Molar volume V (L/mol)", fontsize=10)
        ax.set_ylabel("Pressure P (bar)", fontsize=10)
        ax.set_ylim(0, 3 * P_bar + 10)
        ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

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
    st.latex(r"\left(P_r + \frac{3}{V_r^2}\right)(3V_r - 1) = 8T_r \quad \Longleftrightarrow \quad P_r = \frac{8T_r}{3V_r - 1} - \frac{3}{V_r^2}")
    st.markdown("**4. Spinodal (stability limit, where dP/dV = 0)**")
    st.latex(r"T_r = \frac{(3V_r - 1)^2}{4V_r^3}, \qquad P_r = \frac{3V_r - 2}{V_r^3}")
    st.markdown("**5. Coexistence (Maxwell equal-area rule)**")
    st.latex(r"\int_{V_l}^{V_g} P\,dV = P_{sat}\,(V_g - V_l)")
    st.markdown("The saturation pressure is found numerically by bisection, using the "
                "analytic integral of the reduced isotherm.")
    st.markdown("**6. Compressibility factor**")
    st.latex(r"Z = \frac{PV}{RT} = Z_c\,\frac{P_r V_r}{T_r}, \qquad Z_c = \frac{3}{8}")
    st.markdown("**7. Boyle and inversion temperatures**")
    st.latex(r"T_B = \frac{a}{Rb} = \frac{27}{8}T_c, \qquad T_{inv} = \frac{2a}{Rb} = \frac{27}{4}T_c")
    st.markdown("Above the inversion temperature a gas heats up when throttled, and below it "
                "the gas cools (Joule–Thomson effect).")
    st.markdown("**8. Symbols**")
    st.markdown(
        "| Symbol | Meaning | Unit |\n"
        "|---|---|---|\n"
        "| $P$, $V$, $T$ | pressure, molar volume, temperature | Pa, m³/mol, K |\n"
        "| $a$, $b$ | attraction and excluded-volume constants | Pa·m⁶/mol², m³/mol |\n"
        "| $R$ | gas constant | 8.314 J/(mol·K) |\n"
        "| $P_r$, $V_r$, $T_r$ | reduced pressure, volume, temperature | dimensionless |\n"
        "| $Z$ | compressibility factor | dimensionless |\n"
    )
