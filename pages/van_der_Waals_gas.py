import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Van der Waals gas", layout="wide")

C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"
C_VDW = "#2563EB"
C_IDEAL = "#64748B"
C_CRIT = "#DC2626"
R_GAS = 8.314  # J/(mol·K)

# Gas presets: a in Pa·m⁶/mol², b in m³/mol (standard literature values)
GASES = {
    "Custom (use the boxes)": None,
    "Carbon dioxide (CO₂)": (0.3640, 4.267e-5),
    "Nitrogen (N₂)": (0.1370, 3.870e-5),
    "Oxygen (O₂)": (0.1378, 3.183e-5),
    "Hydrogen (H₂)": (0.0247, 2.661e-5),
    "Helium (He)": (0.00346, 2.370e-5),
    "Argon (Ar)": (0.1355, 3.201e-5),
    "Water vapour (H₂O)": (0.5536, 3.049e-5),
    "Ammonia (NH₃)": (0.4225, 3.707e-5),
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
# Physics
# ------------------------------------------------------------------
def p_ideal(V, n, T):
    return n * R_GAS * T / V


def p_vdw(V, n, T, a, b):
    """Van der Waals pressure, P = nRT/(V - nb) - a n^2 / V^2 (SI units)."""
    return n * R_GAS * T / (V - n * b) - a * n**2 / V**2


def critical_point(a, b):
    """Critical constants of the van der Waals gas (for one mole)."""
    Vc = 3 * b
    Tc = 8 * a / (27 * R_GAS * b)
    Pc = a / (27 * b**2)
    return Vc, Tc, Pc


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
    """When a gas preset is chosen, copy its a and b into the boxes and sliders."""
    vals = GASES[st.session_state[key]]
    if vals is None:
        return
    a_val, b_val = vals
    st.session_state["vdw_a_num"] = a_val * 1e3
    st.session_state["vdw_a_sl"] = a_val * 1e3
    st.session_state["vdw_b_num"] = b_val * 1e5
    st.session_state["vdw_b_sl"] = b_val * 1e5


# ------------------------------------------------------------------
# Page header
# ------------------------------------------------------------------
st.title("Van der Waals gas")
st.caption("Real-gas isotherms from the van der Waals equation, compared with the "
           "ideal gas law. Pick a gas or enter constants, then set the plot options "
           "and press Simulate.")

# ------------------------------------------------------------------
# Inputs. Gas, state and constants update straight away (outside the form).
# ------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**Gas**")
    st.selectbox("Gas preset (fills a and b)", list(GASES), key="vdw_gas",
                 on_change=apply_gas, args=("vdw_gas",))

with st.container(border=True):
    st.markdown("**State of the gas**")
    g1, g2 = st.columns(2)
    with g1:
        n_mol = synced_input("Amount n (mol)", "vdw_n", 0.10, 10.0, 1.00, 0.01, "%.2f")
    with g2:
        T_K = synced_input("Temperature T (K)", "vdw_T", 100.0, 1000.0, 300.0, 1.0, "%.0f")

with st.container(border=True):
    st.markdown("**Van der Waals constants**")
    st.caption("a = attraction between molecules (Pa·m⁶/mol²). "
               "b = excluded volume per mole (m³/mol).")
    c1, c2 = st.columns(2)
    with c1:
        a_pa = synced_input("a (×10⁻³ Pa·m⁶/mol²)", "vdw_a", 0.0, 1000.0, 364.0, 0.01, "%.2f")
    with c2:
        b_1e5 = synced_input("b (×10⁻⁵ m³/mol)", "vdw_b", 0.0, 500.0, 42.7, 0.01, "%.2f")

# ------------------------------------------------------------------
# Plot range and display options: inside the form, with the Simulate button
# ------------------------------------------------------------------
with st.form("vdw_form"):
    with st.container(border=True):
        st.markdown("**Plot range and display**")
        p1, p2 = st.columns(2)
        V_min_L = p1.number_input("Smallest volume V (L)", min_value=0.01, max_value=10.0,
                                  value=0.05, step=0.01, key="vdw_vmin")
        V_max_L = p2.number_input("Largest volume V (L)", min_value=0.1, max_value=100.0,
                                  value=5.00, step=0.01, key="vdw_vmax")
        sh1, sh2, sh3 = st.columns(3)
        show_ideal = sh1.checkbox("Ideal gas for comparison", value=True, key="vdw_ideal")
        show_crit = sh2.checkbox("Mark the critical point", value=True, key="vdw_crit")
        show_coex = sh3.checkbox("Shade the unstable region", value=False, key="vdw_coex")

    st.form_submit_button("▶ Simulate", type="primary", use_container_width=True)

# Convert to SI units
a = a_pa * 1e-3          # Pa·m⁶/mol²
b = b_1e5 * 1e-5         # m³/mol
V_min = V_min_L * 1e-3   # m³
V_max = V_max_L * 1e-3   # m³

if V_max <= V_min:
    st.error("The largest volume must be bigger than the smallest volume.")
    st.stop()
if n_mol * b >= V_min:
    st.warning("The smallest volume is at or below the excluded volume n·b, so part "
               "of the plot is not physical. Increase the smallest volume.")

Vc, Tc, Pc = critical_point(a, b)
st.caption(f"Last run: n = {n_mol:.2f} mol, T = {T_K:.0f} K, a = {a_pa:.2f}×10⁻³ Pa·m⁶/mol², "
           f"b = {b_1e5:.2f}×10⁻⁵ m³/mol.")

# ------------------------------------------------------------------
# Summary cards
# ------------------------------------------------------------------
st.divider()
st.subheader("Summary")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Critical temperature Tc (K)", f"{Tc:.1f}")
k2.metric("Critical pressure Pc (bar)", f"{Pc / 1e5:.1f}")
k3.metric("Critical molar volume (L/mol)", f"{Vc * 1e3:.3f}")
if T_K > Tc:
    state_txt = "Supercritical"
elif T_K < Tc:
    state_txt = "Below Tc"
else:
    state_txt = "At Tc"
k4.metric("State", state_txt)

# ------------------------------------------------------------------
# P–V diagram
# ------------------------------------------------------------------
st.divider()
st.subheader("Pressure against volume")
V = np.linspace(V_min, V_max, 1200)
P_vdw = p_vdw(V, n_mol, T_K, a, b) / 1e5     # bar
P_id = p_ideal(V, n_mol, T_K) / 1e5           # bar
mask = P_vdw > 0

with st.container(border=True):
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)
    ax.set_facecolor(C_PANEL)
    ax.plot(V[mask] * 1e3, P_vdw[mask], color=C_VDW, lw=2.6,
            label=f"Van der Waals, T = {T_K:.0f} K")
    if show_ideal:
        ax.plot(V * 1e3, P_id, color=C_IDEAL, lw=2.0, ls="--",
                label=f"Ideal gas, T = {T_K:.0f} K")
    if show_crit and V_min <= Vc * n_mol <= V_max:
        ax.plot(Vc * n_mol * 1e3, Pc / 1e5, "o", color=C_CRIT, ms=9, zorder=5,
                label=f"Critical point ({Vc * n_mol * 1e3:.3f} L, {Pc / 1e5:.1f} bar)")
    if show_coex and T_K < Tc:
        dPdV = np.gradient(P_vdw, V)
        unstable = (dPdV > 0) & mask
        if unstable.any():
            ax.fill_between(V[unstable] * 1e3, 0, P_vdw[unstable],
                            color="#FCA5A5", alpha=0.35,
                            label="Unstable region (approx.)")
    ax.set_xlabel("Volume V (L)", fontsize=11)
    ax.set_ylabel("Pressure P (bar)", fontsize=11)
    ax.set_title(f"P–V isotherm for n = {n_mol:.2f} mol",
                 fontsize=12, fontweight="bold", color=C_HEAD)
    ax.set_xlim(V_min * 1e3, V_max * 1e3)
    top = max(float(np.nanmax(P_vdw[mask])) if mask.any() else 1.0,
              float(P_id.max()) if show_ideal else 1.0, 1.0)
    ax.set_ylim(0, top * 1.15)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ------------------------------------------------------------------
# Results table
# ------------------------------------------------------------------
st.divider()
st.subheader("Results")
V_ideal_1atm = (n_mol * R_GAS * T_K) / 101325.0
rows = [
    ("Critical temperature Tc (K)", [f"{Tc:.2f}"], True),
    ("Critical pressure Pc (bar)", [f"{Pc / 1e5:.2f}"], True),
    ("Critical molar volume Vc (L/mol)", [f"{Vc * 1e3:.4f}"], True),
    ("Reduced temperature T/Tc", [f"{T_K / Tc:.3f}"], False),
    ("Ideal-gas volume at 1 atm (L)", [f"{V_ideal_1atm * 1e3:.3f}"], False),
    ("Excluded volume n·b (L)", [f"{n_mol * b * 1e3:.4f}"], False),
]
st.markdown(results_table(["Quantity", "Value"], rows), unsafe_allow_html=True)
st.caption("Critical values depend only on a and b, not on n.")

# ------------------------------------------------------------------
# Graphs between quantities, collapsed by default
# ------------------------------------------------------------------
st.divider()
with st.expander("Graphs between quantities (optional)"):
    st.caption("Each graph shows how one quantity changes with another, for the same gas.")

    # 1. P against 1/V: the ideal gas is a straight line through the origin
    V_grid = np.linspace(V_min, V_max, 800)
    x_inv = (n_mol / V_grid) * 1e-3                 # 1/(molar volume), in mol/L
    Pv_grid = p_vdw(V_grid, n_mol, T_K, a, b) / 1e5
    Pi_grid = p_ideal(V_grid, n_mol, T_K) / 1e5
    fig1, ax1 = plt.subplots(figsize=(8, 4.4), dpi=120)
    ax1.set_facecolor(C_PANEL)
    ax1.plot(x_inv, Pv_grid, color=C_VDW, lw=2.4, label="Van der Waals")
    ax1.plot(x_inv, Pi_grid, color=C_IDEAL, lw=1.8, ls="--", label="Ideal gas")
    ax1.set_xlabel("1 / molar volume (mol/L)", fontsize=10)
    ax1.set_ylabel("Pressure P (bar)", fontsize=10)
    ax1.set_title("P against 1/V", fontsize=11, fontweight="bold", color=C_HEAD)
    ax1.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig1.tight_layout()
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    # 2. Compressibility factor Z = PV / nRT against pressure
    P_range = np.linspace(0.5e5, 100e5, 400)        # 0.5 to 100 bar
    V_of_P = []
    for Pv in P_range:
        coeffs = [Pv, -(Pv * n_mol * b + n_mol * R_GAS * T_K), a * n_mol**2, -a * n_mol**3 * b]
        roots = np.roots(coeffs)
        real = roots[np.abs(roots.imag) < 1e-9].real
        real = real[real > n_mol * b]
        V_of_P.append(real.max() if real.size else np.nan)   # largest root = gas-like
    V_of_P = np.array(V_of_P)
    Z = P_range * V_of_P / (n_mol * R_GAS * T_K)
    fig2, ax2 = plt.subplots(figsize=(8, 4.4), dpi=120)
    ax2.set_facecolor(C_PANEL)
    ax2.plot(P_range / 1e5, Z, color=C_VDW, lw=2.4, label="Van der Waals")
    ax2.axhline(1.0, color=C_IDEAL, lw=1.6, ls="--", label="Ideal gas (Z = 1)")
    ax2.set_xlabel("Pressure P (bar)", fontsize=10)
    ax2.set_ylabel("Compressibility Z = PV/(nRT)", fontsize=10)
    ax2.set_title("Compressibility factor against pressure", fontsize=11,
                  fontweight="bold", color=C_HEAD)
    ax2.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    ax2.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

    # 3. Pressure against temperature at constant volume
    T_grid = np.linspace(100.0, 1000.0, 400)
    V_fixed = (V_min + V_max) / 2.0
    Pt_vdw = p_vdw(V_fixed, n_mol, T_grid, a, b) / 1e5
    Pt_id = p_ideal(V_fixed, n_mol, T_grid) / 1e5
    fig3, ax3 = plt.subplots(figsize=(8, 4.4), dpi=120)
    ax3.set_facecolor(C_PANEL)
    ax3.plot(T_grid, Pt_vdw, color=C_VDW, lw=2.4, label="Van der Waals")
    ax3.plot(T_grid, Pt_id, color=C_IDEAL, lw=1.8, ls="--", label="Ideal gas")
    ax3.axvline(Tc, color=C_CRIT, lw=1.2, ls=":", label=f"Tc = {Tc:.1f} K")
    ax3.set_xlabel("Temperature T (K)", fontsize=10)
    ax3.set_ylabel("Pressure P (bar)", fontsize=10)
    ax3.set_title(f"P against T at constant V = {V_fixed * 1e3:.2f} L",
                  fontsize=11, fontweight="bold", color=C_HEAD)
    ax3.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax3.spines[side].set_visible(False)
    ax3.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig3.tight_layout()
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)

# ------------------------------------------------------------------
# Equations, collapsed by default
# ------------------------------------------------------------------
st.divider()
with st.expander("Show the equations (optional)"):
    st.markdown("**1. Van der Waals equation**")
    st.latex(r"\left(P + \frac{a n^2}{V^2}\right)(V - n b) = n R T")
    st.markdown("Solved for pressure, which is the form used in the plot:")
    st.latex(r"P = \frac{n R T}{V - n b} - \frac{a n^2}{V^2}")
    st.markdown("**2. Ideal gas law (for comparison)**")
    st.latex(r"P = \frac{n R T}{V}")
    st.markdown("**3. Critical constants**")
    st.latex(r"V_c = 3 n b, \qquad T_c = \frac{8a}{27 R b}, \qquad P_c = \frac{a}{27 b^2}")
    st.markdown("**4. Compressibility factor**")
    st.latex(r"Z = \frac{PV}{nRT}")
    st.markdown("**5. Symbols**")
    st.markdown(
        "| Symbol | Meaning | Unit |\n"
        "|---|---|---|\n"
        "| $P$ | pressure | Pa (plot in bar) |\n"
        "| $V$ | volume | m³ (plot in L) |\n"
        "| $n$ | amount of gas | mol |\n"
        "| $T$ | temperature | K |\n"
        "| $R$ | gas constant, 8.314 | J/(mol·K) |\n"
        "| $a$ | attraction between molecules | Pa·m⁶/mol² |\n"
        "| $b$ | excluded volume per mole | m³/mol |\n"
    )
    st.markdown(
        "The $a n^2/V^2$ term corrects for attraction between molecules, and the $n b$ term "
        "corrects for the volume the molecules themselves occupy. The model is accurate "
        "for real gases away from the liquid region."
    )
