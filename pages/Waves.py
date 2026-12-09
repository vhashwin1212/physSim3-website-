"""Waves: transverse waves on a string and longitudinal sound waves, with standing modes, beats, power and a probe point."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from lib.ui import (
    apply_css, check_mark, fmt, get_palette, off_msg, page_header, render_footer,
    results_table, section, show, style_ax, style_legend, synced_input, theme_toggle, trap,
)

st.set_page_config(page_title="Waves — PhysSim", layout="wide")

TRANS = "Transverse (string)"
LONG = "Longitudinal (medium / sound)"
BC_CC = "Closed–closed"
BC_CO = "Closed–open"
DIR_R = "Right (+x)"
DIR_L = "Left (−x)"
TYPE_LABEL = {"T": TRANS, "L": LONG}

HELP_T = "Tension T (N) in the string. Transverse wave speed v = √(T/μ) rises with √T."
HELP_MU = "Linear density μ (kg/m) of the string. Heavier strings carry slower waves."
HELP_B = ("Bulk modulus B (kPa): how hard the medium resists compression. "
          "Air ≈ 142 kPa, water ≈ 2.2 × 10⁶ kPa.")
HELP_RHO = "Density ρ (kg/m³) of the medium. Longitudinal speed v = √(B/ρ). Air ≈ 1.2, water ≈ 1000."
HELP_S = ("Tube cross-section area S (m²). Power equals intensity times S, "
          "so the area converts intensity (W/m²) into power (W).")
HELP_L = "Length L (m) between the two ends. It sets the standing-wave frequencies."
HELP_A = ("Amplitude A (m): the largest displacement. Power scales with A². "
          "Sound amplitudes are tiny, often about 10⁻⁶ m.")
HELP_F = "Frequency f (Hz) of the travelling wave. Its wavelength is λ = v/f."
HELP_PHI = "Initial phase φ (°) of the first wave at x = 0, t = 0."
HELP_DPHI = ("Phase difference between the two waves in the superposition. "
             "0° = in step (reinforce), 180° = out of step (cancel).")
HELP_F2 = ("Second frequency f₂ (Hz). Two close frequencies make beats at |f₁ − f₂|, "
           "and the beat packet moves at the group velocity.")
HELP_N = ("Mode number n. Closed–closed: n antinodes. Closed–open: n antinodes, the last one at the open end.")
HELP_BC = ("Boundary condition for standing modes. Applies to longitudinal waves only: "
           "a string is always fixed at both ends.")
HELP_TF = "Snapshot time as a fraction of one period: 0 = start, 0.25 = a quarter period later."
HELP_X = "Probe position x (m). A vertical marker shows it on every plot, and the probe table reports the local values."

C_WAVE = "#2563EB"
C_SECOND = "#EA580C"
C_NODE = "#DC2626"
C_AN = "#16A34A"
C_PROBE = "#7C3AED"
C_BLUE = "#2563EB"
MODE_COLORS = ["#2563EB", "#EA580C", "#16A34A", "#9333EA", "#0891B2", "#DB2777"]

PRESETS = {
    "Custom (use the boxes)": None,
    "Guitar A string, 110 Hz": dict(
        type="T", T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=1, bc=BC_CC,
        dphi=90.0, f2=None, direction=DIR_R,
        desc="A 65 cm steel string. Its fundamental v/2L is about 110 Hz, with v ≈ 143 m/s."),
    "Heavy rope, low tension": dict(
        type="T", T=10.0, mu=0.5, L=3.0, A=0.1, f=1.0, n=1, bc=BC_CC,
        dphi=90.0, f2=None, direction=DIR_L,
        desc="A heavy rope (0.5 kg/m) under 10 N. The speed is only about 4.5 m/s, so you can follow the pulse."),
    "Constructive, Δφ = 0°": dict(
        type="T", T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=2, bc=BC_CC,
        dphi=0.0, f2=None, direction=DIR_R,
        desc="Two identical waves in step. Their amplitudes add, so the sum reaches 2A."),
    "Destructive, Δφ = 180°": dict(
        type="T", T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=2, bc=BC_CC,
        dphi=180.0, f2=None, direction=DIR_R,
        desc="Two identical waves half a cycle apart. They cancel, so the sum is zero everywhere."),
    "Beats: 110 Hz with 112 Hz": dict(
        type="T", T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=1, bc=BC_CC,
        dphi=0.0, f2=112.0, direction=DIR_R,
        desc="Two close frequencies. The sum swells and fades at the beat frequency of 2 Hz."),
    "Sound in air, 440 Hz pipe (closed–open)": dict(
        type="L", B=141.8, rho=1.204, S=0.01, L=0.195, A=1e-6, f=440.0, n=1, bc=BC_CO,
        dphi=90.0, f2=None, direction=DIR_R,
        desc="Air at 20 °C in a 19.5 cm pipe, closed at one end. The fundamental v/4L is about 440 Hz."),
    "Sound in water, 500 Hz (closed–closed)": dict(
        type="L", B=2200000.0, rho=1000.0, S=0.01, L=1.5, A=1e-6, f=500.0, n=1, bc=BC_CC,
        dphi=90.0, f2=None, direction=DIR_R,
        desc="Sound in water (v ≈ 1480 m/s) in a 1.5 m column with both ends closed."),
}

top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="waves_theme_toggle")

p = get_palette()
apply_css()
plt.rcParams.update({
    "font.size": 11.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "figure.facecolor": p["bg"],
    "axes.facecolor": p["surface"],
    "text.color": p["text"],
    "axes.labelcolor": p["muted"],
    "xtick.color": p["muted"],
    "ytick.color": p["muted"],
})


# ----------------------------------------------------------------
# Physics, written once for both wave types.
#   u     = displacement (y for a string, ξ for sound)
#   K     = restoring modulus: tension T (N) or bulk modulus B (Pa)
#   S     = area (1 for a string)
#   lin   = mass per unit length: μ (string) or ρS (tube)
# Transverse: u = A sin θ.   Longitudinal: u = A cos θ.
# ----------------------------------------------------------------
def gfun(th, is_long):
    """Shape function: sin for a transverse wave, cos for a longitudinal wave."""
    return np.cos(th) if is_long else np.sin(th)


def gprime(th, is_long):
    return -np.sin(th) if is_long else np.cos(th)


def trav_fields(x, t, A, k, w, phi, d, is_long):
    """Displacement u, particle velocity u_t and spatial derivative u_x of one travelling wave."""
    th = k * x - d * w * t + phi
    u = A * gfun(th, is_long)
    ut = -d * w * A * gprime(th, is_long)
    ux = k * A * gprime(th, is_long)
    return u, ut, ux


def sec_field(ux, K, is_long):
    """Secondary field: slope ∂y/∂x for a string, or pressure ΔP = −B ∂ξ/∂x for sound."""
    return -K * ux if is_long else ux


def stand_fields(x, t, A, kn, wn):
    """Standing mode u = 2A sin(k_n x) cos(ω_n t), with its derivatives."""
    u = 2.0 * A * np.sin(kn * x) * np.cos(wn * t)
    ut = -2.0 * A * wn * np.sin(kn * x) * np.sin(wn * t)
    ux = 2.0 * A * kn * np.cos(kn * x) * np.cos(wn * t)
    return u, ut, ux


def energy_standing(x, t, A, kn, wn, lin, Kt):
    """Kinetic and potential energy of the standing mode at time t."""
    _, ut, ux = stand_fields(x, t, A, kn, wn)
    return 0.5 * lin * trap(ut**2, x), 0.5 * Kt * trap(ux**2, x)


def cumulative(y, t):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])


def nodes_antinodes(kn, L):
    """Displacement nodes and antinodes of sin(k_n x) on 0 ≤ x ≤ L."""
    half = np.pi / kn
    nodes = np.arange(0.0, L + 1e-9, half)
    nodes = nodes[nodes <= L + 1e-9]
    antis = (np.arange(0, 500) + 0.5) * half
    antis = antis[antis <= L + 1e-9]
    return nodes, antis


# ----------------------------------------------------------------
# Preset callback: writes both halves of each synced pair and the
# radio/checkbox keys. Runs before the widgets are created.
# ----------------------------------------------------------------
def apply_preset():
    pr = PRESETS.get(st.session_state["w_preset"])
    if pr is None:
        return
    for ui_key, data_key in [("w_T", "T"), ("w_mu", "mu"), ("w_B", "B"), ("w_rho", "rho"),
                             ("w_S", "S"), ("w_L", "L"), ("w_A", "A"), ("w_f", "f"),
                             ("w_n", "n"), ("w_dphi", "dphi")]:
        if data_key in pr:
            st.session_state[f"{ui_key}_num"] = float(pr[data_key])
            st.session_state[f"{ui_key}_sl"] = float(pr[data_key])
    st.session_state["w_type"] = TYPE_LABEL[pr["type"]]
    st.session_state["w_dir"] = pr["direction"]
    st.session_state["w_bc"] = pr["bc"]
    st.session_state["w_f2_on"] = pr["f2"] is not None
    if pr["f2"] is not None:
        st.session_state["w_f2_num"] = float(pr["f2"])
        st.session_state["w_f2_sl"] = float(pr["f2"])


# ----------------------------------------------------------------
# Page header
# ----------------------------------------------------------------
with top_l:
    page_header(
        "Waves: String and Sound",
        "Transverse waves on a string and longitudinal sound waves: travelling and standing modes, "
        "beats, power transfer, and a probe point.",
        topic="Waves",
        difficulty="Intermediate",
    )
st.caption("Units: T in N · μ in kg/m · B in kPa · ρ in kg/m³ · S in m² · L, λ, A, u in m · "
           "f in Hz · time in s · v in m/s · power in W · intensity in W/m² · pressure in Pa.")

# ----------------------------------------------------------------
# INPUTS (left) and the live wave that they describe (right)
# ----------------------------------------------------------------
in_col, pv_col = st.columns([3, 2], gap="large")
with pv_col:
    st.markdown("**The wave your inputs describe**")
    preview_slot = st.container()

with in_col:
    with section("Preset wave", "Input",
                 "Pick a worked example to fill every box below, or keep Custom.", expanded=True):
        st.selectbox("Preset wave", list(PRESETS), key="w_preset", on_change=apply_preset,
                     help="Fills every input with a worked example. Choose Custom to type your own values.")
        _pr = PRESETS.get(st.session_state.get("w_preset"))
        st.caption(_pr["desc"] if _pr else "Custom: the boxes below are used as typed.")

    with section("Wave type and medium", "Input",
                 "A transverse wave on a string is set by tension and linear density. A longitudinal "
                 "sound wave is set by bulk modulus and density.", expanded=True):
        wave_type = st.radio("Wave type", [TRANS, LONG], horizontal=True, key="w_type",
                             help="Transverse: particles move across the wave. Longitudinal: particles "
                                  "move along it, as in sound.")
        is_long = wave_type == LONG
        if not is_long:
            T_ten = synced_input("Tension T (N)", "w_T", 1.0, 200.0, 40.0, 0.5, "%.1f", HELP_T)
            mu = synced_input("Linear density μ (kg/m)", "w_mu", 0.0001, 2.0, 0.010, 0.0001,
                              "%.4f", HELP_MU)
            B_kpa, rho, S_area = 0.0, 1.0, 1.0
        else:
            B_kpa = synced_input("Bulk modulus B (kPa)", "w_B", 10.0, 3000000.0, 141.8, 1.0,
                                 "%.1f", HELP_B)
            rho = synced_input("Density ρ (kg/m³)", "w_rho", 0.1, 2000.0, 1.204, 0.001, "%.3f",
                               HELP_RHO)
            S_area = synced_input("Tube area S (m²)", "w_S", 0.0001, 1.0, 0.01, 0.0001, "%.4f",
                                  HELP_S)
            T_ten, mu = 0.0, 1.0
        L = synced_input("Length L (m)", "w_L", 0.1, 5.0, 1.0, 0.05, "%.2f", HELP_L)

    with section("Wave and mode", "Input",
                 "Amplitude, travelling frequency, initial phase, direction, and the snapshot time.",
                 expanded=True):
        A = synced_input("Amplitude A (m)", "w_A", 0.000001, 0.1, 0.020, 0.000001, "%.6f", HELP_A)
        f_trav = synced_input("Travelling frequency f₁ (Hz)", "w_f", 1.0, 500.0, 50.0, 1.0,
                              "%.1f", HELP_F)
        phi_deg = synced_input("Initial phase φ (°)", "w_phi", 0.0, 360.0, 0.0, 1.0, "%.0f", HELP_PHI)
        snap = synced_input("Snapshot time (fraction of one period)", "w_tf", 0.0, 1.0, 0.25, 0.01,
                            "%.2f", HELP_TF)
        direction = st.radio("Travelling direction", [DIR_R, DIR_L], horizontal=True, key="w_dir")

    with section("Superposition, beats and probe", "Input",
                 "Phase difference for the superposition, an optional second frequency for beats, "
                 "and the probe position.", expanded=True):
        dphi_deg = synced_input("Phase difference Δφ (°)", "w_dphi", 0.0, 360.0, 90.0, 1.0, "%.0f",
                                HELP_DPHI)
        f2_on = st.checkbox("Add a second frequency f₂ (beats)", key="w_f2_on",
                            help="Superposes a second wave of different frequency. The sum shows beats.")
        if f2_on:
            f2 = synced_input("Second frequency f₂ (Hz)", "w_f2", 1.0, 500.0, 112.0, 1.0, "%.1f",
                              HELP_F2)
        else:
            f2 = f_trav
        x_in = synced_input("Probe position x (m)", "w_x", 0.0, 5.0, 0.25, 0.01, "%.2f", HELP_X)

    with section("Standing modes", "Input",
                 "Mode number n and the boundary condition that sets the standing-wave frequencies.",
                 expanded=True):
        n_mode = int(synced_input("Standing mode n", "w_n", 1, 10, 2, 1, "%.0f", HELP_N))
        bc = st.radio("Boundary condition", [BC_CC, BC_CO], horizontal=True, key="w_bc",
                      disabled=not is_long, help=HELP_BC)

with section("Plot settings", "Input",
             "Choose which plots are drawn, then press Apply plot settings.", expanded=True):
    with st.form("waves_plots_form"):
        c_a, c_b, c_c, c_d, c_e, c_f = st.columns(6)
        show_snap = c_a.checkbox("Snapshot", value=True, key="pl_snap",
                                 help="The wave along the medium at one instant.")
        show_space = c_b.checkbox("Space–time diagram", value=True, key="pl_space",
                                  help="Displacement as a colour map over x and t.")
        show_modes = c_c.checkbox("Standing modes", value=True, key="pl_modes",
                                  help="Mode shapes and the standing-wave snapshot, with nodes and antinodes.")
        show_super = c_d.checkbox("Superposition and beats", value=True, key="pl_super",
                                  help="Two waves, their sum, and the beat envelope.")
        show_probe = c_e.checkbox("Probe, power and transfer", value=True, key="pl_probe",
                                  help="Local history at the probe, power along the medium, and energy transfer.")
        show_energy = c_f.checkbox("Energy against time", value=True, key="pl_energy",
                                   help="Kinetic, potential and total energy of the standing mode.")
        st.form_submit_button("Apply plot settings", type="primary", width="stretch")

# ----------------------------------------------------------------
# Validation
# ----------------------------------------------------------------
errors = []
if not is_long and T_ten <= 0:
    errors.append("Tension must be above 0 N. Enter T, for example 40 N.")
if not is_long and mu <= 0:
    errors.append("Linear density must be above 0 kg/m. Enter μ, for example 0.01 kg/m.")
if is_long and (B_kpa <= 0 or rho <= 0 or S_area <= 0):
    errors.append("Bulk modulus, density and tube area must all be above 0.")
if L <= 0:
    errors.append("Length must be above 0 m. Enter L, for example 1 m.")
if A <= 0:
    errors.append("Amplitude must be above 0 m. Enter A, for example 0.02 m.")
if f_trav <= 0:
    errors.append("Frequency must be above 0 Hz. Enter f, for example 50 Hz.")
if f2_on and f2 <= 0:
    errors.append("The second frequency must be above 0 Hz.")
if errors:
    for msg_ in errors:
        st.error(msg_)
    st.stop()

# ----------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------
if is_long:
    K = B_kpa * 1000.0              # bulk modulus, Pa
    S = S_area
    lin = rho * S                   # mass per unit length of the tube
    v = float(np.sqrt(K / rho))
else:
    K = T_ten                       # tension, N
    S = 1.0
    lin = mu
    v = float(np.sqrt(T_ten / mu))
Kt = K * S                          # stiffness used for energy
Z = K / v                           # impedance per unit area
d = 1 if direction == DIR_R else -1
dir_txt = "right" if d > 0 else "left"
bc_open = is_long and bc == BC_CO
bc_txt = ("closed–open (displacement node at x = 0, antinode at x = L)" if bc_open
          else ("closed–closed (displacement nodes at both ends)" if is_long
                else "fixed at both ends (string)"))

w = 2.0 * np.pi * f_trav
k = w / v
lam = v / f_trav
Tp = 1.0 / f_trav
phi = np.radians(phi_deg)
dphi = np.radians(dphi_deg)

kn = (2 * n_mode - 1) * np.pi / (2.0 * L) if bc_open else n_mode * np.pi / L
wn = v * kn
fn = wn / (2.0 * np.pi)
Tn = 1.0 / fn
lam_n = 2.0 * np.pi / kn

x_p = min(x_in, L)
clamped = x_in > L
t_tr = snap * Tp
t_st = snap * Tn

P_avg = 0.5 * Z * w**2 * A**2 * S      # average power of the travelling wave, W
P_signed = d * P_avg
I_avg = 0.5 * Z * w**2 * A**2          # average intensity per unit area, W/m²
E_std = lin * wn**2 * A**2 * L         # total energy of the standing mode, J

# Second frequency and beats
beat_on = f2_on and abs(f_trav - f2) > 1e-9
w2 = 2.0 * np.pi * f2 if f2_on else w
k2 = w2 / v
dk = k - k2
dw = w - w2
f_beat = abs(f_trav - f2) if f2_on else 0.0
lam_beat = v / f_beat if beat_on else float("nan")
wbar = 0.5 * (w + w2)
kbar = 0.5 * (k + k2)
v_p = wbar / kbar                           # phase velocity of the mean wave
v_g = dw / dk if abs(dk) > 1e-12 else float("nan")   # group velocity of the envelope
phi2 = phi + dphi

xmax_snap = 2.0 * max(lam, L) if is_long else 3.0 * lam
xmax2 = max(3.0 * lam, min(1.2 * lam_beat, 40.0)) if beat_on else 3.0 * lam


def sup_u(x, t):
    """Sum of wave 1 (f₁, φ) and wave 2 (f₂ or f₁, φ + Δφ)."""
    u1 = A * gfun(k * x - d * w * t + phi, is_long)
    u2 = A * gfun(k2 * x - d * w2 * t + phi2, is_long)
    return u1 + u2


def envelope(x, t):
    """Exact envelope 2A|cos((Δk·x − d·Δω·t − Δφ)/2)|."""
    return 2.0 * A * np.abs(np.cos(0.5 * (dk * x - d * dw * t - dphi)))


# Probe values at the snapshot times
u1p, ut1p, ux1p = trav_fields(x_p, t_tr, A, k, w, phi, d, is_long)
us_p, uts_p, uxs_p = stand_fields(x_p, t_st, A, kn, wn)
P_t_p = -K * S * ux1p * ut1p
P_s_p = -K * S * uxs_p * uts_p
sec_t_p = sec_field(ux1p, K, is_long)
sec_s_p = sec_field(uxs_p, K, is_long)

# ----------------------------------------------------------------
# Live preview beside the inputs
# ----------------------------------------------------------------
with preview_slot:
    xs_pv = np.linspace(0.0, xmax2, 700)
    y1_pv = A * gfun(k * xs_pv - d * w * t_tr + phi, is_long)
    y2_pv = A * gfun(k2 * xs_pv - d * w2 * t_tr + phi2, is_long)
    with st.container(border=True):
        fig_pv, ax_pv = plt.subplots(figsize=(6.2, 3.9), dpi=120)
        ax_pv.plot(xs_pv, y1_pv, color=C_WAVE, lw=1.3, alpha=0.6, label="Wave 1")
        ax_pv.plot(xs_pv, y2_pv, color=C_SECOND, lw=1.3, alpha=0.6,
                   label="Wave 2" + (" (f₂)" if f2_on else " (same f, Δφ)"))
        ax_pv.plot(xs_pv, y1_pv + y2_pv, color=p["text"], lw=2.4, label="Sum")
        ax_pv.axhline(0, color=p["border"], lw=0.8)
        ax_pv.set_ylim(-2.3 * A, 2.3 * A)
        style_ax(ax_pv, "Position x (m)", "u (m)", f"t = {t_tr:.4f} s")
        style_legend(ax_pv, loc="upper right", fontsize=8)
        fig_pv.tight_layout()
        show(fig_pv)
    st.caption(f"v = {v:.2f} m/s · λ = {lam:.4f} m · f₁ = {f_trav:g} Hz"
               + (f" · f₂ = {f2:g} Hz" if f2_on else "")
               + f" · mode n = {n_mode}, f_n = {fn:.2f} Hz")

# ----------------------------------------------------------------
# Result sections
# ----------------------------------------------------------------
with section("Result status", "Essential",
             "The wave speed, the wavelength, the mode frequency, and any warnings about the probe "
             "or the beats.", expanded=False):
    kind = "Longitudinal" if is_long else "Transverse"
    st.success(f"**{kind} travelling wave** moving {dir_txt} at v = {v:.2f} m/s, "
               f"λ = {lam:.4f} m, f₁ = {f_trav:g} Hz. **Standing mode n = {n_mode}** with "
               f"{bc_txt}: f_n = {fn:.3f} Hz.")
    if beat_on:
        st.info(f"Two frequencies: the sum beats at {f_beat:.3f} Hz, and the beat packet has a "
                f"spatial length of {lam_beat:.3f} m.")
    if clamped:
        st.warning(f"The probe was set beyond the medium length L = {L:.2f} m, so it is drawn at L.")

with section("Summary values", "Essential",
             "Wave speed, wavelength, frequencies and power at a glance.", expanded=True):
    k1, k2c, k3, k4 = st.columns(4)
    k1.metric("Wave speed v (m/s)", fmt(v, 2),
              help="v = √(T/μ) for a string, v = √(B/ρ) for sound.")
    k2c.metric("Wavelength λ (m)", fmt(lam, 4), help="λ = v/f")
    k3.metric("Angular frequency ω (rad/s)", fmt(w, 3), help="ω = 2πf")
    k4.metric("Average power ⟨P⟩ (W)", fmt(P_avg, 4),
              help="⟨P⟩ = ½ Z ω² A² S, with Z = K/v. For sound, ⟨P⟩ = ⟨I⟩S.")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Wave number k (rad/m)", fmt(k, 3), help="k = 2π/λ")
    j2.metric("Mode frequency f_n (Hz)", fmt(fn, 3), help="f_n = n v/2L (closed–closed), (2n−1) v/4L (closed–open)")
    j3.metric("Standing-mode energy (J)", fmt(E_std, 6), help="E = lin · ω_n² A² L")
    nodes_s, antis_s = nodes_antinodes(kn, L)
    j4.metric("Displacement nodes in 0 ≤ x ≤ L", str(len(nodes_s)),
              help="Includes any end nodes.")
    if is_long:
        st.caption(f"Average intensity ⟨I⟩ = ½ρvω²A² = {I_avg:.4e} W/m² · pressure amplitude "
                   f"B·k·A = {K * k * A:.4e} Pa.")

# ----------------------------------------------------------------
# ANALYSIS
# ----------------------------------------------------------------
st.divider()

tab_trav, tab_stand, tab_sup, tab_energy, tab_checks, tab_eq = st.tabs([
    "🔴 Travelling Wave",
    "🔵 Standing Waves",
    "🟠 Superposition & Beats",
    "🟢 Probe, Power & Energy",
    "✅ Checks",
    "⚪ Derivations & Equations",
])

# ---------------------------- Travelling tab ------------------------
with tab_trav:
    with section("1. Snapshot of the wave", "Essential",
                 ("The displacement along the string at one instant, with the envelope ±A. The "
                  "purple line is the probe." if not is_long else
                  "Grey dots are equilibrium particle positions; coloured dots show where they are "
                  "displaced by ξ(x, t). Red = compression (ΔP > 0), blue = rarefaction (ΔP < 0). "
                  "Below, ξ and ΔP share one x-axis, so the 90° phase shift is visible."),
                 expanded=False):
        if not show_snap:
            off_msg("Snapshot")
        elif not is_long:
            xs = np.linspace(0.0, xmax_snap, 900)
            ys, _, _ = trav_fields(xs, t_tr, A, k, w, phi, d, False)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
                ax.plot(xs, ys, color=C_WAVE, lw=2.6, label="y(x, t)")
                ax.plot(xs, np.full_like(xs, A), ls="--", color=p["dim"], lw=1.2, label="Envelope ±A")
                ax.plot(xs, np.full_like(xs, -A), ls="--", color=p["dim"], lw=1.2)
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.axvline(x_p, color=C_PROBE, lw=1.6, label=f"Probe x = {x_p:.3f} m")
                ax.set_ylim(-1.3 * A, 1.3 * A)
                style_ax(ax, "Position x (m)", "Displacement y (m)",
                         f"Travelling wave at t = {t_tr:.4f} s, moving {dir_txt}")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
        else:
            xs = np.linspace(0.0, xmax_snap, 900)
            xe = np.linspace(0.0, xmax_snap, 90)
            xi_s, _, ux_s = trav_fields(xs, t_tr, A, k, w, phi, d, True)
            dp_s = sec_field(ux_s, K, True)
            xi_e, _, ux_e = trav_fields(xe, t_tr, A, k, w, phi, d, True)
            dp_e = sec_field(ux_e, K, True)
            max_xi = float(np.max(np.abs(xi_e)))
            scale = 0.4 * (xe[1] - xe[0]) / max_xi if max_xi > 0 else 0.0
            xd = xe + scale * xi_e
            colours = [C_NODE if val >= 0 else C_BLUE for val in dp_e]
            with st.container(border=True):
                fig = plt.figure(figsize=(10, 7.4), dpi=120)
                gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1, 1], hspace=0.45)
                axs = fig.add_subplot(gs[0])
                axd = fig.add_subplot(gs[1], sharex=axs)
                axp = fig.add_subplot(gs[2], sharex=axs)
                axs.scatter(xe, np.zeros_like(xe), s=14, color="#94A3B8", zorder=2,
                            label="Equilibrium")
                axs.scatter(xd, np.zeros_like(xd), s=48, color=colours, zorder=3,
                            label="Displaced particles")
                axs.axvline(x_p, color=C_PROBE, lw=1.6)
                axs.set_ylim(-1, 1)
                axs.set_yticks([])
                axs.set_xlim(0, xmax_snap)
                style_ax(axs, "", "", "Particle strip (red = compression, blue = rarefaction)")
                axs.tick_params(labelbottom=False)
                axd.plot(xs, xi_s, color=C_WAVE, lw=2.4, label="ξ(x, t)")
                axd.axhline(0, color=p["border"], lw=1.0)
                axd.axvline(x_p, color=C_PROBE, lw=1.6)
                style_ax(axd, "", "ξ (m)", "Displacement ξ(x, t)")
                axd.tick_params(labelbottom=False)
                axp.plot(xs, dp_s, color=C_SECOND, lw=2.4, label="ΔP(x, t)")
                axp.axhline(0, color=p["border"], lw=1.0)
                axp.axvline(x_p, color=C_PROBE, lw=1.6)
                style_ax(axp, "Position x (m)", "ΔP (Pa)", "Gauge pressure ΔP(x, t): peaks where ξ = 0")
                fig.tight_layout()
                show(fig)
            st.caption(f"Particle dots are drawn with displacement scaled ×{scale:,.0f} so the motion "
                       f"is visible. The true amplitude is A = {A:.2e} m.")

    with section("2. Space–time diagram", "Important",
                 "Displacement as a colour map over position and time. Diagonal bands move at speed v, "
                 "and their tilt shows the direction. The purple line is the probe.", expanded=False):
        if not show_space:
            off_msg("Space–time diagram")
        else:
            xg2 = np.linspace(0.0, xmax_snap, 400)
            tg2 = np.linspace(0.0, 2.0 * Tp, 320)
            Zst, _, _ = trav_fields(xg2[None, :], tg2[:, None], A, k, w, phi, d, is_long)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
                im = ax.imshow(Zst, extent=[0, xmax_snap, 0, 2.0 * Tp], origin="lower",
                               aspect="auto", cmap="RdBu_r", vmin=-A, vmax=A)
                ax.axvline(x_p, color=C_PROBE, lw=1.8)
                cb = fig.colorbar(im, ax=ax)
                cb.set_label("u (m)")
                style_ax(ax, "Position x (m)", "Time t (s)", "Space–time displacement")
                ax.grid(False)
                fig.tight_layout()
                show(fig)

# ---------------------------- Standing tab --------------------------
with tab_stand:
    with section("3. Mode shapes and boundary conditions", "Essential",
                 "Mode shapes for the chosen boundary condition. The chosen mode is drawn thick, with "
                 "displacement nodes (N) and antinodes (AN) labelled. For sound, the dashed curve is the "
                 "pressure shape, which is largest where the displacement is zero.", expanded=False):
        if not show_modes:
            off_msg("Standing modes")
        else:
            xl = np.linspace(0.0, L, 600)
            shown = sorted({1, 2, 3, 4, n_mode})
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                for i, m in enumerate(shown):
                    km = (2 * m - 1) * np.pi / (2.0 * L) if bc_open else m * np.pi / L
                    is_cur = m == n_mode
                    fm = v * km / (2.0 * np.pi)
                    ax.plot(xl, np.sin(km * xl), color=MODE_COLORS[i % len(MODE_COLORS)],
                            lw=3.0 if is_cur else 1.2, alpha=1.0 if is_cur else 0.5,
                            label=f"n = {m}, f = {fm:.1f} Hz" + ("  (chosen)" if is_cur else ""))
                nodes, antis = nodes_antinodes(kn, L)
                ax.plot(nodes, np.zeros_like(nodes), "o", color=C_NODE, ms=8, zorder=5,
                        label="Displacement nodes (N)")
                ax.plot(antis, np.sin(kn * antis), "^", color=C_AN, ms=9, zorder=5,
                        label="Displacement antinodes (AN)")
                for xn in nodes:
                    ax.annotate("N", (xn, 0), textcoords="offset points", xytext=(0, -18),
                                ha="center", fontsize=10, fontweight="bold", color=C_NODE)
                for xa in antis:
                    ya = float(np.sin(kn * xa))
                    ax.annotate("AN", (xa, ya), textcoords="offset points",
                                xytext=(0, 10) if ya >= 0 else (0, -18),
                                ha="center", fontsize=10, fontweight="bold", color=C_AN)
                if is_long:
                    ax.plot(xl, np.cos(kn * xl), ls="--", color=C_SECOND, lw=2.0,
                            label="Pressure shape cos(k_n x), chosen mode")
                ax.axvline(x_p, color=C_PROBE, lw=1.4)
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-1.45, 1.45)
                style_ax(ax, "Position x (m)", "Normalised shape", f"Mode shapes: {bc_txt.split(' (')[0]}")
                style_legend(ax, loc="upper right", fontsize=8.5)
                fig.tight_layout()
                show(fig)

    with section("4. Standing-wave snapshot", "Essential",
                 "The displacement (top) and the secondary field (bottom) at one instant. Displacement "
                 "nodes are where the secondary field is largest: for sound, pressure antinodes; for a "
                 "string, slope antinodes.", expanded=False):
        if not show_modes:
            off_msg("Standing modes")
        else:
            xg = np.linspace(0.0, L, 900)
            us, _, uxs = stand_fields(xg, t_st, A, kn, wn)
            secs = sec_field(uxs, K, is_long)
            env = 2.0 * A * np.abs(np.sin(kn * xg))
            amp_sec = 2.0 * A * kn * (K if is_long else 1.0)
            nodes, antis = nodes_antinodes(kn, L)
            sec_name = "pressure" if is_long else "slope"
            with st.container(border=True):
                fig, (axu, axq) = plt.subplots(2, 1, figsize=(10, 7.0), dpi=120, sharex=True)
                axu.plot(xg, us, color=C_WAVE, lw=2.6, label=f"u(x, t) at t = {t_st:.4f} s")
                axu.plot(xg, env, ls="--", color=p["dim"], lw=1.2, label="Envelope ±2A|sin k_n x|")
                axu.plot(xg, -env, ls="--", color=p["dim"], lw=1.2)
                axu.plot(nodes, np.zeros_like(nodes), "o", color=C_NODE, ms=8, zorder=5,
                         label="Displacement nodes")
                ua = 2.0 * A * np.sin(kn * antis) * np.cos(wn * t_st)
                axu.plot(antis, ua, "^", color=C_AN, ms=9, zorder=5, label="Displacement antinodes")
                for xn in nodes:
                    axu.annotate("node", (xn, 0), textcoords="offset points", xytext=(0, -18),
                                 ha="center", fontsize=9.5, fontweight="bold", color=C_NODE)
                for xa, yv in zip(antis, ua):
                    axu.annotate("antinode", (xa, yv), textcoords="offset points",
                                 xytext=(0, 10) if yv >= 0 else (0, -18),
                                 ha="center", fontsize=9.5, fontweight="bold", color=C_AN)
                axu.axhline(0, color=p["border"], lw=1.0)
                axu.axvline(x_p, color=C_PROBE, lw=1.4)
                axu.set_ylim(-2.6 * A, 2.6 * A)
                style_ax(axu, "", "Displacement u (m)", "Standing wave: displacement")
                style_legend(axu, loc="upper right", fontsize=9)

                axq.plot(xg, secs, color=C_SECOND, lw=2.6,
                         label="ΔP(x, t) = −B ∂ξ/∂x" if is_long else "Slope ∂y/∂x")
                axq.axhline(0, color=p["border"], lw=1.0)
                axq.axvline(x_p, color=C_PROBE, lw=1.4)
                sec_nodes = sec_field(2.0 * A * kn * np.cos(kn * nodes) * np.cos(wn * t_st), K, is_long)
                for xn, yv in zip(nodes, sec_nodes):
                    axq.annotate(f"{sec_name} AN", (xn, yv), textcoords="offset points",
                                 xytext=(0, 10) if yv >= 0 else (0, -18),
                                 ha="center", fontsize=9, fontweight="bold", color=C_SECOND)
                for xa in antis:
                    axq.annotate(f"{sec_name} N", (xa, 0), textcoords="offset points", xytext=(0, -18),
                                 ha="center", fontsize=9, fontweight="bold", color=C_NODE)
                axq.set_ylim(-1.3 * amp_sec, 1.3 * amp_sec)
                style_ax(axq, "Position x (m)", "ΔP (Pa)" if is_long else "Slope (1/m)",
                         f"Secondary field: {sec_name}")
                style_legend(axq, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Mode frequency f_n (Hz)", [f"{fn:.3f}"], True),
                ("Standing wavelength λ_n (m)", [f"{lam_n:.4f}"], False),
                ("Period of the mode (s)", [f"{Tn:.5f}"], False),
                ("Displacement nodes in 0 ≤ x ≤ L", [str(len(nodes))], False),
                ("Displacement antinodes", [str(len(antis))], False),
                ("Boundary condition", [bc_txt], False),
            ]), unsafe_allow_html=True)

# ---------------------------- Superposition tab ---------------------
with tab_sup:
    with section("5. Superposition snapshot", "Core",
                 "Two waves, their sum, and the envelope. Without a second frequency the envelope is "
                 "fixed; with f₂ it sweeps along the medium and the sum beats.", expanded=False):
        if not show_super:
            off_msg("Superposition and beats")
        else:
            xs2 = np.linspace(0.0, xmax2, 2000)
            y1 = A * gfun(k * xs2 - d * w * t_tr + phi, is_long)
            y2 = A * gfun(k2 * xs2 - d * w2 * t_tr + phi2, is_long)
            ysum = y1 + y2
            E_env = envelope(xs2, t_tr)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.plot(xs2, y1, color=C_WAVE, lw=1.2, alpha=0.6, label="Wave 1 (f₁)")
                ax.plot(xs2, y2, color=C_SECOND, lw=1.2, alpha=0.6,
                        label=f"Wave 2 ({'f₂' if f2_on else 'f₁'}, Δφ = {dphi_deg:.0f}°)")
                ax.plot(xs2, ysum, color=p["text"], lw=2.2, label="Sum")
                ax.plot(xs2, E_env, ls="--", color=p["dim"], lw=1.4, label="Beat envelope")
                ax.plot(xs2, -E_env, ls="--", color=p["dim"], lw=1.4)
                ax.axvline(x_p, color=C_PROBE, lw=1.4, label="Probe")
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-2.4 * A, 2.4 * A)
                style_ax(ax, "Position x (m)", "u (m)", f"Superposition at t = {t_tr:.4f} s")
                style_legend(ax, loc="upper right", fontsize=8.5)
                fig.tight_layout()
                show(fig)
            rows_sup = [
                ("Wave 1 frequency f₁ (Hz)", [f"{f_trav:g}"], False),
                ("Wave 2 frequency (Hz)", [f"{f2:g}" if f2_on else f"{f_trav:g} (same)"], False),
                ("Phase difference Δφ (°)", [f"{dphi_deg:.0f}"], False),
                ("Envelope maximum 2A (m)", [f"{2 * A:.5f}"], True),
                ("Envelope at the probe at this time (m)",
                 [f"{float(envelope(x_p, t_tr)):.5f}"], False),
                ("Numerical maximum of |sum| on the plot (m)", [f"{float(np.max(np.abs(ysum))):.5f}"], False),
            ]
            if not f2_on:
                rows_sup.insert(4, ("Predicted amplitude 2A|cos(Δφ/2)| (m)",
                                    [f"{2 * A * abs(np.cos(dphi / 2)):.5f}"], True))
            st.markdown(results_table(["Quantity", "Value"], rows_sup), unsafe_allow_html=True)

    with section("6. Beats, phase velocity and group velocity", "Important",
                 "The fast carrier moves at the phase velocity v_p. The slow envelope, the beat packet, "
                 "moves at the group velocity v_g. Set f₂ away from f₁ to see the beat packet.",
                 expanded=False):
        if not beat_on:
            st.info("Turn on the second frequency f₂ and set it away from f₁ to see beats. With equal "
                    "frequencies the envelope is fixed, so the group velocity is undefined.")
        else:
            win = 2.0 / f_beat
            tb = np.linspace(0.0, win, 20000)
            yb = sup_u(x_p, tb)
            Eb = envelope(x_p, tb)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
                ax.plot(tb, yb, color="#94A3B8", lw=0.9, label="Sum at the probe")
                ax.plot(tb, Eb, color=C_WAVE, lw=2.4, label="Envelope at the probe")
                ax.plot(tb, -Eb, color=C_WAVE, lw=2.4)
                ax.axhline(0, color=p["border"], lw=1.0)
                style_ax(ax, "Time t (s)", "u at the probe (m)",
                         f"Beats at x = {x_p:.3f} m: envelope period {1 / f_beat:.3f} s")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value", "Meaning"], [
                ("Phase velocity v_p = ω̄/k̄ (m/s)", [f"{abs(v_p):.4f}", "speed of the fast carrier"], True),
                ("Group velocity v_g = Δω/Δk (m/s)", [f"{abs(v_g):.4f}", "speed of the beat packet"], True),
                ("Wave speed v = √(T/μ) or √(B/ρ) (m/s)", [f"{v:.4f}", "speed in the medium"], False),
                ("Beat frequency |f₁ − f₂| (Hz)", [f"{f_beat:.4f}", "envelope repeats this often"], False),
                ("Beat spatial length v/|f₁ − f₂| (m)", [f"{lam_beat:.4f}", "distance between envelope nodes"], False),
            ]), unsafe_allow_html=True)
            st.caption("On a string or in air at these frequencies the medium is non-dispersive: the speed "
                       "does not depend on frequency. So v_p = v_g = v. A dispersive medium, such as a stiff "
                       "string, would make them differ.")

# ---------------------------- Probe, power, energy tab --------------
with tab_energy:
    with section("7. Probe history: one period at x_p", "Essential",
                 "Displacement, particle velocity, the secondary field and the power at the probe, over one "
                 "period of the travelling wave. The dashed line marks the snapshot time.", expanded=False):
        if not show_probe:
            off_msg("Probe, power and transfer")
        else:
            tt = np.linspace(0.0, Tp, 400)
            ut_, utt_, uxt_ = trav_fields(x_p, tt, A, k, w, phi, d, is_long)
            sect_ = sec_field(uxt_, K, is_long)
            Pt_ = -K * S * uxt_ * utt_
            panels = [
                (ut_, C_WAVE, "Displacement u (m)" if True else "", "u(t) at probe"),
                (utt_, C_NODE, "Velocity ∂u/∂t (m/s)", "Particle or string velocity"),
                (sect_, C_SECOND, "ΔP (Pa)" if is_long else "Slope ∂y/∂x (1/m)",
                 "Pressure" if is_long else "Slope"),
                (Pt_, C_AN, "Power P (W)", "Power P = −K·S·∂u/∂x·∂u/∂t"),
            ]
            with st.container(border=True):
                fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=120)
                for ax, (yy, col, ylab, ttl) in zip(axes.flatten(), panels):
                    ax.plot(tt, yy, color=col, lw=2.2)
                    ax.axhline(0, color=p["border"], lw=1.0)
                    ax.axvline(t_tr, color=p["dim"], ls="--", lw=1.0)
                    style_ax(ax, "Time t (s)", ylab, ttl)
                fig.suptitle(f"Probe at x = {x_p:.3f} m over one period", fontsize=12,
                             fontweight="bold", color=p["text"])
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Local quantity", "Travelling wave", "Standing mode"], [
                ("Displacement u (m)", [f"{float(u1p):.6g}", f"{float(us_p):.6g}"], True),
                ("Velocity ∂u/∂t (m/s)", [f"{float(ut1p):.6g}", f"{float(uts_p):.6g}"], False),
                ("Slope or strain ∂u/∂x (1/m)", [f"{float(ux1p):.6g}", f"{float(uxs_p):.6g}"], False),
                ("Secondary field " + ("ΔP (Pa)" if is_long else "(slope)"),
                 [f"{float(sec_t_p):.6g}", f"{float(sec_s_p):.6g}"], False),
                ("Instantaneous power P (W)", [f"{float(P_t_p):.6g}", f"{float(P_s_p):.6g}"], True),
            ]), unsafe_allow_html=True)
            st.caption(f"Values at the snapshot times t = {t_tr:.4f} s (travelling) and t = {t_st:.4f} s "
                       "(standing). For sound, the power is intensity times the tube area S.")

    with section("8. Power along the medium at one instant", "Essential",
                 "Left: the travelling wave's power at every point. Right: the standing mode's power, "
                 "with nodes and antinodes labelled. Positive means flow towards +x. The purple line "
                 "is the probe.", expanded=False):
        if not show_probe:
            off_msg("Probe, power and transfer")
        else:
            xp_t = np.linspace(0.0, xmax_snap, 800)
            pt_snap = -K * S * trav_fields(xp_t, t_tr, A, k, w, phi, d, is_long)[2] * \
                trav_fields(xp_t, t_tr, A, k, w, phi, d, is_long)[1]
            xp_s = np.linspace(0.0, L, 800)
            _, uts_s, uxs_s = stand_fields(xp_s, t_st, A, kn, wn)
            ps_snap = -K * S * uxs_s * uts_s
            nodes, antis = nodes_antinodes(kn, L)
            with st.container(border=True):
                fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=120)
                axl.fill_between(xp_t, pt_snap, 0, color=C_WAVE, alpha=0.15)
                axl.plot(xp_t, pt_snap, color=C_WAVE, lw=2.4, label="P(x, t)")
                axl.axhline(P_signed * S if False else P_signed, ls="--", color=C_SECOND, lw=1.8,
                            label="⟨P⟩")
                axl.axhline(0, color=p["border"], lw=1.0)
                axl.axvline(x_p, color=C_PROBE, lw=1.6)
                style_ax(axl, "Position x (m)", "Power P (W)", f"Travelling wave, t = {t_tr:.4f} s")
                style_legend(axl, loc="upper right", fontsize=9)

                axr.plot(xp_s, ps_snap, color=C_SECOND, lw=2.4, label="P(x, t)")
                axr.axhline(0, color=p["border"], lw=1.0, label="⟨P⟩ = 0")
                for xn in nodes:
                    axr.axvline(xn, color=C_NODE, ls=":", lw=1.2)
                    axr.annotate("node", (xn, 0), textcoords="offset points", xytext=(3, 6),
                                 fontsize=9, color=C_NODE, fontweight="bold")
                for xa in antis:
                    axr.axvline(xa, color=C_AN, ls=":", lw=1.2)
                    axr.annotate("antinode", (xa, 0), textcoords="offset points", xytext=(3, 6),
                                 fontsize=9, color=C_AN, fontweight="bold")
                axr.axvline(x_p, color=C_PROBE, lw=1.6)
                peak_st = float(np.max(np.abs(ps_snap))) if np.max(np.abs(ps_snap)) > 0 else 1.0
                axr.set_ylim(-1.25 * peak_st, 1.25 * peak_st)
                style_ax(axr, "Position x (m)", "Power P (W)", f"Standing mode, t = {t_st:.4f} s")
                style_legend(axr, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.caption("In the standing mode, power is zero at every node and antinode. Between them, "
                       "energy moves towards a node in one half of each segment and away in the other half, "
                       "so the net flow is zero.")

    with section("9. Energy transfer through the probe", "Important",
                 "The running total of energy that passes the probe. For the travelling wave it grows in a "
                 "straight line at ⟨P⟩, so energy keeps moving along the medium.", expanded=False):
        if not show_probe:
            off_msg("Probe, power and transfer")
        else:
            tc = np.linspace(0.0, 3.0 * Tp, 1500)
            _, utc, uxc = trav_fields(x_p, tc, A, k, w, phi, d, is_long)
            pc = -K * S * uxc * utc
            Ec = cumulative(pc, tc)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.plot(tc, Ec, color=C_WAVE, lw=2.6, label="Energy passed the probe (running total)")
                ax.plot(tc, P_signed * tc, ls="--", color=C_SECOND, lw=1.8, label="⟨P⟩ · t")
                ax.axhline(0, color=p["border"], lw=1.0)
                style_ax(ax, "Time t (s)", "Energy E (J)", "Energy delivered past the probe")
                style_legend(ax, loc="upper left", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Energy passed the probe per period, ⟨P⟩·T (J)", [f"{P_signed * Tp:.6g}"], True),
                ("Energy passed per second, ⟨P⟩ (W)", [f"{P_signed:.6g}"], False),
                ("Energy per wavelength, ⟨P⟩·λ/v (J)", [f"{P_signed * lam / v:.6g}"], False),
            ]), unsafe_allow_html=True)

    with section("10. Power at the probe against time (standing mode)", "Important",
                 "The standing mode's power at the probe swings positive and negative, with zero average. "
                 "Energy sloshes back and forth without any net transport.", expanded=False):
        if not show_probe:
            off_msg("Probe, power and transfer")
        else:
            tps = np.linspace(0.0, 2.0 * Tn, 800)
            _, utsp, uxsp = stand_fields(x_p, tps, A, kn, wn)
            psp = -K * S * uxsp * utsp
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
                ax.fill_between(tps, psp, 0, color=C_SECOND, alpha=0.15)
                ax.plot(tps, psp, color=C_SECOND, lw=2.6, label=f"P(x_p, t), x_p = {x_p:.3f} m")
                ax.axhline(0, color=p["border"], lw=1.2, label="Average ⟨P⟩ = 0")
                style_ax(ax, "Time t (s)", "Power P (W)", "Standing-mode power at the probe")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)

    with section("11. Energy in the standing mode", "Important",
                 "Kinetic energy (from the velocity) and potential energy (from the slope or compression) "
                 "trade places each period. Their sum stays at lin·ω_n²A²L.", expanded=False):
        if not show_energy:
            off_msg("Energy against time")
        else:
            tt = np.linspace(0.0, Tn, 240)
            xe_ = np.linspace(0.0, L, 801)
            KE_t = np.empty_like(tt)
            PE_t = np.empty_like(tt)
            for i, ti in enumerate(tt):
                KE_t[i], PE_t[i] = energy_standing(xe_, ti, A, kn, wn, lin, Kt)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.plot(tt, KE_t, color=C_SECOND, lw=2.2, label="Kinetic energy")
                ax.plot(tt, PE_t, color=C_WAVE, lw=2.2, label="Potential energy")
                ax.plot(tt, KE_t + PE_t, color=p["text"], lw=2.6, label="Total")
                style_ax(ax, "Time t (s)", "Energy (J)", "Energy against time in one period")
                style_legend(ax, loc="center right", fontsize=9)
                fig.tight_layout()
                show(fig)

# ---------------------------- Checks tab ----------------------------
with tab_checks:
    with section("12. Conservation and accuracy checks", "Core",
                 "Independent checks: the wave equation by finite differences, the power formula against "
                 "finite differences, the average power, the peak secondary field, the standing energy, "
                 "node count, and the superposition identity and velocities.", expanded=True):
        # (a) wave equation residual on a finite-difference grid
        xc = np.linspace(0.0, 3.0 * lam, 600)
        tcg = np.linspace(0.0, Tp, 600, endpoint=False)
        dxc, dtc = xc[1] - xc[0], tcg[1] - tcg[0]
        Xg, Tg = np.meshgrid(xc, tcg)
        Ug = trav_fields(Xg, Tg, A, k, w, phi, d, is_long)[0]
        Utt = np.gradient(np.gradient(Ug, dtc, axis=0), dtc, axis=0)
        Uxx = np.gradient(np.gradient(Ug, dxc, axis=1), dxc, axis=1)
        inner = (slice(4, -4), slice(4, -4))
        res_wave = float(np.max(np.abs((Utt - v**2 * Uxx)[inner])) / (v**2 * np.max(np.abs(Uxx[inner]))))

        # (b) average power, numerical average over a period at the probe
        tg = np.linspace(0.0, Tp, 4000, endpoint=False)
        P_num_series = trav_fields(x_p, tg, A, k, w, phi, d, is_long)
        P_num_series = -K * S * P_num_series[2] * P_num_series[1]
        P_num = float(np.mean(P_num_series))
        err_pow = abs(P_num - P_signed) / abs(P_signed)

        # (c) power formula against finite differences of u
        def u_at(x, t):
            return trav_fields(x, t, A, k, w, phi, d, is_long)[0]

        tg_fd = np.linspace(0.0, Tp, 200, endpoint=False)
        hx = 1e-4 * lam
        ht = 1e-4 * Tp
        ux_fd = (u_at(x_p + hx, tg_fd) - u_at(x_p - hx, tg_fd)) / (2 * hx)
        ut_fd = (u_at(x_p, tg_fd + ht) - u_at(x_p, tg_fd - ht)) / (2 * ht)
        P_fd = -K * S * ux_fd * ut_fd
        P_an_fd = trav_fields(x_p, tg_fd, A, k, w, phi, d, is_long)
        P_an_fd = -K * S * P_an_fd[2] * P_an_fd[1]
        err_fd = float(np.max(np.abs(P_fd - P_an_fd)) / np.max(np.abs(P_an_fd)))

        # (d) peak secondary field at the probe
        sec_series = sec_field(trav_fields(x_p, tg, A, k, w, phi, d, is_long)[2], K, is_long)
        sec_peak_num = float(np.max(np.abs(sec_series)))
        sec_peak_an = (K if is_long else 1.0) * k * A
        err_sec = abs(sec_peak_num - sec_peak_an) / sec_peak_an

        # (e) standing power averages to zero over a period at the probe
        tsn = np.linspace(0.0, Tn, 4000, endpoint=False)
        _, utsn, uxsn = stand_fields(x_p, tsn, A, kn, wn)
        ps_series = -K * S * uxsn * utsn
        net_st = float(np.mean(ps_series))
        net_ok = abs(net_st) < 1e-3 * float(np.max(np.abs(ps_series)) + 1e-300)

        # (f) interior displacement nodes of the standing mode
        xf = (np.arange(4000) + 0.5) * L / 4000
        sf = np.sin(kn * xf)
        n_int = int(np.count_nonzero(sf[:-1] * sf[1:] < 0))

        # (g) standing energy from the integrals
        xe2 = np.linspace(0.0, L, 2001)
        KE0, PE0 = energy_standing(xe2, 0.0, A, kn, wn, lin, Kt)
        KE1, PE1 = energy_standing(xe2, Tn / 8.0, A, kn, wn, lin, Kt)
        E0, E1 = KE0 + PE0, KE1 + PE1
        err_E = abs(E0 - E_std) / E_std
        err_cons = abs(E1 - E0) / E0

        # (h) superposition identity
        xg2 = np.linspace(0.0, xmax2, 200)
        tg2 = np.linspace(0.0, Tp, 120)
        X2, T2 = np.meshgrid(xg2, tg2)
        lhs = sup_u(X2, T2)
        rhs = 2.0 * A * np.cos(0.5 * (dk * X2 - d * dw * T2 - dphi)) * \
            gfun(kbar * X2 - d * wbar * T2 + phi + 0.5 * dphi, is_long)
        err_id = float(np.max(np.abs(lhs - rhs)) / (2.0 * A))

        # (i) phase and group velocity
        err_vp = abs(v_p - v) / v

        rows_chk = [
            ("Wave equation u_tt = v²·u_xx (finite differences, relative residual)",
             ["0", f"{res_wave:.2e}", check_mark(res_wave < 2e-3)], True),
            ("Average power ⟨P⟩ (W): numerical average at the probe vs formula",
             [f"{P_signed:.6g}", f"{P_num:.6g}", check_mark(err_pow < 0.01)], False),
            ("Power formula −K·S·∂u/∂x·∂u/∂t vs finite differences (max relative error)",
             ["0", f"{err_fd:.2e}", check_mark(err_fd < 1e-4)], False),
            ("Peak secondary field " + ("K·k·A (Pa)" if is_long else "k·A (1/m)"),
             [f"{sec_peak_an:.6g}", f"{sec_peak_num:.6g}", check_mark(err_sec < 0.01)], False),
            ("Standing mode: net power over a period at the probe (W)",
             ["0", f"{net_st:.2e}", check_mark(net_ok)], False),
            ("Interior displacement nodes (should be n − 1)",
             [str(n_mode - 1), str(n_int), check_mark(n_int == n_mode - 1)], False),
            ("Standing energy lin·ω_n²·A²·L (J), from the integrals",
             [f"{E_std:.6e}", f"{E0:.6e}", check_mark(err_E < 1e-3)], False),
            ("Energy conserved: total at T/8 equals total at t = 0 (J)",
             [f"{E0:.6e}", f"{E1:.6e}", check_mark(err_cons < 1e-3)], False),
            ("Superposition identity: sum = 2A cos(Δk·x/2…)·carrier (max error / 2A)",
             ["0", f"{err_id:.2e}", check_mark(err_id < 1e-9)], False),
            ("Phase velocity v_p = ω̄/k̄ equals v (relative error)",
             ["0", f"{err_vp:.2e}", check_mark(err_vp < 1e-9)], False),
        ]
        if beat_on:
            err_vg = abs(v_g - v) / v
            rows_chk.append(("Group velocity v_g = Δω/Δk equals v (relative error)",
                             ["0", f"{err_vg:.2e}", check_mark(err_vg < 1e-9)], False))
        st.markdown(results_table(["Check", "Expected", "Measured", "Verdict"], rows_chk),
                    unsafe_allow_html=True)
        st.caption("The power checks use P = −K·S·∂u/∂x·∂u/∂t, which for sound is the intensity times S. "
                   "The energy checks use the integrals of kinetic and potential energy. The superposition "
                   "identity is checked on a grid against the closed form.")

# ---------------------------- Derivations tab -----------------------
with tab_eq:
    with section("Full equation list", "Optional",
                 "Every equation used on this page, for both wave types.", expanded=False):
        st.markdown("**1. Wave equation (both types)**")
        st.latex(r"\frac{\partial^2 u}{\partial t^2} = v^2\,\frac{\partial^2 u}{\partial x^2}, \qquad v = \sqrt{\frac{K}{\rho_{\text{eff}}}}")
        st.markdown("**2. Transverse wave on a string**")
        st.latex(r"v = \sqrt{\frac{T}{\mu}}, \qquad y(x,t) = A\sin(kx - \omega t + \varphi)")
        st.markdown("**3. Longitudinal wave in a medium**")
        st.latex(r"v = \sqrt{\frac{B}{\rho}}, \qquad \xi(x,t) = A\cos(kx - \omega t + \varphi)")
        st.latex(r"\Delta P(x,t) = -B\frac{\partial\xi}{\partial x} = BkA\sin(kx - \omega t + \varphi)")
        st.markdown("**4. Instantaneous power (string) and intensity (sound)**")
        st.latex(r"P = -T\,\frac{\partial y}{\partial x}\frac{\partial y}{\partial t}, \qquad I = -B\,\frac{\partial \xi}{\partial x}\frac{\partial \xi}{\partial t} = \Delta P\,\frac{\partial \xi}{\partial t}")
        st.markdown("**5. Average power and intensity**")
        st.latex(r"\langle P\rangle = \tfrac{1}{2}\mu v\omega^2A^2 \;\text{(string)}, \qquad \langle I\rangle = \tfrac{1}{2}\rho v\omega^2A^2, \quad \langle P\rangle = \langle I\rangle S \;\text{(sound)}")
        st.markdown("**6. Superposition with two frequencies**")
        st.latex(r"u_1 + u_2 = 2A\cos\!\left(\frac{\Delta k\,x - \Delta\omega\,t - \Delta\varphi}{2}\right)\,g\!\left(\bar k x - \bar\omega t + \varphi + \tfrac{\Delta\varphi}{2}\right)")
        st.markdown("Here $g = \\sin$ for a string and $g = \\cos$ for sound. The envelope is $2A|\\cos(\\cdot)|$, so the beat frequency is $|f_1 - f_2|$.")
        st.markdown("**7. Phase and group velocity**")
        st.latex(r"v_p = \frac{\bar\omega}{\bar k}, \qquad v_g = \frac{\Delta\omega}{\Delta k}")
        st.markdown("For a non-dispersive medium, $\\omega = vk$, so $v_p = v_g = v$.")
        st.markdown("**8. Standing modes**")
        st.latex(r"\text{closed–closed: } k_n = \frac{n\pi}{L}, \quad f_n = \frac{nv}{2L}")
        st.latex(r"\text{closed–open: } k_n = \frac{(2n-1)\pi}{2L}, \quad f_n = \frac{(2n-1)v}{4L}")
        st.latex(r"u(x,t) = 2A\sin(k_n x)\cos(\omega_n t)")
        st.markdown("**9. Pressure and displacement in a standing sound wave**")
        st.latex(r"\Delta P(x,t) = -2AB\,k_n\cos(k_n x)\cos(\omega_n t)")
        st.markdown("Displacement nodes ($\\sin k_n x = 0$) are pressure antinodes ($\\cos k_n x = \\pm 1$), and the reverse.")
        st.markdown("**10. Standing-mode power and energy**")
        st.latex(r"P(x,t) = K S A^2 k_n\omega_n\sin(2k_n x)\sin(2\omega_n t), \qquad \langle P\rangle = 0")
        st.latex(r"E = \text{lin}\cdot\omega_n^2A^2L, \qquad \text{lin} = \mu \text{ (string)},\; \rho S \text{ (sound)}")
        st.markdown("**11. Symbols and units**")
        st.markdown(
            "| Symbol | Meaning | Unit |\n"
            "|---|---|---|\n"
            "| $T$ | string tension | N |\n"
            "| $\\mu$ | linear density of the string | kg/m |\n"
            "| $B$ | bulk modulus | Pa |\n"
            "| $\\rho$ | density of the medium | kg/m³ |\n"
            "| $S$ | tube cross-section | m² |\n"
            "| $v$ | wave speed | m/s |\n"
            "| $A$ | amplitude | m |\n"
            "| $k$, $\\omega$ | wave number, angular frequency | rad/m, rad/s |\n"
            "| $u$, $\\xi$, $y$ | displacement | m |\n"
            "| $\\Delta P$ | acoustic pressure | Pa |\n"
            "| $P$, $\\langle P\\rangle$ | instantaneous and average power | W |\n"
            "| $I$, $\\langle I\\rangle$ | instantaneous and average intensity | W/m² |\n"
            "| $L$ | length of the medium | m |\n"
            "| $n$ | mode number | dimensionless |\n"
        )

render_footer()
