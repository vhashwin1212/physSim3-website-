"""Waves on a string: travelling waves, standing modes, superposition, power and energy transport."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
    section,
    show,
    style_ax,
    style_legend,
    synced_input,
    theme_toggle,
    trap,
)

st.set_page_config(page_title="Waves on a String — PhysSim", layout="wide")

HELP_T = "Tension T (N) in the string. Wave speed rises with the square root of T."
HELP_MU = "Linear density μ (kg/m), the mass per unit length. Heavier strings carry slower waves."
HELP_L = "String length L (m) between two fixed ends. It sets the standing-wave frequencies."
HELP_A = "Amplitude A (m): the largest displacement of a travelling wave. Power scales with A²."
HELP_F = "Frequency f (Hz) of the travelling wave. Its wavelength is λ = v/f."
HELP_PHI = "Initial phase φ (degrees) of the travelling wave at x = 0, t = 0."
HELP_DPHI = "Phase difference between two identical travelling waves. 0° = in step, 180° = cancel."
HELP_N = "Standing-wave mode number n. Mode n has n antinodes and n − 1 interior nodes."
HELP_TF = "Where in one period the snapshots are taken: 0 = start, 0.25 = a quarter period later."

C_WAVE = "#2563EB"
C_SECOND = "#EA580C"
C_NODE = "#DC2626"
C_AN = "#16A34A"
MODE_COLORS = ["#2563EB", "#EA580C", "#16A34A", "#9333EA", "#0891B2", "#DB2777"]

# Preset waves. "desc" is shown beside the inputs.
PRESETS = {
    "Custom (use the boxes)": None,
    "Guitar string, low E (fundamental)": dict(
        T=60.0, mu=0.005, L=0.65, A=0.003, f=82.4, n=1, dphi=90.0, direction="Right (+x)",
        desc="A 65 cm string tuned near 82 Hz. Its fundamental standing mode is set by v/2L."),
    "Slow travelling pulse train": dict(
        T=20.0, mu=0.02, L=2.0, A=0.05, f=2.0, n=1, dphi=90.0, direction="Left (−x)",
        desc="A slow, large-amplitude wave moving left. Easy to follow on the snapshot."),
    "Third harmonic (standing)": dict(
        T=40.0, mu=0.010, L=1.0, A=0.02, f=50.0, n=3, dphi=90.0, direction="Right (+x)",
        desc="Mode 3 has three antinodes and two interior nodes. Good for the node labels."),
    "Two waves in step (constructive)": dict(
        T=40.0, mu=0.010, L=1.0, A=0.02, f=50.0, n=2, dphi=0.0, direction="Right (+x)",
        desc="Δφ = 0°, so the two waves add to twice the single amplitude."),
    "Two waves out of step (cancel)": dict(
        T=40.0, mu=0.010, L=1.0, A=0.02, f=50.0, n=2, dphi=180.0, direction="Right (+x)",
        desc="Δφ = 180°, so the two waves cancel and the sum is zero everywhere."),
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
# Physics. String: tension T [N], linear density mu [kg/m].
# ----------------------------------------------------------------
def travelling(x, t, A, k, w, phi, d):
    """y = A sin(kx − d·ωt + φ). d = +1 moves right, d = −1 moves left."""
    return A * np.sin(k * x - d * w * t + phi)


def travelling_power(x, t, T_ten, A, k, w, phi, d):
    """Instantaneous power P = −T ∂y/∂x ∂y/∂t = d·T·A²·k·ω·cos²(kx − dωt + φ) [W]."""
    th = k * x - d * w * t + phi
    return d * T_ten * A**2 * k * w * np.cos(th) ** 2


def standing(x, t, A, L, n, w_n):
    """Fixed-end standing mode: y = 2A sin(nπx/L) cos(ω_n t)."""
    return 2.0 * A * np.sin(n * np.pi * x / L) * np.cos(w_n * t)


def standing_power(x, t, T_ten, A, L, n, w_n):
    """Instantaneous power of the standing mode: P = T·A²·(nπ/L)·ω_n·sin(2nπx/L)·sin(2ω_n t) [W]."""
    return T_ten * A**2 * (n * np.pi / L) * w_n * np.sin(2.0 * n * np.pi * x / L) * np.sin(2.0 * w_n * t)


def standing_energy(x, t, A, L, n, w_n, T_ten, mu):
    """Kinetic and potential energy of the standing mode at time t [J]."""
    y_t = -2.0 * A * w_n * np.sin(n * np.pi * x / L) * np.sin(w_n * t)
    y_x = 2.0 * A * (n * np.pi / L) * np.cos(n * np.pi * x / L) * np.cos(w_n * t)
    KE = 0.5 * mu * trap(y_t**2, x)
    PE = 0.5 * T_ten * trap(y_x**2, x)
    return KE, PE


def cumulative(y, t):
    """Running integral of y over t, starting at 0 (trapezoidal)."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])


# ----------------------------------------------------------------
# Preset callback: writes both halves of each synced pair.
# Runs before the widgets are created, so the writes are allowed.
# ----------------------------------------------------------------
def apply_preset():
    pr = PRESETS.get(st.session_state["w_preset"])
    if pr is None:
        return
    for ui_key, data_key in [("w_T", "T"), ("w_mu", "mu"), ("w_L", "L"), ("w_A", "A"),
                             ("w_f", "f"), ("w_n", "n"), ("w_dphi", "dphi")]:
        st.session_state[f"{ui_key}_num"] = float(pr[data_key])
        st.session_state[f"{ui_key}_sl"] = float(pr[data_key])
    st.session_state["w_dir"] = pr["direction"]


# ----------------------------------------------------------------
# Page header
# ----------------------------------------------------------------
with top_l:
    page_header(
        "Waves on a String",
        "Travelling and standing waves: wave speed, mode shapes, superposition, power, and energy transport.",
        topic="Waves",
        difficulty="Intermediate",
    )
st.caption("Units: T in N · μ in kg/m · L, λ, A, y in m · f in Hz · time in s · "
           "v in m/s · power in W · energy in J.")

# ----------------------------------------------------------------
# INPUTS, with the preset beside them
# ----------------------------------------------------------------
c_main, c_side = st.columns([3, 1], gap="large")

with c_side:
    st.markdown("**Preset wave**")
    st.selectbox("Load a preset", list(PRESETS), key="w_preset", on_change=apply_preset,
                 help="Fills every input with a worked example. Choose Custom to type your own values.")
    current = PRESETS.get(st.session_state.get("w_preset"))
    if current is None:
        st.caption("Custom: the boxes on the left are used as typed.")
    else:
        st.caption(current["desc"])

with c_main:
    with section("String and medium", "Input",
                 "Tension and linear density set the wave speed v = √(T/μ). The length sets the "
                 "standing-wave modes.", expanded=True):
        m1, m2 = st.columns(2)
        with m1:
            T_ten = synced_input("Tension T (N)", "w_T", 1.0, 200.0, 40.0, 0.5, "%.1f", HELP_T)
        with m2:
            mu = synced_input("Linear density μ (kg/m)", "w_mu", 0.001, 0.1, 0.010, 0.001,
                              "%.4f", HELP_MU)
        L = synced_input("Length L (m)", "w_L", 0.1, 5.0, 1.0, 0.05, "%.2f", HELP_L)

    with section("Wave and mode", "Input",
                 "Amplitude, the travelling-wave frequency, phase and direction, the phase "
                 "difference used in the superposition, the standing-wave mode n, and the "
                 "snapshot time.", expanded=True):
        r1, r2 = st.columns(2)
        with r1:
            A = synced_input("Amplitude A (m)", "w_A", 0.001, 0.1, 0.020, 0.001, "%.3f", HELP_A)
        with r2:
            f_trav = synced_input("Travelling frequency f (Hz)", "w_f", 1.0, 500.0, 50.0, 1.0,
                                  "%.1f", HELP_F)
        r3, r4 = st.columns(2)
        with r3:
            phi_deg = synced_input("Initial phase φ (°)", "w_phi", 0.0, 360.0, 0.0, 1.0, "%.0f",
                                   HELP_PHI)
        with r4:
            dphi_deg = synced_input("Phase difference Δφ (°)", "w_dphi", 0.0, 360.0, 90.0, 1.0,
                                    "%.0f", HELP_DPHI)
        r5, r6 = st.columns(2)
        with r5:
            n_mode = int(synced_input("Standing mode n", "w_n", 1, 10, 2, 1, "%.0f", HELP_N))
        with r6:
            snap = synced_input("Snapshot time (fraction of one period)", "w_tf", 0.0, 1.0, 0.25,
                                0.01, "%.2f", HELP_TF)
        direction = st.radio("Travelling direction", ["Right (+x)", "Left (−x)"], horizontal=True,
                             key="w_dir")

with section("Plot settings", "Input",
             "Choose which plots are drawn, then press Apply plot settings.", expanded=True):
    with st.form("waves_plots_form"):
        c_a, c_b, c_c, c_d, c_e, c_f = st.columns(6)
        show_snap = c_a.checkbox("Travelling snapshot", value=True, key="pl_snap",
                                 help="Displacement along the string at one instant.")
        show_space = c_b.checkbox("Space–time diagram", value=True, key="pl_space",
                                  help="Displacement as a colour map over x and t.")
        show_modes = c_c.checkbox("Mode shapes and standing snapshot", value=True, key="pl_modes",
                                  help="Fixed-end mode shapes, with nodes and antinodes labelled.")
        show_super = c_d.checkbox("Superposition", value=True, key="pl_super",
                                  help="Two travelling waves and their sum.")
        show_power = c_e.checkbox("Power plots", value=True, key="pl_power",
                                  help="Power against time, power along the string, and energy transfer.")
        show_energy = c_f.checkbox("Energy against time", value=True, key="pl_energy",
                                   help="Kinetic, potential and total energy of the standing mode.")
        st.form_submit_button("Apply plot settings", type="primary", width="stretch")

# ----------------------------------------------------------------
# Validation
# ----------------------------------------------------------------
errors = []
if T_ten <= 0:
    errors.append("Tension must be above 0 N. Enter T, for example 40 N.")
if mu <= 0:
    errors.append("Linear density must be above 0 kg/m. Enter μ, for example 0.01 kg/m.")
if L <= 0:
    errors.append("Length must be above 0 m. Enter L, for example 1 m.")
if A <= 0:
    errors.append("Amplitude must be above 0 m. Enter A, for example 0.02 m.")
if f_trav <= 0:
    errors.append("Frequency must be above 0 Hz. Enter f, for example 50 Hz.")
if errors:
    for msg_ in errors:
        st.error(msg_)
    st.stop()

# ----------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------
v = np.sqrt(T_ten / mu)
w = 2.0 * np.pi * f_trav
k = w / v
lam = v / f_trav
Tp = 1.0 / f_trav

f_n = n_mode * v / (2.0 * L)
w_n = 2.0 * np.pi * f_n
lam_n = 2.0 * L / n_mode
Tn = 1.0 / f_n

phi = np.radians(phi_deg)
dphi = np.radians(dphi_deg)
d = 1 if direction.startswith("Right") else -1
direction_txt = "right" if d > 0 else "left"
t_tr = snap * Tp
t_st = snap * Tn

P_avg = 0.5 * mu * v * w**2 * A**2          # magnitude of the average power, W
P_signed = d * P_avg                         # signed average (positive = towards +x)
P_peak = 2.0 * P_avg                         # peak instantaneous power of the travelling wave
E_std = mu * w_n**2 * A**2 * L              # total energy of the standing mode, J
P_st_peak = T_ten * A**2 * (n_mode * np.pi / L) * w_n   # peak of the standing-wave power, W
x_quarter = L / (4.0 * n_mode)              # a point where standing power is largest

# Superposition of two identical travelling waves (same direction)
A_r = 2.0 * A * abs(np.cos(dphi / 2.0))
tg_one = np.linspace(0.0, Tp, 400, endpoint=False)
xs_s = np.linspace(0.0, 3.0 * lam, 61)
Xs, Ts_s = np.meshgrid(xs_s, tg_one)
S_num = travelling(Xs, Ts_s, A, k, w, phi, d) + travelling(Xs, Ts_s, A, k, w, phi + dphi, d)
amp_num = float(np.max(np.abs(S_num)))

# ----------------------------------------------------------------
# Result sections
# ----------------------------------------------------------------
with section("Result status", "Essential",
             "The wave speed, the travelling-wave wavelength, and the frequency of the chosen "
             "standing mode.", expanded=False):
    st.success(f"**Travelling wave** moving {direction_txt} at v = {v:.2f} m/s, "
               f"λ = {lam:.4f} m, f = {f_trav:g} Hz. **Standing mode n = {n_mode}** "
               f"at f_n = {f_n:.3f} Hz.")

with section("Summary values", "Essential",
             "Wave speed, wavelength, frequencies and power at a glance.", expanded=True):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Wave speed v (m/s)", fmt(v, 2), help="v = √(T/μ)")
    k2.metric("Wavelength λ (m)", fmt(lam, 4), help="λ = v/f")
    k3.metric("Angular frequency ω (rad/s)", fmt(w, 3), help="ω = 2πf")
    k4.metric("Average power ⟨P⟩ (W)", fmt(P_avg, 4), help="⟨P⟩ = ½ μ v ω² A²")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Wave number k (rad/m)", fmt(k, 3), help="k = 2π/λ")
    j2.metric("Mode frequency f_n (Hz)", fmt(f_n, 3), help="f_n = n v / 2L")
    j3.metric("Standing-mode energy (J)", fmt(E_std, 6), help="E = μ ω_n² A² L")
    j4.metric("Nodes in mode n", str(n_mode + 1), help="Including the two fixed ends.")

# ----------------------------------------------------------------
# ANALYSIS SECTIONS
# ----------------------------------------------------------------
st.divider()

tab_trav, tab_stand, tab_sup, tab_energy, tab_eq = st.tabs([
    "🔴 Travelling Wave",
    "🔵 Standing Waves",
    "🟠 Superposition",
    "🟢 Power & Energy",
    "⚪ Derivations & Equations",
])

with tab_trav:
    with section("1. Snapshot of the travelling wave", "Essential",
                 "The displacement along the string at one instant, with the envelope ±A. "
                 "The whole pattern moves at speed v.", expanded=False):
        if not show_snap:
            off_msg("Travelling snapshot")
        else:
            xs = np.linspace(0.0, 3.0 * lam, 900)
            ys = travelling(xs, t_tr, A, k, w, phi, d)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
                ax.plot(xs, ys, color=C_WAVE, lw=2.6, label="y(x, t)")
                ax.plot(xs, np.full_like(xs, A), ls="--", color=p["dim"], lw=1.2, label="Envelope ±A")
                ax.plot(xs, np.full_like(xs, -A), ls="--", color=p["dim"], lw=1.2)
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-1.3 * A, 1.3 * A)
                style_ax(ax, "Position x (m)", "Displacement y (m)",
                         f"Travelling wave at t = {t_tr:.4f} s, moving {direction_txt}")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.caption(f"One wavelength λ = {lam:.4f} m is shown as a full cycle. "
                       f"Every point repeats after the period T = {Tp:.4f} s.")

    with section("2. Space–time diagram", "Important",
                 "Displacement as a colour map over position and time. Diagonal bands are "
                 "crests and troughs moving at speed v, and their tilt shows the direction.",
                 expanded=False):
        if not show_space:
            off_msg("Space–time diagram")
        else:
            xg2 = np.linspace(0.0, 3.0 * lam, 400)
            tg2 = np.linspace(0.0, 2.0 * Tp, 320)
            Z = travelling(xg2[None, :], tg2[:, None], A, k, w, phi, d)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
                im = ax.imshow(Z, extent=[0, 3.0 * lam, 0, 2.0 * Tp], origin="lower",
                               aspect="auto", cmap="RdBu_r", vmin=-A, vmax=A)
                cb = fig.colorbar(im, ax=ax)
                cb.set_label("y (m)")
                style_ax(ax, "Position x (m)", "Time t (s)", "Space–time displacement")
                ax.grid(False)
                fig.tight_layout()
                show(fig)

with tab_stand:
    with section("3. Mode shapes on the string", "Essential",
                 "Fixed-end modes sin(nπx/L). The chosen mode is drawn thick. Its nodes (zero "
                 "displacement) are marked N, and its antinodes (largest swing) are marked AN.",
                 expanded=False):
        if not show_modes:
            off_msg("Mode shapes")
        else:
            xl = np.linspace(0.0, L, 600)
            shown_modes = sorted({1, 2, 3, 4, n_mode})
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                for i, m in enumerate(shown_modes):
                    is_cur = m == n_mode
                    ax.plot(xl, np.sin(m * np.pi * xl / L),
                            color=MODE_COLORS[i % len(MODE_COLORS)],
                            lw=3.0 if is_cur else 1.2, alpha=1.0 if is_cur else 0.5,
                            label=f"n = {m}" + ("  (chosen)" if is_cur else ""))
                nodes = np.arange(0, n_mode + 1) * L / n_mode
                antis = (np.arange(n_mode) + 0.5) * L / n_mode
                ax.plot(nodes, np.zeros_like(nodes), "o", color=C_NODE, ms=8, zorder=5,
                        label="Nodes (N)")
                ax.plot(antis, np.sin(n_mode * np.pi * antis / L), "^", color=C_AN, ms=9,
                        zorder=5, label="Antinodes (AN)")
                for xn in nodes:
                    ax.annotate("N", (xn, 0), textcoords="offset points", xytext=(0, -18),
                                ha="center", fontsize=10, fontweight="bold", color=C_NODE)
                for xa in antis:
                    ya = np.sin(n_mode * np.pi * xa / L)
                    ax.annotate("AN", (xa, ya), textcoords="offset points",
                                xytext=(0, 10) if ya >= 0 else (0, -18),
                                ha="center", fontsize=10, fontweight="bold", color=C_AN)
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-1.45, 1.45)
                style_ax(ax, "Position x (m)", "Normalised shape sin(nπx/L)", "Fixed-end mode shapes")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)

    with section("4. Standing-wave snapshot", "Essential",
                 "y(x, t) = 2A sin(nπx/L) cos(ω_n t). Every point oscillates in step, and the "
                 "envelope shows the largest swing at each position. Nodes and antinodes are labelled.",
                 expanded=False):
        if not show_modes:
            off_msg("Standing snapshot")
        else:
            xl2 = np.linspace(0.0, L, 900)
            y_st = standing(xl2, t_st, A, L, n_mode, w_n)
            env = 2.0 * A * np.sin(n_mode * np.pi * xl2 / L)
            nodes = np.arange(0, n_mode + 1) * L / n_mode
            antis = (np.arange(n_mode) + 0.5) * L / n_mode
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.plot(xl2, y_st, color=C_WAVE, lw=2.6, label=f"y(x, t) at t = {t_st:.4f} s")
                ax.plot(xl2, env, ls="--", color=p["dim"], lw=1.2, label="Envelope ±2A sin(nπx/L)")
                ax.plot(xl2, -env, ls="--", color=p["dim"], lw=1.2)
                ax.plot(nodes, np.zeros_like(nodes), "o", color=C_NODE, ms=8, zorder=5, label="Nodes")
                ax.plot(antis, standing(antis, t_st, A, L, n_mode, w_n), "^", color=C_AN,
                        ms=9, zorder=5, label="Antinodes")
                for xn in nodes:
                    ax.annotate("node", (xn, 0), textcoords="offset points", xytext=(0, -18),
                                ha="center", fontsize=9.5, fontweight="bold", color=C_NODE)
                for xa in antis:
                    ya = standing(xa, t_st, A, L, n_mode, w_n)
                    ax.annotate("antinode", (xa, ya), textcoords="offset points",
                                xytext=(0, 10) if ya >= 0 else (0, -18),
                                ha="center", fontsize=9.5, fontweight="bold", color=C_AN)
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-2.6 * A, 2.6 * A)
                style_ax(ax, "Position x (m)", "Displacement y (m)", "Standing wave snapshot")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Mode frequency f_n = n·v/(2L) (Hz)", [f"{f_n:.3f}"], True),
                ("Standing wavelength λ_n = 2L/n (m)", [f"{lam_n:.4f}"], False),
                ("Period of the mode (s)", [f"{Tn:.5f}"], False),
                ("Nodes, including the two fixed ends", [str(n_mode + 1)], False),
                ("Antinodes", [str(n_mode)], False),
            ]), unsafe_allow_html=True)

with tab_sup:
    with section("5. Superposition of two travelling waves", "Core",
                 "Two identical waves moving the same way, offset by Δφ. Their sum has "
                 "amplitude 2A|cos(Δφ/2)|: in step they reinforce, and out of step they cancel.",
                 expanded=False):
        if not show_super:
            off_msg("Superposition")
        else:
            xs2 = np.linspace(0.0, 3.0 * lam, 900)
            y1 = travelling(xs2, t_tr, A, k, w, phi, d)
            y2 = travelling(xs2, t_tr, A, k, w, phi + dphi, d)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.plot(xs2, y1, color=C_WAVE, lw=1.4, alpha=0.7, label="Wave 1")
                ax.plot(xs2, y2, color=C_SECOND, lw=1.4, alpha=0.7,
                        label=f"Wave 2 (Δφ = {dphi_deg:.0f}°)")
                ax.plot(xs2, y1 + y2, color=p["text"], lw=2.8, label="Sum")
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-2.3 * A, 2.3 * A)
                style_ax(ax, "Position x (m)", "Displacement y (m)",
                         f"Superposition at t = {t_tr:.4f} s")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Amplitude of one wave A (m)", [f"{A:.4f}"], False),
                ("Predicted amplitude 2A|cos(Δφ/2)| (m)", [f"{A_r:.5f}"], True),
                ("Numerical amplitude of the sum (m)", [f"{amp_num:.5f}"], True),
                ("Intensity ratio (sum/single)²", [f"{(A_r / A) ** 2:.3f}"], False),
            ]), unsafe_allow_html=True)

with tab_energy:
    with section("6. Power at a point against time (travelling wave)", "Essential",
                 "Instantaneous power at x = 0. It never changes sign, it peaks at 2⟨P⟩, and "
                 "its average is ⟨P⟩. The dashed line marks the average.", expanded=False):
        if not show_power:
            off_msg("Power plots")
        else:
            tpw = np.linspace(0.0, 2.0 * Tp, 800)
            p0 = travelling_power(0.0, tpw, T_ten, A, k, w, phi, d)
            lo = min(0.0, float(p0.min()))
            hi = max(0.0, float(p0.max()))
            pad = 0.15 * max(hi - lo, 1e-12)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.fill_between(tpw, p0, 0, color=C_WAVE, alpha=0.15)
                ax.plot(tpw, p0, color=C_WAVE, lw=2.6, label="Instantaneous power P(0, t)")
                ax.axhline(P_signed, ls="--", color=C_SECOND, lw=1.8,
                           label=f"Average ⟨P⟩ = {P_signed:.4f} W")
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(lo - pad, hi + pad)
                style_ax(ax, "Time t (s)", "Power P (W)", "Power at x = 0 over two periods")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.caption("The power oscillates at twice the wave frequency. The string pushes its "
                       "neighbour sideways with force T·∂y/∂x, and the rate of work is that force "
                       "times the transverse speed ∂y/∂t. The two factors peak at different "
                       "moments, so the power swings between 0 and 2⟨P⟩ and averages ⟨P⟩.")

    with section("7. Power along the string at one instant", "Essential",
                 "Left: the travelling wave's power at every point. Right: the standing wave's "
                 "power, with nodes and antinodes labelled. Positive means energy flows toward +x.",
                 expanded=False):
        if not show_power:
            off_msg("Power plots")
        else:
            xp_t = np.linspace(0.0, 2.0 * lam, 600)
            pt_snap = travelling_power(xp_t, t_tr, T_ten, A, k, w, phi, d)
            xp_s = np.linspace(0.0, L, 800)
            ps_snap = standing_power(xp_s, t_st, T_ten, A, L, n_mode, w_n)
            with st.container(border=True):
                fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=120)
                axl.fill_between(xp_t, pt_snap, 0, color=C_WAVE, alpha=0.15)
                axl.plot(xp_t, pt_snap, color=C_WAVE, lw=2.4, label="P(x, t)")
                axl.axhline(P_signed, ls="--", color=C_SECOND, lw=1.8, label="⟨P⟩")
                axl.axhline(0, color=p["border"], lw=1.0)
                style_ax(axl, "Position x (m)", "Power P (W)", f"Travelling wave, t = {t_tr:.4f} s")
                style_legend(axl, loc="upper right", fontsize=9)

                axr.plot(xp_s, ps_snap, color=C_SECOND, lw=2.4, label="P(x, t)")
                axr.axhline(0, color=p["border"], lw=1.0, label="⟨P⟩ = 0")
                nodes_p = np.arange(0, n_mode + 1) * L / n_mode
                antis_p = (np.arange(n_mode) + 0.5) * L / n_mode
                for xn in nodes_p:
                    axr.axvline(xn, color=C_NODE, ls=":", lw=1.2)
                    axr.annotate("node", (xn, 0), textcoords="offset points", xytext=(3, 6),
                                 fontsize=9, color=C_NODE, fontweight="bold")
                for xa in antis_p:
                    axr.axvline(xa, color=C_AN, ls=":", lw=1.2)
                    axr.annotate("antinode", (xa, 0), textcoords="offset points", xytext=(3, 6),
                                 fontsize=9, color=C_AN, fontweight="bold")
                axr.set_ylim(-1.25 * P_st_peak, 1.25 * P_st_peak)
                style_ax(axr, "Position x (m)", "Power P (W)", f"Standing wave, t = {t_st:.4f} s")
                style_legend(axr, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.caption("In the standing wave, power is zero at every node and every antinode. "
                       "Between them, energy moves toward a node in one half of each segment and "
                       "away from it in the other half, so the net flow is zero.")

    with section("8. How energy is transferred", "Important",
                 "The running total of energy that passes x = 0. For the travelling wave it grows "
                 "in a straight line at ⟨P⟩, so energy keeps moving along the string.",
                 expanded=False):
        if not show_power:
            off_msg("Power plots")
        else:
            tc = np.linspace(0.0, 3.0 * Tp, 1500)
            pc = travelling_power(0.0, tc, T_ten, A, k, w, phi, d)
            Ec = cumulative(pc, tc)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.plot(tc, Ec, color=C_WAVE, lw=2.6, label="Energy passed x = 0 (running total)")
                ax.plot(tc, P_signed * tc, ls="--", color=C_SECOND, lw=1.8,
                        label="⟨P⟩ · t (steady-state rate)")
                ax.axhline(0, color=p["border"], lw=1.0)
                style_ax(ax, "Time t (s)", "Energy E (J)", "Energy delivered past x = 0")
                style_legend(ax, loc="upper left", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Energy passed x = 0 per period, ⟨P⟩·T (J)", [f"{P_signed * Tp:.6f}"], True),
                ("Energy passed x = 0 per second, ⟨P⟩ (J/s)", [f"{P_signed:.4f}"], False),
                ("Energy per wavelength, ⟨P⟩·λ/v (J)", [f"{P_signed * lam / v:.6f}"], False),
            ]), unsafe_allow_html=True)
            st.caption("Each point on the string moves up and down but does not travel along "
                       "the string. The energy does: it moves forward as each section of string "
                       "pulls on the next, at speed v.")

    with section("9. Power of the standing wave against time", "Important",
                 "At a point a quarter of the way from a node to an antinode, the power swings "
                 "positive and negative with zero average. Power is zero at nodes and antinodes.",
                 expanded=False):
        if not show_power:
            off_msg("Power plots")
        else:
            tps = np.linspace(0.0, 2.0 * Tn, 800)
            ps_q = standing_power(x_quarter, tps, T_ten, A, L, n_mode, w_n)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.fill_between(tps, ps_q, 0, color=C_SECOND, alpha=0.15)
                ax.plot(tps, ps_q, color=C_SECOND, lw=2.6,
                        label=f"P(x, t) at x = L/4n = {x_quarter:.3f} m")
                ax.axhline(0, color=p["border"], lw=1.2, label="Average ⟨P⟩ = 0")
                ax.set_ylim(-1.25 * P_st_peak, 1.25 * P_st_peak)
                style_ax(ax, "Time t (s)", "Power P (W)", "Standing-wave power at one point")
                style_legend(ax, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig)
            st.caption("Energy sloshes back and forth: it flows toward the node for half a "
                       "period and back again for the other half. Nothing is transported on "
                       "average, which is why a standing wave carries no net power.")

    with section("10. Energy in the standing mode", "Important",
                 "Kinetic energy (from the velocity) and potential energy (from the slope) "
                 "trade places each period. Their sum stays at μω_n²A²L.", expanded=False):
        if not show_energy:
            off_msg("Energy against time")
        else:
            tt = np.linspace(0.0, Tn, 240)
            xe = np.linspace(0.0, L, 801)
            KE_t = np.empty_like(tt)
            PE_t = np.empty_like(tt)
            for i, ti in enumerate(tt):
                KE_t[i], PE_t[i] = standing_energy(xe, ti, A, L, n_mode, w_n, T_ten, mu)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.plot(tt, KE_t, color=C_SECOND, lw=2.2, label="Kinetic energy")
                ax.plot(tt, PE_t, color=C_WAVE, lw=2.2, label="Potential energy")
                ax.plot(tt, KE_t + PE_t, color=p["text"], lw=2.6, label="Total")
                style_ax(ax, "Time t (s)", "Energy (J)", "Energy against time in one period")
                style_legend(ax, loc="center right", fontsize=9)
                fig.tight_layout()
                show(fig)

    with section("11. Conservation and accuracy checks", "Core",
                 "Independent checks: the wave equation by finite differences, the power average, "
                 "the energy transferred per period, the standing-wave net power, the node count, "
                 "energy conservation, and the superposition amplitude and identity.", expanded=False):
        # (a) wave equation residual on a finite-difference space–time grid
        nxc, ntc = 600, 600
        xc = np.linspace(0.0, 3.0 * lam, nxc)
        tc2 = np.linspace(0.0, Tp, ntc, endpoint=False)
        dxc, dtc = xc[1] - xc[0], tc2[1] - tc2[0]
        Xg, Tg = np.meshgrid(xc, tc2)
        Yg = travelling(Xg, Tg, A, k, w, phi, d)
        Ytt = np.gradient(np.gradient(Yg, dtc, axis=0), dtc, axis=0)
        Yxx = np.gradient(np.gradient(Yg, dxc, axis=1), dxc, axis=1)
        inner = (slice(4, -4), slice(4, -4))
        res_wave = float(np.max(np.abs((Ytt - v**2 * Yxx)[inner]))
                         / (v**2 * np.max(np.abs(Yxx[inner]))))

        # (b) average power at x = 0 from the power formula, averaged over one period
        Pow = travelling_power(0.0, tg_one, T_ten, A, k, w, phi, d)
        P_num = float(np.mean(Pow))
        err_pow = abs(P_num - P_signed) / abs(P_signed)

        # (c) energy passed x = 0 in one period: integral of P vs ⟨P⟩·T
        tcum = np.linspace(0.0, Tp, 4001)
        E_period_num = float(trap(travelling_power(0.0, tcum, T_ten, A, k, w, phi, d), tcum))
        E_period_an = P_signed * Tp
        err_Ep = abs(E_period_num - E_period_an) / abs(E_period_an)

        # (d) standing-wave net power over one period at a quarter point should be zero
        ts_s = np.linspace(0.0, Tn, 4001)
        net_st = float(trap(standing_power(x_quarter, ts_s, T_ten, A, L, n_mode, w_n), ts_s))
        net_ok = abs(net_st) < 1e-3 * P_st_peak * Tn

        # (e) interior nodes of the standing mode, counted on a grid between the ends
        xf = (np.arange(4000) + 0.5) * L / 4000
        Yf = np.sin(n_mode * np.pi * xf / L)
        n_int = int(np.count_nonzero(np.sign(Yf[:-1]) * np.sign(Yf[1:]) < 0))

        # (f) standing energy from the string integrals, at t = 0 and t = T/8
        xe2 = np.linspace(0.0, L, 2001)
        KE0, PE0 = standing_energy(xe2, 0.0, A, L, n_mode, w_n, T_ten, mu)
        KE1, PE1 = standing_energy(xe2, Tn / 8.0, A, L, n_mode, w_n, T_ten, mu)
        E0, E1 = KE0 + PE0, KE1 + PE1
        err_E = abs(E0 - E_std) / E_std
        err_cons = abs(E1 - E0) / E0

        # (g) superposition amplitude
        amp_err = abs(amp_num - A_r)

        # (h) left + right travelling waves = 2A sin(kx) cos(ωt)
        xq = np.linspace(0.0, 3.0 * lam, 300)
        tq = np.linspace(0.0, Tp, 200)
        Xq, Tq = np.meshgrid(xq, tq)
        lr = travelling(Xq, Tq, A, k, w, 0.0, +1) + travelling(Xq, Tq, A, k, w, 0.0, -1)
        err_id = float(np.max(np.abs(lr - 2.0 * A * np.sin(k * Xq) * np.cos(w * Tq))))

        rows_chk = [
            ("Wave equation y_tt = v²·y_xx (finite differences, relative residual)",
             ["0", f"{res_wave:.2e}", check_mark(res_wave < 2e-3)], True),
            ("Average power ⟨P⟩ (W), numerical average of P(0, t) over a period",
             [f"{P_signed:.4f}", f"{P_num:.4f}", check_mark(err_pow < 0.01)], False),
            ("Energy passed x = 0 per period (J), integral of P vs ⟨P⟩·T",
             [f"{E_period_an:.6f}", f"{E_period_num:.6f}", check_mark(err_Ep < 0.01)], False),
            ("Standing wave: net power over a period at a quarter point (J)",
             ["0", f"{net_st:.2e}", check_mark(net_ok)], False),
            ("Interior nodes of mode n (should be n − 1)",
             [str(n_mode - 1), str(n_int), check_mark(n_int == n_mode - 1)], False),
            ("Standing energy μω_n²A²L (J), from the string integrals",
             [f"{E_std:.6e}", f"{E0:.6e}", check_mark(err_E < 1e-3)], False),
            ("Energy conserved: total at t = T/8 equals total at t = 0 (J)",
             [f"{E0:.6e}", f"{E1:.6e}", check_mark(err_cons < 1e-3)], False),
            ("Superposition amplitude 2A|cos(Δφ/2)| (m)",
             [f"{A_r:.5f}", f"{amp_num:.5f}", check_mark(amp_err < 1e-3 * A)], False),
            ("Left + right waves = 2A sin(kx) cos(ωt), maximum error (m)",
             ["0", f"{err_id:.2e}", check_mark(err_id < 1e-9)], False),
        ]
        st.markdown(results_table(["Check", "Expected", "Measured", "Verdict"], rows_chk),
                    unsafe_allow_html=True)
        st.caption("The power rows use the formula P = −T·∂y/∂x·∂y/∂t, integrated numerically, "
                   "so they test the algebra behind ⟨P⟩ = ½μvω²A². The energy checks use the string "
                   "integrals, not the closed-form total. The wave-equation residual measures "
                   "discretisation error only.")

with tab_eq:
    with section("Full equation list", "Optional",
                 "Every equation used on this page.", expanded=False):
        st.markdown("**1. Wave equation**")
        st.latex(r"\frac{\partial^2 y}{\partial t^2} = v^2\,\frac{\partial^2 y}{\partial x^2}, \qquad v = \sqrt{\frac{T}{\mu}}")
        st.markdown("**2. Travelling wave**")
        st.latex(r"y(x,t) = A\sin(kx - \omega t + \varphi), \qquad k = \frac{2\pi}{\lambda}, \quad \omega = 2\pi f, \quad v = \frac{\omega}{k} = f\lambda")
        st.markdown("**3. Instantaneous power along the string**")
        st.latex(r"P(x,t) = -T\,\frac{\partial y}{\partial x}\,\frac{\partial y}{\partial t}")
        st.markdown("**4. Power of the travelling wave**")
        st.latex(r"P(x,t) = d\,T A^2 k\omega\cos^2(kx - d\omega t + \varphi), \qquad \langle P\rangle = \tfrac{1}{2}\mu v\omega^2 A^2")
        st.markdown("**5. Standing wave with fixed ends**")
        st.latex(r"y(x,t) = 2A\sin\!\left(\frac{n\pi x}{L}\right)\cos(\omega_n t), \qquad f_n = \frac{n v}{2L}, \qquad \lambda_n = \frac{2L}{n}")
        st.markdown("**6. Power of the standing wave**")
        st.latex(r"P(x,t) = T A^2\frac{n\pi}{L}\,\omega_n\,\sin\!\left(\frac{2n\pi x}{L}\right)\sin(2\omega_n t), \qquad \langle P\rangle = 0")
        st.markdown("**7. Nodes and antinodes**")
        st.latex(r"\text{nodes: } x_j = \frac{jL}{n}\ (j = 0,\dots,n), \qquad \text{antinodes: } x_j = \frac{(2j+1)L}{2n}")
        st.markdown("**8. Superposition of two identical waves**")
        st.latex(r"y_1 + y_2 = 2A\cos\!\left(\frac{\Delta\varphi}{2}\right)\sin\!\left(kx - \omega t + \varphi + \frac{\Delta\varphi}{2}\right)")
        st.latex(r"A_{\text{resultant}} = 2A\left|\cos\frac{\Delta\varphi}{2}\right|")
        st.markdown("**9. Energy of the standing mode**")
        st.latex(r"E_k = \tfrac{1}{2}\mu\int_0^L \left(\frac{\partial y}{\partial t}\right)^2 dx, \qquad E_p = \tfrac{1}{2}T\int_0^L \left(\frac{\partial y}{\partial x}\right)^2 dx, \qquad E = \mu\,\omega_n^2 A^2 L")
        st.markdown("**10. Symbols and units**")
        st.markdown(
            "| Symbol | Meaning | Unit |\n"
            "|---|---|---|\n"
            "| $T$ | string tension | N |\n"
            "| $\\mu$ | linear density | kg/m |\n"
            "| $v$ | wave speed | m/s |\n"
            "| $A$ | amplitude | m |\n"
            "| $k$, $\\omega$ | wave number, angular frequency | rad/m, rad/s |\n"
            "| $\\lambda$, $f$ | wavelength, frequency | m, Hz |\n"
            "| $P$, $\\langle P\\rangle$ | instantaneous and average power | W |\n"
            "| $L$ | string length (fixed ends) | m |\n"
            "| $n$ | mode number | dimensionless |\n"
        )

render_footer()
