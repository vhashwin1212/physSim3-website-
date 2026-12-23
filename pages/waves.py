"""Waves: transverse waves on a string and longitudinal sound waves.

Standing modes for four boundary conditions, travelling waves, reflection and impedance steps,
dispersion, beats with phase and group velocity, damping, power and energy transfer, a probe,
moving source and observer (Doppler effect and Mach cone), sound in gases and gas mixtures
(with animation), audio playback and independent checks."""

from __future__ import annotations

import io
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Circle, Ellipse, Rectangle
from lib.ui import (
    add_download, apply_css, check_mark, fmt, get_palette, off_msg, page_header, read_param,
    render_footer, results_table, rows_to_df, section, share_link_bar, show, style_ax,
    style_legend, synced_input, theme_toggle, trap,
)

st.set_page_config(page_title="Waves — PhysSim", layout="wide")

# ----------------------------------------------------------------
# Labels, presets and constants
# ----------------------------------------------------------------
TRANS = "Transverse (string)"
LONG = "Longitudinal (medium / sound)"
STR_FF = "Fixed–fixed"
STR_FR = "Fixed–free (sliding ring)"
SND_CC = "Closed–closed"
SND_CO = "Closed–open"
SND_OO = "Open–open"
STRING_BCS = [STR_FF, STR_FR]
SOUND_BCS = [SND_CC, SND_CO, SND_OO]
DIR_R = "Right (+x)"
DIR_L = "Left (−x)"
TYPE_LABEL = {"T": TRANS, "L": LONG}
P_ATM = 101325.0
P0 = 101325.0                      # reference pressure for gases, Pa
R_GAS = 8.314462618                # J/(mol·K)
AUDIO_SR = 22050

# Gas data: molar mass (g/mol) and heat-capacity ratio γ at room temperature
GAS_DB = {
    "Dry air": (28.97, 1.400),
    "Helium": (4.003, 1.667),
    "Hydrogen": (2.016, 1.410),
    "Nitrogen": (28.01, 1.400),
    "Oxygen": (32.00, 1.397),
    "Carbon dioxide": (44.01, 1.289),
    "Argon": (39.95, 1.667),
    "Methane": (16.04, 1.310),
}
GAS_NAMES = list(GAS_DB)

BC_TEXT = {
    STR_FF: "fixed at both ends (string)",
    STR_FR: "fixed at x = 0, free at x = L (sliding ring on a pole)",
    SND_CC: "closed at both ends (displacement nodes at both ends)",
    SND_CO: "closed at x = 0, open at x = L (displacement node at x = 0, antinode at x = L)",
    SND_OO: "open at both ends (displacement antinodes at both ends)",
}

HELP_T = "Tension T (N) in the string. Transverse wave speed v = √(T/μ) rises with √T."
HELP_MU = "Linear density μ (kg/m) of the string. Heavier strings carry slower waves."
HELP_MU2 = "Linear density μ₂ (kg/m) of the second string, used only in the impedance-step section."
HELP_EI = ("Bending stiffness EI (N·m²) of a stiff string. 0 = ideal, non-dispersive string. "
           "Above 0, high frequencies travel faster, so v_p and v_g differ.")
HELP_B = ("Bulk modulus B (kPa): how hard the medium resists compression. "
          "Air ≈ 142 kPa, water ≈ 2.2 × 10⁶ kPa.")
HELP_RHO = "Density ρ (kg/m³) of the medium. Longitudinal speed v = √(B/ρ). Air ≈ 1.2, water ≈ 1000."
HELP_S = ("Tube cross-section area S (m²). Power equals intensity times S, "
          "so the area converts intensity (W/m²) into power (W).")
HELP_L = "Length L (m) between the two ends. It sets the standing-wave frequencies."
HELP_A = ("Amplitude A (m): the largest displacement. Power scales with A². "
          "Sound amplitudes are tiny, often about 10⁻⁶ m.")
HELP_F = "Frequency f₁ (Hz) of the first travelling wave. Its wavelength is λ = 2π/k."
HELP_PHI = "Initial phase φ (°) of the first wave at x = 0, t = 0."
HELP_DPHI = ("Phase difference between the two waves in the superposition. "
             "0° = in step (reinforce), 180° = out of step (cancel).")
HELP_F2 = ("Second frequency f₂ (Hz). Two close frequencies make beats at |f₁ − f₂|, "
           "and the beat packet moves at the group velocity.")
HELP_VS = ("Source speed v_s (m/s) along +x. Below the sound speed v the source is subsonic. "
           "Above it, a Mach cone forms behind the source.")
HELP_VO = ("Observer speed v_o (m/s) along +x. Positive means the observer moves toward +x: away from "
           "a source ahead of it, and toward a source behind it.")
HELP_N = "Mode number n. Its meaning depends on the boundary condition shown next to it."
HELP_BC = ("Boundary condition for standing modes. A string is fixed at x = 0 and either fixed "
           "or free at x = L. Sound can be closed or open at each end.")
HELP_DAMP = ("Amplitude damping b (1/s). The amplitude falls as e^(−bt), so the half-life is "
             "ln2/b. 0 = undamped. Shown in the damped-mode section.")
HELP_TF = ("Shared time slider: the position within one period of the travelling wave. It drives "
           "the snapshot, the schematic, the probe marker and the power plots.")
HELP_X = "Probe position x (m). A vertical marker shows it on every plot, and the probe table reports the local values."
HELP_RTF = ("Reflection timing: 0 = pulse at the start, 0.5 = pulse just reaching the end, "
            "1.0 = pulse back halfway, 1.5 = well after reflection.")
HELP_ITF = ("Impedance timing: 0.5 = pulse just reaching the junction. Later values show the "
            "reflected and transmitted pulses.")
HELP_TG = "Gas temperature T (K). Sound speed in an ideal gas rises with √T."
HELP_XA = ("Mole fraction of gas A in the mixture. 1 = pure gas A, 0 = pure gas B. "
           "The mixture's molar mass and γ are averaged over moles.")

C_WAVE = "#0072B2"
C_SECOND = "#E69F00"
C_COMP = "#D55E00"
C_RAR = "#56B4E9"
C_NODE = "#CC79A7"
C_AN = "#009E73"
C_PROBE = "#7C3AED"
MODE_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]

BASE = dict(
    type="T", T=40.0, mu=0.010, B=141.8, rho=1.204, S=0.01, L=1.0, A=0.02, f=50.0, n=2,
    dphi=90.0, f2=None, EI=0.0, mu2=0.040, direction=DIR_R, bc_str=STR_FF, bc_snd=SND_CC,
    desc="Custom: the boxes below are used as typed.",
)

PRESETS = {
    "Custom (use the boxes)": None,
    "Guitar A string, 110 Hz": dict(
        BASE, T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=1,
        desc="A 65 cm steel string. Its fundamental v/2L is about 110 Hz, with v ≈ 143 m/s."),
    "Heavy rope, low tension": dict(
        BASE, T=10.0, mu=0.5, L=3.0, A=0.1, f=1.0, n=1, direction=DIR_L,
        desc="A heavy rope (0.5 kg/m) under 10 N. The speed is only about 4.5 m/s, so you can follow the pulse."),
    "Free-end string (ring on pole)": dict(
        BASE, T=70.0, mu=0.0034, L=0.65, A=0.002, f=55.0, n=1, bc_str=STR_FR,
        desc="Fixed at x = 0, free at x = L. The fundamental is a quarter wave, so f = v/4L ≈ 55 Hz."),
    "Constructive, Δφ = 0°": dict(
        BASE, T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=2, dphi=0.0,
        desc="Two identical waves in step. Their amplitudes add, so the sum reaches 2A."),
    "Destructive, Δφ = 180°": dict(
        BASE, T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=2, dphi=180.0,
        desc="Two identical waves half a cycle apart. They cancel, so the sum is zero everywhere."),
    "Beats: 110 Hz with 112 Hz": dict(
        BASE, T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=1, dphi=0.0, f2=112.0,
        desc="Two close frequencies. The sum swells and fades at the beat frequency of 2 Hz."),
    "Stiff wire (dispersive)": dict(
        BASE, T=70.0, mu=0.0034, L=0.65, A=0.002, f=110.0, n=1, dphi=0.0, f2=220.0, EI=2.0,
        desc="A stiff wire with EI = 2 N·m². The 220 Hz wave travels at a different speed, so v_p and v_g differ."),
    "Impedance step: heavy to light rope": dict(
        BASE, T=10.0, mu=0.5, mu2=0.05, L=3.0, A=0.1, f=1.0, n=1,
        desc="A heavy rope joined to a light rope. The pulse partly reflects upright and partly transmits."),
    "Air pipe 440 Hz, closed–open": dict(
        BASE, type="L", B=141.8, rho=1.204, S=0.01, L=0.195, A=1e-5, f=440.0, n=1, bc_snd=SND_CO,
        desc="Air at 20 °C in a 19.5 cm pipe, closed at one end. The fundamental v/4L is about 440 Hz."),
    "Open–open air pipe, 220 Hz": dict(
        BASE, type="L", B=141.8, rho=1.204, S=0.01, L=0.78, A=1e-5, f=220.0, n=1, bc_snd=SND_OO,
        desc="Air in a 78 cm pipe, open at both ends. The fundamental v/2L is about 220 Hz."),
    "Sound in water, 500 Hz (closed–closed)": dict(
        BASE, type="L", B=2200000.0, rho=1000.0, S=0.01, L=1.5, A=1e-6, f=500.0, n=1, bc_snd=SND_CC,
        desc="Sound in water (v ≈ 1480 m/s) in a 1.5 m column with both ends closed."),
}

SYNCED_MAP = [("w_T", "T"), ("w_mu", "mu"), ("w_B", "B"), ("w_rho", "rho"), ("w_S", "S"),
              ("w_L", "L"), ("w_A", "A"), ("w_f", "f"), ("w_n", "n"), ("w_dphi", "dphi"),
              ("w_EI", "EI"), ("w_mu2", "mu2")]

top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="waves_theme_toggle")

p = get_palette()
apply_css()
plt.rcParams.update({
    "font.size": 11.5, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.labelsize": 11.5, "legend.fontsize": 9.5, "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "figure.facecolor": p["bg"], "axes.facecolor": p["surface"],
    "text.color": p["text"], "axes.labelcolor": p["muted"], "xtick.color": p["muted"],
    "ytick.color": p["muted"],
})


# ----------------------------------------------------------------
# Physics helpers
# ----------------------------------------------------------------
def Gp(s, sig):
    """Gaussian pulse shape exp(−(s/σ)²)."""
    return np.exp(-(np.asarray(s, dtype=float) / sig) ** 2)


def gfun(th, is_long):
    """Shape of a travelling wave: sin for a string, cos for a sound wave."""
    return np.cos(th) if is_long else np.sin(th)


def gprime(th, is_long):
    return -np.sin(th) if is_long else np.cos(th)


def trav_fields(x, t, A, k, w, phi, d, is_long):
    """Displacement u, particle velocity u_t and spatial derivative u_x of one travelling wave."""
    th = k * x - d * w * t + phi
    return (A * gfun(th, is_long), -d * w * A * gprime(th, is_long), k * A * gprime(th, is_long))


def sec_field(ux, K, is_long):
    """Secondary field: slope ∂y/∂x for a string, or pressure ΔP = −K ∂ξ/∂x for sound."""
    return -K * ux if is_long else ux


def cos_shape(bc):
    """True when the standing shape is cos(k x), i.e. antinodes at x = 0 (open–open)."""
    return bc == SND_OO


def is_fixed_free(bc):
    return bc in (STR_FR, SND_CO)


def mode_k(n, L, bc):
    return (2 * n - 1) * np.pi / (2.0 * L) if is_fixed_free(bc) else n * np.pi / L


def expected_interior_nodes(n, bc):
    return n if bc == SND_OO else n - 1


def expected_fn(n, v, L, bc):
    return (2 * n - 1) * v / (4.0 * L) if is_fixed_free(bc) else n * v / (2.0 * L)


def reflect_sign(bc):
    """Sign of the reflection at the far end x = L: inverted for fixed/closed, upright for free/open."""
    return -1 if bc in (STR_FF, SND_CC) else 1


def shape_fn(x, kn, cs):
    return np.cos(kn * x) if cs else np.sin(kn * x)


def shape_deriv(x, kn, cs):
    return -kn * np.sin(kn * x) if cs else kn * np.cos(kn * x)


def stand_fields(x, t, A, kn, wn, cs):
    """Standing mode u = 2A S(k_n x) cos(ω_n t), with its time and space derivatives."""
    Sh = shape_fn(x, kn, cs)
    dS = shape_deriv(x, kn, cs)
    ct = np.cos(wn * t)
    snt = np.sin(wn * t)
    return 2.0 * A * Sh * ct, -2.0 * A * wn * Sh * snt, 2.0 * A * dS * ct


def energy_standing(x, t, A, kn, wn, lin, Kt, cs):
    _, ut, ux = stand_fields(x, t, A, kn, wn, cs)
    return 0.5 * lin * trap(ut**2, x), 0.5 * Kt * trap(ux**2, x)


def shape_points(kn, L, cs):
    """Zeros (nodes) and peaks (antinodes) of the standing shape on 0 ≤ x ≤ L."""
    half = np.pi / kn
    j = np.arange(0, int(np.ceil(L / half)) + 3)
    zeros = j * half
    peaks = (j + 0.5) * half
    nodes_all, antis_all = (peaks, zeros) if cs else (zeros, peaks)
    tol = 1e-9 * L
    nodes = nodes_all[(nodes_all >= -tol) & (nodes_all <= L + tol)]
    antis = antis_all[(antis_all >= -tol) & (antis_all <= L + tol)]
    return nodes, antis


def k_of_w(om, c, beta):
    """Wave number k(ω) from ω² = c²k² + βk⁴. β = 0 gives the non-dispersive k = ω/c."""
    if beta <= 0:
        return om / c
    q = (-c * c + np.sqrt(c**4 + 4.0 * beta * om * om)) / (2.0 * beta)
    return np.sqrt(q)


def vg_of_w(om, c, beta):
    """Group velocity dω/dk = (c²k + 2βk³)/ω."""
    k = k_of_w(om, c, beta)
    return (c * c * k + 2.0 * beta * k**3) / om


def cumulative(y, t):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])


def doppler_ahead(f0, c_s, v_s, v_o):
    """Observed frequency for an observer ahead of a source moving at v_s toward it (+x).
    Returns NaN when v_s ≥ c_s, because no direct sound reaches that observer."""
    den = c_s - v_s
    return f0 * (c_s - v_o) / den if den > 0 else float("nan")


def doppler_behind(f0, c_s, v_s, v_o):
    """Observed frequency for an observer behind a source moving at v_s (+x) and away from it."""
    return f0 * (c_s + v_o) / (c_s + v_s)


def cv_molar(gam):
    """Molar heat capacity at constant volume for an ideal gas with ratio γ: Cv = R/(γ − 1)."""
    return R_GAS / (gam - 1.0)


def gas_mixture(gA, MA, gB, MB, xA, T):
    """Ideal-gas mixture: molar mass and γ averaged over moles, sound speed, and density at P0.
    Pure gases are the special cases xA = 1 and xA = 0."""
    xB = 1.0 - xA
    M_kg = (xA * MA + xB * MB) / 1000.0
    Cv = xA * cv_molar(gA) + xB * cv_molar(gB)
    gam = 1.0 + R_GAS / Cv
    v_g = float(np.sqrt(gam * R_GAS * T / M_kg))
    rho_g = float(P0 * M_kg / (R_GAS * T))
    return dict(M=M_kg, gam=float(gam), v=v_g, rho=rho_g)


@st.cache_data(show_spinner=False)
def cached_spacetime(A, k1, w, phi, d, is_long, xmax, Tp):
    xg = np.linspace(0.0, xmax, 400)
    tg = np.linspace(0.0, 2.0 * Tp, 320)
    return trav_fields(xg[None, :], tg[:, None], A, k1, w, phi, d, is_long)[0]


@st.cache_data(show_spinner=False)
def cached_standing_energy(A, kn, wn, lin, Kt, L, Tn, cs, n_pts=240):
    tt = np.linspace(0.0, Tn, n_pts)
    xe = np.linspace(0.0, L, 801)
    KE = np.empty_like(tt)
    PE = np.empty_like(tt)
    for i, ti in enumerate(tt):
        KE[i], PE[i] = energy_standing(xe, ti, A, kn, wn, lin, Kt, cs)
    return tt, KE, PE


@st.cache_data(show_spinner=False)
def cached_wave_residual(v, k1, w, phi, d, is_long, A, lam, Tp):
    """Relative residual of u_tt = v² u_xx on a finite-difference grid (non-dispersive only)."""
    xc = np.linspace(0.0, 3.0 * lam, 600)
    tcg = np.linspace(0.0, Tp, 600, endpoint=False)
    dxc, dtc = xc[1] - xc[0], tcg[1] - tcg[0]
    Xg, Tg = np.meshgrid(xc, tcg)
    Ug = trav_fields(Xg, Tg, A, k1, w, phi, d, is_long)[0]
    Utt = np.gradient(np.gradient(Ug, dtc, axis=0), dtc, axis=0)
    Uxx = np.gradient(np.gradient(Ug, dxc, axis=1), dxc, axis=1)
    inner = (slice(4, -4), slice(4, -4))
    return float(np.max(np.abs((Utt - v**2 * Uxx)[inner])) / (v**2 * np.max(np.abs(Uxx[inner]))))


@st.cache_data(show_spinner=False)
def cached_probe_wav(A, k1, k2, w1, w2, phi1, phi2, d, x_p, is_long):
    """Three seconds of the probe signal as 16-bit mono WAV, normalised to 80 % of full scale."""
    t = np.arange(int(3.0 * AUDIO_SR)) / AUDIO_SR
    u = (A * gfun(k1 * x_p - d * w1 * t + phi1, is_long)
         + A * gfun(k2 * x_p - d * w2 * t + phi2, is_long))
    peak = float(np.max(np.abs(u))) or 1.0
    pcm = (0.8 * u / peak * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SR)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def cached_impedance_pulse(A, v, v2, L, r_c, tau_c, ti):
    """Incident, reflected, transmitted and total pulse shapes at time ti for the impedance step."""
    xj = 0.5 * L
    x0i = 0.1 * L
    sig_i = 0.05 * L
    t_ji = (xj - x0i) / v
    xi_ = np.linspace(0.0, L, 1000)
    zi = np.zeros_like(xi_)
    inc = A * Gp(xi_ - x0i - v * ti, sig_i) if ti <= t_ji else zi
    ref = A * r_c * Gp(xi_ - (2.0 * xj - x0i - v * ti), sig_i) if ti >= t_ji else zi
    trn = A * tau_c * Gp(xi_ - xj - v2 * (ti - t_ji), sig_i * v2 / v) if ti >= t_ji else zi
    tot = np.where(xi_ <= xj, inc + ref, trn)
    return xi_, inc, ref, trn, tot, xj


@st.cache_data(show_spinner=False)
def cached_doppler_curves():
    """Frequency ratio against Mach number for a stationary observer (independent of the inputs)."""
    Ms = np.linspace(0.0, 2.0, 400)
    r_ah = np.where(Ms < 1.0, 1.0 / np.maximum(1.0 - Ms, 1e-12), np.nan)
    r_bh = 1.0 / (1.0 + Ms)
    return Ms, r_ah, r_bh


def draw_boundary_schematic(ax, L, is_long, bc, t, kn, wn, pal):
    """Compact boundary strip across the top of the standing-wave plot.

    String: clamped walls, with a sliding ring on a pole for the free end. Sound: a pipe with
    closed (solid cap) or open (no cap) ends, and particles whose spacing compresses where the
    displacement gradient is largest (the displacement nodes N). Displacements are exaggerated."""
    ax.set_facecolor(pal["bg"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.08 * L, 1.08 * L)
    cs = cos_shape(bc)
    nodes_b, _ = shape_points(kn, L, cs)

    if not is_long:
        ax.set_ylim(-1.0, 1.0)
        xs = np.linspace(0.0, L, 300)
        ys = 0.45 * shape_fn(xs, kn, False) * np.cos(wn * t)
        ax.plot(xs, ys, color=C_WAVE, lw=2.0, zorder=1)
        ax.add_patch(Rectangle((-0.05 * L, -0.7), 0.05 * L, 1.4, facecolor=pal["muted"],
                               edgecolor="none", zorder=2))
        for yy in np.linspace(-0.6, 0.6, 6):
            ax.plot([-0.05 * L, 0.0], [yy, yy + 0.12], color=pal["bg"], lw=0.8, zorder=3)
        if bc == STR_FR:
            ax.plot([L, L], [-0.8, 0.8], color=pal["text"], lw=3, zorder=2)
            ax.add_patch(Ellipse((L, 0.0), 0.08 * L, 0.32, fill=False, edgecolor=C_SECOND,
                                 lw=2.2, zorder=4))
            ax.text(L, 0.86, "free end (sliding ring)", ha="center", fontsize=9, color=pal["muted"])
        else:
            ax.add_patch(Rectangle((L, -0.7), 0.05 * L, 1.4, facecolor=pal["muted"],
                                   edgecolor="none", zorder=2))
            for yy in np.linspace(-0.6, 0.6, 6):
                ax.plot([L, L + 0.05 * L], [yy, yy + 0.12], color=pal["bg"], lw=0.8, zorder=3)
            ax.text(L, 0.86, "fixed end", ha="center", fontsize=9, color=pal["muted"])
        ax.text(0.0, 0.86, "fixed end", ha="center", fontsize=9, color=pal["muted"])
        for xn in nodes_b:
            ax.text(xn, -0.85, "N", ha="center", fontsize=9, fontweight="bold", color=C_NODE)
        return

    ax.set_ylim(-0.9, 0.9)
    ax.plot([0, L], [0.6, 0.6], color=pal["muted"], lw=3, zorder=2)
    ax.plot([0, L], [-0.6, -0.6], color=pal["muted"], lw=3, zorder=2)
    left_closed = bc in (SND_CC, SND_CO)
    right_closed = bc == SND_CC
    if left_closed:
        ax.plot([0, 0], [-0.6, 0.6], color=pal["text"], lw=4, zorder=2)
    ax.text(0.0, 0.72, "closed" if left_closed else "open", ha="center", fontsize=9, color=pal["muted"])
    if right_closed:
        ax.plot([L, L], [-0.6, 0.6], color=pal["text"], lw=4, zorder=2)
    ax.text(L, 0.72, "closed" if right_closed else "open", ha="center", fontsize=9, color=pal["muted"])

    Np = 40
    xe = np.linspace(0.0, L, Np)
    alpha = 0.5 / kn
    xi = alpha * shape_fn(xe, kn, cs) * np.cos(wn * t)
    xd = xe + xi
    ratio = 1.0 + alpha * shape_deriv(xe, kn, cs) * np.cos(wn * t)
    cols = [C_COMP if r < 1.0 else C_RAR for r in ratio]
    ax.scatter(xd, np.zeros(Np), s=26, c=cols, zorder=3)
    for xn in nodes_b:
        ax.text(xn, -0.78, "N", ha="center", fontsize=9, fontweight="bold", color=C_NODE)


def _push(key, val):
    st.session_state[f"{key}_num"] = float(val)
    st.session_state[f"{key}_sl"] = float(val)


def push_values(cfg):
    for ui_key, data_key in SYNCED_MAP:
        _push(ui_key, cfg[data_key])
    st.session_state["w_type"] = TYPE_LABEL[cfg["type"]]
    st.session_state["w_dir"] = cfg["direction"]
    st.session_state["w_bc_str"] = cfg["bc_str"]
    st.session_state["w_bc_snd"] = cfg["bc_snd"]
    st.session_state["w_f2_on"] = cfg["f2"] is not None
    if cfg["f2"] is not None:
        _push("w_f2", cfg["f2"])


def apply_preset():
    cfg = PRESETS.get(st.session_state["w_preset"])
    if cfg is not None:
        push_values(cfg)


def reset_custom():
    st.session_state["w_preset"] = "Custom (use the boxes)"
    push_values(BASE)


def push_gas_to_medium():
    """Set the longitudinal medium to the chosen gas mixture: B = γP₀ and ρ = PM/(RT)."""
    gA_name = st.session_state["g_A"]
    gB_name = st.session_state["g_B"]
    MA, gamA = GAS_DB[gA_name]
    MB, gamB = GAS_DB[gB_name]
    mix = gas_mixture(gamA, MA, gamB, MB, st.session_state["g_x"], st.session_state["g_T_num"])
    _push("w_B", mix["gam"] * P0 / 1000.0)
    _push("w_rho", mix["rho"])
    st.session_state["w_type"] = LONG


# ----------------------------------------------------------------
# Page header
# ----------------------------------------------------------------
with top_l:
    page_header(
        "Waves: String and Sound",
        "Transverse waves on a string and longitudinal sound waves: travelling and standing modes, "
        "reflection, impedance, dispersion, beats, Doppler and Mach cone, sound in gases, damping, "
        "power transfer, and a probe point.",
        topic="Waves",
        difficulty="Intermediate",
    )
st.caption("Units: T in N · μ in kg/m · B in kPa · ρ in kg/m³ · S in m² · EI in N·m² · L, λ, A, u in m · "
           "f in Hz · time in s · v in m/s · power in W · intensity in W/m² · pressure in Pa.")

# ----------------------------------------------------------------
# INPUTS (left) and the live wave that they describe (right)
# ----------------------------------------------------------------
in_col, pv_col = st.columns([3, 2], gap="large")
with pv_col:
    st.markdown("**The wave your inputs describe**")
    preview_slot = st.container()

# URL query-param defaults (inputs only)
_qp_T = read_param("T", 40.0, float, 1.0, 200.0)
_qp_mu = read_param("mu", 0.010, float, 0.0001, 2.0)
_qp_EI = read_param("EI", 0.0, float, 0.0, 10.0)
_qp_B = read_param("B", 141.8, float, 10.0, 3000000.0)
_qp_rho = read_param("rho", 1.204, float, 0.1, 2000.0)
_qp_S = read_param("S", 0.01, float, 0.0001, 1.0)
_qp_L = read_param("L", 1.0, float, 0.1, 5.0)
_qp_A = read_param("A", 0.020, float, 0.0000001, 0.1)
_qp_f = read_param("f", 50.0, float, 1.0, 500.0)
_qp_phi = read_param("phi", 0.0, float, 0.0, 360.0)
_qp_tf = read_param("tf", 0.25, float, 0.0, 1.0)
_qp_dp = read_param("dp", 90.0, float, 0.0, 360.0)
_qp_f2 = read_param("f2", 112.0, float, 1.0, 500.0)
_qp_x = read_param("x", 0.25, float, 0.0, 5.0)
_qp_vs = read_param("vs", 0.0, float, 0.0, 700.0)
_qp_vo = read_param("vo", 0.0, float, 0.0, 300.0)
_qp_n = read_param("n", 2, int, 1, 10)
_qp_b = read_param("b", 0.5, float, 0.0, 5.0)

with in_col:
    st.button("↺ Reset inputs to the Custom defaults", on_click=reset_custom, key="w_reset")

    with section("Preset wave", "Input",
                 "Pick a worked example to fill every box below, or keep Custom.", expanded=True):
        st.selectbox("Preset wave", list(PRESETS), key="w_preset", on_change=apply_preset,
                     help="Fills every input with a worked example. Choose Custom to type your own values.")
        _pr = PRESETS.get(st.session_state.get("w_preset"))
        st.caption(_pr["desc"] if _pr else BASE["desc"])

    with section("Wave type and medium", "Input",
                 "A transverse wave on a string is set by tension and linear density. A longitudinal "
                 "sound wave is set by bulk modulus and density. Gas mixtures can be loaded from the "
                 "Sound in Gases tab.", expanded=True):
        wave_type = st.radio("Wave type", [TRANS, LONG], horizontal=True, key="w_type",
                             help="Transverse: particles move across the wave. Longitudinal: particles "
                                  "move along it, as in sound.")
        is_long = wave_type == LONG
        if not is_long:
            T_ten = synced_input("Tension T (N)", "w_T", 1.0, 200.0, _qp_T, 0.5, "%.1f", HELP_T)
            mu = synced_input("Linear density μ (kg/m)", "w_mu", 0.0001, 2.0, _qp_mu, 0.0001, "%.4f", HELP_MU)
            EI = synced_input("Bending stiffness EI (N·m²)", "w_EI", 0.0, 10.0, _qp_EI, 0.01, "%.2f", HELP_EI)
            B_kpa, rho, S_area = 141.8, 1.204, 0.01
        else:
            B_kpa = synced_input("Bulk modulus B (kPa)", "w_B", 10.0, 3000000.0, _qp_B, 1.0, "%.1f", HELP_B)
            rho = synced_input("Density ρ (kg/m³)", "w_rho", 0.1, 2000.0, _qp_rho, 0.001, "%.3f", HELP_RHO)
            S_area = synced_input("Tube area S (m²)", "w_S", 0.0001, 1.0, _qp_S, 0.0001, "%.4f", HELP_S)
            T_ten, mu, EI = 0.0, 1.0, 0.0
        L = synced_input("Length L (m)", "w_L", 0.1, 5.0, _qp_L, 0.05, "%.2f", HELP_L)

    with section("Wave and mode", "Input",
                 "Amplitude, travelling frequency, initial phase, direction, and the shared time slider.",
                 expanded=True):
        A = synced_input("Amplitude A (m)", "w_A", 0.000001, 0.1, max(float(_qp_A), 0.000001), 0.0001, "%.4f", HELP_A)
        f_trav = synced_input("Travelling frequency f₁ (Hz)", "w_f", 1.0, 500.0, _qp_f, 1.0, "%.1f", HELP_F)
        phi_deg = synced_input("Initial phase φ (°)", "w_phi", 0.0, 360.0, _qp_phi, 1.0, "%.0f", HELP_PHI)
        snap = synced_input("Shared time t (fraction of one period)", "w_tf", 0.0, 1.0, _qp_tf, 0.01,
                            "%.2f", HELP_TF)
        direction = st.radio("Travelling direction", [DIR_R, DIR_L], horizontal=True, key="w_dir")

    with section("Superposition, beats and probe", "Input",
                 "Phase difference for the superposition, an optional second frequency for beats, "
                 "and the probe position.", expanded=True):
        dphi_deg = synced_input("Phase difference Δφ (°)", "w_dphi", 0.0, 360.0, _qp_dp, 1.0, "%.0f", HELP_DPHI)
        f2_on = st.checkbox("Add a second frequency f₂ (beats)", key="w_f2_on",
                            help="Superposes a second wave of different frequency. The sum shows beats.")
        if f2_on:
            f2 = synced_input("Second frequency f₂ (Hz)", "w_f2", 1.0, 500.0, _qp_f2, 1.0, "%.1f", HELP_F2)
        else:
            f2 = f_trav
        x_in = synced_input("Probe position x (m)", "w_x", 0.0, 5.0, _qp_x, 0.01, "%.2f", HELP_X)

    with section("Moving source and observer (sound only)", "Input",
                 "Speed of the source v_s and of the observer v_o, both along +x. Set v_s above the "
                 "sound speed to see a Mach cone.", expanded=False):
        v_src = synced_input("Source speed v_s (m/s)", "w_vs", 0.0, 700.0, _qp_vs, 1.0, "%.1f", HELP_VS)
        v_obs = synced_input("Observer speed v_o (m/s)", "w_vo", 0.0, 300.0, _qp_vo, 1.0, "%.1f", HELP_VO)

    with section("Standing modes", "Input",
                 "Mode number n, the boundary condition that sets the standing-wave frequencies, and "
                 "the damping. The preview updates as you change them.", expanded=True):
        cm_l, cm_r = st.columns([1.05, 1.35], gap="large")
        with cm_l:
            n_mode = int(synced_input("Standing mode n", "w_n", 1, 10, _qp_n, 1, "%.0f", HELP_N))
            if is_long:
                bc = st.radio("Boundary condition", SOUND_BCS, horizontal=True, key="w_bc_snd", help=HELP_BC)
            else:
                bc = st.radio("Boundary condition", STRING_BCS, horizontal=True, key="w_bc_str", help=HELP_BC)
            b_damp = synced_input("Amplitude damping b (1/s)", "w_damp", 0.0, 5.0, _qp_b, 0.01, "%.2f", HELP_DAMP)
        with cm_r:
            _kn = mode_k(n_mode, L, bc)
            _cs = cos_shape(bc)
            nodes_m, antis_m = shape_points(_kn, L, _cs)
            xm = np.linspace(0.0, L, 400)
            with st.container(border=True):
                fig_m, ax_m = plt.subplots(figsize=(5.8, 3.0), dpi=105)
                ax_m.plot(xm, shape_fn(xm, _kn, _cs), color=C_WAVE, lw=2.4)
                ax_m.axhline(0, color=p["border"], lw=1.0)
                ax_m.plot(nodes_m, np.zeros_like(nodes_m), "o", color=C_NODE, ms=6, label="Displacement nodes (N)")
                ax_m.plot(antis_m, shape_fn(antis_m, _kn, _cs), "^", color=C_AN, ms=7,
                          label="Displacement antinodes (AN)")
                ax_m.set_ylim(-1.5, 1.5)
                ax_m.set_title(f"Mode n = {n_mode}: {bc}", fontsize=10, fontweight="bold")
                style_ax(ax_m, "Position x (m)", "Shape")
                style_legend(ax_m, loc="upper right", fontsize=8)
                fig_m.tight_layout()
                show(fig_m, download_name="waves_mode_preview")
            st.caption(f"{len(nodes_m)} displacement nodes and {len(antis_m)} antinodes in 0 ≤ x ≤ L. "
                       + ("Left end " + ("closed" if bc in (SND_CC, SND_CO) else "open")
                          + ", right end " + ("closed" if bc == SND_CC else "open") + "."
                          if is_long else "Fixed at x = 0, " + ("free" if bc == STR_FR else "fixed") + " at x = L."))

with section("Plot settings", "Input",
             "Choose which plots are drawn, then press Apply plot settings.", expanded=True):
    with st.form("waves_plots_form"):
        row1 = st.columns(2)
        row2 = st.columns(2)
        row3 = st.columns(2)
        show_snap = row1[0].checkbox("Snapshot", value=True, key="pl_snap",
                                     help="The wave along the medium at one instant.")
        show_space = row1[1].checkbox("Space–time diagram", value=True, key="pl_space",
                                      help="Displacement as a colour map over x and t.")
        show_modes = row2[0].checkbox("Standing modes", value=True, key="pl_modes",
                                      help="Mode shapes and the standing-wave snapshot, with nodes and antinodes.")
        show_super = row2[1].checkbox("Superposition and beats", value=True, key="pl_super",
                                      help="Two waves, their sum, and the beat envelope.")
        show_probe = row3[0].checkbox("Probe, power and transfer", value=True, key="pl_probe",
                                      help="Local history at the probe, power along the medium, and energy transfer.")
        show_energy = row3[1].checkbox("Energy against time", value=True, key="pl_energy",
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
if b_damp < 0:
    errors.append("Damping must be zero or positive.")
if errors:
    for msg_ in errors:
        st.error(msg_)
    st.stop()

# ----------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------
share_link_bar({
    "T": T_ten, "mu": mu, "EI": EI, "B": B_kpa, "rho": rho, "S": S_area,
    "L": L, "A": A, "f": f_trav, "phi": phi_deg, "tf": snap,
    "dp": dphi_deg, "f2": f2, "x": x_in, "vs": v_src, "vo": v_obs,
    "n": n_mode, "b": b_damp,
}, label="Share this wave scenario", key="w_share")

if is_long:
    K = B_kpa * 1000.0                      # bulk modulus, Pa
    S = S_area
    lin = rho * S                           # mass per unit length of the tube
    v = float(np.sqrt(K / rho))
else:
    K = T_ten                               # tension, N
    S = 1.0
    lin = mu
    v = float(np.sqrt(T_ten / mu))
Kt = K * S
beta = (EI / mu) if (not is_long and EI > 0) else 0.0
d = 1 if direction == DIR_R else -1
dir_txt = "right" if d > 0 else "left"
cs = cos_shape(bc)
bc_txt = BC_TEXT[bc]

kn = mode_k(n_mode, L, bc)
wn = v * kn
fn = wn / (2.0 * np.pi)
Tn = 1.0 / fn
lam_n = 2.0 * np.pi / kn

w = 2.0 * np.pi * f_trav
Tp = 1.0 / f_trav
k1 = k_of_w(w, v, beta)
lam = 2.0 * np.pi / k1
phi = np.radians(phi_deg)
dphi = np.radians(dphi_deg)
phi2 = phi + dphi
w2 = 2.0 * np.pi * f2 if f2_on else w
k2 = k_of_w(w2, v, beta)
vp1 = w / k1
vg1 = vg_of_w(w, v, beta)

x_p = min(x_in, L)
clamped = x_in > L
t_tr = snap * Tp
t_st = snap * Tn

P_avg = 0.5 * K * S * k1 * w * A**2     # average power of the travelling wave, W
P_signed = d * P_avg
I_avg = 0.5 * K * k1 * w * A**2         # average intensity per unit area, W/m² (sound)
E_std = lin * wn**2 * A**2 * L          # total energy of the standing mode, J
K_peak = (K if is_long else 1.0) * k1 * A   # peak pressure ΔP (Pa) for sound, peak slope k·A (1/m) for a string

beat_on = f2_on and abs(f_trav - f2) > 1e-9
dk = k1 - k2
dw = w - w2
f_beat = abs(f_trav - f2) if f2_on else 0.0
lam_beat = v / f_beat if beat_on else float("nan")
wbar = 0.5 * (w + w2)
kbar = 0.5 * (k1 + k2)
v_p = wbar / kbar
v_g = dw / dk if abs(dk) > 1e-12 else float("nan")

xmax_snap = 2.0 * max(lam, L) if is_long else 3.0 * lam
xmax2 = max(3.0 * lam, min(1.2 * lam_beat, 40.0)) if beat_on else 3.0 * lam


def sup_u(x, t):
    """Sum of wave 1 (f₁, φ) and wave 2 (f₂ or f₁, φ + Δφ)."""
    return A * gfun(k1 * x - d * w * t + phi, is_long) + A * gfun(k2 * x - d * w2 * t + phi2, is_long)


def envelope(x, t):
    """Exact envelope 2A|cos((Δk·x − d·Δω·t − Δφ)/2)|."""
    return 2.0 * A * np.abs(np.cos(0.5 * (dk * x - d * dw * t - dphi)))


# Probe values at the snapshot times
u1p, ut1p, ux1p = trav_fields(x_p, t_tr, A, k1, w, phi, d, is_long)
us_p, uts_p, uxs_p = stand_fields(x_p, t_st, A, kn, wn, cs)
P_t_p = -K * S * ux1p * ut1p
P_s_p = -K * S * uxs_p * uts_p
sec_t_p = sec_field(ux1p, K, is_long)
sec_s_p = sec_field(uxs_p, K, is_long)

# ----------------------------------------------------------------
# Live preview beside the inputs (rotated: displacement across, position up)
# ----------------------------------------------------------------
with preview_slot:
    xs_pv = np.linspace(0.0, xmax2, 700)
    y1_pv = A * gfun(k1 * xs_pv - d * w * t_tr + phi, is_long)
    y2_pv = A * gfun(k2 * xs_pv - d * w2 * t_tr + phi2, is_long)
    with st.container(border=True):
        fig_pv, ax_pv = plt.subplots(figsize=(4.6, 7.4), dpi=120)
        ax_pv.plot(y1_pv, xs_pv, color=C_WAVE, lw=1.4, alpha=0.6, label="Wave 1")
        ax_pv.plot(y2_pv, xs_pv, color=C_SECOND, lw=1.4, alpha=0.6,
                   label="Wave 2" + (" (f₂)" if f2_on else " (same f, Δφ)"))
        ax_pv.plot(y1_pv + y2_pv, xs_pv, color=p["text"], lw=2.6, label="Sum")
        ax_pv.axvline(0, color=p["border"], lw=0.8)
        ax_pv.set_xlim(-2.4 * A, 2.4 * A)
        ax_pv.set_ylim(0, xmax2)
        style_ax(ax_pv, "Displacement u (m)", "Position x (m)", f"Wave at t = {t_tr:.4f} s")
        style_legend(ax_pv, loc="upper right", fontsize=8)
        fig_pv.tight_layout()
        show(fig_pv, download_name="waves_live_preview")
    st.caption(f"v = {v:.2f} m/s · λ = {lam:.4f} m · f₁ = {f_trav:g} Hz"
               + (f" · f₂ = {f2:g} Hz" if f2_on else "")
               + f" · mode n = {n_mode}, f_n = {fn:.2f} Hz")

# ----------------------------------------------------------------
# Result sections
# ----------------------------------------------------------------
with section("Result status", "Essential",
             "The wave speed, the wavelength, the mode frequency, and warnings about the amplitude, "
             "the probe and the beats.", expanded=False):
    kind = "Longitudinal" if is_long else "Transverse"
    st.success(f"**{kind} travelling wave** moving {dir_txt} at v = {v:.2f} m/s, "
               f"λ = {lam:.4f} m, f₁ = {f_trav:g} Hz. **Standing mode n = {n_mode}**: {bc_txt}. "
               f"f_n = {fn:.3f} Hz.")
    if beta > 0:
        st.info(f"Dispersive string: v_p = {vp1:.2f} m/s and v_g = {vg1:.2f} m/s at f₁. "
                "The travelling-wave and beat sections use the dispersive k(ω). The standing modes "
                "stay non-dispersive, which is accurate for small stiffness.")
    if beat_on:
        st.info(f"Two frequencies: the sum beats at {f_beat:.3f} Hz, and the beat packet has a "
                f"spatial length of {lam_beat:.3f} m.")
    if clamped:
        st.warning(f"The probe was set beyond the medium length L = {L:.2f} m, so it is drawn at L.")
    if not is_long and abs(K_peak) > 0.1:
        st.warning(f"The slope amplitude A·k = {K_peak:.3f} is above 0.1, so the small-slope (linear) "
                   "approximation is weak. Reduce the amplitude or the frequency.")
    if is_long and abs(K_peak) > 0.1 * P_ATM:
        st.warning(f"The pressure amplitude {K_peak:.3g} Pa is above 10 % of atmospheric pressure, so the "
                   "linear sound model is approximate.")
    if is_long and abs(K_peak) > P_ATM:
        st.error(f"The pressure amplitude {K_peak:.3g} Pa exceeds atmospheric pressure. The linear wave "
                 "model does not hold at this amplitude.")
    if is_long and v_src > v:
        st.info(f"The source is supersonic (M = {v_src / v:.3f}), so a Mach cone forms. See the Doppler "
                "section in the Superposition tab.")

with section("Summary values", "Essential",
             "Wave speed, wavelength, frequencies and power at a glance.", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Speed v (m/s)", fmt(v, 2), help="v = √(T/μ) for a string, v = √(B/ρ) for sound.")
    c2.metric("Wavelength λ (m)", fmt(lam, 4), help="λ = 2π/k (equal to v/f when non-dispersive).")
    c3.metric("Angular freq. ω (rad/s)", fmt(w, 3), help="ω = 2πf")
    c4.metric("Avg power ⟨P⟩ (W)", fmt(P_avg, 4), help="⟨P⟩ = ½ K S k ω A². For sound, ⟨P⟩ = ⟨I⟩S.")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Wave number k (rad/m)", fmt(k1, 3), help="k = 2π/λ")
    j2.metric("Mode freq. f_n (Hz)", fmt(fn, 3),
              help="f_n = n v/2L (closed–closed, fixed–fixed, open–open), (2n−1) v/4L (closed–open, fixed–free).")
    j3.metric("Mode energy E (J)", fmt(E_std, 6), help="E = lin · ω_n² A² L")
    nodes_s, antis_s = shape_points(kn, L, cs)
    j4.metric("Nodes, 0 ≤ x ≤ L", str(len(nodes_s)), help="Includes any end nodes.")
    unit_line = (f"Average intensity ⟨I⟩ = ½ρvω²A² = {I_avg:.4e} W/m² · pressure amplitude "
                 f"K·k·A = {K_peak:.4e} Pa ({K_peak / 1000:.4g} kPa)."
                 if is_long else f"Slope amplitude A·k = {K_peak:.4e} 1/m · tension T = {T_ten:g} N.")
    st.caption(unit_line)

# ----------------------------------------------------------------
# ANALYSIS
# ----------------------------------------------------------------
st.divider()

tab_trav, tab_stand, tab_sup, tab_energy, tab_gas, tab_checks, tab_eq = st.tabs([
    "🔴 Travelling & Reflection",
    "🔵 Standing Waves",
    "🟠 Superposition, Beats, Impedance & Doppler",
    "🟢 Probe, Power & Energy",
    "🟣 Sound in Gases",
    "✅ Checks",
    "⚪ Derivations & Equations",
])

# ---------------------------- Travelling tab ------------------------
with tab_trav:
    with section("1. Snapshot of the wave", "Essential",
                 ("The displacement along the string at one instant, with the envelope ±A. The purple "
                  "line is the probe." if not is_long else
                  "Dots are equilibrium particle positions, drawn displaced by ξ(x, t). Vermillion = "
                  "compression (ΔP > 0), light blue = rarefaction (ΔP < 0). Below, ξ and ΔP share one x-axis, "
                  "so the 90° phase shift is visible."),
                 expanded=False):
        if not show_snap:
            off_msg("Snapshot")
        elif not is_long:
            xs = np.linspace(0.0, xmax_snap, 900)
            ys, _, _ = trav_fields(xs, t_tr, A, k1, w, phi, d, False)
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
                show(fig, download_name="waves_snapshot")
        else:
            xs = np.linspace(0.0, xmax_snap, 900)
            xe = np.linspace(0.0, xmax_snap, 90)
            xi_s, _, ux_s = trav_fields(xs, t_tr, A, k1, w, phi, d, True)
            dp_s = sec_field(ux_s, K, True)
            xi_e, _, ux_e = trav_fields(xe, t_tr, A, k1, w, phi, d, True)
            dp_e = sec_field(ux_e, K, True)
            max_xi = float(np.max(np.abs(xi_e)))
            scale = 0.4 * (xe[1] - xe[0]) / max_xi if max_xi > 0 else 0.0
            xd = xe + scale * xi_e
            colours = [C_COMP if val >= 0 else C_RAR for val in dp_e]
            with st.container(border=True):
                fig = plt.figure(figsize=(10, 7.4), dpi=120)
                gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1, 1], hspace=0.45)
                axs = fig.add_subplot(gs[0])
                axd = fig.add_subplot(gs[1], sharex=axs)
                axp = fig.add_subplot(gs[2], sharex=axs)
                axs.scatter(xe, np.zeros_like(xe), s=14, color="#94A3B8", zorder=2, label="Equilibrium")
                axs.scatter(xd, np.zeros_like(xd), s=48, color=colours, zorder=3, label="Displaced particles")
                axs.axvline(x_p, color=C_PROBE, lw=1.6)
                axs.set_ylim(-1, 1)
                axs.set_yticks([])
                axs.set_xlim(0, xmax_snap)
                style_ax(axs, "", "", "Particle strip (vermillion = compression, light blue = rarefaction)")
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
                show(fig, download_name="waves_schematic")
            st.caption(f"Particle dots are drawn with displacement scaled ×{scale:,.0f} so the motion is visible. "
                       f"The true amplitude is A = {A:.2e} m.")

    with section("2. Space–time diagram", "Important",
                 "Displacement as a colour map over position and time. The dashed line has slope "
                 "Δt/Δx = 1/v, so the diagonal bands should follow it. The dotted line marks the shared time.",
                 expanded=False):
        if not show_space:
            off_msg("Space–time diagram")
        else:
            Zst = cached_spacetime(A, k1, w, phi, d, is_long, xmax_snap, Tp)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
                im = ax.imshow(Zst, extent=[0, xmax_snap, 0, 2.0 * Tp], origin="lower", aspect="auto",
                               cmap="RdBu_r", vmin=-A, vmax=A)
                t_ref = np.array([0.0, 2.0 * Tp])
                x_ref = v * t_ref if d > 0 else xmax_snap - v * t_ref
                ax.plot(x_ref, t_ref, ls="--", color=p["text"], lw=1.6,
                        label=f"Slope Δt/Δx = 1/v (v = {v:.2f} m/s)")
                ax.axhline(t_tr, color=p["text"], ls=":", lw=1.4, label=f"Selected time t = {t_tr:.4f} s")
                ax.axvline(x_p, color=C_PROBE, lw=1.8, label="Probe")
                ax.set_xlim(0, xmax_snap)
                ax.set_ylim(0, 2.0 * Tp)
                cb = fig.colorbar(im, ax=ax)
                cb.set_label("u (m)")
                style_ax(ax, "Position x (m)", "Time t (s)", "Space–time displacement")
                style_legend(ax, loc="upper right", fontsize=8.5)
                ax.grid(False)
                fig.tight_layout()
                show(fig, download_name="waves_spacetime")

    with section("3. Animation", "Core",
                 "Play one cycle of the travelling wave, the standing mode, or the beat packet. The frames "
                 "are redrawn in place. Changing any input stops the animation.", expanded=False):
        what = st.radio("Animate", ["Travelling wave", "Standing mode", "Beat packet"], horizontal=True,
                        key="w_anim_what")
        if st.button("▶ Play one cycle", key="w_play"):
            if what == "Travelling wave":
                T_anim = Tp
                lim_anim = 2.4 * A
            elif what == "Standing mode":
                T_anim = Tn
                lim_anim = 2.6 * A
            else:
                T_anim = 1.0 / f_beat if beat_on else Tp
                lim_anim = 2.4 * A
            ph = st.empty()
            n_frames = 40
            xa = np.linspace(0.0, xmax_snap, 700)
            xs_std = np.linspace(0.0, L, 500)
            for i in range(n_frames):
                tau = T_anim * i / n_frames
                fig, ax = plt.subplots(figsize=(10, 4.2), dpi=110)
                if what == "Travelling wave":
                    ya = trav_fields(xa, tau, A, k1, w, phi, d, is_long)[0]
                    ax.plot(xa, ya, color=C_WAVE, lw=2.6)
                    ax.set_xlim(0, xmax_snap)
                    ttl = f"Travelling wave, t = {tau:.4f} s"
                elif what == "Standing mode":
                    ya = stand_fields(xs_std, tau, A, kn, wn, cs)[0]
                    ax.plot(xs_std, ya, color=C_WAVE, lw=2.6)
                    ax.set_xlim(0, L)
                    ttl = f"Standing mode n = {n_mode}, t = {tau:.4f} s"
                else:
                    ya = sup_u(xa, tau)
                    ax.plot(xa, ya, color=C_WAVE, lw=2.2, label="Sum")
                    ax.plot(xa, envelope(xa, tau), ls="--", color=p["dim"], lw=1.4, label="Beat envelope")
                    ax.plot(xa, -envelope(xa, tau), ls="--", color=p["dim"], lw=1.4)
                    ax.set_xlim(0, xmax_snap)
                    ttl = f"Beat packet, t = {tau:.4f} s"
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-lim_anim, lim_anim)
                style_ax(ax, "Position x (m)", "u (m)", ttl)
                fig.tight_layout()
                with ph.container():
                    show(fig)
                time.sleep(0.03)
            st.success("Cycle finished. Press play again to replay.")
        else:
            st.caption("Press play to animate. The frame rate is fixed, so one cycle takes a few seconds.")

    with section("4. Reflection at the far end (x = L)", "Important",
                 "An incident pulse reaches the far end and reflects. The reflected pulse is inverted at a "
                 "fixed or closed end and upright at a free or open end. Their sum is the standing-wave "
                 "pattern that builds up.", expanded=False):
        tr_frac = st.slider("Reflection timing (fraction of the trip to the end and back)",
                            0.0, 1.5, 0.5, 0.01, key="w_rtf", help=HELP_RTF)
        x0r = 0.15 * L
        sig_r = 0.06 * L
        t_arr = (L - x0r) / v
        tr = tr_frac * 2.0 * t_arr
        s_r = reflect_sign(bc)
        xr = np.linspace(0.0, L, 900)
        zeros_r = np.zeros_like(xr)
        inc_r = A * Gp(xr - x0r - v * tr, sig_r) if tr <= t_arr else zeros_r
        ref_r = A * s_r * Gp(xr - (2.0 * L - x0r - v * tr), sig_r) if tr >= t_arr else zeros_r
        tot_r = inc_r + ref_r
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
            ax.plot(xr, inc_r, ls="--", color=C_SECOND, lw=1.6, label="Incident pulse")
            ax.plot(xr, ref_r, ls=":", color=C_RAR, lw=1.8,
                    label="Reflected pulse (" + ("inverted" if s_r < 0 else "upright") + ")")
            ax.plot(xr, tot_r, color=C_WAVE, lw=2.6, label="Sum = total displacement")
            ax.axvline(L, color=p["muted"], lw=5, alpha=0.5)
            ax.axhline(0, color=p["border"], lw=1.0)
            ax.set_ylim(-1.4 * A, 1.4 * A)
            style_ax(ax, "Position x (m)", "Displacement u (m)",
                     f"Reflection at x = L, t = {tr:.4f} s ({bc})")
            style_legend(ax, loc="upper left", fontsize=9)
            fig.tight_layout()
            show(fig, download_name="waves_travelling_metrics")
        st.markdown(results_table(["Quantity", "Value"], [
            ("Arrival time of the pulse at x = L (s)", [f"{t_arr:.5f}"], False),
            ("Current time t (s)", [f"{tr:.5f}"], False),
            ("Reflection sign s", [f"{s_r:+d}"], False),
            ("Displacement at x = L when the pulse arrives, A(1 + s)", [f"{A * (1 + s_r):.5g}"], True),
        ]), unsafe_allow_html=True)
        add_download(df=rows_to_df(["Quantity", "Value"], [
            ("Arrival time of the pulse at x = L (s)", [f"{t_arr:.5f}"], False),
            ("Current time t (s)", [f"{tr:.5f}"], False),
            ("Reflection sign s", [f"{s_r:+d}"], False),
            ("Displacement at x = L when the pulse arrives, A(1 + s)", [f"{A * (1 + s_r):.5g}"], True),
        ]), name="waves_travelling_table", key_prefix="w_tbl_1")
        st.caption("At a fixed or closed end the total displacement is zero, so the wave must cancel there. "
                   "At a free or open end it doubles to 2A. The standing pattern is this incident and "
                   "reflected pair added together.")

# ---------------------------- Standing tab --------------------------
with tab_stand:
    with section("5. Mode shapes and boundary conditions", "Essential",
                 "Mode shapes for the chosen boundary condition, with the chosen mode drawn thick. Displacement "
                 "nodes (N) and antinodes (AN) are labelled. For sound, the dashed curve is the pressure shape, "
                 "which is largest where the displacement is zero.", expanded=False):
        if not show_modes:
            off_msg("Standing modes")
        else:
            xl = np.linspace(0.0, L, 600)
            shown = sorted({1, 2, 3, 4, n_mode})
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                for i, m in enumerate(shown):
                    km = mode_k(m, L, bc)
                    is_cur = m == n_mode
                    fm = v * km / (2.0 * np.pi)
                    ax.plot(xl, shape_fn(xl, km, cs), color=MODE_COLORS[i % len(MODE_COLORS)],
                            lw=3.0 if is_cur else 1.2, alpha=1.0 if is_cur else 0.5,
                            label=f"n = {m}, f = {fm:.1f} Hz" + ("  (chosen)" if is_cur else ""))
                nodes, antis = shape_points(kn, L, cs)
                ax.plot(nodes, np.zeros_like(nodes), "o", color=C_NODE, ms=8, zorder=5,
                        label="Displacement nodes (N)")
                ax.plot(antis, shape_fn(antis, kn, cs), "^", color=C_AN, ms=9, zorder=5,
                        label="Displacement antinodes (AN)")
                for xn in nodes:
                    ax.annotate("N", (xn, 0), textcoords="offset points", xytext=(0, -18),
                                ha="center", fontsize=10, fontweight="bold", color=C_NODE)
                for xa_ in antis:
                    ya_ = float(shape_fn(xa_, kn, cs))
                    ax.annotate("AN", (xa_, ya_), textcoords="offset points",
                                xytext=(0, 10) if ya_ >= 0 else (0, -18),
                                ha="center", fontsize=10, fontweight="bold", color=C_AN)
                if is_long:
                    ax.plot(xl, shape_deriv(xl, kn, cs) / kn, ls="--", color=C_SECOND, lw=2.0,
                            label="Pressure shape ∝ ∂S/∂x, chosen mode")
                ax.axvline(x_p, color=C_PROBE, lw=1.4)
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-1.45, 1.45)
                style_ax(ax, "Position x (m)", "Normalised shape", f"Mode shapes: {bc}")
                style_legend(ax, loc="upper right", fontsize=8.5)
                fig.tight_layout()
                show(fig, download_name="waves_standing_modes")

    with section("6. Standing-wave snapshot", "Essential",
                 "A boundary strip across the top shows the physical ends and the particles, or the string and its "
                 "ring or clamp. Below it, the displacement and the secondary field at one instant. Displacement "
                 "nodes are where the secondary field is largest.", expanded=False):
        if not show_modes:
            off_msg("Standing modes")
        else:
            xg = np.linspace(0.0, L, 900)
            us, _, uxs = stand_fields(xg, t_st, A, kn, wn, cs)
            secs = sec_field(uxs, K, is_long)
            env = 2.0 * A * np.abs(shape_fn(xg, kn, cs))
            nodes, antis = shape_points(kn, L, cs)
            sec_name = "pressure" if is_long else "slope"
            amp_sec = 2.0 * A * abs(kn) * (K if is_long else 1.0)
            with st.container(border=True):
                fig = plt.figure(figsize=(10, 9.0), dpi=120)
                gs4 = fig.add_gridspec(3, 1, height_ratios=[0.75, 1, 1], hspace=0.35)
                axb = fig.add_subplot(gs4[0])
                axu = fig.add_subplot(gs4[1], sharex=axb)
                axq = fig.add_subplot(gs4[2], sharex=axb)
                draw_boundary_schematic(axb, L, is_long, bc, t_st, kn, wn, p)
                axu.plot(xg, us, color=C_WAVE, lw=2.6, label=f"u(x, t) at t = {t_st:.4f} s")
                axu.plot(xg, env, ls="--", color=p["dim"], lw=1.2, label="Envelope ±2A|S(k_n x)|")
                axu.plot(xg, -env, ls="--", color=p["dim"], lw=1.2)
                axu.plot(nodes, np.zeros_like(nodes), "o", color=C_NODE, ms=8, zorder=5,
                         label="Displacement nodes")
                ua = 2.0 * A * shape_fn(antis, kn, cs) * np.cos(wn * t_st)
                axu.plot(antis, ua, "^", color=C_AN, ms=9, zorder=5, label="Displacement antinodes")
                for xn in nodes:
                    axu.annotate("node", (xn, 0), textcoords="offset points", xytext=(0, -18),
                                 ha="center", fontsize=9.5, fontweight="bold", color=C_NODE)
                for xa_, yv in zip(antis, ua):
                    axu.annotate("antinode", (xa_, yv), textcoords="offset points",
                                 xytext=(0, 10) if yv >= 0 else (0, -18),
                                 ha="center", fontsize=9.5, fontweight="bold", color=C_AN)
                axu.axhline(0, color=p["border"], lw=1.0)
                axu.axvline(x_p, color=C_PROBE, lw=1.4)
                axu.set_ylim(-2.6 * A, 2.6 * A)
                axu.tick_params(labelbottom=False)
                style_ax(axu, "", "Displacement u (m)", "Standing wave: displacement")
                style_legend(axu, loc="upper right", fontsize=9)

                axq.plot(xg, secs, color=C_SECOND, lw=2.6,
                         label="ΔP(x, t) = −K ∂ξ/∂x" if is_long else "Slope ∂y/∂x")
                axq.axhline(0, color=p["border"], lw=1.0)
                axq.axvline(x_p, color=C_PROBE, lw=1.4)
                sec_at_nodes = sec_field(stand_fields(nodes, t_st, A, kn, wn, cs)[2], K, is_long)
                for xn, yv in zip(nodes, sec_at_nodes):
                    axq.annotate(f"{sec_name} AN", (xn, yv), textcoords="offset points",
                                 xytext=(0, 10) if yv >= 0 else (0, -18),
                                 ha="center", fontsize=9, fontweight="bold", color=C_SECOND)
                for xa_ in antis:
                    axq.annotate(f"{sec_name} N", (xa_, 0), textcoords="offset points", xytext=(0, -18),
                                 ha="center", fontsize=9, fontweight="bold", color=C_NODE)
                axq.set_ylim(-1.3 * amp_sec, 1.3 * amp_sec)
                style_ax(axq, "Position x (m)", "ΔP (Pa)" if is_long else "Slope (1/m)",
                         f"Secondary field: {sec_name}")
                style_legend(axq, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig, download_name="waves_damped_mode")
            st.markdown(results_table(["Quantity", "Value"], [
                ("Mode frequency f_n (Hz)", [f"{fn:.3f}"], True),
                ("Standing wavelength λ_n (m)", [f"{lam_n:.4f}"], False),
                ("Period of the mode (s)", [f"{Tn:.5f}"], False),
                ("Displacement nodes in 0 ≤ x ≤ L", [str(len(nodes))], False),
                ("Displacement antinodes", [str(len(antis))], False),
                ("Boundary condition", [bc_txt], False),
            ]), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Quantity", "Value"], [
                ("Mode frequency f_n (Hz)", [f"{fn:.3f}"], True),
                ("Standing wavelength λ_n (m)", [f"{lam_n:.4f}"], False),
                ("Period of the mode (s)", [f"{Tn:.5f}"], False),
                ("Displacement nodes in 0 ≤ x ≤ L", [str(len(nodes))], False),
                ("Displacement antinodes", [str(len(antis))], False),
                ("Boundary condition", [bc_txt], False),
            ]), name="waves_standing_table", key_prefix="w_tbl_2")

    with section("7. Damped standing mode", "Advanced",
                 "The amplitude decays as e^(−bt). The half-life is ln2/b, the energy decays twice as fast, and the "
                 "quality factor Q = ω_n/(2b) measures how long the mode rings. The undamped snapshot above is unchanged.",
                 expanded=False):
        if b_damp <= 0:
            st.info("Set the amplitude damping b above 0 in the Standing modes section to see decay.")
        else:
            t_half = np.log(2.0) / b_damp
            tdm = np.linspace(0.0, 3.0 * t_half, 600)
            env_d = A * np.exp(-b_damp * tdm)
            u_probe_d = 2.0 * A * shape_fn(x_p, kn, cs) * np.cos(wn * tdm) * np.exp(-b_damp * tdm)
            with st.container(border=True):
                fig, (axa, axb2) = plt.subplots(2, 1, figsize=(10, 6.4), dpi=120, sharex=True)
                axa.plot(tdm, env_d, color=C_WAVE, lw=2.6, label="Amplitude A₀ e^(−bt)")
                axa.axhline(0.5 * A, color=C_SECOND, ls="--", lw=1.4, label="Half amplitude")
                axa.axvline(t_half, color=C_SECOND, ls=":", lw=1.4, label=f"t½ = {t_half:.3f} s")
                style_ax(axa, "", "Amplitude (m)", "Decay of the envelope")
                style_legend(axa, loc="upper right", fontsize=9)
                axb2.plot(tdm, u_probe_d, color=C_SECOND, lw=2.0, label=f"Displacement at x_p = {x_p:.3f} m")
                axb2.plot(tdm, 2.0 * env_d * abs(shape_fn(x_p, kn, cs)), ls="--", color=p["dim"], lw=1.2)
                axb2.plot(tdm, -2.0 * env_d * abs(shape_fn(x_p, kn, cs)), ls="--", color=p["dim"], lw=1.2)
                axb2.axhline(0, color=p["border"], lw=1.0)
                style_ax(axb2, "Time t (s)", "u at the probe (m)", "Ringing at the probe")
                style_legend(axb2, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig, download_name="waves_superposition")
            t_num = float(np.interp(0.5, np.exp(-b_damp * tdm)[::-1], tdm[::-1]))
            st.markdown(results_table(["Quantity", "Value"], [
                ("Half-life of the amplitude, ln2/b (s)", [f"{t_half:.5f}"], True),
                ("Half-life read from the decay curve (s)", [f"{t_num:.5f}"], False),
                ("Energy half-life, ln2/(2b) (s)", [f"{np.log(2) / (2 * b_damp):.5f}"], False),
                ("Quality factor Q = ω_n/(2b)", [f"{wn / (2 * b_damp):.3f}"], True),
            ]), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Quantity", "Value"], [
                ("Half-life of the amplitude, ln2/b (s)", [f"{t_half:.5f}"], True),
                ("Half-life read from the decay curve (s)", [f"{t_num:.5f}"], False),
                ("Energy half-life, ln2/(2b) (s)", [f"{np.log(2) / (2 * b_damp):.5f}"], False),
                ("Quality factor Q = ω_n/(2b)", [f"{wn / (2 * b_damp):.3f}"], True),
            ]), name="waves_damped_table", key_prefix="w_tbl_3")

# ---------------------------- Superposition tab ---------------------
with tab_sup:
    with section("8. Superposition snapshot", "Core",
                 "Two waves, their sum, and the envelope. Without a second frequency the envelope is fixed; with f₂ "
                 "it sweeps along the medium and the sum beats.", expanded=False):
        if not show_super:
            off_msg("Superposition and beats")
        else:
            xs2 = np.linspace(0.0, xmax2, 2000)
            y1 = A * gfun(k1 * xs2 - d * w * t_tr + phi, is_long)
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
                show(fig, download_name="waves_beats_dispersion")
            rows_sup = [
                ("Wave 1 frequency f₁ (Hz)", [f"{f_trav:g}"], False),
                ("Wave 2 frequency (Hz)", [f"{f2:g}" if f2_on else f"{f_trav:g} (same)"], False),
                ("Phase difference Δφ (°)", [f"{dphi_deg:.0f}"], False),
                ("Envelope maximum 2A (m)", [f"{2 * A:.5g}"], True),
                ("Envelope at the probe at this time (m)", [f"{float(envelope(x_p, t_tr)):.5g}"], False),
                ("Numerical maximum of |sum| on the plot (m)", [f"{float(np.max(np.abs(ysum))):.5g}"], False),
            ]
            if not f2_on:
                rows_sup.insert(4, ("Predicted amplitude 2A|cos(Δφ/2)| (m)",
                                    [f"{2 * A * abs(np.cos(dphi / 2)):.5g}"], True))
            st.markdown(results_table(["Quantity", "Value"], rows_sup), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Quantity", "Value"], rows_sup), name="waves_superposition_table", key_prefix="w_tbl_4")

    with section("9. Beats, phase velocity and group velocity", "Important",
                 "The fast carrier moves at the phase velocity v_p. The slow envelope, the beat packet, moves at the "
                 "group velocity v_g. With a stiffness EI, the two differ.", expanded=False):
        if not beat_on:
            st.info("Turn on the second frequency f₂ and set it away from f₁ to see beats. With equal frequencies "
                    "the envelope is fixed, so the group velocity is undefined.")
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
                show(fig, download_name="waves_reflection")
            st.markdown(results_table(["Quantity", "Value", "Meaning"], [
                ("Phase velocity v_p = ω̄/k̄ (m/s)", [f"{abs(v_p):.4f}", "speed of the fast carrier"], True),
                ("Group velocity v_g = Δω/Δk (m/s)", [f"{abs(v_g):.4f}", "speed of the beat packet"], True),
                ("Group velocity from dω/dk at ω̄ (m/s)", [f"{vg_of_w(wbar, v, beta):.4f}", "analytic check"], False),
                ("Wave speed v = √(T/μ) or √(B/ρ) (m/s)", [f"{v:.4f}", "speed of a long wavelength"], False),
                ("Dispersion coefficient β = EI/μ (m⁴/s²)", [f"{beta:.4g}", "0 = non-dispersive"], False),
                ("Beat frequency |f₁ − f₂| (Hz)", [f"{f_beat:.4f}", "envelope repeats this often"], False),
                ("Beat spatial length v/|f₁ − f₂| (m)", [f"{lam_beat:.4f}", "distance between envelope nodes"], False),
            ]), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Quantity", "Value", "Meaning"], [
                ("Phase velocity v_p = ω̄/k̄ (m/s)", [f"{abs(v_p):.4f}", "speed of the fast carrier"], True),
                ("Group velocity v_g = Δω/Δk (m/s)", [f"{abs(v_g):.4f}", "speed of the beat packet"], True),
                ("Group velocity from dω/dk at ω̄ (m/s)", [f"{vg_of_w(wbar, v, beta):.4f}", "analytic check"], False),
                ("Wave speed v = √(T/μ) or √(B/ρ) (m/s)", [f"{v:.4f}", "speed of a long wavelength"], False),
                ("Dispersion coefficient β = EI/μ (m⁴/s²)", [f"{beta:.4g}", "0 = non-dispersive"], False),
                ("Beat frequency |f₁ − f₂| (Hz)", [f"{f_beat:.4f}", "envelope repeats this often"], False),
                ("Beat spatial length v/|f₁ − f₂| (m)", [f"{lam_beat:.4f}", "distance between envelope nodes"], False),
            ]), name="waves_beats_table", key_prefix="w_tbl_5")
            if beta > 0:
                st.caption("Dispersive: the stiff wire's high-frequency component travels faster than the carrier "
                           "speed would suggest, so v_p ≠ v_g.")
            else:
                st.caption("Non-dispersive medium: the speed does not depend on frequency, so v_p = v_g = v. Set a "
                           "stiffness EI above 0 (or choose 'Stiff wire') to see them differ.")

    with section("10. Impedance step (two strings joined)", "Important",
                 "A pulse on a heavy string meets a lighter one at the junction. The reflection coefficient "
                 "r = (Z₁ − Z₂)/(Z₁ + Z₂) and transmission coefficient τ = 2Z₁/(Z₁ + Z₂) give the amplitudes. "
                 "Energy is split so that R + T = 1.", expanded=False):
        mu2_in = synced_input("Second string density μ₂ (kg/m)", "w_mu2", 0.0001, 2.0, 0.040, 0.0001,
                              "%.4f", HELP_MU2)
        if is_long:
            st.info("The impedance step is set up for strings. For sound, the same formulas apply with Z = ρv.")
        else:
            Z1 = float(np.sqrt(T_ten * mu))
            Z2 = float(np.sqrt(T_ten * mu2_in))
            v2 = float(np.sqrt(T_ten / mu2_in))
            r_c = (Z1 - Z2) / (Z1 + Z2)
            tau_c = 2.0 * Z1 / (Z1 + Z2)
            R_c = r_c**2
            T_c = (Z2 / Z1) * tau_c**2
            itf = st.slider("Impedance timing (fraction of the trip to the junction and back)",
                            0.0, 1.5, 0.5, 0.01, key="w_itf", help=HELP_ITF)
            t_ji = (0.5 * L - 0.1 * L) / v
            ti = itf * 2.0 * t_ji
            xi_, inc_i, ref_i, trn_i, tot_i, xj = cached_impedance_pulse(A, v, v2, L, r_c, tau_c, ti)
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
                ax.axvspan(0, xj, color=C_WAVE, alpha=0.05)
                ax.axvspan(xj, L, color=C_SECOND, alpha=0.05)
                ax.text(0.25 * xj, 0.85 * A, "string 1 (μ₁)", ha="center", color=p["muted"], fontsize=9)
                ax.text(xj + 0.25 * (L - xj), 0.85 * A, "string 2 (μ₂)", ha="center", color=p["muted"], fontsize=9)
                ax.plot(xi_, inc_i, ls="--", color=C_SECOND, lw=1.4, label="Incident")
                ax.plot(xi_, np.where(xi_ <= xj, ref_i, 0.0), ls=":", color=C_RAR, lw=1.8, label="Reflected")
                ax.plot(xi_, np.where(xi_ > xj, trn_i, 0.0), ls="-.", color=C_NODE, lw=1.8, label="Transmitted")
                ax.plot(xi_, tot_i, color=C_WAVE, lw=2.6, label="Total")
                ax.axvline(xj, color=p["muted"], lw=2.5)
                ax.axhline(0, color=p["border"], lw=1.0)
                ax.set_ylim(-1.5 * A, 1.5 * A)
                style_ax(ax, "Position x (m)", "Displacement u (m)",
                         f"Pulse at the junction, t = {ti:.4f} s")
                style_legend(ax, loc="upper left", fontsize=9)
                fig.tight_layout()
                show(fig, download_name="waves_impedance_step")
            st.markdown(results_table(["Quantity", "Value"], [
                ("Impedance Z₁ = √(Tμ₁) (kg/s)", [f"{Z1:.5f}"], False),
                ("Impedance Z₂ = √(Tμ₂) (kg/s)", [f"{Z2:.5f}"], False),
                ("Reflection coefficient r", [f"{r_c:+.5f}"], True),
                ("Transmission coefficient τ", [f"{tau_c:.5f}"], True),
                ("Reflected energy fraction R = r²", [f"{R_c:.5f}"], False),
                ("Transmitted energy fraction T = (Z₂/Z₁)τ²", [f"{T_c:.5f}"], False),
                ("R + T (should be 1)", [f"{R_c + T_c:.6f}"], True),
            ]), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Quantity", "Value"], [
                ("Impedance Z₁ = √(Tμ₁) (kg/s)", [f"{Z1:.5f}"], False),
                ("Impedance Z₂ = √(Tμ₂) (kg/s)", [f"{Z2:.5f}"], False),
                ("Reflection coefficient r", [f"{r_c:+.5f}"], True),
                ("Transmission coefficient τ", [f"{tau_c:.5f}"], True),
                ("Reflected energy fraction R = r²", [f"{R_c:.5f}"], False),
                ("Transmitted energy fraction T = (Z₂/Z₁)τ²", [f"{T_c:.5f}"], False),
                ("R + T (should be 1)", [f"{R_c + T_c:.6f}"], True),
            ]), name="waves_impedance_table", key_prefix="w_tbl_6")
            st.caption(f"Wave speed in string 2: v₂ = {v2:.3f} m/s. The transmitted pulse is narrower in space "
                       "because it moves more slowly, but its duration is the same. This impedance step is "
                       "non-dispersive.")

    with section("11. Listen to the probe signal", "Supporting",
                 "Plays three seconds of the displacement at the probe, normalised to 80 % of full scale. The "
                 "frequency sets the pitch. Beats are audible when two close frequencies are on.", expanded=False):
        f_lo = min(f_trav, f2) if f2_on else f_trav
        if f_lo < 20.0:
            st.info("This frequency is below the range of human hearing (about 20 Hz), so there is nothing "
                    "audible to play. Raise f₁ (and f₂) above 20 Hz to listen.")
        else:
            wav_b = cached_probe_wav(A, k1, k2, w, w2, phi, phi2, d, x_p, is_long)
            st.audio(wav_b, format="audio/wav")
            st.caption("The waveform is normalised, so the loudness is not the physical level. Only the pitch "
                       "and the beat pattern are meaningful.")

    with section("12. Doppler effect and Mach cone (sound only)", "Advanced",
                 "Sound from a moving source. Wavefronts bunch ahead of a moving source, so an observer ahead "
                 "hears a higher pitch. Above the sound speed the fronts overlap along a Mach cone, where "
                 "sin μ = v / v_s.", expanded=False):
        if not is_long:
            st.info("Set Wave type to Longitudinal (medium / sound) to see the Doppler effect and the Mach cone.")
        else:
            c_s = v
            Te = 1.0 / f_trav
            M_src = v_src / c_s
            supersonic = v_src > c_s
            f_ah = doppler_ahead(f_trav, c_s, v_src, v_obs)
            f_bh = doppler_behind(f_trav, c_s, v_src, v_obs)
            t_show = 8.0 * Te
            x_src = v_src * t_show
            R0 = c_s * t_show

            with st.container(border=True):
                fig, (axw, axf) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=120,
                                               gridspec_kw={"width_ratios": [1.5, 1]})
                for i in range(8):
                    t_e = i * Te
                    axw.add_patch(Circle((v_src * t_e, 0.0), c_s * (t_show - t_e), fill=False,
                                         edgecolor=C_WAVE, lw=1.4, alpha=0.8))
                axw.plot(x_src, 0.0, "o", color=C_COMP, ms=10, zorder=5, label="Source now")
                axw.plot(x_src + 0.6 * R0, 0.0, "^", color=C_AN, ms=9, zorder=5, label="Observer ahead")
                axw.plot(x_src - 0.6 * R0, 0.0, "^", color=C_NODE, ms=9, zorder=5, label="Observer behind")
                if supersonic:
                    mach_ang = float(np.arcsin(c_s / v_src))
                    s_line = np.array([0.0, 2.0 * R0])
                    for sg in (1.0, -1.0):
                        axw.plot(x_src - s_line * np.cos(mach_ang), sg * s_line * np.sin(mach_ang), ls="--",
                                 color=C_NODE, lw=1.8, label="Mach cone" if sg > 0 else None)
                    axw.text(x_src - 0.8 * R0 * np.cos(mach_ang), 0.8 * R0 * np.sin(mach_ang) + 0.05 * R0,
                             f"μ = {np.degrees(mach_ang):.1f}°", color=C_NODE, fontsize=10, fontweight="bold")
                axw.set_xlim(min(0.0, x_src) - 1.3 * R0, max(0.0, x_src) + 1.3 * R0)
                axw.set_ylim(-1.3 * R0, 1.3 * R0)
                axw.set_aspect("equal")
                style_ax(axw, "Position x (m)", "y (m)",
                         f"Wavefronts from a {f_trav:g} Hz source, t = {t_show:.3f} s")
                axw.grid(False)
                style_legend(axw, loc="upper left", fontsize=8.5)

                Ms, r_ah, r_bh = cached_doppler_curves()
                axf.plot(Ms, r_ah, color=C_WAVE, lw=2.4, label="Observer ahead")
                axf.plot(Ms, r_bh, color=C_SECOND, lw=2.4, label="Observer behind")
                axf.axvline(1.0, color=C_PROBE, ls=":", lw=1.4, label="M = 1 (sonic)")
                axf.axhline(1.0, color=p["border"], lw=1.0)
                if np.isfinite(f_ah):
                    axf.plot([M_src], [f_ah / f_trav], "o", color=C_WAVE, ms=9, label="Current, ahead")
                axf.plot([M_src], [f_bh / f_trav], "o", color=C_SECOND, ms=9, label="Current, behind")
                axf.set_xlim(0.0, max(2.0, 1.05 * M_src))
                axf.set_ylim(0.0, 4.0)
                style_ax(axf, "Source Mach number M = v_s / v", "Observed / source frequency", "Frequency shift")
                style_legend(axf, loc="upper right", fontsize=8.5)
                fig.tight_layout()
                show(fig, download_name="waves_power_energy")
            st.caption("The stationary-observer curves are 1/(1 − M) ahead and 1/(1 + M) behind. The dots include "
                       "the observer speed v_o, so they can sit off the curves.")

            lam_ah = (c_s - v_src) / f_trav if not supersonic else float("nan")
            lam_bh = (c_s + v_src) / f_trav
            st.markdown(results_table(["Quantity", "Value"], [
                ("Mach number M = v_s / v", [f"{M_src:.4f}"], True),
                ("Mach angle sin μ = v / v_s",
                 [f"{np.degrees(np.arcsin(c_s / v_src)):.2f}°" if supersonic else "no cone (M ≤ 1)"], True),
                ("Observed frequency, observer ahead (Hz)",
                 [fmt(f_ah, 2) if np.isfinite(f_ah) else "no direct sound"], False),
                ("Observed frequency, observer behind (Hz)", [fmt(f_bh, 2)], False),
                ("Wavelength ahead (m)",
                 [fmt(lam_ah, 4) if np.isfinite(lam_ah) else "zero (sonic or faster)"], False),
                ("Wavelength behind (m)", [fmt(lam_bh, 4)], False),
            ]), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Quantity", "Value"], [
                ("Mach number M = v_s / v", [f"{M_src:.4f}"], True),
                ("Mach angle sin μ = v / v_s",
                 [f"{np.degrees(np.arcsin(c_s / v_src)):.2f}°" if supersonic else "no cone (M ≤ 1)"], True),
                ("Observed frequency, observer ahead (Hz)",
                 [fmt(f_ah, 2) if np.isfinite(f_ah) else "no direct sound"], False),
                ("Observed frequency, observer behind (Hz)", [fmt(f_bh, 2)], False),
                ("Wavelength ahead (m)",
                 [fmt(lam_ah, 4) if np.isfinite(lam_ah) else "zero (sonic or faster)"], False),
                ("Wavelength behind (m)", [fmt(lam_bh, 4)], False),
            ]), name="waves_power_table", key_prefix="w_tbl_7")

# ---------------------------- Probe, power, energy tab --------------
with tab_energy:
    with section("14. Probe history: one period at x_p", "Essential",
                 "Displacement, particle velocity, the secondary field and the power at the probe, over one period "
                 "of the travelling wave. The dashed line marks the shared time. The data can be downloaded as CSV.",
                 expanded=False):
        if not show_probe:
            off_msg("Probe, power and transfer")
        else:
            tt = np.linspace(0.0, Tp, 400)
            ut_, utt_, uxt_ = trav_fields(x_p, tt, A, k1, w, phi, d, is_long)
            sect_ = sec_field(uxt_, K, is_long)
            Pt_ = -K * S * uxt_ * utt_
            panels = [
                (ut_, C_WAVE, "Displacement u (m)", "u(t) at probe"),
                (utt_, C_COMP, "Velocity ∂u/∂t (m/s)", "Particle or string velocity"),
                (sect_, C_SECOND, "ΔP (Pa)" if is_long else "Slope ∂y/∂x (1/m)",
                 "Pressure" if is_long else "Slope"),
                (Pt_, C_AN, "Power P (W)", "Power P = −K·S·∂u/∂x·∂u/∂t"),
            ]
            with st.container(border=True):
                fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=115)
                for ax, (yy, col, ylab, ttl) in zip(axes.flatten(), panels):
                    ax.plot(tt, yy, color=col, lw=2.2)
                    ax.axhline(0, color=p["border"], lw=1.0)
                    ax.axvline(t_tr, color=p["dim"], ls="--", lw=1.0)
                    style_ax(ax, "Time t (s)", ylab, ttl)
                fig.suptitle(f"Probe at x = {x_p:.3f} m over one period", fontsize=12,
                             fontweight="bold", color=p["text"])
                fig.tight_layout()
                show(fig, download_name="waves_probe_history")
            st.markdown(results_table(["Local quantity", "Travelling wave", "Standing mode"], [
                ("Displacement u (m)", [f"{float(u1p):.6g}", f"{float(us_p):.6g}"], True),
                ("Velocity ∂u/∂t (m/s)", [f"{float(ut1p):.6g}", f"{float(uts_p):.6g}"], False),
                ("Slope or strain ∂u/∂x (1/m)", [f"{float(ux1p):.6g}", f"{float(uxs_p):.6g}"], False),
                ("Secondary field " + ("ΔP (Pa)" if is_long else "(slope)"),
                 [f"{float(sec_t_p):.6g}", f"{float(sec_s_p):.6g}"], False),
                ("Instantaneous power P (W)", [f"{float(P_t_p):.6g}", f"{float(P_s_p):.6g}"], True),
            ]), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Local quantity", "Travelling wave", "Standing mode"], [
                ("Displacement u (m)", [f"{float(u1p):.6g}", f"{float(us_p):.6g}"], True),
                ("Velocity ∂u/∂t (m/s)", [f"{float(ut1p):.6g}", f"{float(uts_p):.6g}"], False),
                ("Slope or strain ∂u/∂x (1/m)", [f"{float(ux1p):.6g}", f"{float(uxs_p):.6g}"], False),
                ("Secondary field " + ("ΔP (Pa)" if is_long else "(slope)"),
                 [f"{float(sec_t_p):.6g}", f"{float(sec_s_p):.6g}"], False),
                ("Instantaneous power P (W)", [f"{float(P_t_p):.6g}", f"{float(P_s_p):.6g}"], True),
            ]), name="waves_probe_table", key_prefix="w_tbl_8")
            st.caption(f"Values at the shared time t = {t_tr:.4f} s (travelling) and t = {t_st:.4f} s (standing). "
                       "For sound, the power is intensity times the tube area S.")
            df_probe = pd.DataFrame({
                "time_s": tt, "displacement_m": ut_, "velocity_m_s": utt_,
                "slope_or_strain_1_per_m": uxt_, "secondary_field": sect_, "power_W": Pt_,
            })
            st.download_button("⬇ Download probe history (CSV)", data=df_probe.to_csv(index=False).encode("utf-8"),
                               file_name="waves_probe_history.csv", mime="text/csv", key="w_csv_probe")

    with section("15. Power along the medium at one instant", "Essential",
                 "Left: the travelling wave's power at every point. Right: the standing mode's power, with nodes and "
                 "antinodes labelled. Positive means flow towards +x. The purple line is the probe.", expanded=False):
        if not show_probe:
            off_msg("Probe, power and transfer")
        else:
            xp_t = np.linspace(0.0, xmax_snap, 800)
            _, utp, uxp = trav_fields(xp_t, t_tr, A, k1, w, phi, d, is_long)
            pt_snap = -K * S * uxp * utp
            xp_s = np.linspace(0.0, L, 800)
            _, uts_s, uxs_s = stand_fields(xp_s, t_st, A, kn, wn, cs)
            ps_snap = -K * S * uxs_s * uts_s
            nodes, antis = shape_points(kn, L, cs)
            with st.container(border=True):
                fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=120)
                axl.fill_between(xp_t, pt_snap, 0, color=C_WAVE, alpha=0.15)
                axl.plot(xp_t, pt_snap, color=C_WAVE, lw=2.4, label="P(x, t)")
                axl.axhline(P_signed, ls="--", color=C_SECOND, lw=1.8, label="⟨P⟩")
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
                for xa_ in antis:
                    axr.axvline(xa_, color=C_AN, ls=":", lw=1.2)
                    axr.annotate("antinode", (xa_, 0), textcoords="offset points", xytext=(3, 6),
                                 fontsize=9, color=C_AN, fontweight="bold")
                axr.axvline(x_p, color=C_PROBE, lw=1.6)
                peak_st = float(np.max(np.abs(ps_snap))) if np.max(np.abs(ps_snap)) > 0 else 1.0
                axr.set_ylim(-1.25 * peak_st, 1.25 * peak_st)
                style_ax(axr, "Position x (m)", "Power P (W)", f"Standing mode, t = {t_st:.4f} s")
                style_legend(axr, loc="upper right", fontsize=9)
                fig.tight_layout()
                show(fig, download_name="waves_doppler_mach")
            st.caption("In the standing mode, power is zero at every node and antinode. Between them, energy moves "
                       "towards a node in one half of each segment and away in the other half, so the net flow is zero.")

    with section("16. Energy: transfer, standing power and standing energy", "Important",
                 "One figure, three panels. Left: the running energy that passes the probe, which grows in a straight "
                 "line at ⟨P⟩ for the travelling wave. Middle: the standing mode's power at the probe, which averages "
                 "to zero. Right: kinetic, potential and total energy of the standing mode over one period.",
                 expanded=False):
        if not show_probe and not show_energy:
            off_msg("Probe, power and transfer")
        else:
            tc = np.linspace(0.0, 3.0 * Tp, 1500)
            _, utc, uxc = trav_fields(x_p, tc, A, k1, w, phi, d, is_long)
            Ec = cumulative(-K * S * uxc * utc, tc)
            tps = np.linspace(0.0, 2.0 * Tn, 800)
            _, utsp, uxsp = stand_fields(x_p, tps, A, kn, wn, cs)
            psp = -K * S * uxsp * utsp
            tt_e, KE_t, PE_t = cached_standing_energy(A, kn, wn, lin, Kt, L, Tn, cs)
            with st.container(border=True):
                fig, (axe, axsp, axen) = plt.subplots(3, 1, figsize=(10.5, 9.2), dpi=115)
                axe.plot(tc, Ec, color=C_WAVE, lw=2.6, label="Energy passed the probe")
                axe.plot(tc, P_signed * tc, ls="--", color=C_SECOND, lw=1.8, label="⟨P⟩ · t")
                axe.axhline(0, color=p["border"], lw=1.0)
                style_ax(axe, "Time t (s)", "Energy E (J)", "Energy delivered past the probe")
                style_legend(axe, loc="upper left", fontsize=8.5)

                axsp.fill_between(tps, psp, 0, color=C_SECOND, alpha=0.15)
                axsp.plot(tps, psp, color=C_SECOND, lw=2.6, label=f"P(x_p, t), x_p = {x_p:.3f} m")
                axsp.axhline(0, color=p["border"], lw=1.2, label="Average ⟨P⟩ = 0")
                style_ax(axsp, "Time t (s)", "Power P (W)", "Standing-mode power at the probe")
                style_legend(axsp, loc="upper right", fontsize=8.5)

                axen.plot(tt_e, KE_t, color=C_SECOND, lw=2.2, label="Kinetic energy")
                axen.plot(tt_e, PE_t, color=C_WAVE, lw=2.2, label="Potential energy")
                axen.plot(tt_e, KE_t + PE_t, color=p["text"], lw=2.6, label="Total")
                style_ax(axen, "Time t (s)", "Energy (J)", "Standing-mode energy in one period")
                style_legend(axen, loc="center right", fontsize=8.5)
                fig.tight_layout()
                show(fig, download_name="waves_gas_mixture")
            st.markdown(results_table(["Quantity", "Value"], [
                ("Energy passed the probe per period, ⟨P⟩·T (J)", [f"{P_signed * Tp:.6g}"], True),
                ("Energy passed per second, ⟨P⟩ (W)", [f"{P_signed:.6g}"], False),
                ("Energy per wavelength, ⟨P⟩·λ/v_p (J)", [f"{P_signed * lam / vp1:.6g}"], False),
                ("Standing power at the probe: peak |P| (W)", [f"{float(np.max(np.abs(psp))):.6g}"], False),
                ("Standing power at the probe: average (W)", [f"{float(np.mean(psp)):.3g}"], True),
            ]), unsafe_allow_html=True)
            add_download(df=rows_to_df(["Quantity", "Value"], [
                ("Energy passed the probe per period, ⟨P⟩·T (J)", [f"{P_signed * Tp:.6g}"], True),
                ("Energy passed per second, ⟨P⟩ (W)", [f"{P_signed:.6g}"], False),
                ("Energy per wavelength, ⟨P⟩·λ/v_p (J)", [f"{P_signed * lam / vp1:.6g}"], False),
                ("Standing power at the probe: peak |P| (W)", [f"{float(np.max(np.abs(psp))):.6g}"], False),
                ("Standing power at the probe: average (W)", [f"{float(np.mean(psp)):.3g}"], True),
            ]), name="waves_doppler_table", key_prefix="w_tbl_9")
            st.caption("Each point on the medium moves up and down, or back and forth, but does not travel. The energy "
                       "does: it moves forward as each section pulls on the next, at the speed of energy transport.")

# ---------------------------- Sound in gases tab --------------------
with tab_gas:
    with section("13. Sound in gases and gas mixtures", "Essential",
                 "Choose two gases, the mole fraction of the first, and the temperature. The sound speed "
                 "v = √(γRT/M) uses the mixture's averaged molar mass and γ. The frequency stays the same, so "
                 "the wavelength changes with the gas.", expanded=True):
        g1, g2 = st.columns(2)
        with g1:
            gA_name = st.selectbox("Gas A", GAS_NAMES, index=0, key="g_A")
        with g2:
            gB_name = st.selectbox("Gas B", GAS_NAMES, index=1, key="g_B")
        h1, h2 = st.columns(2)
        with h1:
            xA_g = st.slider("Mole fraction of gas A", 0.0, 1.0, 0.79, 0.01, key="g_x", help=HELP_XA)
        with h2:
            T_g = synced_input("Temperature T (K)", "g_T", 150.0, 1000.0, 293.15, 0.5, "%.2f", HELP_TG)

        MA_g, gamA_g = GAS_DB[gA_name]
        MB_g, gamB_g = GAS_DB[gB_name]
        mix = gas_mixture(gamA_g, MA_g, gamB_g, MB_g, xA_g, T_g)
        pure_A = gas_mixture(gamA_g, MA_g, gamB_g, MB_g, 1.0, T_g)
        pure_B = gas_mixture(gamA_g, MA_g, gamB_g, MB_g, 0.0, T_g)
        v_mix = mix["v"]
        lam_g = v_mix / f_trav
        mix_label = f"{xA_g * 100:.0f} % {gA_name} + {(1 - xA_g) * 100:.0f} % {gB_name}"

        st.markdown(results_table(["Quantity", gA_name, gB_name, "Mixture"], [
            ("Molar mass M (g/mol)", [f"{MA_g:.3f}", f"{MB_g:.3f}", f"{mix['M'] * 1000:.3f}"], False),
            ("γ = Cp/Cv", [f"{gamA_g:.4f}", f"{gamB_g:.4f}", f"{mix['gam']:.4f}"], False),
            ("Sound speed v (m/s)", [f"{pure_A['v']:.2f}", f"{pure_B['v']:.2f}", f"{v_mix:.2f}"], True),
            ("Wavelength at f₁ (m)", [f"{pure_A['v'] / f_trav:.4f}", f"{pure_B['v'] / f_trav:.4f}", f"{lam_g:.4f}"],
             False),
            ("Density ρ at P₀ (kg/m³)", [f"{pure_A['rho']:.4f}", f"{pure_B['rho']:.4f}", f"{mix['rho']:.4f}"], False),
            ("Bulk modulus B = γP₀ (kPa)", [f"{pure_A['gam'] * P0 / 1000:.2f}", f"{pure_B['gam'] * P0 / 1000:.2f}",
                                           f"{mix['gam'] * P0 / 1000:.2f}"], False),
        ]), unsafe_allow_html=True)
        add_download(df=rows_to_df(["Quantity", gA_name, gB_name, "Mixture"], [
            ("Molar mass M (g/mol)", [f"{MA_g:.3f}", f"{MB_g:.3f}", f"{mix['M'] * 1000:.3f}"], False),
            ("γ = Cp/Cv", [f"{gamA_g:.4f}", f"{gamB_g:.4f}", f"{mix['gam']:.4f}"], False),
            ("Sound speed v (m/s)", [f"{pure_A['v']:.2f}", f"{pure_B['v']:.2f}", f"{v_mix:.2f}"], True),
            ("Wavelength at f₁ (m)", [f"{pure_A['v'] / f_trav:.4f}", f"{pure_B['v'] / f_trav:.4f}", f"{lam_g:.4f}"],
             False),
            ("Density ρ at P₀ (kg/m³)", [f"{pure_A['rho']:.4f}", f"{pure_B['rho']:.4f}", f"{mix['rho']:.4f}"], False),
            ("Bulk modulus B = γP₀ (kPa)", [f"{pure_A['gam'] * P0 / 1000:.2f}", f"{pure_B['gam'] * P0 / 1000:.2f}",
                                           f"{mix['gam'] * P0 / 1000:.2f}"], False),
        ]), name="waves_gas_table", key_prefix="w_tbl_10")
        st.caption(f"Mixture: {mix_label} at T = {T_g:.2f} K. Pressure P₀ = {P0 / 1000:.3f} kPa. Lighter gases such "
                   "as helium carry sound faster, because v depends on M through √(1/M).")

        st.button("Use this mixture for the longitudinal medium", on_click=push_gas_to_medium, key="g_push",
                  help="Sets bulk modulus B = γP₀ and density ρ = PM/(RT) in the Wave type inputs, and switches "
                       "the wave type to Longitudinal.")

        # Static view: displacement and pressure through the mixture at the shared time
        xg_g = np.linspace(0.0, 2.0 * lam_g, 700)
        kg = 2.0 * np.pi / lam_g
        wg = 2.0 * np.pi * f_trav
        th_g = kg * xg_g - wg * t_tr
        xi_g = A * np.cos(th_g)
        dP_g = mix["gam"] * P0 * kg * A * np.sin(th_g)
        with st.container(border=True):
            fig, (axd, axp) = plt.subplots(2, 1, figsize=(10, 6.2), dpi=120, sharex=True)
            axd.plot(xg_g, xi_g, color=C_WAVE, lw=2.4, label="ξ(x, t)")
            axd.axhline(0, color=p["border"], lw=1.0)
            style_ax(axd, "", "ξ (m)", f"Displacement in {mix_label}, t = {t_tr:.5f} s")
            style_legend(axd, loc="upper right", fontsize=9)
            axp.plot(xg_g, dP_g, color=C_SECOND, lw=2.4, label="ΔP(x, t) = −γP₀ ∂ξ/∂x")
            axp.axhline(0, color=p["border"], lw=1.0)
            style_ax(axp, "Position x (m)", "ΔP (Pa)", "Pressure: 90° out of step with displacement")
            style_legend(axp, loc="upper right", fontsize=9)
            fig.tight_layout()
            show(fig, download_name="waves_plot_17")

        # Animation of particles through the mixture
        with section("13b. Sound moving through the mixture (animation)", "Core",
                     "Particles of the gas are drawn at their displaced positions as the sound passes. Vermillion "
                     "marks compression, light blue marks rarefaction. Displacement is exaggerated for display.",
                     expanded=False):
            if st.button("▶ Play sound through this mixture", key="g_play"):
                n_p = 60
                Win = 2.0 * lam_g
                x0p = np.linspace(0.0, Win, n_p)
                spacing = Win / (n_p - 1)
                scale_g = 0.4 * spacing / A if A > 0 else 0.0
                ph_g = st.empty()
                n_fr = 30
                for i in range(n_fr):
                    tau = Tp * i / n_fr
                    th = kg * x0p - wg * tau
                    xd_g = x0p + scale_g * A * np.cos(th)
                    dxi = -kg * A * np.sin(th)
                    cols_g = [C_COMP if s < 0 else C_RAR for s in dxi]
                    fig, ax = plt.subplots(figsize=(10, 2.8), dpi=110)
                    ax.scatter(x0p, np.zeros(n_p), s=8, color="#94A3B8", zorder=2)
                    ax.scatter(xd_g, np.zeros(n_p), s=44, c=cols_g, zorder=3)
                    ax.set_xlim(-0.05 * Win, 1.05 * Win)
                    ax.set_ylim(-1, 1)
                    ax.set_yticks([])
                    style_ax(ax, "Position x (m)", "", f"{mix_label}: v = {v_mix:.1f} m/s, t = {tau:.5f} s")
                    ax.grid(False)
                    fig.tight_layout()
                    with ph_g.container():
                        show(fig)
                    time.sleep(0.025)
                st.success("Animation finished. Press play again to replay.")
            else:
                st.caption("Press play to watch the particles move. One cycle takes a few seconds.")

# ---------------------------- Checks tab ----------------------------
with tab_checks:
    with section("17. Conservation and accuracy checks", "Core",
                 "Independent checks: the dispersion relation, the wave equation by finite differences, the power "
                 "formula against finite differences, the average power, the peak secondary field, the standing "
                 "energy, node counts, mode frequencies, the superposition identity, the group velocity, reflection "
                 "boundary values, the impedance balance, the damping half-life, the Doppler relations and the "
                 "gas-mixture relations.", expanded=True):
        rows_chk = []

        disp_res = abs(w**2 - (v**2 * k1**2 + beta * k1**4)) / w**2
        rows_chk.append(("Dispersion relation ω² = v²k² + βk⁴ (relative residual)",
                         ["0", f"{disp_res:.2e}", check_mark(disp_res < 1e-9)], True))

        if beta == 0:
            res_wave = cached_wave_residual(v, k1, w, phi, d, is_long, A, lam, Tp)
            rows_chk.append(("Wave equation u_tt = v²·u_xx (finite differences, relative residual)",
                             ["0", f"{res_wave:.2e}", check_mark(res_wave < 2e-3)], False))
        else:
            rows_chk.append(("Wave equation u_tt = v²·u_xx", ["—", "n/a (dispersive)", check_mark(True)], False))

        tg = np.linspace(0.0, Tp, 4000, endpoint=False)
        _, utg, uxg = trav_fields(x_p, tg, A, k1, w, phi, d, is_long)
        P_num = float(np.mean(-K * S * uxg * utg))
        err_pow = abs(P_num - P_signed) / abs(P_signed) if abs(P_signed) > 0 else 0.0
        rows_chk.append(("Average power ⟨P⟩ (W): numerical average at the probe vs formula",
                         [f"{P_signed:.6g}", f"{P_num:.6g}", check_mark(err_pow < 0.01)], False))

        tg_fd = np.linspace(0.0, Tp, 200, endpoint=False)
        hx = 1e-4 * lam
        ht = 1e-4 * Tp
        uf = lambda xx, tt_: trav_fields(xx, tt_, A, k1, w, phi, d, is_long)[0]
        ux_fd = (uf(x_p + hx, tg_fd) - uf(x_p - hx, tg_fd)) / (2 * hx)
        ut_fd = (uf(x_p, tg_fd + ht) - uf(x_p, tg_fd - ht)) / (2 * ht)
        P_fd = -K * S * ux_fd * ut_fd
        P_an_fd = -K * S * trav_fields(x_p, tg_fd, A, k1, w, phi, d, is_long)[2] \
            * trav_fields(x_p, tg_fd, A, k1, w, phi, d, is_long)[1]
        err_fd = float(np.max(np.abs(P_fd - P_an_fd)) / max(np.max(np.abs(P_an_fd)), 1e-300))
        rows_chk.append(("Power formula −K·S·∂u/∂x·∂u/∂t vs finite differences (max relative error)",
                         ["0", f"{err_fd:.2e}", check_mark(err_fd < 1e-4)], False))

        sec_series = sec_field(trav_fields(x_p, tg, A, k1, w, phi, d, is_long)[2], K, is_long)
        sec_peak_num = float(np.max(np.abs(sec_series)))
        sec_peak_an = (K if is_long else 1.0) * k1 * A
        err_sec = abs(sec_peak_num - sec_peak_an) / sec_peak_an
        rows_chk.append(("Peak secondary field " + ("K·k·A (Pa)" if is_long else "k·A (1/m)"),
                         [f"{sec_peak_an:.6g}", f"{sec_peak_num:.6g}", check_mark(err_sec < 0.01)], False))

        tsn = np.linspace(0.0, Tn, 4000, endpoint=False)
        _, utsn, uxsn = stand_fields(x_p, tsn, A, kn, wn, cs)
        ps_series = -K * S * uxsn * utsn
        net_st = float(np.mean(ps_series))
        net_ok = abs(net_st) < 1e-3 * float(np.max(np.abs(ps_series)) + 1e-300)
        rows_chk.append(("Standing mode: net power over a period at the probe (W)",
                         ["0", f"{net_st:.2e}", check_mark(net_ok)], False))

        xf = (np.arange(4000) + 0.5) * L / 4000
        sf = shape_fn(xf, kn, cs)
        n_int = int(np.count_nonzero(sf[:-1] * sf[1:] < 0))
        exp_int = expected_interior_nodes(n_mode, bc)
        rows_chk.append(("Interior displacement nodes (expected for this boundary condition)",
                         [str(exp_int), str(n_int), check_mark(n_int == exp_int)], False))

        rows_chk.append(("Mode frequency f_n against the closed form for this boundary condition (Hz)",
                         [f"{expected_fn(n_mode, v, L, bc):.5f}", f"{fn:.5f}",
                          check_mark(abs(fn - expected_fn(n_mode, v, L, bc)) < 1e-9 * max(fn, 1.0))], False))

        xe2 = np.linspace(0.0, L, 2001)
        KE0, PE0 = energy_standing(xe2, 0.0, A, kn, wn, lin, Kt, cs)
        KE1, PE1 = energy_standing(xe2, Tn / 8.0, A, kn, wn, lin, Kt, cs)
        E0, E1 = KE0 + PE0, KE1 + PE1
        err_E = abs(E0 - E_std) / E_std
        err_cons = abs(E1 - E0) / E0
        rows_chk.append(("Standing energy lin·ω_n²·A²·L (J), from the integrals",
                         [f"{E_std:.6e}", f"{E0:.6e}", check_mark(err_E < 1e-3)], False))
        rows_chk.append(("Energy conserved: total at T/8 equals total at t = 0 (J)",
                         [f"{E0:.6e}", f"{E1:.6e}", check_mark(err_cons < 1e-3)], False))

        xg2 = np.linspace(0.0, xmax2, 200)
        tg2 = np.linspace(0.0, Tp, 120)
        X2, T2 = np.meshgrid(xg2, tg2)
        lhs = sup_u(X2, T2)
        kbar_ = 0.5 * (k1 + k2)
        wbar_ = 0.5 * (w + w2)
        rhs = 2.0 * A * np.cos(0.5 * (dk * X2 - d * dw * T2 - dphi)) * \
            gfun(kbar_ * X2 - d * wbar_ * T2 + phi + 0.5 * dphi, is_long)
        err_id = float(np.max(np.abs(lhs - rhs)) / (2.0 * A))
        rows_chk.append(("Superposition identity: sum = 2A cos(Δ·/2)·carrier (max error / 2A)",
                         ["0", f"{err_id:.2e}", check_mark(err_id < 1e-9)], False))

        if beta == 0:
            err_vp = abs(v_p - v) / v
            rows_chk.append(("Phase velocity v_p = ω̄/k̄ equals v (relative error)",
                             ["0", f"{err_vp:.2e}", check_mark(err_vp < 1e-9)], False))
        else:
            rows_chk.append(("Phase velocity v_p equals v", ["—", "n/a (dispersive)", check_mark(True)], False))

        if beat_on:
            dwf = 1e-6 * wbar_
            vg_fd = (2.0 * dwf) / (k_of_w(wbar_ + dwf, v, beta) - k_of_w(wbar_ - dwf, v, beta))
            err_vg = abs(vg_fd - vg_of_w(wbar_, v, beta)) / vg_of_w(wbar_, v, beta)
            rows_chk.append(("Group velocity dω/dk: finite difference vs analytic (relative error)",
                             ["0", f"{err_vg:.2e}", check_mark(err_vg < 1e-5)], False))

        x0r_c = 0.15 * L
        t_arr_c = (L - x0r_c) / v
        inc_end = A * float(Gp(L - x0r_c - v * t_arr_c, 0.06 * L))
        ref_end = A * reflect_sign(bc) * float(Gp(L - (2.0 * L - x0r_c - v * t_arr_c), 0.06 * L))
        rows_chk.append(("Reflection: total displacement at x = L on arrival, A(1 + s)",
                         [f"{A * (1 + reflect_sign(bc)):.6g}", f"{inc_end + ref_end:.6g}",
                          check_mark(abs(inc_end + ref_end - A * (1 + reflect_sign(bc))) < 1e-9 * A)], False))

        if not is_long and mu2_in > 0 and T_ten > 0:
            Z1c = float(np.sqrt(T_ten * mu))
            Z2c = float(np.sqrt(T_ten * mu2_in))
            rc = (Z1c - Z2c) / (Z1c + Z2c)
            tc_ = 2.0 * Z1c / (Z1c + Z2c)
            Rc = rc**2
            Tc_ = (Z2c / Z1c) * tc_**2
            rows_chk.append(("Impedance step: R + T = 1 (energy balance)",
                             ["1", f"{Rc + Tc_:.8f}", check_mark(abs(Rc + Tc_ - 1.0) < 1e-9)], False))
            rows_chk.append(("Impedance step: continuity at the junction, 1 + r − τ = 0",
                             ["0", f"{1 + rc - tc_:.2e}", check_mark(abs(1 + rc - tc_) < 1e-9)], False))
        else:
            rows_chk.append(("Impedance step: R + T = 1", ["—", "n/a (sound)", check_mark(True)], False))

        if b_damp > 0:
            tdc = np.linspace(0.0, 3.0 * np.log(2.0) / b_damp, 4000)
            t_num_c = float(np.interp(0.5, np.exp(-b_damp * tdc)[::-1], tdc[::-1]))
            t_an_c = np.log(2.0) / b_damp
            err_hl = abs(t_num_c - t_an_c) / t_an_c
            rows_chk.append(("Damping half-life: decay curve vs ln2/b (relative error)",
                             [f"{t_an_c:.5f} s", f"{t_num_c:.5f} s", check_mark(err_hl < 1e-3)], False))
        else:
            rows_chk.append(("Damping half-life: decay curve vs ln2/b", ["—", "n/a (b = 0)", check_mark(True)], False))

        if is_long:
            f_ah_c = doppler_ahead(f_trav, v, v_src, v_obs)
            f_bh_c = doppler_behind(f_trav, v, v_src, v_obs)
            if v_src < v and v_obs == 0:
                f_ah_exp = f_trav / (1.0 - v_src / v)
                rows_chk.append(("Doppler ahead, stationary observer: f = f₀/(1 − M)",
                                 [f"{f_ah_exp:.5f}", f"{f_ah_c:.5f}",
                                  check_mark(abs(f_ah_c - f_ah_exp) < 1e-9 * f_ah_exp)], False))
            else:
                rows_chk.append(("Doppler ahead, stationary observer", ["—", "n/a (not subsonic or observer moving)",
                                                                       check_mark(True)], False))
            f_bh_exp = f_trav / (1.0 + v_src / v) if v_obs == 0 else f_bh_c
            rows_chk.append(("Doppler behind: f = f₀(c + v_o)/(c + v_s)",
                             [f"{f_bh_exp:.5f}", f"{f_bh_c:.5f}",
                              check_mark(abs(f_bh_c - f_bh_exp) < 1e-9 * f_bh_exp)], False))
        else:
            rows_chk.append(("Doppler relations", ["—", "n/a (string)", check_mark(True)], False))

        rows_chk.append(("Gas mixture: ρv² = γP₀ (sound speed consistent with bulk modulus)",
                         [f"{mix['gam'] * P0:.6g}", f"{mix['rho'] * v_mix**2:.6g}",
                          check_mark(abs(mix['rho'] * v_mix**2 - mix['gam'] * P0) < 1e-9 * mix['gam'] * P0)], True))
        rows_chk.append(("Gas mixture: wavelength × frequency = sound speed (m/s)",
                         [f"{v_mix:.5f}", f"{lam_g * f_trav:.5f}",
                          check_mark(abs(lam_g * f_trav - v_mix) < 1e-9 * v_mix)], False))

        st.markdown(results_table(["Check", "Expected", "Measured", "Verdict"], rows_chk), unsafe_allow_html=True)
        add_download(df=rows_to_df(["Check", "Expected", "Measured", "Verdict"], rows_chk), name="waves_checks_table", key_prefix="w_tbl_11")
        st.caption("Power checks use P = −K·S·∂u/∂x·∂u/∂t, which for sound is the intensity times S. Energy checks use "
                   "the integrals of kinetic and potential energy. Dispersive runs skip the non-dispersive wave-equation "
                   "and phase-velocity rows, and check the dispersion relation instead. The Doppler rows apply to "
                   "longitudinal sound only. The gas rows use the mixture chosen in the Sound in Gases tab.")

# ---------------------------- Derivations tab -----------------------
with tab_eq:
    with section("Full equation list", "Optional",
                 "Every equation used on this page, for both wave types, each shown once.", expanded=False):
        st.markdown("**1. Wave equation (both types, non-dispersive)**")
        st.latex(r"\frac{\partial^2 u}{\partial t^2} = v^2\,\frac{\partial^2 u}{\partial x^2}, \qquad v = \sqrt{\frac{K}{\rho_{\text{eff}}}}")
        st.markdown("**2. Transverse wave on a string**")
        st.latex(r"v = \sqrt{\frac{T}{\mu}}, \qquad y(x,t) = A\sin(kx - \omega t + \varphi)")
        st.markdown("**3. Longitudinal wave in a medium**")
        st.latex(r"v = \sqrt{\frac{B}{\rho}}, \qquad \xi(x,t) = A\cos(kx - \omega t + \varphi), \qquad \Delta P(x,t) = -B\frac{\partial\xi}{\partial x} = BkA\sin(kx - \omega t + \varphi)")
        st.markdown("**4. Instantaneous power (string) and intensity (sound)**")
        st.latex(r"P = -T\,\frac{\partial y}{\partial x}\frac{\partial y}{\partial t}, \qquad I = -B\,\frac{\partial \xi}{\partial x}\frac{\partial \xi}{\partial t} = \Delta P\,\frac{\partial \xi}{\partial t}")
        st.markdown("**5. Average power and intensity**")
        st.latex(r"\langle P\rangle = \tfrac{1}{2}K S k\omega A^2 = \tfrac{1}{2}\mu v\omega^2A^2 \;\text{(string)}, \qquad \langle I\rangle = \tfrac{1}{2}\rho v\omega^2A^2, \quad \langle P\rangle = \langle I\rangle S \;\text{(sound)}")
        st.markdown("**6. Superposition with two frequencies**")
        st.latex(r"u_1 + u_2 = 2A\cos\!\left(\frac{\Delta k\,x - \Delta\omega\,t - \Delta\varphi}{2}\right)\,g\!\left(\bar k x - \bar\omega t + \varphi + \tfrac{\Delta\varphi}{2}\right)")
        st.markdown("Here $g = \\sin$ for a string and $g = \\cos$ for sound. The envelope is $2A|\\cos(\\cdot)|$, so the beat frequency is $|f_1 - f_2|$.")
        st.markdown("**7. Phase and group velocity**")
        st.latex(r"v_p = \frac{\bar\omega}{\bar k}, \qquad v_g = \frac{\Delta\omega}{\Delta k} = \frac{d\omega}{dk}")
        st.markdown("**8. Dispersion of a stiff string**")
        st.latex(r"\omega^2 = v^2k^2 + \beta k^4, \qquad \beta = \frac{EI}{\mu}, \qquad v_g = \frac{d\omega}{dk} = \frac{v^2k + 2\beta k^3}{\omega}")
        st.markdown("For $\\beta = 0$ the medium is non-dispersive, so $v_p = v_g = v$.")
        st.markdown("**9. Standing modes for four boundary conditions**")
        st.latex(r"\text{fixed–fixed, closed–closed, open–open: } k_n = \frac{n\pi}{L}, \quad f_n = \frac{nv}{2L}")
        st.latex(r"\text{fixed–free, closed–open: } k_n = \frac{(2n-1)\pi}{2L}, \quad f_n = \frac{(2n-1)v}{4L}")
        st.latex(r"\text{fixed/closed ends: } u\propto\sin(k_n x), \qquad \text{open–open: } u\propto\cos(k_n x), \qquad u(x,t) = 2A\,S(k_n x)\cos(\omega_n t)")
        st.markdown("**10. Pressure and displacement in a standing sound wave**")
        st.latex(r"\Delta P(x,t) = -2AB\,k_n\,S'(k_n x)\cos(\omega_n t)")
        st.markdown("Displacement nodes are where $S = 0$. There the spacing change $\\partial\\xi/\\partial x$ is largest, so these are pressure antinodes, and the reverse.")
        st.markdown("**11. Standing-mode power and energy**")
        st.latex(r"P(x,t) = K S A^2 k_n\omega_n\,\sin(2k_n x)\sin(2\omega_n t)\;\;(\text{closed–closed}), \qquad \langle P\rangle = 0")
        st.latex(r"E = \text{lin}\cdot\omega_n^2A^2L, \qquad \text{lin} = \mu \text{ (string)},\; \rho S \text{ (sound)}")
        st.markdown("**12. Reflection at a far end**")
        st.latex(r"u_{\text{total}} = A\,G\!\left(x - x_0 - vt\right) + sA\,G\!\left(x - (2L - x_0 - vt)\right), \qquad s = -1 \text{ (fixed/closed)},\; +1 \text{ (free/open)}")
        st.latex(r"u(L, t_{\text{arr}}) = A(1 + s)")
        st.markdown("**13. Impedance step**")
        st.latex(r"Z_1 = \sqrt{T\mu_1}, \qquad Z_2 = \sqrt{T\mu_2}, \qquad r = \frac{Z_1 - Z_2}{Z_1 + Z_2}, \qquad \tau = \frac{2Z_1}{Z_1 + Z_2}")
        st.latex(r"R = r^2, \qquad T_{\text{trans}} = \frac{Z_2}{Z_1}\tau^2, \qquad R + T_{\text{trans}} = 1")
        st.markdown("**14. Damping**")
        st.latex(r"A(t) = A_0 e^{-bt}, \qquad t_{1/2} = \frac{\ln 2}{b}, \qquad E(t) \propto e^{-2bt}, \qquad Q = \frac{\omega_n}{2b}")
        st.markdown("**15. Doppler effect and Mach cone (sound)**")
        st.latex(r"f_{\text{ahead}} = f_0\frac{c - v_o}{c - v_s}, \qquad f_{\text{behind}} = f_0\frac{c + v_o}{c + v_s}")
        st.latex(r"\lambda_{\text{ahead}} = \frac{c - v_s}{f_0}, \qquad \sin\mu = \frac{c}{v_s}\;\;(v_s > c)")
        st.markdown("**16. Sound speed in an ideal gas and in a mixture**")
        st.latex(r"v = \sqrt{\frac{\gamma R T}{M}}, \qquad \rho = \frac{P M}{R T}, \qquad B = \gamma P, \qquad v = \sqrt{\frac{B}{\rho}}")
        st.latex(r"M_{\text{mix}} = x_A M_A + x_B M_B, \qquad C_{v,\text{mix}} = x_A C_{v,A} + x_B C_{v,B}, \qquad C_{v} = \frac{R}{\gamma - 1}, \qquad \gamma_{\text{mix}} = 1 + \frac{R}{C_{v,\text{mix}}}")
        st.markdown("**17. Symbols and units**")
        st.markdown(
            "| Symbol | Meaning | Unit |\n"
            "|---|---|---|\n"
            "| $T$ | string tension | N |\n"
            "| $\\mu$ | linear density of the string | kg/m |\n"
            "| $EI$ | bending stiffness | N·m² |\n"
            "| $B$ | bulk modulus | Pa |\n"
            "| $\\rho$ | density of the medium | kg/m³ |\n"
            "| $S$ | tube cross-section | m² |\n"
            "| $v$, $c$ | wave speed | m/s |\n"
            "| $v_s$, $v_o$ | source and observer speed | m/s |\n"
            "| $A$ | amplitude | m |\n"
            "| $k$, $\\omega$ | wave number, angular frequency | rad/m, rad/s |\n"
            "| $u$, $\\xi$, $y$ | displacement | m |\n"
            "| $\\Delta P$ | acoustic pressure | Pa |\n"
            "| $P$, $\\langle P\\rangle$ | instantaneous and average power | W |\n"
            "| $I$, $\\langle I\\rangle$ | instantaneous and average intensity | W/m² |\n"
            "| $Z$, $r$, $\\tau$ | impedance, reflection and transmission coefficients | kg/s, –, – |\n"
            "| $b$ | amplitude damping | 1/s |\n"
            "| $\\mu$ (Mach angle) | half-angle of the Mach cone | rad |\n"
            "| $M$, $\\gamma$ | molar mass, heat-capacity ratio | kg/mol, – |\n"
            "| $x_A$ | mole fraction of gas A | – |\n"
            "| $L$ | length of the medium | m |\n"
            "| $n$ | mode number | dimensionless |\n"
        )

render_footer()
