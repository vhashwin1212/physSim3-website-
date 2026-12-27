"""Double-Slit Interference & Diffraction: exact far-field optics.

N-slit Fraunhofer interference modulated by the single-slit diffraction envelope,
wavelength-to-RGB virtual observation screen, ray-path geometry, tip-to-tail
phasor addition, missing-order detection, wavelength dispersion sweep, exact vs.
small-angle comparison, and independent verification checks."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from lib.ui import (
    add_download, apply_css, check_mark, fmt, get_palette, page_header,
    read_param, render_footer, results_table, rows_to_df, section,
    share_link_bar, show, style_ax, style_legend, synced_input, theme_toggle,
)

st.set_page_config(page_title="Double-Slit Optics — PhysSim", layout="wide")

# ----------------------------------------------------------------
# Presets & constants
# ----------------------------------------------------------------
BASE = dict(
    wl=532.0, d=250.0, a=60.0, L=1.50, N=2, ym=15.0, y=3.2,
    env=True, sa=False, white=False,
    desc="Custom: the boxes below are used as typed.",
)

PRESETS = {
    "Custom (use the boxes)": None,
    "Classic Green Laser (532 nm)": dict(
        BASE, wl=532.0, d=250.0, a=60.0, L=1.50, N=2, ym=15.0, y=3.2,
        desc="Standard green diode laser through two 60 µm slits spaced 250 µm apart at L = 1.50 m.",
    ),
    "Red He–Ne (633 nm)": dict(
        BASE, wl=633.0, d=200.0, a=50.0, L=1.20, N=2, ym=20.0, y=3.8,
        desc="Classic helium–neon lab laser. Longer wavelength spreads the fringes wider than green.",
    ),
    "Missing Order (d/a = 3)": dict(
        BASE, wl=550.0, d=180.0, a=60.0, L=1.50, N=2, ym=25.0, y=13.8,
        desc="Because d/a = 3 exactly, the m = ±3 interference peaks fall on the p = ±1 diffraction minima and vanish.",
    ),
    "Single-Slit Limit (N = 1)": dict(
        BASE, wl=488.0, d=200.0, a=80.0, L=1.50, N=1, ym=20.0, y=4.5,
        desc="One slit only: pure sinc² diffraction pattern with no two-slit carrier fringes.",
    ),
    "Multi-Slit Grating (N = 6)": dict(
        BASE, wl=532.0, d=120.0, a=24.0, L=1.00, N=6, ym=20.0, y=4.4,
        desc="Six evenly spaced slits sharpen the principal maxima and suppress the light between them.",
    ),
    "Wide-Angle Stress Test": dict(
        BASE, wl=650.0, d=18.0, a=6.0, L=0.08, N=2, ym=60.0, y=18.0, sa=True,
        desc="Close screen (L = 8 cm) and fine slits: sin θ and tan θ diverge visibly across the screen.",
    ),
    "White-Light Spectrum": dict(
        BASE, wl=550.0, d=220.0, a=50.0, L=1.50, N=2, ym=18.0, y=3.8, env=False, white=True,
        desc="Broadband 7-wavelength superposition. Only the central m = 0 fringe is white; higher orders disperse into rainbows.",
    ),
}

HELP_WL = "Wavelength λ (nm) of the incident light (visible range: 380–750 nm)."
HELP_D = "Centre-to-centre separation d (µm) between adjacent slits. Controls interference fringe spacing Δy ≈ λL/d."
HELP_A = "Width a (µm) of each individual slit. Controls the diffraction envelope width 2λL/a. Must satisfy a ≤ d."
HELP_L = "Distance L (m) from the slit plane to the observation screen."
HELP_N = "Number of identical, evenly spaced slits N (1 = single slit, 2 = double slit, 3–12 = small grating)."
HELP_YM = "Half-width y_max (mm) of the displayed screen from −y_max to +y_max."
HELP_Y = "Probe position y (mm) on the screen. Drives the ray-path diagram, phasor sum, and local readout."


def _set_synced(k: str, val: float) -> None:
    st.session_state[f"{k}_num"] = float(val)
    st.session_state[f"{k}_sl"] = float(val)


def apply_preset() -> None:
    p = PRESETS.get(st.session_state.get("ds_preset"))
    if not p:
        return
    for k in ("wl", "d", "a", "L", "N", "ym", "y"):
        _set_synced(f"ds_{k}", float(p[k]))
    st.session_state["ds_env"] = bool(p["env"])
    st.session_state["ds_sa"] = bool(p["sa"])
    st.session_state["ds_white"] = bool(p["white"])


def reset_custom() -> None:
    st.session_state["ds_preset"] = "Custom (use the boxes)"
    for k in ("wl", "d", "a", "L", "N", "ym", "y"):
        _set_synced(f"ds_{k}", float(BASE[k]))
    st.session_state["ds_env"] = bool(BASE["env"])
    st.session_state["ds_sa"] = bool(BASE["sa"])
    st.session_state["ds_white"] = bool(BASE["white"])


# ----------------------------------------------------------------
# Physics helpers
# ----------------------------------------------------------------
def wavelength_to_rgb(wl_nm: float) -> tuple[float, float, float]:
    """Map visible wavelength (380–750 nm) to an approximate sRGB tuple in [0, 1]."""
    wl = float(wl_nm)
    if 380 <= wl < 440:
        r, g, b = -(wl - 440) / 60.0, 0.0, 1.0
    elif 440 <= wl < 490:
        r, g, b = 0.0, (wl - 440) / 50.0, 1.0
    elif 490 <= wl < 510:
        r, g, b = 0.0, 1.0, -(wl - 510) / 20.0
    elif 510 <= wl < 580:
        r, g, b = (wl - 510) / 70.0, 1.0, 0.0
    elif 580 <= wl < 645:
        r, g, b = 1.0, -(wl - 645) / 65.0, 0.0
    elif 645 <= wl <= 780:
        r, g, b = 1.0, 0.0, 0.0
    else:
        r, g, b = 0.0, 0.0, 0.0

    if 380 <= wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / 40.0
    elif 700 < wl <= 780:
        factor = 0.3 + 0.7 * (780 - wl) / 80.0
    elif 420 <= wl <= 700:
        factor = 1.0
    else:
        factor = 0.0

    gamma = 0.8
    return (
        0.0 if r == 0 else float((r * factor) ** gamma),
        0.0 if g == 0 else float((g * factor) ** gamma),
        0.0 if b == 0 else float((b * factor) ** gamma),
    )


def grating_factor(alpha: np.ndarray, N: int) -> np.ndarray:
    """Compute [sin(N*alpha) / (N*sin(alpha))]^2 safely at alpha = m*pi."""
    alpha_arr = np.asarray(alpha, dtype=float)
    if N <= 1:
        return np.ones_like(alpha_arr)
    s = np.sin(alpha_arr)
    near_zero = np.abs(s) < 1e-8
    out = np.ones_like(alpha_arr)
    safe_s = np.where(near_zero, 1.0, s)
    ratio = np.sin(N * alpha_arr) / (N * safe_s)
    out[~near_zero] = ratio[~near_zero] ** 2
    return out


def compute_pattern(
    y_mm: np.ndarray,
    wl_nm: float,
    d_um: float,
    a_um: float,
    L_m: float,
    N: int,
    small_angle: bool = False,
):
    """Return (total, envelope, interference, theta_rad, sin_theta, dr_nm, dphi_rad)."""
    wl_m = wl_nm * 1e-9
    d_m = d_um * 1e-6
    a_m = a_um * 1e-6
    y_m = np.asarray(y_mm, dtype=float) * 1e-3

    theta = np.arctan2(y_m, L_m)
    sin_t = (y_m / L_m) if small_angle else (y_m / np.hypot(y_m, L_m))

    beta_over_pi = (a_m * sin_t) / wl_m
    alpha = np.pi * (d_m * sin_t) / wl_m

    env = np.sinc(beta_over_pi) ** 2
    interf = grating_factor(alpha, int(N))
    total = env * interf
    dr_nm = d_m * sin_t * 1e9
    dphi = 2.0 * alpha
    return total, env, interf, theta, sin_t, dr_nm, dphi


# ----------------------------------------------------------------
# Header & Theme
# ----------------------------------------------------------------
top_l, top_r = st.columns([4.2, 1.1], vertical_alignment="center")
with top_r:
    theme_toggle(key="ds_theme")
apply_css()
PAL = get_palette()

with top_l:
    page_header(
        "Double-Slit Interference & Diffraction",
        "Exact N-slit Fraunhofer irradiance modulated by the single-slit diffraction envelope, "
        "wavelength-to-RGB virtual screen, ray-path geometry, phasor addition, missing orders, "
        "and independent verification checks.",
        topic="Optics & Signals",
        difficulty="Intermediate",
    )

# ----------------------------------------------------------------
# URL query-param defaults (inputs only)
# ----------------------------------------------------------------
_qp_wl = read_param("wl", 532.0, float, 380.0, 750.0)
_qp_d = read_param("d", 250.0, float, 10.0, 1000.0)
_qp_a = read_param("a", 60.0, float, 2.0, 300.0)
_qp_L = read_param("L", 1.50, float, 0.05, 5.0)
_qp_N = read_param("N", 2, int, 1, 12)
_qp_ym = read_param("ym", 15.0, float, 2.0, 100.0)
_qp_y = read_param("y", 3.2, float, -100.0, 100.0)
_qp_env = read_param("env", True, bool)
_qp_sa = read_param("sa", False, bool)
_qp_white = read_param("wt", False, bool)

# ----------------------------------------------------------------
# Share Link slot (populated right after inputs are read)
# ----------------------------------------------------------------
share_slot = st.container()

# ----------------------------------------------------------------
# INPUTS (left) and Live Optical Bench preview (right)
# ----------------------------------------------------------------
in_col, pv_col = st.columns([3, 2], gap="medium")
with pv_col:
    with st.container(border=True):
        st.markdown(
            f"<div style='font-size:0.74rem;font-weight:700;letter-spacing:0.06em;"
            f"text-transform:uppercase;color:{PAL['muted']};margin-bottom:4px;'>Live Optical Bench</div>",
            unsafe_allow_html=True,
        )
        preview_slot = st.container()

with in_col:
    with st.container(border=True):
        hd_l, hd_r, hd_b = st.columns([2.2, 2.3, 0.9], vertical_alignment="center")
        with hd_l:
            st.markdown(
                f"<div style='font-size:0.74rem;font-weight:700;letter-spacing:0.06em;"
                f"text-transform:uppercase;color:{PAL['muted']};'>Optical Setup &amp; Presets</div>",
                unsafe_allow_html=True,
            )
        with hd_r:
            st.selectbox(
                "Preset",
                list(PRESETS),
                key="ds_preset",
                on_change=apply_preset,
                label_visibility="collapsed",
                help="Fills every input with a worked example. Choose Custom to type your own values.",
            )
        with hd_b:
            st.button("↺ Reset", on_click=reset_custom, key="ds_reset", use_container_width=True)

        _pr = PRESETS.get(st.session_state.get("ds_preset"))
        st.caption(_pr["desc"] if _pr else BASE["desc"])

        g_l, g_r = st.columns(2, gap="medium")
        with g_l:
            _cur_wl = float(st.session_state.get("ds_wl_num", _qp_wl))
            _r_s, _g_s, _b_s = wavelength_to_rgb(_cur_wl)
            _wl_hex = f"#{int(_r_s*255):02x}{int(_g_s*255):02x}{int(_b_s*255):02x}"
            wl_nm = synced_input("Wavelength λ (nm)", "ds_wl", 380.0, 750.0, _qp_wl, 1.0, "%.0f", HELP_WL, swatch=_wl_hex)
            d_um = synced_input("Slit separation d (µm)", "ds_d", 10.0, 1000.0, _qp_d, 5.0, "%.1f", HELP_D)
            L_m = synced_input("Screen distance L (m)", "ds_L", 0.05, 5.0, _qp_L, 0.05, "%.2f", HELP_L)
        with g_r:
            n_slits = int(synced_input("Number of slits N", "ds_N", 1.0, 12.0, float(_qp_N), 1.0, "%.0f", HELP_N))
            a_um = synced_input("Slit width a (µm)", "ds_a", 2.0, 300.0, _qp_a, 2.0, "%.1f", HELP_A)
            y_max = synced_input("Screen half-width y_max (mm)", "ds_ym", 2.0, 100.0, _qp_ym, 1.0, "%.1f", HELP_YM)

        y_probe = synced_input("Probe position y (mm)", "ds_y", -100.0, 100.0, _qp_y, 0.1, "%.1f", HELP_Y)

        c_t1, c_t2, c_t3 = st.columns(3)
        with c_t1:
            show_env = st.checkbox("Single-slit envelope", value=_qp_env, key="ds_env")
        with c_t2:
            show_sa = st.checkbox("Small-angle approx", value=_qp_sa, key="ds_sa")
        with c_t3:
            white_mode = st.checkbox("White-light RGB", value=_qp_white, key="ds_white")

# Guard physical constraint a <= d and clamp probe to screen
if a_um > d_um:
    st.warning(f"Slit width a ({a_um:.1f} µm) exceeds separation d ({d_um:.1f} µm). Clamping a = d for calculations.")
    a_eff = d_um
else:
    a_eff = a_um
y_probe_eff = float(np.clip(y_probe, -y_max, y_max))

# ----------------------------------------------------------------
# Derived quantities & Share link
# ----------------------------------------------------------------
with share_slot:
    share_link_bar({
        "wl": wl_nm, "d": d_um, "a": a_um, "L": L_m, "N": n_slits,
        "ym": y_max, "y": y_probe, "env": show_env, "sa": show_sa, "wt": white_mode,
    }, label="Share this optics scenario", key="ds_share")

wl_m = wl_nm * 1e-9
d_m = d_um * 1e-6
a_m = a_eff * 1e-6
dy_mm = (wl_m * L_m / d_m) * 1e3
w0_mm = (2.0 * wl_m * L_m / a_m) * 1e3
ratio_da = d_um / a_eff
beam_rgb = wavelength_to_rgb(wl_nm)
main_color = "#e2e8f0" if (white_mode and PAL["bg"].startswith("#0")) else (
    "#334155" if white_mode else beam_rgb
)

y_grid = np.linspace(-y_max, y_max, 900)
I_tot, I_env, I_int, theta_g, sin_g, _, _ = compute_pattern(
    y_grid, wl_nm, d_um, a_eff, L_m, n_slits, small_angle=False
)
I_sa, _, _, _, _, _, _ = compute_pattern(
    y_grid, wl_nm, d_um, a_eff, L_m, n_slits, small_angle=True
)
p_tot, p_env, p_int, p_theta, p_sin, p_dr_nm, p_dphi = compute_pattern(
    np.array([y_probe_eff]), wl_nm, d_um, a_eff, L_m, n_slits, small_angle=False
)
p_tot_v, p_env_v, p_int_v = float(p_tot[0]), float(p_env[0]), float(p_int[0])
p_theta_deg = float(np.degrees(p_theta[0]))
p_dr_v = float(p_dr_nm[0])
p_dphi_deg = float(np.degrees(p_dphi[0]) % 360.0)

# Live optical bench mini-preview in right column
with preview_slot:
    fig_pv, ax = plt.subplots(figsize=(5.6, 4.8))
    # Let the app's page surface show through, with a faint glass panel behind the bench.
    fig_pv.patch.set_alpha(0)
    ax.set_facecolor((0, 0, 0, 0))
    ax.add_patch(FancyBboxPatch(
        (0.015, -0.69), 0.97, 1.43,
        boxstyle="round,pad=0.012,rounding_size=0.035",
        facecolor=PAL["surface"], edgecolor=PAL["grid"],
        linewidth=1.0, alpha=0.28, zorder=0,
    ))

    x_src, x_slit, x_scr = 0.08, 0.36, 0.90
    ax.axhline(0, xmin=0.05, xmax=0.94, color=PAL["muted"], ls="--", lw=0.9, alpha=0.6)

    # Incident plane wavefronts
    wf_col = PAL["text"] if white_mode else beam_rgb
    for frac in np.linspace(0.14, 0.31, 4):
        ax.plot([frac, frac], [-0.45, 0.45], color=wf_col, lw=1.6, alpha=0.5)

    # Laser housing: translucent body with a crisp illuminated rim.
    ax.add_patch(Rectangle(
        (0.02, -0.14), 0.09, 0.28,
        facecolor=PAL["primary"], alpha=0.16,
        edgecolor=wf_col, linewidth=1.5, zorder=3,
    ))
    ax.plot([0.035, 0.095], [0.105, 0.105], color="white", alpha=0.42, lw=1.0, zorder=4)

    # Slit barrier: softened glass-like body; openings remain fully clear.
    show_n = min(n_slits, 7)
    slit_ys = np.array([0.0]) if show_n == 1 else np.linspace(-0.38, 0.38, show_n)
    ax.add_patch(Rectangle(
        (x_slit - 0.015, -0.62), 0.03, 1.24,
        facecolor="#64748b", alpha=0.34,
        edgecolor=PAL["grid"], linewidth=0.8, zorder=2,
    ))
    for sy in slit_ys:
        ax.add_patch(Rectangle((x_slit - 0.018, sy - 0.045), 0.036, 0.09, facecolor=PAL["bg"], edgecolor="none"))

    # Rays to probe: a soft translucent glow under a sharper core line.
    yp_norm = 0.48 * (y_probe_eff / y_max)
    for sy in slit_ys:
        ax.plot([x_slit + 0.015, x_scr], [sy, yp_norm], color=wf_col, lw=4.0, alpha=0.10, zorder=3)
        ax.plot([x_slit + 0.015, x_scr], [sy, yp_norm], color=wf_col, lw=1.25, alpha=0.88, zorder=4)

    # Observation screen: translucent glass strip with a bright edge.
    ax.add_patch(Rectangle(
        (x_scr, -0.62), 0.022, 1.24,
        facecolor="#64748b", alpha=0.30,
        edgecolor=PAL["grid"], linewidth=0.9, zorder=3,
    ))
    ax.plot([x_scr + 0.022, x_scr + 0.022], [-0.60, 0.60], color="white", alpha=0.38, lw=0.8, zorder=4)
    ax.scatter([x_scr], [yp_norm], s=55, color=wf_col, edgecolor="white", linewidth=0.8, zorder=5)

    max_theta_deg = float(np.degrees(np.arctan((y_max * 1e-3) / L_m)))
    regime_txt = f"Wide-angle ({max_theta_deg:.1f}°)" if max_theta_deg > 10 else f"Small-angle ({max_theta_deg:.1f}°)"
    ax.text(0.065, -0.56, "Source", ha="center", va="top", color=PAL["muted"], fontsize=8.5)
    ax.text(x_slit, 0.66, f"{n_slits} slit{'s' if n_slits > 1 else ''}", ha="center", va="bottom", color=PAL["muted"], fontsize=8.5)
    ax.text(x_scr, 0.66, "Screen", ha="center", va="bottom", color=PAL["muted"], fontsize=8.5)
    ax.text((x_slit + x_scr) / 2, -0.56, f"L = {L_m:.2f} m · {regime_txt}", ha="center", va="top", color=PAL["muted"], fontsize=8.5)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.72, 0.78)
    ax.axis("off")
    fig_pv.tight_layout()
    show(fig_pv, download_name="double_slit_optical_bench")

    k1, k2, k3 = st.columns(3)
    k1.metric("Fringe Δy", f"{dy_mm:.2f} mm" if n_slits > 1 else "—")
    k2.metric("Central width", f"{w0_mm:.2f} mm")
    k3.metric("d / a ratio", f"{ratio_da:.2f}")

# ----------------------------------------------------------------
# 1. Virtual Observation Screen & Intensity Profile
# ----------------------------------------------------------------
with st.container(border=True):
    st.markdown(
        f"<div style='font-size:1.0rem;font-weight:600;color:{PAL['text']};margin-bottom:2px;'>Virtual Observation Screen &amp; Intensity Profile</div>",
        unsafe_allow_html=True,
    )
    st.latex(r"\frac{I(y)}{I_0} = \operatorname{sinc}^2\!\left(\frac{a \sin\theta}{\lambda}\right) \cdot \left[\frac{\sin(N\alpha)}{N\sin\alpha}\right]^2, \qquad \alpha = \frac{\pi d \sin\theta}{\lambda}, \quad \sin\theta = \frac{y}{\sqrt{y^2 + L^2}}")

    # Build 2D virtual screen image
    screen_w = 720
    screen_h = 48
    xs_scr = np.linspace(-y_max, y_max, screen_w)
    if white_mode:
        wls_white = [410.0, 450.0, 490.0, 532.0, 575.0, 615.0, 665.0]
        acc = np.zeros((screen_w, 3), dtype=float)
        for w_i in wls_white:
            i_w, *_ = compute_pattern(xs_scr, w_i, d_um, a_eff, L_m, n_slits, small_angle=False)
            rgb_w = np.array(wavelength_to_rgb(w_i))
            acc += (np.clip(i_w, 0, 1) ** 0.55)[:, None] * rgb_w[None, :]
        strip = np.clip(acc / 2.4, 0.0, 1.0)
    else:
        i_scr, *_ = compute_pattern(xs_scr, wl_nm, d_um, a_eff, L_m, n_slits, small_angle=False)
        strip = (np.clip(i_scr, 0, 1) ** 0.48)[:, None] * np.array(beam_rgb)[None, :]
    screen_img = np.repeat(strip[None, :, :], screen_h, axis=0)

    fig_hero, (ax_scr, ax_prof) = plt.subplots(
        2, 1, figsize=(10.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 3.2], "hspace": 0.08}
    )
    ax_scr.imshow(screen_img, extent=[-y_max, y_max, 0, 1], aspect="auto", origin="lower")
    ax_scr.axvline(y_probe_eff, color="white", ls="--", lw=1.3, alpha=0.9)
    ax_scr.set_yticks([])
    ax_scr.set_title(
        "2D Virtual Screen — White-Light Superposition (7 λ)" if white_mode else f"2D Virtual Screen — λ = {wl_nm:.0f} nm",
        fontsize=11, color=PAL["text"], pad=6,
    )
    for sp in ax_scr.spines.values():
        sp.set_edgecolor(PAL["grid"])

    ax_prof.fill_between(y_grid, 0, I_tot, color=main_color, alpha=0.20)
    ax_prof.plot(y_grid, I_tot, color=main_color, lw=2.0, label="Exact I(y)/I₀")
    if show_env:
        ax_prof.plot(y_grid, I_env, color="#E69F00", ls="--", lw=1.5, label="Single-slit envelope")
    if show_sa:
        ax_prof.plot(y_grid, I_sa, color="#CC79A7", ls=":", lw=1.7, label="Small-angle approx")
    ax_prof.axvline(y_probe_eff, color=PAL["muted"], ls="--", lw=1.1, alpha=0.8)
    ax_prof.scatter([y_probe_eff], [p_tot_v], s=48, color="white", edgecolor=main_color, linewidth=1.8, zorder=5, label=f"Probe ({y_probe_eff:.1f} mm)")
    ax_prof.set_ylim(-0.02, 1.09)
    style_ax(ax_prof, "Position on screen y (mm)", "Normalized irradiance I / I₀")
    style_legend(ax_prof, loc="upper right", ncol=2)
    show(fig_hero, download_name="double_slit_intensity_profile")

    summary_headers = ["Quantity", "Value", "Meaning"]
    summary_rows = [
        ("Fringe spacing Δy = λL / d", [f"{fmt(dy_mm, 3)} mm" if n_slits > 1 else "N/A (single slit)", "Small-angle spacing between adjacent bright fringes"], False),
        ("Central diffraction width 2λL / a", [f"{fmt(w0_mm, 3)} mm", "Width between first single-slit envelope minima (p = ±1)"], False),
        ("Probe intensity I(y) / I₀", [fmt(p_tot_v, 4), f"Envelope = {fmt(p_env_v, 3)}, interference factor = {fmt(p_int_v, 3)}"], True),
        ("Probe path difference Δr = d sin θ", [f"{fmt(p_dr_v, 1)} nm", f"{fmt(p_dr_v / wl_nm, 2)} wavelengths at θ = {fmt(p_theta_deg, 2)}°"], False),
        ("Probe phase step Δφ", [f"{fmt(p_dphi_deg, 1)}°", "Phase lag between rays from adjacent slits"], False),
        ("Missing-order ratio d / a", [fmt(ratio_da, 3), f"Order m = ±{int(round(ratio_da))} vanishes" if abs(ratio_da - round(ratio_da)) < 0.02 and round(ratio_da) >= 1 else "No exact integer missing order"], False),
    ]
    st.markdown(results_table(summary_headers, summary_rows), unsafe_allow_html=True)
    add_download(df=rows_to_df(summary_headers, summary_rows), name="double_slit_summary_table", key_prefix="ds_tbl_sum")

    df_prof = pd.DataFrame({
        "y_mm": np.round(y_grid, 5),
        "theta_deg": np.round(np.degrees(theta_g), 5),
        "I_norm_exact": np.round(I_tot, 6),
        "envelope_sinc2": np.round(I_env, 6),
        "interference_factor": np.round(I_int, 6),
        "I_norm_small_angle": np.round(I_sa, 6),
    })
    add_download(df=df_prof, name="double_slit_intensity_profile", key_prefix="ds_csv_prof")

# ----------------------------------------------------------------
# 2. Ray-Path Geometry & Phasor Addition
# ----------------------------------------------------------------
c_geo, c_ph = st.columns(2, gap="medium")

with c_geo:
    with st.container(border=True):
        st.markdown(f"<div style='font-size:0.98rem;font-weight:600;color:{PAL['text']};'>Ray-Path Geometry at Probe</div><div style='font-size:0.78rem;color:{PAL['muted']};margin-bottom:6px;'>Path difference Δr = d sin θ between adjacent slits</div>", unsafe_allow_html=True)
        fig_r, ax = plt.subplots(figsize=(5.5, 3.6))
    th_p = float(p_theta[0])
    dir_x, dir_y = np.cos(th_p), np.sin(th_p)
    x0, y1, y2 = 0.0, 0.45, -0.45
    ray_len = 2.0

    ax.add_patch(Rectangle((x0 - 0.08, -1.0), 0.12, 2.0, facecolor="#475569", edgecolor="none"))
    ax.add_patch(Rectangle((x0 - 0.10, y1 - 0.10), 0.16, 0.20, facecolor=PAL["bg"], edgecolor="none"))
    ax.add_patch(Rectangle((x0 - 0.10, y2 - 0.10), 0.16, 0.20, facecolor=PAL["bg"], edgecolor="none"))

    ax.plot([x0, x0 + ray_len * dir_x], [y1, y1 + ray_len * dir_y], color=beam_rgb, lw=2.0, label="Ray 1")
    ax.plot([x0, x0 + ray_len * dir_x], [y2, y2 + ray_len * dir_y], color=beam_rgb, lw=2.0, alpha=0.85, label="Ray 2")

    # Perpendicular drop from slit 1 onto ray 2
    proj = (y1 - y2) * dir_y
    px, py = x0 + proj * dir_x, y2 + proj * dir_y
    ax.plot([x0, px], [y2, py], color="#E69F00", lw=3.0, label=f"Δr = {p_dr_v:.1f} nm")
    ax.plot([x0, px], [y1, py], color=PAL["muted"], ls="--", lw=1.2)

    ax.text(x0 - 0.16, y1, "Slit 1", ha="right", va="center", color=PAL["text"], fontsize=9)
    ax.text(x0 - 0.16, y2, "Slit 2", ha="right", va="center", color=PAL["text"], fontsize=9)
    ax.set_xlim(-0.55, 2.2)
    ax.set_ylim(-1.25, 1.35)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    style_ax(ax, "", "", title=f"Adjacent-Slit Geometry at y = {y_probe_eff:.1f} mm (θ = {p_theta_deg:.2f}°)")
    style_legend(ax, loc="upper right")
    show(fig_r, download_name="double_slit_ray_geometry")

with c_ph:
    with st.container(border=True):
        st.markdown(f"<div style='font-size:0.98rem;font-weight:600;color:{PAL['text']};'>Phasor Addition (N Slits)</div><div style='font-size:0.78rem;color:{PAL['muted']};margin-bottom:6px;'>Tip-to-tail sum with phase step Δφ = 2π d sin θ / λ</div>", unsafe_allow_html=True)
        fig_p, ax = plt.subplots(figsize=(5.5, 3.6))
    dphi_r = float(p_dphi[0])
    pts_x = [0.0]
    pts_y = [0.0]
    for k in range(n_slits):
        pts_x.append(pts_x[-1] + np.cos(k * dphi_r))
        pts_y.append(pts_y[-1] + np.sin(k * dphi_r))
    for k in range(n_slits):
        ax.add_patch(FancyArrowPatch(
            (pts_x[k], pts_y[k]), (pts_x[k + 1], pts_y[k + 1]),
            arrowstyle="-|>", mutation_scale=12, lw=1.8, color=beam_rgb,
        ))
    ax.add_patch(FancyArrowPatch(
        (0.0, 0.0), (pts_x[-1], pts_y[-1]),
        arrowstyle="-|>", mutation_scale=14, lw=2.4, color="#E69F00",
    ))
    amp_norm = float(np.hypot(pts_x[-1], pts_y[-1]) / n_slits)
    pad_lim = max(1.2, 0.65 * max(max(pts_x) - min(pts_x), max(pts_y) - min(pts_y)))
    cx = 0.5 * (min(pts_x) + max(pts_x))
    cy = 0.5 * (min(pts_y) + max(pts_y))
    ax.set_xlim(cx - pad_lim, cx + pad_lim)
    ax.set_ylim(cy - pad_lim, cy + pad_lim)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, color=PAL["grid"], lw=0.9)
    ax.axvline(0, color=PAL["grid"], lw=0.9)
    style_ax(ax, "Re(E)", "Im(E)", title=f"Phasor Sum (Δφ = {p_dphi_deg:.1f}°, |E|/(NE₀) = {amp_norm:.3f})")
    show(fig_p, download_name="double_slit_phasors")

# ----------------------------------------------------------------
# 3. Interactive Explorer Tabs
# ----------------------------------------------------------------
with st.container(border=True):
    st.markdown(
        f"<div style='font-size:1.0rem;font-weight:600;color:{PAL['text']};margin-bottom:2px;'>Parameter Explorer</div>",
        unsafe_allow_html=True,
    )
    tab_n, tab_m, tab_w, tab_e = st.tabs([
        "Slit Count (N)",
        "Missing Orders (d/a)",
        "Wavelength Sweep",
        "Exact vs. Small-Angle Error",
    ])

    with tab_n:
        st.caption("Comparing N = 1, 2, 4, and 8 slits at the same separation d and width a. More slits sharpen principal maxima.")
        fig_n, ax = plt.subplots(figsize=(10.0, 3.8))
        for Nc, col in [(1, "#94a3b8"), (2, "#0072B2"), (4, "#E69F00"), (8, "#009E73")]:
            i_nc, *_ = compute_pattern(y_grid, wl_nm, d_um, a_eff, L_m, Nc, small_angle=False)
            ax.plot(y_grid, i_nc, color=col, lw=1.7, label=f"N = {Nc}")
        ax.set_ylim(-0.02, 1.07)
        style_ax(ax, "Position on screen y (mm)", "Normalized irradiance I / I₀", title="Effect of Slit Count N")
        style_legend(ax, loc="upper right", ncol=4)
        show(fig_n, download_name="double_slit_n_slit_comparison")

    with tab_m:
        st.caption("Interference maxima (d sin θ = mλ) that coincide with single-slit diffraction minima (a sin θ = pλ) are suppressed.")
        fig_m, ax = plt.subplots(figsize=(10.0, 3.8))
        ax.plot(y_grid, I_tot, color=main_color, lw=2.0, label="Exact I(y)/I₀")
        ax.plot(y_grid, I_env, color="#E69F00", ls="--", lw=1.5, label="Envelope sinc²")
        max_sin = float(np.sin(np.arctan((y_max * 1e-3) / L_m)))
        max_m = min(20, int(np.floor((d_m / wl_m) * max_sin)))
        missing_orders = []
        for m_ord in range(-max_m, max_m + 1):
            if m_ord == 0:
                continue
            s_t = m_ord * wl_m / d_m
            if abs(s_t) >= 1.0:
                continue
            y_m_pos = L_m * np.tan(np.arcsin(s_t)) * 1e3
            _, env_at_m, *_ = compute_pattern(np.array([y_m_pos]), wl_nm, d_um, a_eff, L_m, n_slits)
            if float(env_at_m[0]) < 0.03:
                missing_orders.append(m_ord)
                ax.axvline(y_m_pos, color="#D55E00", ls="--", lw=1.2, alpha=0.8)
                ax.scatter([y_m_pos], [0.02], s=70, facecolors="none", edgecolor="#D55E00", lw=2.0, zorder=6)
                ax.text(y_m_pos, 0.12, f"m={m_ord}", ha="center", color="#D55E00", fontsize=8.5)
            else:
                ax.axvline(y_m_pos, color=PAL["muted"], ls=":", lw=0.8, alpha=0.45)
        ax.set_ylim(-0.02, 1.09)
        style_ax(ax, "Position on screen y (mm)", "Normalized irradiance I / I₀",
                 title=f"Missing-Order Map (d/a = {ratio_da:.2f}; suppressed: {missing_orders or 'none'})")
        style_legend(ax, loc="upper right")
        show(fig_m, download_name="double_slit_missing_orders")

    with tab_w:
        st.caption("2D dispersion map across visible wavelengths (380–750 nm). Dashed line marks your selected λ.")
        wls_map = np.linspace(380.0, 750.0, 120)
        ys_map = np.linspace(-y_max, y_max, 360)
        map_rgb = np.zeros((len(wls_map), len(ys_map), 3), dtype=float)
        for r_idx, w_i in enumerate(wls_map):
            i_row, *_ = compute_pattern(ys_map, w_i, d_um, a_eff, L_m, n_slits)
            rgb_row = np.array(wavelength_to_rgb(w_i))
            map_rgb[r_idx, :, :] = (np.clip(i_row, 0, 1) ** 0.52)[:, None] * rgb_row[None, :]
        fig_w, ax = plt.subplots(figsize=(10.0, 3.8))
        ax.imshow(map_rgb, extent=[-y_max, y_max, 380, 750], aspect="auto", origin="lower")
        ax.axhline(wl_nm, color="white", ls="--", lw=1.4, alpha=0.9)
        style_ax(ax, "Position on screen y (mm)", "Wavelength λ (nm)", title="Visible-Spectrum Dispersion Heatmap")
        show(fig_w, download_name="double_slit_wavelength_sweep")

    with tab_e:
        st.caption("Pointwise discrepancy |I_exact − I_small-angle| across the screen. Large y/L breaks the small-angle formula.")
        err_abs = np.abs(I_tot - I_sa)
        fig_e, ax = plt.subplots(figsize=(10.0, 3.8))
        ax.fill_between(y_grid, 0, err_abs, color="#CC79A7", alpha=0.22)
        ax.plot(y_grid, err_abs, color="#CC79A7", lw=1.9, label="|I_exact − I_small-angle|")
        style_ax(ax, "Position on screen y (mm)", "|ΔI / I₀|",
                 title=f"Small-Angle Approximation Error (max = {float(np.max(err_abs)):.4f})")
        style_legend(ax, loc="upper center")
        show(fig_e, download_name="double_slit_small_angle_error")

# ----------------------------------------------------------------
# 4. Independent Verification Checks
# ----------------------------------------------------------------

with st.container(border=True):
    st.markdown(
        f"<div style='font-size:1.0rem;font-weight:600;color:{PAL['text']};margin-bottom:2px;'>Independent Verification Checks</div>",
        unsafe_allow_html=True,
    )
    i_zero = float(compute_pattern(np.array([0.0]), wl_nm, d_um, a_eff, L_m, n_slits)[0][0])
    sym_pts = np.array([0.2, 0.45, 0.75, 0.95]) * y_max
    i_pos = compute_pattern(sym_pts, wl_nm, d_um, a_eff, L_m, n_slits)[0]
    i_neg = compute_pattern(-sym_pts, wl_nm, d_um, a_eff, L_m, n_slits)[0]
    sym_err = float(np.max(np.abs(i_pos - i_neg)))

    y_min1 = (wl_m * L_m / a_m) * 1e3
    env_min1 = float(compute_pattern(np.array([y_min1]), wl_nm, d_um, a_eff, L_m, n_slits, small_angle=True)[1][0])
    max_sa_err = float(np.max(np.abs(I_tot - I_sa)))

    # Numerical fringe spacing check for N >= 2
    checks_headers = ["Check", "Expected", "Measured", "Verdict"]
    checks_rows = [
        ("Peak normalization I(0)/I₀", ["1.0000", fmt(i_zero, 4), check_mark(abs(i_zero - 1.0) < 1e-6)], False),
        ("Even symmetry |I(y) − I(−y)|", ["0", f"{sym_err:.1e}", check_mark(sym_err < 1e-9)], False),
        ("First diffraction min (small-angle)", ["0", f"{env_min1:.1e}", check_mark(env_min1 < 1e-9)], False),
        ("Small-angle fidelity max |ΔI/I₀|", ["< 0.05", fmt(max_sa_err, 4), check_mark(max_sa_err < 0.05)], False),
    ]
    if abs(ratio_da - round(ratio_da)) < 1e-3 and round(ratio_da) >= 2 and n_slits >= 2:
        m_miss = int(round(ratio_da))
        s_miss = m_miss * wl_m / d_m
        if s_miss < 1.0:
            y_miss = L_m * np.tan(np.arcsin(s_miss)) * 1e3
            i_miss = float(compute_pattern(np.array([y_miss]), wl_nm, d_um, a_eff, L_m, n_slits)[0][0])
            checks_rows.append((
                f"Missing-order suppression (m = {m_miss})",
                ["0", f"{i_miss:.1e}", check_mark(i_miss < 1e-6)],
                False,
            ))

    st.markdown(results_table(checks_headers, checks_rows), unsafe_allow_html=True)
    add_download(df=rows_to_df(checks_headers, checks_rows), name="double_slit_checks", key_prefix="ds_tbl_chk")


render_footer()
