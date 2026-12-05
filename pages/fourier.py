"""Fourier series and harmonic spectrum simulation page."""

from __future__ import annotations

import time
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from lib.ui import (
    apply_css,
    check_mark,
    fmt,
    get_palette,
    page_header,
    render_footer,
    results_table,
    show,
    style_ax,
    synced_input,
    theme_toggle,
    trap,
)

st.set_page_config(
    page_title="Fourier Series — PhysSim",
    page_icon="〰️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants & Help Strings
# ---------------------------------------------------------------------------
SHAPES = ["Square wave", "Sawtooth", "Triangle wave", "Custom segments"]
DEFAULT_SEGS = [(0.0, 1.0, 1.0), (1.0, 2.0, -1.0)]
M_SAMPLES = 4000

HELP_N = "Number of Fourier harmonics N included in the partial sum (1–50)."
HELP_T = "Fundamental period T in seconds (0.5–5.0 s)."
HELP_HI = "Upper waveform level."
HELP_LO = "Lower waveform level."


# ---------------------------------------------------------------------------
# Physics & Fourier Computation
# ---------------------------------------------------------------------------
def target(tt, shape, T, A_high, A_low, segs):
    """Target waveform f(t) for one period tt in [0, T)."""
    x = tt / T
    if shape == "Square wave":
        return A_low + (A_high - A_low) * np.where(x < 0.5, 1.0, 0.0)
    if shape == "Sawtooth":
        return A_low + (A_high - A_low) * x
    if shape == "Triangle wave":
        return A_low + (A_high - A_low) * (1 - np.abs(2 * x - 1))
    y = np.zeros_like(tt)
    for start, end, value in segs:
        y[(tt >= start) & (tt < end)] = value
    return y


@st.cache_data(show_spinner=False)
def fourier_coeffs(shape, T, N, A_high, A_low, segs):
    """Fourier coefficients a_n, b_n (mean of samples over one period)."""
    w0 = 2 * np.pi / T
    ts = np.linspace(0, T, M_SAMPLES, endpoint=False)
    fs = target(ts, shape, T, A_high, A_low, segs)
    a0 = 2 * np.mean(fs)
    a_n = np.zeros(N + 1)
    b_n = np.zeros(N + 1)
    for n in range(1, N + 1):
        a_n[n] = 2 * np.mean(fs * np.cos(n * w0 * ts))
        b_n[n] = 2 * np.mean(fs * np.sin(n * w0 * ts))
    return w0, a0, a_n, b_n


@st.cache_data(show_spinner=False)
def complex_coeffs(shape, T, N, A_high, A_low, segs):
    """Complex-exponential Fourier coefficients c_n for n in [-N, N]."""
    w0 = 2 * np.pi / T
    ts = np.linspace(0, T, M_SAMPLES, endpoint=False)
    fs = target(ts, shape, T, A_high, A_low, segs)
    ns = np.arange(-N, N + 1)
    c = np.array([np.mean(fs * np.exp(-1j * k * w0 * ts)) for k in ns])
    return ns, c


def eval_partial_sum(tt, w0, a0, a_n, b_n, n_terms):
    """Evaluate Fourier partial sum up to n_terms harmonics."""
    f_n = np.full_like(tt, 0.5 * a0, dtype=float)
    for n in range(1, n_terms + 1):
        f_n += a_n[n] * np.cos(n * w0 * tt) + b_n[n] * np.sin(n * w0 * tt)
    return f_n


# ---------------------------------------------------------------------------
# Page Setup & Header
# ---------------------------------------------------------------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="fourier_theme_toggle")

p = get_palette()
apply_css()

with top_l:
    page_header(
        "Fourier Series & Harmonic Spectrum",
        "Synthesize periodic waveforms from harmonics, animate convergence, and inspect frequency spectra.",
        topic="Signals",
        difficulty="Intermediate",
    )

# ---------------------------------------------------------------------------
# 1. Top Control Card (Waveform | Period & Harmonics)
# ---------------------------------------------------------------------------
if "f_anim_playing" not in st.session_state:
    st.session_state["f_anim_playing"] = False
if "f_anim_n" not in st.session_state:
    st.session_state["f_anim_n"] = None

with st.container(border=True):
    ctrl_left, ctrl_right = st.columns(2, gap="large")

    with ctrl_left:
        st.markdown("**Waveform controls**")
        shape = st.selectbox("Periodic function", SHAPES, key="f_shape")

        segs = list(DEFAULT_SEGS)
        if shape == "Custom segments":
            A_high, A_low = 1.0, -1.0
            with st.popover("Edit custom segments", use_container_width=True):
                nseg = st.number_input(
                    "Number of segments", min_value=1, max_value=20, value=2, step=1, key="f_nseg"
                )
                segs = []
                for idx in range(int(nseg)):
                    d_s, d_e, d_v = DEFAULT_SEGS[idx] if idx < len(DEFAULT_SEGS) else (0.0, 0.5, 0.0)
                    sc1, sc2, sc3 = st.columns(3)
                    s_val = sc1.number_input(f"Start {idx+1} (s)", value=float(d_s), step=0.1, key=f"seg_s_{idx}")
                    e_val = sc2.number_input(f"End {idx+1} (s)", value=float(d_e), step=0.1, key=f"seg_e_{idx}")
                    v_val = sc3.number_input(f"Val {idx+1}", value=float(d_v), step=0.1, key=f"seg_v_{idx}")
                    segs.append((s_val, e_val, v_val))
        else:
            lvl1, lvl2 = st.columns(2)
            with lvl1:
                A_high = st.number_input("Upper level", value=1.0, step=0.25, key="f_hi_box", help=HELP_HI)
            with lvl2:
                A_low = st.number_input("Lower level", value=-1.0, step=0.25, key="f_lo_box", help=HELP_LO)

    with ctrl_right:
        st.markdown("**Period & harmonics controls**")
        N_target = int(synced_input("Harmonics N", "f_N", 1, 50, 7, 1, "%d", HELP_N))
        T = synced_input("Period T (s)", "f_T", 0.5, 5.0, 2.0, 0.1, "%.2f", HELP_T)

        anim_c1, anim_c2, anim_c3 = st.columns([1.2, 1.0, 1.5], vertical_alignment="center")
        with anim_c1:
            if st.session_state["f_anim_playing"]:
                if st.button("⏸ Pause", use_container_width=True):
                    st.session_state["f_anim_playing"] = False
                    st.rerun()
            else:
                if st.button("▶ Animate N", type="primary", use_container_width=True):
                    st.session_state["f_anim_playing"] = True
                    st.session_state["f_anim_n"] = 1
                    st.rerun()
        with anim_c2:
            if st.button("Reset", use_container_width=True):
                st.session_state["f_anim_playing"] = False
                st.session_state["f_anim_n"] = None
                st.rerun()
        with anim_c3:
            show_error = st.checkbox("Overlay error |fₙ − f|", value=False, key="f_show_err")

# Determine active N for display (either animated step or user's N_target)
if st.session_state["f_anim_playing"] and st.session_state["f_anim_n"] is not None:
    N_active = min(int(st.session_state["f_anim_n"]), N_target)
else:
    N_active = N_target

# ---------------------------------------------------------------------------
# Compute Fourier Series
# ---------------------------------------------------------------------------
segs_tuple = tuple(segs)
w0, a0, a_n, b_n = fourier_coeffs(shape, T, N_active, A_high, A_low, segs_tuple)

n_axis = np.arange(1, N_active + 1)
C_n = np.hypot(a_n[1:], b_n[1:])
phi_deg = np.degrees(np.arctan2(-b_n[1:], a_n[1:]))

best_idx = int(np.argmax(C_n))
best_n = int(n_axis[best_idx])
best_C = float(C_n[best_idx])
f1_hz = 1.0 / T
mean_val = 0.5 * a0
c1_val = float(C_n[0]) if len(C_n) > 0 else 0.0

# Evaluate over 2 periods for clear periodic visualization
t_plot = np.linspace(0, 2 * T, 1200, endpoint=False)
t_mod = np.mod(t_plot, T)
f_exact = target(t_mod, shape, T, A_high, A_low, segs_tuple)
f_approx = eval_partial_sum(t_plot, w0, a0, a_n, b_n, N_active)
err = np.abs(f_approx - f_exact)
rms_err = float(np.sqrt(np.mean(err**2)))
max_err = float(np.max(err))

# Parseval check over 1 period
t_one = np.linspace(0, T, M_SAMPLES, endpoint=False)
f_one = target(t_one, shape, T, A_high, A_low, segs_tuple)
power_time = float(np.mean(f_one**2))
power_freq = mean_val**2 + 0.5 * float(np.sum(C_n**2))

# ---------------------------------------------------------------------------
# 2. Main Visualization: Waveform + Partial Sum Plot
# ---------------------------------------------------------------------------
with st.container(border=True):
    fig1, ax1 = plt.subplots(figsize=(11, 4.4), dpi=130)
    ax1.plot(
        t_plot,
        f_exact,
        color=p["exact"],
        lw=1.35,
        alpha=0.85,
        label="Exact signal f(t)",
        zorder=2,
    )
    ax1.plot(
        t_plot,
        f_approx,
        color=p["approx"],
        lw=2.4,
        label=f"Fourier partial sum fₙ(t) (N = {N_active})",
        zorder=3,
    )
    if show_error:
        ax1.plot(
            t_plot,
            err,
            color=p["highlight"],
            lw=1.2,
            linestyle="--",
            alpha=0.9,
            label="Pointwise error |fₙ − f|",
            zorder=2,
        )
    ax1.axhline(0, color=p["border"], lw=0.9, zorder=1)
    style_ax(
        ax1,
        "Time t (s)",
        "Amplitude f(t)",
        f"{shape} — Exact Waveform vs. {N_active}-Harmonic Partial Sum",
    )
    leg = ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor=p["surface_alt"],
        edgecolor=p["border"],
        labelcolor=p["text"],
        fontsize=9.5,
    )
    fig1.tight_layout()
    show(fig1)

# ---------------------------------------------------------------------------
# 3. Four Key Metric Cards
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("Mean (a₀ / 2)", fmt(mean_val, 3), help="DC / average value over one period")
m2.metric("Fundamental amplitude (C₁)", fmt(c1_val, 3), help="Magnitude of the n = 1 harmonic")
m3.metric("Largest harmonic", f"n = {best_n}", delta=f"C = {fmt(best_C, 3)}", delta_color="off")
m4.metric("Fundamental frequency (f₁)", f"{fmt(f1_hz, 3)} Hz", help=f"ω₀ = {fmt(w0, 3)} rad/s")

st.write("")

# ---------------------------------------------------------------------------
# 4. Detailed Analysis in Tabs
# ---------------------------------------------------------------------------
tab_spec, tab_coeff, tab_conv, tab_complex, tab_eq = st.tabs(
    ["Spectrum", "Coefficients", "Convergence", "Complex form", "Equations"]
)

with tab_spec:
    sp1, sp2 = st.columns(2, gap="large")
    xticks = n_axis if N_active <= 20 else n_axis[:: max(1, N_active // 10)]

    with sp1:
        with st.container(border=True):
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0), dpi=130)
            bar_colors = [
                p["highlight"] if int(n) == best_n else p["approx"] for n in n_axis
            ]
            bars = ax2.bar(
                n_axis,
                C_n,
                color=bar_colors,
                width=0.66,
                edgecolor="none",
                zorder=3,
            )
            # Label only the largest harmonic (and second-largest if distinct)
            top_indices = np.argsort(C_n)[::-1][:2]
            for idx in top_indices:
                if C_n[idx] > 1e-6:
                    ax2.annotate(
                        f"n={int(n_axis[idx])}\n{C_n[idx]:.2f}",
                        xy=(n_axis[idx], C_n[idx]),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                        color=p["highlight"] if idx == best_idx else p["text"],
                    )
            ax2.set_xticks(xticks)
            ax2.set_ylim(0, max(float(np.max(C_n)) * 1.22, 0.1))
            style_ax(ax2, "Harmonic index n", "Amplitude Cₙ", "Amplitude Spectrum (largest highlighted)")
            fig2.tight_layout()
            show(fig2)

    with sp2:
        with st.container(border=True):
            fig3, ax3 = plt.subplots(figsize=(6.2, 4.0), dpi=130)
            phase_colors = [
                p["highlight"] if int(n) == best_n else p["muted"] for n in n_axis
            ]
            ax3.bar(n_axis, phi_deg, color=phase_colors, width=0.66, alpha=0.88, zorder=3)
            ax3.axhline(0, color=p["border"], lw=0.9, zorder=1)
            ax3.set_xticks(xticks)
            style_ax(ax3, "Harmonic index n", "Phase φₙ (deg)", "Phase Spectrum")
            fig3.tight_layout()
            show(fig3)

with tab_coeff:
    rows = []
    for i, n in enumerate(n_axis):
        rows.append(
            (
                f"n = {int(n)}",
                [fmt(a_n[i + 1], 4), fmt(b_n[i + 1], 4), fmt(C_n[i], 4), fmt(phi_deg[i], 1)],
                int(n) == best_n,
            )
        )
    st.markdown(
        results_table(["Harmonic", "aₙ", "bₙ", "Cₙ (amplitude)", "φₙ (deg)"], rows),
        unsafe_allow_html=True,
    )
    st.caption("Highlighted row marks the largest harmonic amplitude Cₙ.")

with tab_conv:
    orders = sorted({k for k in (1, 2, 4, 8, 16, 32, N_active) if k <= max(N_active, 32)})
    _, a0_max, a_max, b_max = fourier_coeffs(shape, T, max(orders), A_high, A_low, segs_tuple)
    conv_rows = []
    mean_errs = []
    for k in orders:
        fk = eval_partial_sum(t_one, w0, a0_max, a_max, b_max, k)
        ek = np.abs(fk - f_one)
        me = float(np.mean(ek))
        mx = float(np.max(ek))
        mean_errs.append(me)
        conv_rows.append((f"N = {k}", [fmt(me, 4), fmt(mx, 4)], k == N_active))

    st.markdown(
        results_table(["Truncation order", "Mean |error|", "Max |error|"], conv_rows),
        unsafe_allow_html=True,
    )
    monotone = all(mean_errs[i + 1] <= mean_errs[i] + 1e-6 for i in range(len(mean_errs) - 1))
    parseval_ok = abs(power_time - power_freq) <= 0.05 * max(power_time, 1e-6)
    chk_rows = [
        ("Mean error decreases with N", [fmt(mean_errs[-1], 4), check_mark(monotone)], False),
        (
            "Parseval power balance (time vs. freq)",
            [f"{fmt(power_time, 3)} vs {fmt(power_freq, 3)}", check_mark(parseval_ok)],
            True,
        ),
    ]
    st.markdown(
        results_table(["Check", "Value", "Status"], chk_rows),
        unsafe_allow_html=True,
    )
    st.caption(
        f"Current RMS error: {fmt(rms_err, 4)} · Max pointwise error: {fmt(max_err, 4)}."
    )

with tab_complex:
    ns_c, c_vals = complex_coeffs(shape, T, N_active, A_high, A_low, segs_tuple)
    with st.container(border=True):
        fig4, ax4 = plt.subplots(figsize=(10.5, 3.8), dpi=130)
        c_mags = np.abs(c_vals)
        top_c = float(np.max(c_mags)) if len(c_mags) else 0.0
        c_colors = [
            p["highlight"] if (abs(m - top_c) < 1e-9 and top_c > 0) else p["approx"]
            for m in c_mags
        ]
        ax4.bar(ns_c, c_mags, color=c_colors, width=0.66, zorder=3)
        c_ticks = ns_c if N_active <= 12 else ns_c[:: max(1, len(ns_c) // 12)]
        ax4.set_xticks(c_ticks)
        style_ax(ax4, "Harmonic index n", "|cₙ|", "Two-Sided Complex Amplitude Spectrum |cₙ|")
        fig4.tight_layout()
        show(fig4)

    c_rows = []
    for k, cv in zip(ns_c, c_vals):
        c_rows.append(
            (
                f"n = {int(k)}",
                [
                    f"{cv.real:+.4f} {cv.imag:+.4f}j",
                    fmt(abs(cv), 4),
                    fmt(np.degrees(np.angle(cv)), 1),
                ],
                int(k) in (-best_n, best_n),
            )
        )
    st.markdown(
        results_table(["Harmonic", "cₙ (complex)", "|cₙ|", "arg cₙ (deg)"], c_rows),
        unsafe_allow_html=True,
    )

with tab_eq:
    st.markdown("**Trigonometric Fourier Series**")
    st.latex(
        r"f_N(t) = \frac{a_0}{2} + \sum_{n=1}^{N} \left[ a_n \cos(n \omega_0 t) + b_n \sin(n \omega_0 t) \right], "
        r"\qquad \omega_0 = \frac{2\pi}{T}"
    )
    st.markdown("**Integral Coefficients**")
    st.latex(
        r"a_0 = \frac{2}{T}\int_0^T f(t)\,dt, \qquad "
        r"a_n = \frac{2}{T}\int_0^T f(t)\cos(n\omega_0 t)\,dt, \qquad "
        r"b_n = \frac{2}{T}\int_0^T f(t)\sin(n\omega_0 t)\,dt"
    )
    st.markdown("**Amplitude–Phase & Complex-Exponential Forms**")
    st.latex(
        r"C_n = \sqrt{a_n^2 + b_n^2}, \qquad \phi_n = \operatorname{atan2}(-b_n, a_n), \qquad "
        r"c_n = \frac{1}{T}\int_0^T f(t)e^{-j n \omega_0 t}\,dt"
    )
    terms = [f"{mean_val:.3f}"]
    for n in range(1, min(N_active, 6) + 1):
        if abs(a_n[n]) > 1e-4:
            terms.append(f"{a_n[n]:+.3f}\\cos({n}\\omega_0 t)")
        if abs(b_n[n]) > 1e-4:
            terms.append(f"{b_n[n]:+.3f}\\sin({n}\\omega_0 t)")
    suffix = " + \\cdots" if N_active > 6 else ""
    st.markdown("**Substituted Partial Sum (first 6 harmonics)**")
    st.latex(f"f_{{{N_active}}}(t) = " + " ".join(terms) + suffix)

render_footer()

# ---------------------------------------------------------------------------
# Animation Loop (steps N from 1 to N_target)
# ---------------------------------------------------------------------------
if st.session_state["f_anim_playing"]:
    cur_n = int(st.session_state["f_anim_n"] or 1)
    if cur_n < N_target:
        time.sleep(0.18)
        st.session_state["f_anim_n"] = cur_n + 1
        st.rerun()
    else:
        st.session_state["f_anim_playing"] = False
