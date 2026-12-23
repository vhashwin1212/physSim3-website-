"""Fourier series and harmonic analysis — merged UI preserving all original physics, checks, and equations."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from lib.ui import (
    apply_css, check_mark, fmt, get_palette, off_msg, page_header, render_footer, results_table, show, style_ax, style_legend, synced_input, theme_toggle, add_download, read_param, rows_to_df, share_link_bar,
)

st.set_page_config(page_title="Fourier Series & Harmonic Analysis — PhysSim", layout="wide")

SHAPES = ["Square wave", "Sawtooth", "Triangle wave", "Custom segments"]
DEFAULT_SEGS = [(0.0, 1.0, 1.0), (1.0, 2.0, -1.0)]
M_SAMPLES = 4000

HELP_N = (
    "Number of harmonics added to the sum. More harmonics give a closer match to the "
    "waveform. Range 1 to 50."
)
HELP_T = (
    "Period of the waveform in seconds. The fundamental frequency is f₀ = 1/T and "
    "ω₀ = 2π/T."
)
HELP_HI = (
    "Upper level of the waveform (the high value). For a custom waveform this box is "
    "not used."
)
HELP_LO = (
    "Lower level of the waveform (the low value). The mean value is the midpoint of the "
    "two levels for square, sawtooth and triangle waves."
)


# ----------------------------------------------------------------
# Physics
# ----------------------------------------------------------------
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
    """Complex coefficients c_n = (a_n - i b_n)/2 for n = -N..N, from the same samples."""
    w0 = 2 * np.pi / T
    ts = np.linspace(0, T, M_SAMPLES, endpoint=False)
    fs = target(ts, shape, T, A_high, A_low, segs)
    ns = np.arange(-N, N + 1)
    c = np.array([np.mean(fs * np.exp(-1j * k * w0 * ts)) for k in ns])
    return ns, c


# ----------------------------------------------------------------
# Header & Theme
# ----------------------------------------------------------------
top_l, top_r = st.columns([4.2, 1.1], vertical_alignment="center")
with top_r:
    theme_toggle(key="fourier_theme_toggle")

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

with top_l:
    page_header(
        "Fourier Series & Harmonic Analysis",
        "Decompose periodic waveforms into harmonics, animate partial-sum convergence, and inspect amplitude, phase, and complex spectra.",
        topic="Signals",
        difficulty="Intermediate",
    )

# ----------------------------------------------------------------
# 1. Top Control Card (Signal Waveform | Period & Harmonics)
# ----------------------------------------------------------------
if "f_anim_playing" not in st.session_state:
    st.session_state["f_anim_playing"] = False
if "f_anim_n" not in st.session_state:
    st.session_state["f_anim_n"] = None

_def_f_hi = read_param("hi", 1.00, float, -10.0, 10.0)
_def_f_lo = read_param("lo", -1.00, float, -10.0, 10.0)
_def_f_N = read_param("N", 7, int, 1, 50)
_def_f_T = read_param("T", 2.00, float, 0.5, 5.0)
_def_f_err = read_param("err", False, bool)
segs = []
with st.container(border=True):
    c_left, c_right = st.columns(2, gap="large")

    with c_left:
        st.markdown("**Signal Waveform**")
        shape = st.selectbox(
            "Periodic function",
            SHAPES,
            key="f_shape",
            help="Square, sawtooth and triangle waves use two levels. Custom segments use values you enter for each time interval.",
        )
        n_seg = 0
        if shape == "Custom segments":
            A_high, A_low = 1.0, 0.0
            with st.popover("Edit custom segments", use_container_width=True):
                n_seg = int(
                    st.number_input("Number of segments", min_value=1, max_value=20, value=2, step=1, key="f_nseg")
                )
                for i in range(n_seg):
                    d_start, d_end, d_val = DEFAULT_SEGS[i] if i < len(DEFAULT_SEGS) else (0.0, 1.0, 0.0)
                    s1, s2, s3 = st.columns(3)
                    s_start = s1.number_input(f"Seg {i+1} start (s)", min_value=0.0, max_value=10.0, value=d_start, step=0.01, key=f"f_s{i}")
                    s_end = s2.number_input(f"Seg {i+1} end (s)", min_value=0.0, max_value=10.0, value=d_end, step=0.01, key=f"f_e{i}")
                    s_val = s3.number_input(f"Seg {i+1} value", min_value=-10.0, max_value=10.0, value=d_val, step=0.01, key=f"f_v{i}")
                    segs.append((s_start, s_end, s_val))
        else:
            l1, l2 = st.columns(2)
            with l1:
                A_high = synced_input("Upper level", "f_hi", -10.0, 10.0, _def_f_hi, 0.01, "%.2f", HELP_HI)
            with l2:
                A_low = synced_input("Lower level", "f_lo", -10.0, 10.0, _def_f_lo, 0.01, "%.2f", HELP_LO)

    with c_right:
        st.markdown("**Period & Harmonics**")
        N_target = int(synced_input("Number of harmonics N", "f_N", 1, 50, float(_def_f_N), 1, "%.0f", HELP_N))
        T = synced_input("Period T (s)", "f_T", 0.5, 5.0, _def_f_T, 0.01, "%.2f", HELP_T)

        ac1, ac2, ac3 = st.columns([1.2, 0.9, 1.5], vertical_alignment="center")
        with ac1:
            if st.session_state["f_anim_playing"]:
                if st.button("⏸ Pause", use_container_width=True):
                    st.session_state["f_anim_playing"] = False
                    st.rerun()
            else:
                if st.button("▶ Animate N", type="primary", use_container_width=True):
                    st.session_state["f_anim_playing"] = True
                    st.session_state["f_anim_n"] = 1
                    st.rerun()
        with ac2:
            if st.button("Reset", use_container_width=True):
                st.session_state["f_anim_playing"] = False
                st.session_state["f_anim_n"] = None
                st.rerun()
        with ac3:
            show_error = st.checkbox("Overlay error |fₙ − f|", value=_def_f_err, key="f_show_err")
share_link_bar({"hi": A_high, "lo": A_low, "N": N_target, "T": T, "err": show_error}, label="Share this Fourier scenario", key="f_share")

# Validation
errors = []
if N_target < 1:
    errors.append("Number of harmonics must be at least 1. Enter N = 1 or more.")
if T <= 0:
    errors.append("Period T must be above 0 s. Enter T, for example 2 s.")
for i, (s_st, s_en, _) in enumerate(segs):
    if s_en <= s_st:
        errors.append(f"Segment {i + 1}: the end ({s_en:.2f} s) must be later than the start ({s_st:.2f} s).")
if errors:
    for msg_ in errors:
        st.error(msg_)
    st.stop()

N = min(int(st.session_state["f_anim_n"]), N_target) if (st.session_state["f_anim_playing"] and st.session_state["f_anim_n"] is not None) else N_target

segs_tuple = tuple(segs)
w0, a0, a_n, b_n = fourier_coeffs(shape, T, N, A_high, A_low, segs_tuple)
ns_c, c_c_vals = complex_coeffs(shape, T, N, A_high, A_low, segs_tuple)

t = np.linspace(0, 2 * T, 2000)
t_one = t % T
f_exact = target(t_one, shape, T, A_high, A_low, segs_tuple)
partial = np.full_like(t, a0 / 2)
for n in range(1, N + 1):
    partial += a_n[n] * np.cos(n * w0 * t) + b_n[n] * np.sin(n * w0 * t)

n_axis = np.arange(1, N + 1)
a_v = a_n[1:]
b_v = b_n[1:]
C = np.sqrt(a_v**2 + b_v**2)
phi = np.arctan2(b_v, a_v)
phi_deg = np.where(C > 1e-6, np.degrees(phi), 0.0)
peak_C = float(C.max()) if C.size else 0.0
best_idx = int(np.argmax(C)) if C.size else 0
largest_n = int(n_axis[best_idx]) if C.size else 0
is_discontinuous = shape in ("Square wave", "Custom segments")

# Feasibility warnings
feas = []
if shape != "Custom segments" and abs(A_high - A_low) < 1e-12:
    feas.append("The upper and lower levels are equal, so the waveform is constant. Only the mean value remains and every harmonic is zero.")
if shape == "Custom segments":
    for i, (s_st, s_en, _) in enumerate(segs):
        if s_en > T:
            feas.append(f"Segment {i + 1} ends at {s_en:.2f} s, after the period T = {T:.2f} s. The part beyond T is ignored.")
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a1, b1_, _ = segs[i]
            a2, b2_, _ = segs[j]
            if max(a1, a2) < min(b1_, b2_):
                feas.append(f"Segments {i + 1} and {j + 1} overlap. In the overlap the later segment's value is used.")
if is_discontinuous and N <= 10:
    feas.append("This waveform has sharp jumps, and with only a few harmonics the sum is a rough match. Gibbs overshoot (about 9 % of each jump) stays near the edges however many harmonics you add.")
if peak_C < 1e-9:
    feas.append("All harmonic amplitudes are essentially zero, so the waveform has no oscillating part.")

# ----------------------------------------------------------------
# 2. Main Visualization: Waveform & Partial Sum (with zoom & cursor)
# ----------------------------------------------------------------
zc1, zc2, zc3 = st.columns([1.4, 1.4, 1.0])
with zc1:
    t_zoom = st.slider("Zoom time window (s)", 0.0, float(2 * T), (0.0, float(2 * T)), 0.05, key="f_tzoom")
with zc2:
    t_cursor = st.slider("Cursor time t (s)", 0.0, float(2 * T), round(float(T) * 0.25, 2), 0.01, key="f_tcursor")
with zc3:
    n_cursor = int(st.number_input("Inspect harmonic n", min_value=1, max_value=int(N), value=1, step=1, key="f_ncursor"))

idx_cur = int(np.argmin(np.abs(t - t_cursor)))
val_exact_cur = float(f_exact[idx_cur])
val_part_cur = float(partial[idx_cur])
val_err_cur = abs(val_part_cur - val_exact_cur)

with st.container(border=True):
    fig1, ax1 = plt.subplots(figsize=(10.5, 4.4), dpi=130)
    ax1.plot(t, f_exact, color=p["exact"], lw=1.45, alpha=0.85, label="Exact function f(t)", zorder=2)
    ax1.plot(t, partial, color=p["approx"], lw=2.4, label=f"Sum of first {N} harmonics", zorder=3)
    if show_error:
        ax1.plot(t, np.abs(partial - f_exact), color=p["highlight"], lw=1.2, ls="--", alpha=0.9, label="Pointwise error |fₙ − f|", zorder=2)
    ax1.axhline(0, color=p["border"], lw=0.9, zorder=1)
    ax1.axvline(t_cursor, color=p["highlight"], lw=1.3, ls=":", zorder=4, label=f"Cursor t = {t_cursor:.2f} s")
    ax1.scatter([t_cursor, t_cursor], [val_exact_cur, val_part_cur], color=[p["exact"], p["highlight"]], s=45, zorder=5)
    ax1.set_xlim(t_zoom[0], max(t_zoom[1], t_zoom[0] + 0.05))
    style_ax(ax1, "Time t (s)", "Amplitude f(t)", f"{shape} — Exact Waveform vs. {N}-Harmonic Partial Sum")
    style_legend(ax1, loc="upper right")
    fig1.tight_layout()
    show(fig1, download_name="fourier_waveform")
    st.caption(
        f"**Cursor at t = {t_cursor:.2f} s:** Exact f(t) = `{val_exact_cur:+.4f}` · "
        f"Partial sum fₙ(t) = `{val_part_cur:+.4f}` · |Error| = `{val_err_cur:.4f}` | "
        f"**Harmonic n = {n_cursor}:** aₙ = `{a_n[n_cursor]:+.4f}`, bₙ = `{b_n[n_cursor]:+.4f}`, "
        f"Cₙ = `{C[n_cursor-1]:.4f}`, φₙ = `{phi_deg[n_cursor-1]:+.1f}°`"
    )

# ----------------------------------------------------------------
# 3. Four Key Metric Cards + Compact Status
# ----------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("DC Offset (a₀ / 2)", fmt(a0 / 2, 3), help="Average value of the waveform over one period.")
m2.metric("Fundamental (C₁)", fmt(C[0], 3) if C.size else "—", help="Amplitude of the n = 1 harmonic.")
m3.metric("Dominant Harmonic", f"n = {largest_n}" if C.size else "—", delta=f"C = {fmt(peak_C, 3)}", delta_color="off")
m4.metric("Fundamental Freq (f₀)", f"{fmt(1.0 / T, 3)} Hz", help=f"ω₀ = {fmt(w0, 4)} rad/s")

for msg_ in feas:
    st.warning(msg_)

st.write("")

# ----------------------------------------------------------------
# 4. Tabbed Detailed Analysis (All original content preserved)
# ----------------------------------------------------------------
tab_spec, tab_coeff, tab_conv, tab_complex, tab_eq = st.tabs([
    "🟠 Spectrum",
    "🟢 Coefficients",
    "🔵 Convergence",
    "🟣 Complex Form",
    "⚪ Derivations",
])

with tab_spec:
    xticks = n_axis if N <= 20 else n_axis[::5]
    s_left = st.container()
    s_right = st.container()
    with s_left:
        with st.container(border=True):
            fig2, ax2 = plt.subplots(figsize=(10.2, 4.0), dpi=130)
            bar_cols = [p["highlight"] if int(n) == largest_n else p["approx"] for n in n_axis]
            ax2.bar(n_axis, C, color=bar_cols, width=0.65, zorder=3)
            for idx in np.argsort(C)[::-1][:2]:
                if C[idx] > 1e-6:
                    ax2.annotate(
                        f"n={int(n_axis[idx])}\n{C[idx]:.2f}",
                        xy=(n_axis[idx], C[idx]),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                        color=p["highlight"] if idx == best_idx else p["text"],
                    )
            ax2.set_xticks(xticks)
            ax2.set_ylim(0, max(peak_C * 1.25, 0.1))
            style_ax(ax2, "Harmonic n (frequency = n/T)", "Amplitude Cₙ", "Amplitude Spectrum (largest highlighted)")
            fig2.tight_layout()
            show(fig2, download_name="fourier_amplitude_spectrum")
    with s_right:
        with st.container(border=True):
            fig3, ax3 = plt.subplots(figsize=(10.2, 3.8), dpi=130)
            phase_cols = [p["highlight"] if int(n) == largest_n else p["muted"] for n in n_axis]
            ax3.bar(n_axis, phi_deg, color=phase_cols, width=0.65, alpha=0.88, zorder=3)
            ax3.axhline(0, color=p["border"], lw=0.9, zorder=1)
            ax3.set_xticks(xticks)
            style_ax(ax3, "Harmonic n", "Phase φₙ (degrees)", "Phase Spectrum")
            fig3.tight_layout()
            show(fig3, download_name="fourier_phase_spectrum")
    st.caption("Amplitude tells you how strong each harmonic is; phase tells you where it sits in time.")

with tab_coeff:
    rows = [
        (
            f"n = {int(n)}",
            [f"{a_v[i]:+.4f}", f"{b_v[i]:+.4f}", f"{C[i]:.4f}", f"{phi_deg[i]:.2f}"],
            bool(i == best_idx),
        )
        for i, n in enumerate(n_axis)
    ]
    st.markdown(results_table(["Harmonic", "aₙ", "bₙ", "Cₙ (amplitude)", "φₙ (deg)"], rows), unsafe_allow_html=True)
    add_download(df=rows_to_df(["Harmonic", "aₙ", "bₙ", "Cₙ (amplitude)", "φₙ (deg)"], rows), name="fourier_table_1", key_prefix="fourier_tbl_1")
    st.caption(f"Mean value a₀/2 = {a0 / 2:+.4f}. Highlighted row marks the dominant harmonic.")

with tab_conv:
    Ns_chk = sorted({min(N, n) for n in (1, 2, 4, 8, 16, 32)} | {N})
    conv_rows = []
    conv_means = []
    for n_chk in Ns_chk:
        _, a0_c, a_c, b_c = fourier_coeffs(shape, T, n_chk, A_high, A_low, segs_tuple)
        p_chk = np.full_like(t, a0_c / 2)
        for k in range(1, n_chk + 1):
            p_chk += a_c[k] * np.cos(k * w0 * t) + b_c[k] * np.sin(k * w0 * t)
        err_chk = np.abs(p_chk - f_exact)
        conv_means.append(float(np.mean(err_chk)))
        conv_rows.append((f"N = {n_chk}", [f"{float(np.mean(err_chk)):.4f}", f"{float(np.max(err_chk)):.4f}"], bool(n_chk == N)))
    monoton_falls = all(conv_means[i + 1] < conv_means[i] for i in range(len(conv_means) - 1))
    st.markdown(results_table(["Truncation order", "Mean |error|", "Max |error|"], conv_rows), unsafe_allow_html=True)
    add_download(df=rows_to_df(["Truncation order", "Mean |error|", "Max |error|"], conv_rows), name="fourier_table_2", key_prefix="fourier_tbl_2")
    st.markdown(
        results_table(
            ["Check", "Result", "Verdict"],
            [(
                f"Mean |error| falls as N grows (up to N = {N})",
                [f"{conv_means[0]:.4f} → {conv_means[-1]:.4f}", check_mark(conv_means[-1] < conv_means[0] and monoton_falls)],
                True,
            )],
        ),
        unsafe_allow_html=True,
    )
    rate = "about 1/N (waveform has jumps)" if is_discontinuous else "about 1/N² (smooth waveform)"
    st.caption(f"Expected decay of the mean error for this waveform: {rate}.")

with tab_complex:
    st.latex(r"f(t) = \sum_{n=-\infty}^{\infty} c_n\,e^{\,i n\omega_0 t}, \qquad c_n = \frac{1}{T}\int_0^T f(t)\,e^{-i n\omega_0 t}\,dt = \frac{a_n - i\,b_n}{2}")
    st.latex(r"|c_n| = \frac{C_n}{2}, \qquad \arg c_n = -\varphi_n, \qquad c_{-n} = c_n^{*}")
    with st.container(border=True):
        fig4, ax4 = plt.subplots(figsize=(10.5, 3.8), dpi=130)
        c_mags = np.abs(c_c_vals)
        top_c = float(np.max(c_mags)) if len(c_mags) else 0.0
        c_cols = [p["highlight"] if (abs(m - top_c) < 1e-9 and top_c > 0) else p["approx"] for m in c_mags]
        ax4.bar(ns_c, c_mags, color=c_cols, width=0.65, zorder=3)
        ax4.set_xticks(ns_c if N <= 12 else ns_c[::4])
        style_ax(ax4, "Harmonic index n (negative and positive)", "|cₙ|", "Two-Sided Complex Amplitude Spectrum |cₙ|")
        fig4.tight_layout()
        show(fig4, download_name="fourier_convergence")

    complex_rows = []
    for nn, cc in zip(ns_c, c_c_vals):
        if nn < 0:
            continue
        if nn == 0:
            complex_rows.append((f"n = {int(nn)}", [f"{cc.real:+.4f}{cc.imag:+.4f}i", f"{abs(cc):.4f}", "—"], False))
        else:
            complex_rows.append((f"n = {int(nn)}", [f"{cc.real:+.4f}{cc.imag:+.4f}i", f"{abs(cc):.4f}", f"{np.degrees(np.angle(cc)):+.2f}"], bool(nn == largest_n)))
    st.markdown(results_table(["Harmonic", "cₙ (complex)", "|cₙ|", "arg cₙ (deg)"], complex_rows), unsafe_allow_html=True)
    add_download(df=rows_to_df(["Harmonic", "cₙ (complex)", "|cₙ|", "arg cₙ (deg)"], complex_rows), name="fourier_table_3", key_prefix="fourier_tbl_3")

with tab_eq:
    st.markdown("**1. Fourier series**")
    st.latex(r"f(t) = \frac{a_0}{2} + \sum_{n=1}^{N}\left[a_n\cos(n\omega_0 t) + b_n\sin(n\omega_0 t)\right]")
    st.markdown("**2. Fundamental frequency**")
    st.latex(rf"\omega_0 = \frac{{2\pi}}{{T}} = \frac{{2\pi}}{{{T:g}}} = {w0:.4f}\ \mathrm{{rad/s}}")
    st.markdown("**3. Integral coefficients**")
    st.latex(r"a_0 = \frac{2}{T}\int_0^T f(t)\,dt, \qquad a_n = \frac{2}{T}\int_0^T f(t)\cos(n\omega_0 t)\,dt, \qquad b_n = \frac{2}{T}\int_0^T f(t)\sin(n\omega_0 t)\,dt")
    st.markdown("**4. Amplitude and phase form**")
    st.latex(r"C_n = \sqrt{a_n^2 + b_n^2}, \qquad \varphi_n = \operatorname{atan2}(b_n, a_n), \qquad f(t) = \frac{a_0}{2} + \sum_{n=1}^{N} C_n\cos(n\omega_0 t - \varphi_n)")
    st.markdown("**5. Substituted partial sum (up to N harmonics)**")
    terms1 = []
    for n in range(1, N + 1):
        if abs(a_n[n]) < 5e-4 and abs(b_n[n]) < 5e-4:
            continue
        terms1.append(f"{a_n[n]:+.3f}\\cos({n}\\omega_0 t){b_n[n]:+.3f}\\sin({n}\\omega_0 t)")
    st.latex(rf"f(t) \approx {a0 / 2:+.3f}")
    for i in range(0, len(terms1), 2):
        st.latex(" ".join(terms1[i:i + 2]))
    st.markdown("**6. Waveform definitions**")
    st.markdown(
        "Levels run from the lower level to the upper level, with $x = t/T$:\n"
        "- **Square wave:** upper level for $x < 0.5$, lower level otherwise.\n"
        "- **Sawtooth:** rises linearly from the lower to the upper level over one period.\n"
        "- **Triangle wave:** rises to the upper level at $x = 0.5$, then falls back.\n"
        "- **Custom segments:** $f(t)$ equals the value you entered for each interval, and 0 in the gaps."
    )

render_footer()

if st.session_state["f_anim_playing"]:
    cur_n = int(st.session_state["f_anim_n"] or 1)
    if cur_n < N_target:
        time.sleep(0.18)
        st.session_state["f_anim_n"] = cur_n + 1
        st.rerun()
    else:
        st.session_state["f_anim_playing"] = False
