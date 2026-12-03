import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Fourier series", layout="wide")

C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"
C_TARGET = "#0F172A"
C_PARTIAL = "#DC2626"
C_BAR = "#2563EB"
C_PHASE = "#EA580C"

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

SHAPES = ["Square wave", "Sawtooth", "Triangle wave", "Custom segments"]
DEFAULT_SEGS = [(0.0, 1.0, 1.0), (1.0, 2.0, -1.0)]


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
# Target waveform f(t) for one period tt in [0, T)
# ------------------------------------------------------------------
def target(tt, shape, T, A_high, A_low, segs):
    x = tt / T                        # fraction of the period, 0..1
    if shape == "Square wave":
        return A_low + (A_high - A_low) * np.where(x < 0.5, 1.0, 0.0)
    if shape == "Sawtooth":
        return A_low + (A_high - A_low) * x
    if shape == "Triangle wave":
        return A_low + (A_high - A_low) * (1 - np.abs(2 * x - 1))
    # Custom segments: times in seconds, value applies for start <= t < end
    y = np.zeros_like(tt)
    for start, end, value in segs:
        y[(tt >= start) & (tt < end)] = value
    return y


# ------------------------------------------------------------------
# Fourier coefficients a_n, b_n (mean of samples over one period)
# ------------------------------------------------------------------
def fourier_coeffs(shape, T, N, A_high, A_low, segs):
    w0 = 2 * np.pi / T
    M = 4000
    ts = np.linspace(0, T, M, endpoint=False)
    fs = target(ts, shape, T, A_high, A_low, segs)
    a0 = 2 * np.mean(fs)
    a_n = np.zeros(N + 1)
    b_n = np.zeros(N + 1)
    for n in range(1, N + 1):
        a_n[n] = 2 * np.mean(fs * np.cos(n * w0 * ts))
        b_n[n] = 2 * np.mean(fs * np.sin(n * w0 * ts))
    return w0, a0, a_n, b_n


# ------------------------------------------------------------------
# Page header
# ------------------------------------------------------------------
st.title("Fourier series and harmonic spectrum")
st.caption("Build a periodic waveform, add its harmonics one by one, and see the "
           "amplitude and phase of each harmonic.")

# ------------------------------------------------------------------
# Waveform choice: outside the form, so the matching inputs appear at once
# ------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**Waveform**")
    w1, w2 = st.columns([2, 1])
    shape = w1.selectbox("Periodic function", SHAPES, key="f_shape")
    n_seg = 0
    if shape == "Custom segments":
        n_seg = int(w2.number_input("Number of segments", min_value=1, max_value=20,
                                    value=2, step=1, key="f_nseg"))

# ------------------------------------------------------------------
# Inputs: grouped boxes, submitted together with one Simulate button
# ------------------------------------------------------------------
with st.form("fourier_form"):
    with st.container(border=True):
        st.markdown("**Harmonics and period**")
        p1, p2, p3 = st.columns(3)
        N = int(p1.number_input("Number of harmonics N", min_value=1, max_value=50,
                                value=5, step=1, key="f_N"))
        T = p2.number_input("Period T (s)", min_value=0.5, max_value=5.0,
                            value=2.00, step=0.01, key="f_T")
        if shape != "Custom segments":
            A_high = p3.number_input("Upper level", min_value=-10.0, max_value=10.0,
                                     value=1.00, step=0.01, key="f_hi")
            A_low = None
        else:
            A_high = 1.0
            A_low = 0.0
            p3.caption("Custom: set the values in the segment boxes below.")

        if shape != "Custom segments":
            st.caption("Upper and lower levels set the height of the waveform. "
                       "The lower level is entered below.")
            A_low = st.number_input("Lower level", min_value=-10.0, max_value=10.0,
                                    value=-1.00, step=0.01, key="f_lo")

    segs = []
    if shape == "Custom segments":
        with st.container(border=True):
            st.markdown("**Segments within one period (seconds)**")
            st.caption("Each segment gives the value of f(t) from its start to its end. "
                       "Gaps between segments are set to 0.")
            for i in range(n_seg):
                d_start, d_end, d_val = (DEFAULT_SEGS[i] if i < len(DEFAULT_SEGS)
                                         else (0.0, 1.0, 0.0))
                s1, s2, s3 = st.columns(3)
                s_start = s1.number_input(f"Segment {i + 1}: start (s)", min_value=0.0,
                                          max_value=10.0, value=d_start, step=0.01,
                                          key=f"f_s{i}")
                s_end = s2.number_input(f"Segment {i + 1}: end (s)", min_value=0.0,
                                        max_value=10.0, value=d_end, step=0.01,
                                        key=f"f_e{i}")
                s_val = s3.number_input(f"Segment {i + 1}: value", min_value=-10.0,
                                        max_value=10.0, value=d_val, step=0.01,
                                        key=f"f_v{i}")
                segs.append((s_start, s_end, s_val))

    submitted = st.form_submit_button("▶ Simulate", type="primary",
                                      use_container_width=True)

# ------------------------------------------------------------------
# Computation
# ------------------------------------------------------------------
if A_low is None:
    A_low = 0.0
w0, a0, a_n, b_n = fourier_coeffs(shape, T, N, A_high, A_low, segs)

t = np.linspace(0, 2 * T, 2000)       # show two periods
t_one = t % T
partial = np.full_like(t, a0 / 2)
for n in range(1, N + 1):
    partial += a_n[n] * np.cos(n * w0 * t) + b_n[n] * np.sin(n * w0 * t)

n_axis = np.arange(1, N + 1)
a_v = a_n[1:]
b_v = b_n[1:]
C = np.sqrt(a_v ** 2 + b_v ** 2)          # amplitude C_n
phi = np.arctan2(b_v, a_v)                 # phase phi_n (radians)
phi_deg = np.degrees(phi)

st.caption(f"Last run: {shape}, N = {N}, T = {T:g} s, ω₀ = {w0:.4f} rad/s.")

# ------------------------------------------------------------------
# Summary cards
# ------------------------------------------------------------------
st.divider()
st.subheader("Summary")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Mean value a₀/2", f"{a0 / 2:.3f}")
k2.metric("Fundamental C₁", f"{C[0]:.3f}")
k3.metric("Largest harmonic", f"n = {int(n_axis[np.argmax(C)])}")
k4.metric("Harmonics used", f"{N}")

# ------------------------------------------------------------------
# Waveform and partial sum
# ------------------------------------------------------------------
st.divider()
st.subheader("Waveform and partial Fourier sum")
with st.container(border=True):
    fig1, ax1 = plt.subplots(figsize=(10, 4.4), dpi=120)
    ax1.set_facecolor(C_PANEL)
    ax1.plot(t, target(t_one, shape, T, A_high, A_low, segs), color=C_TARGET,
             lw=2.0, label="Exact function f(t)")
    ax1.plot(t, partial, color=C_PARTIAL, lw=2.0,
             label=f"Sum of first {N} harmonics")
    ax1.axhline(0, color="#94A3B8", lw=0.8)
    ax1.set_xlabel("Time t (s)", fontsize=11)
    ax1.set_ylabel("f(t)", fontsize=11)
    ax1.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig1.tight_layout()
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

# ------------------------------------------------------------------
# Spectrum: amplitude and phase, side by side (stacked on phones)
# ------------------------------------------------------------------
st.divider()
st.subheader("Harmonic spectrum")
xticks = n_axis if N <= 20 else n_axis[::5]
s_left, s_right = st.columns(2)
with s_left:
    with st.container(border=True):
        fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=120)
        ax2.set_facecolor(C_PANEL)
        ax2.bar(n_axis, C, color=C_BAR, width=0.7)
        ax2.set_title("Amplitude Cₙ", fontsize=12, fontweight="bold", color=C_HEAD)
        ax2.set_xlabel("Harmonic n (frequency = n / T)", fontsize=10)
        ax2.set_ylabel("Amplitude Cₙ", fontsize=10)
        ax2.set_xticks(xticks)
        ax2.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
        for side in ("top", "right"):
            ax2.spines[side].set_visible(False)
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)
with s_right:
    with st.container(border=True):
        fig3, ax3 = plt.subplots(figsize=(6, 4), dpi=120)
        ax3.set_facecolor(C_PANEL)
        ax3.bar(n_axis, phi_deg, color=C_PHASE, width=0.7)
        ax3.set_title("Phase φₙ", fontsize=12, fontweight="bold", color=C_HEAD)
        ax3.set_xlabel("Harmonic n", fontsize=10)
        ax3.set_ylabel("Phase φₙ (degrees)", fontsize=10)
        ax3.set_xticks(xticks)
        ax3.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
        for side in ("top", "right"):
            ax3.spines[side].set_visible(False)
        fig3.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        plt.close(fig3)

# ------------------------------------------------------------------
# Coefficient table, collapsed by default (it gets long for large N)
# ------------------------------------------------------------------
st.divider()
st.subheader("Coefficients")
with st.expander(f"Coefficient table for n = 1 to {N}"):
    rows = [
        (f"n = {int(n)}",
         [f"{a_v[i]:+.4f}", f"{b_v[i]:+.4f}", f"{C[i]:.4f}", f"{phi_deg[i]:.2f}"],
         bool(i == int(np.argmax(C))))
        for i, n in enumerate(n_axis)
    ]
    st.markdown(results_table(["Harmonic", "aₙ", "bₙ", "Cₙ (amplitude)", "φₙ (deg)"],
                              rows), unsafe_allow_html=True)
    st.caption(f"Mean value a₀/2 = {a0 / 2:+.4f}. The highlighted row is the largest harmonic.")

# ------------------------------------------------------------------
# Equations, collapsed by default
# ------------------------------------------------------------------
st.divider()
with st.expander("Show the equations (optional)"):
    st.markdown("**1. Fourier series**")
    st.latex(r"f(t) = \frac{a_0}{2} + \sum_{n=1}^{N}\left[a_n\cos(n\omega_0 t) + b_n\sin(n\omega_0 t)\right]")

    st.markdown("**2. Fundamental frequency**")
    st.latex(rf"\omega_0 = \frac{{2\pi}}{{T}} = \frac{{2\pi}}{{{T:g}}} = {w0:.4f}\ \mathrm{{rad/s}}")

    st.markdown("**3. Coefficients (integrals over one period)**")
    st.latex(r"a_0 = \frac{2}{T}\int_0^T f(t)\,dt, \qquad a_n = \frac{2}{T}\int_0^T f(t)\cos(n\omega_0 t)\,dt")
    st.latex(r"b_n = \frac{2}{T}\int_0^T f(t)\sin(n\omega_0 t)\,dt")
    st.markdown(
        "The app evaluates these as averages over $M = 4000$ evenly spaced samples of one "
        "period. For evenly spaced samples the integral equals $T$ times the mean, so "
        "$a_n = 2\\,\\text{mean}\\big(f\\cos(n\\omega_0 t)\\big)$ and similarly for $b_n$."
    )

    st.markdown("**4. Amplitude and phase form**")
    st.latex(r"C_n = \sqrt{a_n^2 + b_n^2}, \qquad \varphi_n = \operatorname{atan2}(b_n, a_n)")
    st.latex(r"f(t) = \frac{a_0}{2} + \sum_{n=1}^{N} C_n\cos(n\omega_0 t - \varphi_n)")
    st.markdown(
        "$C_n$ does not change when the waveform is shifted in time, but $\\varphi_n$ does. "
        "This is why the amplitude bars stay the same when you shift a wave."
    )

    st.markdown("**5. Full equation with your values (up to N harmonics)**")
    terms1 = []
    for n in range(1, N + 1):
        if abs(a_n[n]) < 5e-4 and abs(b_n[n]) < 5e-4:
            continue
        terms1.append(f"{a_n[n]:+.3f}\\cos({n}\\omega_0 t)"
                      f"{b_n[n]:+.3f}\\sin({n}\\omega_0 t)")
    st.latex(rf"f(t) \approx {a0 / 2:+.3f}")
    chunk = 2
    for i in range(0, len(terms1), chunk):
        st.latex(" ".join(terms1[i:i + chunk]))
    if not terms1:
        st.caption("All harmonics are zero, so only the mean value remains.")

    st.markdown("**6. Waveform definitions**")
    st.markdown(
        "Levels run from the lower level to the upper level, with $x = t/T$:\n"
        "- **Square wave:** upper level for $x < 0.5$, lower level otherwise.\n"
        "- **Sawtooth:** rises linearly from the lower to the upper level over one period.\n"
        "- **Triangle wave:** rises to the upper level at $x = 0.5$, then falls back.\n"
        "- **Custom segments:** $f(t)$ equals the value you entered for each interval, "
        "and 0 in the gaps.\n\n"
        "Square and triangle waves with equal levels have only odd harmonics. Sharp jumps "
        "show Gibbs overshoot (about 9 % of the jump) near the edges, however many harmonics "
        "you add."
    )
