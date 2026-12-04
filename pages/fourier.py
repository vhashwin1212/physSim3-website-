import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Fourier series", layout="wide")

# Larger, clearer plot text for first-time users
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"
C_TARGET = "#0F172A"
C_PARTIAL = "#DC2626"
C_BAR = "#2563EB"
C_PHASE = "#EA580C"
C_IM = "#7C3AED"

LEVELS = {
    "Essential": ("🔴", "#DC2626"),
    "Important": ("🟠", "#EA580C"),
    "Core": ("🔵", "#2563EB"),
    "Supporting": ("🟢", "#16A34A"),
    "Advanced": ("🟣", "#7C3AED"),
    "Optional": ("⚪", "#64748B"),
    "Input": ("🟡", "#CA8A04"),
}

SHAPES = ["Square wave", "Sawtooth", "Triangle wave", "Custom segments"]
DEFAULT_SEGS = [(0.0, 1.0, 1.0), (1.0, 2.0, -1.0)]
M_SAMPLES = 4000

HELP_N = ("Number of harmonics added to the sum. More harmonics give a closer match to the "
          "waveform. Range 1 to 50.")
HELP_T = ("Period of the waveform in seconds. The fundamental frequency is f₀ = 1/T and "
          "ω₀ = 2π/T.")
HELP_HI = ("Upper level of the waveform (the high value). For a custom waveform this box is "
           "not used.")
HELP_LO = ("Lower level of the waveform (the low value). The mean value is the midpoint of the "
           "two levels for square, sawtooth and triangle waves.")

PAGE_CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem;}
.res-card {background:#F8FAFC; border-radius:12px; padding:18px 20px;
           box-shadow:0 1px 6px rgba(15,23,42,0.06); border:1px solid #E2E8F0;
           overflow-x:auto; margin-top:10px; margin-bottom:10px;}
.res-table {width:100%; border-collapse:collapse; font-size:1.05rem;}
.res-table th {background:#1E293B; color:white; text-align:left; padding:12px 14px;
               font-size:1rem; white-space:nowrap;}
.res-table th.num {text-align:right;}
.res-table td {padding:11px 14px; border-bottom:1px solid #E2E8F0; color:#1E293B;}
.res-table td.num {text-align:right; font-variant-numeric:tabular-nums; font-weight:600;}
.res-table tr.key td {background:#EFF6FF; font-weight:700; color:#1E40AF;}
.sec-head {background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;
           padding:8px 12px; margin-top:18px; margin-bottom:6px;
           box-shadow:0 1px 3px rgba(15,23,42,0.05);}
.sec-title {font-weight:700; font-size:1.0rem; color:#1E293B;}
.sec-brief {font-size:0.9rem; color:#475569; margin-top:4px; line-height:1.5;}
.sec-tag {display:inline-block; color:white; padding:1px 8px; border-radius:999px;
          font-size:0.72rem; font-weight:700; margin-left:6px; vertical-align:middle;}
div[data-testid="stExpander"] {margin-top:-4px; margin-bottom:10px;}
div[data-testid="stVerticalBlock"] > div {gap:0.9rem;}
@media (max-width: 640px) {
  .res-table {font-size:0.92rem;}
  .res-table th, .res-table td {padding:8px 9px;}
  .sec-title {font-size:0.95rem;}
  .sec-brief {font-size:0.85rem;}
}
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------
# Helpers (same look as the other pages)
# ----------------------------------------------------------------
def section(title, level, desc, expanded=False):
    """Visible header card (title, importance badge, brief) followed by an expander."""
    icon, col = LEVELS[level]
    st.markdown(
        f"<div class='sec-head' style='border-left:6px solid {col};'>"
        f"<div class='sec-title'>{icon} {title}"
        f"<span class='sec-tag' style='background:{col};'>{level}</span></div>"
        f"<div class='sec-brief'>{desc}</div></div>",
        unsafe_allow_html=True)
    return st.expander(f"Open: {title}", expanded=expanded)


def results_table(headers, rows):
    """Styled HTML table in a scrollable card. Rows are (label, [cells], is_key)."""
    head = "".join(
        f"<th>{h}</th>" if i == 0 else f"<th class='num'>{h}</th>"
        for i, h in enumerate(headers))
    body = ""
    for label, cells, key in rows:
        cls = " class='key'" if key else ""
        tds = f"<td>{label}</td>" + "".join(f"<td class='num'>{c}</td>" for c in cells)
        body += f"<tr{cls}>{tds}</tr>"
    return ("<div class='res-card'><table class='res-table'><thead><tr>"
            + head + "</tr></thead><tbody>" + body + "</tbody></table></div>")


def style_ax(ax, xlabel, ylabel, title=None):
    ax.set_facecolor(C_PANEL)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", color=C_HEAD)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def show(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def off_msg(name):
    st.info(f"'{name}' is turned off in Plot settings. Tick it there and press "
            f"Apply plot settings to show this plot.")


def fmt(v, nd=3):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def synced_input(label, key, lo, hi, default, step, fmt_str, help_text):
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
    b1.number_input(label, min_value=float(lo), max_value=float(hi), step=float(step),
                    format=fmt_str, key=num_key, on_change=from_num, help=help_text)
    b2.slider(label, min_value=float(lo), max_value=float(hi), step=float(step),
              format=fmt_str, key=sl_key, on_change=from_sl,
              label_visibility="collapsed", help=help_text)
    return float(st.session_state[num_key])


# ----------------------------------------------------------------
# Physics
# ----------------------------------------------------------------
def target(tt, shape, T, A_high, A_low, segs):
    """Target waveform f(t) for one period tt in [0, T)."""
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
# Page header
# ----------------------------------------------------------------
st.title("Fourier series and harmonic spectrum")
st.caption("Units: period T in s · angular frequency ω₀ in rad/s · levels and f(t) in the "
           "units you choose (for example volts).")
st.markdown(
    "**How to use this page:** choose the waveform in the first box, then set the number of "
    "harmonics and the period. The results update as you type. Each section below has a short "
    "brief and opens when you click it. Colours: 🟡 Input · 🔴 Essential · 🟠 Important · "
    "🔵 Core · 🟢 Supporting · 🟣 Advanced · ⚪ Optional.")

# ----------------------------------------------------------------
# INPUT SECTIONS (open by default)
# ----------------------------------------------------------------
with section("Waveform", "Input",
             "Choose the shape of the periodic function. Custom segments let you draw your own "
             "waveform.", expanded=True):
    shape = st.selectbox("Periodic function", SHAPES, key="f_shape",
                         help="Square, sawtooth and triangle waves use two levels. Custom "
                              "segments use values you enter for each time interval.")
    n_seg = 0
    if shape == "Custom segments":
        n_seg = int(st.number_input("Number of segments", min_value=1, max_value=20,
                                    value=2, step=1, key="f_nseg"))

with section("Harmonics and period", "Input",
             "How many harmonics to add, the period, and the two levels of the waveform.",
             expanded=True):
    p1, p2 = st.columns(2)
    with p1:
        N = int(synced_input("Number of harmonics N", "f_N", 1, 50, 5, 1, "%.0f", HELP_N))
    with p2:
        T = synced_input("Period T (s)", "f_T", 0.5, 5.0, 2.00, 0.01, "%.2f", HELP_T)
    if shape != "Custom segments":
        l1, l2 = st.columns(2)
        with l1:
            A_high = synced_input("Upper level", "f_hi", -10.0, 10.0, 1.00, 0.01, "%.2f",
                                  HELP_HI)
        with l2:
            A_low = synced_input("Lower level", "f_lo", -10.0, 10.0, -1.00, 0.01, "%.2f",
                                 HELP_LO)
    else:
        A_high, A_low = 1.0, 0.0
        st.info("Custom segments: the values come from the segment boxes below.")

segs = []
if shape == "Custom segments":
    with section("Custom segments", "Input",
                 "Each segment gives the value of f(t) from its start to its end within one "
                 "period. Gaps between segments are set to 0.", expanded=True):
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

with section("Plot settings", "Input",
             "Choose which plots and tables are drawn, then press Apply plot settings.",
             expanded=True):
    with st.form("plots_form"):
        c_a, c_b, c_c = st.columns(3)
        show_wave = c_a.checkbox("Waveform and partial sum", value=True, key="pl_wave",
                                 help="The exact waveform and the sum of the first N harmonics.")
        show_spec = c_b.checkbox("Harmonic spectrum", value=True, key="pl_spec",
                                 help="Amplitude and phase of each harmonic.")
        show_table = c_c.checkbox("Coefficient table", value=True, key="pl_table",
                                  help="The numerical values of a_n, b_n, C_n and φ_n.")
        st.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

# ----------------------------------------------------------------
# Validation of impossible inputs
# ----------------------------------------------------------------
errors = []
if N < 1:
    errors.append("Number of harmonics must be at least 1. Enter N = 1 or more.")
if T <= 0:
    errors.append("Period T must be above 0 s. Enter T, for example 2 s.")
for i, (s_st, s_en, _) in enumerate(segs):
    if s_en <= s_st:
        errors.append(f"Segment {i + 1}: the end ({s_en:.2f} s) must be later than the start "
                      f"({s_st:.2f} s).")
if errors:
    for msg_ in errors:
        st.error(msg_)
    st.stop()

w0, a0, a_n, b_n = fourier_coeffs(shape, T, N, A_high, A_low, segs)
ns_c, c_c_vals = complex_coeffs(shape, T, N, A_high, A_low, segs)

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
peak_C = float(C.max()) if C.size else 0.0
largest_n = int(n_axis[np.argmax(C)]) if C.size else 0
is_discontinuous = shape in ("Square wave", "Custom segments")

# Feasibility warnings for impossible or unreliable cases
feas = []
if shape != "Custom segments" and abs(A_high - A_low) < 1e-12:
    feas.append("The upper and lower levels are equal, so the waveform is constant. Only the "
                "mean value remains and every harmonic is zero.")
if shape == "Custom segments":
    for i, (s_st, s_en, _) in enumerate(segs):
        if s_en > T:
            feas.append(f"Segment {i + 1} ends at {s_en:.2f} s, after the period T = {T:.2f} s. "
                        "The part beyond T is ignored.")
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a1, b1_, _ = segs[i]
            a2, b2_, _ = segs[j]
            if max(a1, a2) < min(b1_, b2_):
                feas.append(f"Segments {i + 1} and {j + 1} overlap. In the overlap the later "
                            "segment's value is used.")
if is_discontinuous and N <= 10:
    feas.append("This waveform has sharp jumps, and with only a few harmonics the sum is a "
                "rough match. Gibbs overshoot (about 9 % of each jump) stays near the edges "
                "however many harmonics you add.")
if peak_C < 1e-9:
    feas.append("All harmonic amplitudes are essentially zero, so the waveform has no "
                "oscillating part.")

# ----------------------------------------------------------------
# RESULT SECTIONS
# ----------------------------------------------------------------
with section("Result status", "Essential",
             "Says which waveform is being analysed and flags any unusual or unreliable inputs.",
             expanded=False):
    st.success(f"**{shape}** analysed with N = {N} harmonics and period T = {T:.3f} s.")
    for msg_ in feas:
        st.warning("⚠️ " + msg_)

with section("Summary values", "Essential",
             "The mean value, the fundamental amplitude, the largest harmonic and the "
             "frequencies at a glance.", expanded=False):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mean value a₀/2", fmt(a0 / 2, 3),
              help="The average of the waveform over one period.")
    k2.metric("Fundamental C₁", fmt(C[0], 3) if C.size else "—",
              help="Amplitude of the first harmonic, at frequency 1/T.")
    k3.metric("Largest harmonic", f"n = {largest_n}" if C.size else "—",
              help="The harmonic with the largest amplitude Cₙ.")
    k4.metric("Harmonics used", f"{N}", help="Number of harmonics in the sum.")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Fundamental ω₀ (rad/s)", fmt(w0, 4), help="ω₀ = 2π/T.")
    j2.metric("Fundamental f₀ (Hz)", fmt(1.0 / T, 4), help="f₀ = 1/T.")
    j3.metric("Peak amplitude Cₙ", fmt(peak_C, 4), help="Largest harmonic amplitude.")
    j4.metric("Shape", shape.replace(" wave", ""), help="The periodic function being analysed.")

# ----------------------------------------------------------------
# ANALYSIS SECTIONS
# ----------------------------------------------------------------
st.divider()
st.markdown("## Analysis sections")
st.caption("Each section has a brief above it and opens separately.")

# ---- 1 ------------------------------------------------------------
with section("1. Waveform and partial Fourier sum", "Essential",
             "The exact waveform f(t) over two periods, drawn together with the sum of the "
             "first N harmonics.", expanded=False):
    st.markdown(
        "The red curve is the sum of the first N harmonics. Adding more harmonics makes it "
        "follow the exact waveform more closely. Sharp corners and jumps are the last features "
        "to be matched.")
    if show_wave:
        with st.container(border=True):
            fig1, ax1 = plt.subplots(figsize=(10, 4.8), dpi=120)
            ax1.plot(t, target(t_one, shape, T, A_high, A_low, segs), color=C_TARGET,
                     lw=2.2, label="Exact function f(t)")
            ax1.plot(t, partial, color=C_PARTIAL, lw=2.2,
                     label=f"Sum of first {N} harmonics")
            ax1.axhline(0, color="#94A3B8", lw=0.8)
            style_ax(ax1, "Time t (s)", "f(t) (waveform units)",
                     "Exact waveform and partial Fourier sum")
            ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig1.tight_layout()
            show(fig1)
    else:
        off_msg("Waveform and partial sum")

# ---- 2 ------------------------------------------------------------
with section("2. Harmonic spectrum", "Important",
             "Bars showing the amplitude Cₙ and the phase φₙ of each harmonic, side by side.",
             expanded=False):
    st.markdown(
        "The amplitude tells you how strong each harmonic is. The phase tells you where it sits "
        "in time. Shifting the waveform in time changes the phases but not the amplitudes.")
    if show_spec:
        xticks = n_axis if N <= 20 else n_axis[::5]
        s_left, s_right = st.columns(2)
        with s_left:
            with st.container(border=True):
                fig2, ax2 = plt.subplots(figsize=(6, 4.4), dpi=120)
                ax2.bar(n_axis, C, color=C_BAR, width=0.7)
                ax2.set_xticks(xticks)
                style_ax(ax2, "Harmonic n (frequency = n/T)", "Amplitude Cₙ",
                         "Amplitude Cₙ")
                fig2.tight_layout()
                show(fig2)
        with s_right:
            with st.container(border=True):
                fig3, ax3 = plt.subplots(figsize=(6, 4.4), dpi=120)
                ax3.bar(n_axis, phi_deg, color=C_PHASE, width=0.7)
                ax3.set_xticks(xticks)
                style_ax(ax3, "Harmonic n", "Phase φₙ (degrees)", "Phase φₙ")
                fig3.tight_layout()
                show(fig3)
    else:
        off_msg("Harmonic spectrum")

# ---- 3 ------------------------------------------------------------
with section("3. Coefficient table", "Supporting",
             "The numerical values of aₙ, bₙ, Cₙ and φₙ for every harmonic. The largest harmonic "
             "is highlighted.", expanded=False):
    st.markdown(
        "The table lists the coefficients for each harmonic. It is long for large N, so it sits "
        "in its own section.")
    if show_table:
        rows = [
            (f"n = {int(n)}",
             [f"{a_v[i]:+.4f}", f"{b_v[i]:+.4f}", f"{C[i]:.4f}", f"{phi_deg[i]:.2f}"],
             bool(i == int(np.argmax(C))))
            for i, n in enumerate(n_axis)
        ]
        st.markdown(results_table(["Harmonic", "aₙ", "bₙ", "Cₙ (amplitude)", "φₙ (deg)"],
                                  rows), unsafe_allow_html=True)
        st.caption(f"Mean value a₀/2 = {a0 / 2:+.4f}. The highlighted row is the largest harmonic.")
    else:
        off_msg("Coefficient table")

# ---- 4 (new) ------------------------------------------------------
with section("4. Complex-exponential form", "Advanced",
             "Writes the same series as a sum of complex exponentials e^(inω₀t), with complex "
             "coefficients cₙ for negative and positive n.", expanded=False):
    st.markdown(
        "The real form uses cosines and sines. The complex form combines them into one sum over "
        "positive and negative harmonics. Each coefficient cₙ is a complex number, and its "
        "magnitude |cₙ| is half the amplitude of the matching real harmonic. For n ≥ 1, "
        "c₋ₙ is the complex conjugate of cₙ, so the sum is real.")
    st.latex(r"f(t) = \sum_{n=-\infty}^{\infty} c_n\,e^{\,i n\omega_0 t}")
    st.latex(r"c_n = \frac{1}{T}\int_0^T f(t)\,e^{-i n\omega_0 t}\,dt, \qquad c_n = \frac{a_n - i\,b_n}{2}")
    st.latex(r"|c_n| = \frac{C_n}{2}, \qquad \arg c_n = -\varphi_n, \qquad c_{-n} = c_n^{*}")
    if show_table:
        pass
    complex_rows = []
    for nn, cc in zip(ns_c, c_c_vals):
        if nn < 0:
            continue
        if nn == 0:
            complex_rows.append((f"n = {int(nn)}",
                                 [f"{cc.real:+.4f}{cc.imag:+.4f}i", f"{abs(cc):.4f}",
                                  "—"], False))
        else:
            complex_rows.append((f"n = {int(nn)}",
                                 [f"{cc.real:+.4f}{cc.imag:+.4f}i", f"{abs(cc):.4f}",
                                  f"{np.degrees(np.angle(cc)):+.2f}"],
                                 bool(nn == largest_n)))
    st.markdown(results_table(["Harmonic", "cₙ (complex)", "|cₙ|", "arg cₙ (deg)"],
                              complex_rows), unsafe_allow_html=True)
    st.caption("Check: |cₙ| equals Cₙ/2 for each n ≥ 1, and arg cₙ equals −φₙ. The c₀ "
               "term is a₀/2, which is real.")
    with st.container(border=True):
        fig4, ax4 = plt.subplots(figsize=(10, 4.4), dpi=120)
        ax4.bar(ns_c, np.abs(c_c_vals), color=C_VDW_IM if False else C_IM, width=0.7)
        ax4.set_xticks(ns_c if N <= 12 else ns_c[::4])
        style_ax(ax4, "Harmonic index n (negative and positive)", "|cₙ|",
                 "Magnitude of the complex coefficients |cₙ|")
        fig4.tight_layout()
        show(fig4)

# ----------------------------------------------------------------
# Equations, collapsed by default
# ----------------------------------------------------------------
st.divider()
with section("Full equation list", "Optional",
             "Every equation used on this page, with your values substituted, and the waveform "
             "definitions.", expanded=False):
    st.markdown("**1. Fourier series**")
    st.latex(r"f(t) = \frac{a_0}{2} + \sum_{n=1}^{N}\left[a_n\cos(n\omega_0 t) + b_n\sin(n\omega_0 t)\right]")

    st.markdown("**2. Fundamental frequency**")
    st.latex(rf"\omega_0 = \frac{{2\pi}}{{T}} = \frac{{2\pi}}{{{T:g}}} = {w0:.4f}\ \mathrm{{rad/s}}")

    st.markdown("**3. Coefficients (integrals over one period)**")
    st.latex(r"a_0 = \frac{2}{T}\int_0^T f(t)\,dt, \qquad a_n = \frac{2}{T}\int_0^T f(t)\cos(n\omega_0 t)\,dt")
    st.latex(r"b_n = \frac{2}{T}\int_0^T f(t)\sin(n\omega_0 t)\,dt")
    st.markdown(
        f"The app evaluates these as averages over $M = {M_SAMPLES}$ evenly spaced samples of one "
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

    st.markdown("**5. Complex-exponential form**")
    st.latex(r"f(t) = \sum_{n=-\infty}^{\infty} c_n\,e^{\,i n\omega_0 t}, \qquad c_n = \frac{a_n - i b_n}{2}")
    st.latex(r"|c_n| = \frac{C_n}{2}, \qquad c_{-n} = c_n^{*}")

    st.markdown("**6. Full equation with your values (up to N harmonics)**")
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

    st.markdown("**7. Waveform definitions**")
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
