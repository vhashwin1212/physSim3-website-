import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fourier series", layout="wide")
st.title("Fourier series and harmonic amplitudes")

with st.sidebar:
    st.header("Inputs")
    shape = st.selectbox(
        "Periodic function",
        ["Square wave", "Sawtooth", "Triangle wave", "Custom segments"],
    )
    if shape != "Custom segments":
        A_high = st.number_input("Upper level (high value)", -10.0, 10.0, 1.0, 0.1)
        A_low = st.number_input("Lower level (low value)", -10.0, 10.0, -1.0, 0.1)
    N = st.slider("Number of harmonics N", 1, 50, 5, 1)
    period = st.slider("Period T (s)", 0.5, 5.0, 2.0, 0.1)

    seg_list = []
    if shape == "Custom segments":
        st.subheader("Custom segments")
        n_seg = st.number_input("Number of segments", 1, 20, 2, 1)
        defaults = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]
        for i in range(int(n_seg)):
            d_start, d_end, d_val = (defaults[i] if i < len(defaults)
                                     else (0.0, 1.0, 0.0))
            st.markdown(f"**Segment {i + 1}**")
            c_a, c_b, c_c = st.columns(3)
            s_start = c_a.number_input("Start (s)", 0.0, 10.0, d_start, 0.05,
                                       key=f"s{i}")
            s_end = c_b.number_input("End (s)", 0.0, 10.0, d_end, 0.05,
                                     key=f"e{i}")
            s_val = c_c.number_input("Value", -10.0, 10.0, d_val, 0.1,
                                     key=f"v{i}")
            seg_list.append((s_start, s_end, s_val))

# ------------------------------------------------------------------
# Time setup
# ------------------------------------------------------------------
T = period
w0 = 2 * np.pi / T
t = np.linspace(0, 2 * T, 2000)      # show two periods
t_one = t % T                         # position within one period


# ------------------------------------------------------------------
# The target function f(t), for times in one period [0, T)
# Shapes go from A_low (lower level) to A_high (upper level).
# ------------------------------------------------------------------
def target(tt):
    """The exact periodic function, evaluated at times tt in [0, T)."""
    x = tt / T                        # fraction of the period, 0..1
    if shape == "Square wave":
        s = np.where(x < 0.5, 1.0, 0.0)          # high for first half
        return A_low + (A_high - A_low) * s
    if shape == "Sawtooth":
        s = x                                     # ramp from 0 up to 1
        return A_low + (A_high - A_low) * s
    if shape == "Triangle wave":
        s = 1 - np.abs(2 * x - 1)                 # 0 up to 1 and back
        return A_low + (A_high - A_low) * s
    # Custom segments: times are in seconds, so compare tt with start/end
    y = np.zeros_like(tt)
    for start, end, value in seg_list:
        y[(tt >= start) & (tt < end)] = value
    return y


# ------------------------------------------------------------------
# Fourier coefficients a_n and b_n
# For evenly spaced samples over one full period, the integral equals
# T times the average of the samples, so the formulas reduce to means.
# ------------------------------------------------------------------
M = 4000                              # samples over one period
ts = np.linspace(0, T, M, endpoint=False)
fs = target(ts)
a0 = 2 * np.mean(fs)                  # a0/2 is the mean value of f
a_n = np.zeros(N + 1)
b_n = np.zeros(N + 1)
for n in range(1, N + 1):
    a_n[n] = 2 * np.mean(fs * np.cos(n * w0 * ts))
    b_n[n] = 2 * np.mean(fs * np.sin(n * w0 * ts))

# Partial sum using the first N harmonics
partial = np.full_like(t, a0 / 2)
for n in range(1, N + 1):
    partial += a_n[n] * np.cos(n * w0 * t) + b_n[n] * np.sin(n * w0 * t)

# Amplitude C_n and phase phi_n (for a_n cos + b_n sin = C_n cos(n w0 t - phi_n))
n_axis = np.arange(1, N + 1)
a_v = a_n[1:]
b_v = b_n[1:]
C = np.sqrt(a_v ** 2 + b_v ** 2)
phi = np.arctan2(b_v, a_v)            # radians, correct quadrant
phi_deg = np.degrees(phi)

# ------------------------------------------------------------------
# Plot 1: waveform vs partial sum
# ------------------------------------------------------------------
st.subheader("Waveform and partial Fourier sum")
fig1, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.plot(t, target(t_one), color="black", lw=1.5, label="exact function")
ax1.plot(t, partial, color="tab:red", lw=1.8,
         label=f"sum of first {N} harmonics")
ax1.axhline(0, color="gray", lw=0.8)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("f(t)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=9)
fig1.tight_layout()
st.pyplot(fig1)

# ------------------------------------------------------------------
# The equation, up to the N harmonics asked for
# ------------------------------------------------------------------
st.subheader("Fourier series equation")
st.latex(rf"\omega_0 = \frac{{2\pi}}{{T}} = {w0:.4f}\ \mathrm{{rad/s}}"
         rf"\qquad T = {T:g}\ \mathrm{{s}}")

# Form 1: a_n and b_n
terms1 = []
for n in range(1, N + 1):
    if abs(a_n[n]) < 5e-4 and abs(b_n[n]) < 5e-4:
        continue                      # skip harmonics that are zero
    terms1.append(f"{a_n[n]:+.3f}\\cos({n}\\omega_0 t)"
                  f"{b_n[n]:+.3f}\\sin({n}\\omega_0 t)")

# Form 2: amplitude and phase
terms2 = []
for n in range(1, N + 1):
    if C[n - 1] < 5e-4:
        continue
    terms2.append(f"{C[n - 1]:.3f}\\cos({n}\\omega_0 t - {phi_deg[n - 1]:.1f}^\\circ)")

with st.expander("Show full equation (a_n, b_n form)", expanded=True):
    st.latex(rf"f(t) \approx {a0 / 2:+.3f}")
    chunk = 2
    for i in range(0, len(terms1), chunk):
        st.latex(" ".join("+" + s if not s.startswith(("+", "-")) else s
                          for s in terms1[i:i + chunk]))
    if not terms1:
        st.caption("All harmonics are zero, so only the mean value remains.")

with st.expander("Show the same equation (amplitude and phase form)"):
    st.latex(rf"f(t) \approx {a0 / 2:.3f}")
    chunk = 2
    for i in range(0, len(terms2), chunk):
        st.latex(" + ".join(terms2[i:i + chunk]))
    st.caption("Here C_n is the amplitude and φ_n = atan2(b_n, a_n) is the "
               "phase, both shown for each harmonic below.")

# ------------------------------------------------------------------
# Table of coefficients
# ------------------------------------------------------------------
st.subheader("Coefficients for each harmonic")
df = pd.DataFrame({
    "n": n_axis,
    "a_n": np.round(a_v, 4),
    "b_n": np.round(b_v, 4),
    "C_n (amplitude)": np.round(C, 4),
    "phi_n (degrees)": np.round(phi_deg, 2),
})
st.dataframe(df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------
# Plot 2: harmonic amplitude spectrum
# ------------------------------------------------------------------
st.subheader("Harmonic amplitudes C_n")
fig2, ax2 = plt.subplots(figsize=(9, 4))
ax2.bar(n_axis, C, color="tab:blue")
ax2.set_xlabel("Harmonic number n (frequency = n / T)")
ax2.set_ylabel("Amplitude C_n")
ax2.set_xticks(n_axis if N <= 20 else n_axis[::5])
ax2.grid(alpha=0.3, axis="y")
fig2.tight_layout()
st.pyplot(fig2)

# ------------------------------------------------------------------
# Plot 3: harmonic phase spectrum
# ------------------------------------------------------------------
st.subheader("Harmonic phases φ_n")
fig3, ax3 = plt.subplots(figsize=(9, 3.5))
ax3.bar(n_axis, phi_deg, color="tab:orange")
ax3.set_xlabel("Harmonic number n")
ax3.set_ylabel("Phase φ_n (degrees)")
ax3.set_xticks(n_axis if N <= 20 else n_axis[::5])
ax3.grid(alpha=0.3, axis="y")
fig3.tight_layout()
st.pyplot(fig3)

c1, c2 = st.columns(2)
c1.metric("Mean value a0/2", f"{a0 / 2:.3f}")
c2.metric("Largest harmonic", f"n = {int(n_axis[np.argmax(C)])}")

st.caption("Square and triangle waves with symmetric levels contain only odd "
           "harmonics. Changing the upper and lower levels shifts the mean "
           "value and can add even harmonics. Square waves show Gibbs overshoot "
           "near the jumps.")
st.divider()
with st.expander("Show the equations (optional)"):
    st.latex(r"f(t) = \frac{a_0}{2} + \sum_{n=1}^{N}\left[a_n\cos(n\omega_0 t) + b_n\sin(n\omega_0 t)\right]")
    st.latex(rf"\omega_0 = \frac{{2\pi}}{{T}} = {w0:.4f}\ \mathrm{{rad/s}}, \qquad T = {T:g}\ \mathrm{{s}}")
    st.latex(r"a_0 = \frac{2}{T}\int_0^T f(t)\,dt, \qquad"
             r"a_n = \frac{2}{T}\int_0^T f(t)\cos(n\omega_0 t)\,dt")
    st.latex(r"b_n = \frac{2}{T}\int_0^T f(t)\sin(n\omega_0 t)\,dt")
    st.latex(r"C_n = \sqrt{a_n^2 + b_n^2}, \qquad \varphi_n = \operatorname{atan2}(b_n, a_n)")
    st.latex(r"f(t) = \frac{a_0}{2} + \sum_{n=1}^{N} C_n\cos(n\omega_0 t - \varphi_n)")
    st.markdown(
        "The integrals are computed as averages over $M$ evenly spaced samples of one period, "
        "because for evenly spaced samples the integral equals $T$ times the mean.\n\n"
        "**Waveform definitions** (levels run from $A_{low}$ to $A_{high}$, with $x = t/T$):\n"
        "- Square wave: high for $x < 0.5$, low otherwise.\n"
        "- Sawtooth: rises linearly from low to high over one period.\n"
        "- Triangle wave: rises from low to high at $x = 0.5$, then falls back.\n"
        "- Custom segments: $f(t)$ equals the value you entered for each time interval, and 0 in gaps."
    )
