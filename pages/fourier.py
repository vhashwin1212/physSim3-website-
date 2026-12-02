import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Fourier series", layout="wide")
st.title("Fourier series and harmonic amplitudes")

with st.sidebar:
    st.header("Inputs")
    shape = st.selectbox(
        "Periodic function",
        ["Square wave", "Sawtooth", "Triangle wave", "Custom segments"],
    )
    N = st.slider("Number of harmonics N", 1, 50, 5, 1)
    period = st.slider("Period T (s)", 0.5, 5.0, 2.0, 0.1)
    amp = st.slider("Peak amplitude A", 0.1, 5.0, 1.0, 0.1)

    # Custom segments: the user chooses how many, then fills each one in
    seg_list = []
    if shape == "Custom segments":
        st.subheader("Custom segments")
        n_seg = st.number_input("Number of segments", 1, 20, 2, 1)
        defaults = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]
        for i in range(int(n_seg)):
            d_start, d_end, d_val = defaults[i] if i < len(defaults) else (0.0, 1.0, 0.0)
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
t = np.linspace(0, 2 * T, 2000)     # show two periods
t_one = t % T                        # position within one period


# ------------------------------------------------------------------
# The target function f(t), for times in one period [0, T)
# ------------------------------------------------------------------
def target(tt):
    """The exact periodic function, evaluated at times tt in [0, T)."""
    x = tt / T                       # fraction of the period, 0..1
    if shape == "Square wave":
        return amp * np.where(x < 0.5, 1.0, -1.0)
    if shape == "Sawtooth":
        return amp * (2 * x - 1)
    if shape == "Triangle wave":
        return amp * (1 - 4 * np.abs(x - 0.5))
    # Custom segments: times are in seconds, so compare tt with start/end
    y = np.zeros_like(tt)
    for start, end, value in seg_list:
        y[(tt >= start) & (tt < end)] = value
    return amp * y


# ------------------------------------------------------------------
# Fourier coefficients a_n and b_n
# For evenly spaced samples over one full period, the integral equals
# T times the average of the samples, so the formulas reduce to means.
# ------------------------------------------------------------------
M = 4000                             # samples over one period
ts = np.linspace(0, T, M, endpoint=False)
fs = target(ts)
a0 = 2 * np.mean(fs)                 # a0/2 is the mean value of f
a_n = np.zeros(N + 1)
b_n = np.zeros(N + 1)
for n in range(1, N + 1):
    a_n[n] = 2 * np.mean(fs * np.cos(n * w0 * ts))
    b_n[n] = 2 * np.mean(fs * np.sin(n * w0 * ts))

# Partial sum using the first N harmonics
partial = np.full_like(t, a0 / 2)
for n in range(1, N + 1):
    partial += a_n[n] * np.cos(n * w0 * t) + b_n[n] * np.sin(n * w0 * t)

# Harmonic amplitudes C_n = sqrt(a_n^2 + b_n^2)
C = np.sqrt(a_n[1:] ** 2 + b_n[1:] ** 2)
n_axis = np.arange(1, N + 1)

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

c1, c2 = st.columns(2)
c1.metric("Mean value a0/2", f"{a0 / 2:.3f}")
c2.metric("Largest harmonic", f"n = {int(n_axis[np.argmax(C)])}")

st.caption("Square and triangle waves contain only odd harmonics. Their "
           "amplitudes fall off quickly, so a few terms already look close.")
