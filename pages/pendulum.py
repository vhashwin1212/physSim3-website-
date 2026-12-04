import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Pendulum simulator", layout="wide")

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
C_USER = "#111827"
C_GREEN = "#16A34A"
C_ORANGE = "#EA580C"
C_CRIT = "#DC2626"
C_VDW = "#2563EB"
C_IDEAL = "#64748B"

DT = 0.001      # RK4 time step (s)
G_EARTH = 9.81  # m/s²

LEVELS = {
    "Essential": ("🔴", "#DC2626"),
    "Important": ("🟠", "#EA580C"),
    "Core": ("🔵", "#2563EB"),
    "Supporting": ("🟢", "#16A34A"),
    "Advanced": ("🟣", "#7C3AED"),
    "Optional": ("⚪", "#64748B"),
    "Input": ("🟡", "#CA8A04"),
}

HELP_L = ("String length L. A longer string gives a longer period: T₀ = 2π√(L/g). "
          "Units: metres.")
HELP_G = ("Gravity as a multiple of Earth's g = 9.81 m/s². Moon ≈ 0.17, Mars ≈ 0.38, "
          "Jupiter ≈ 2.53. A larger g gives a shorter period.")
HELP_TH = ("Starting angle from the vertical, in degrees. Small angles (below about 15°) give "
           "the simple period formula. Larger angles give a longer period.")
HELP_B = ("Damping coefficient b (1/s) in θ'' = −(g/L) sin θ − b θ'. Larger b makes the "
          "swings die out faster. The amplitude halves every 2 ln2 / b seconds.")
HELP_TEND = ("How long to simulate, in seconds. Make it at least two periods so the period "
             "can be measured.")

PAGE_CSS = """
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.res-card {background:#F8FAFC; border-radius:12px; padding:14px 16px;
           box-shadow:0 1px 6px rgba(15,23,42,0.06); border:1px solid #E2E8F0;
           overflow-x:auto;}
.res-table {width:100%; border-collapse:collapse; font-size:1.05rem;}
.res-table th {background:#1E293B; color:white; text-align:left; padding:10px 12px;
               font-size:1rem; white-space:nowrap;}
.res-table th.num {text-align:right;}
.res-table td {padding:9px 12px; border-bottom:1px solid #E2E8F0; color:#1E293B;}
.res-table td.num {text-align:right; font-variant-numeric:tabular-nums; font-weight:600;}
.res-table tr.key td {background:#EFF6FF; font-weight:700; color:#1E40AF;}
.sec-head {background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px;
           padding:6px 10px; margin-top:8px; margin-bottom:2px;
           box-shadow:0 1px 3px rgba(15,23,42,0.05);}
.sec-title {font-weight:700; font-size:1.0rem; color:#1E293B;}
.sec-brief {font-size:0.9rem; color:#475569; margin-top:2px; line-height:1.35;}
.sec-tag {display:inline-block; color:white; padding:1px 8px; border-radius:999px;
          font-size:0.72rem; font-weight:700; margin-left:6px; vertical-align:middle;}
div[data-testid="stExpander"] {margin-top:-4px;}
@media (max-width: 640px) {
  .res-table {font-size:0.92rem;}
  .res-table th, .res-table td {padding:7px 8px;}
  .sec-title {font-size:0.95rem;}
  .sec-brief {font-size:0.85rem;}
}
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------
# Helpers (same look as the van der Waals page)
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


@st.cache_data(show_spinner=False)
def simulate(L, g, th0, damping, t_end):
    """Pendulum θ'' = −(g/L) sin θ − b θ', solved with RK4 at a fixed step."""
    n = int(round(t_end / DT))
    t = np.linspace(0.0, t_end, n + 1)
    theta = np.zeros(n + 1)
    omega = np.zeros(n + 1)
    theta[0] = th0

    def acc(th, om):
        return -(g / L) * np.sin(th) - damping * om

    for i in range(n):
        th, om = theta[i], omega[i]
        k1t = om
        k1w = acc(th, om)
        k2t = om + 0.5 * DT * k1w
        k2w = acc(th + 0.5 * DT * k1t, om + 0.5 * DT * k1w)
        k3t = om + 0.5 * DT * k2w
        k3w = acc(th + 0.5 * DT * k2t, om + 0.5 * DT * k2w)
        k4t = om + DT * k3w
        k4w = acc(th + DT * k3t, om + DT * k3w)
        theta[i + 1] = th + DT / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
        omega[i + 1] = om + DT / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
    return t, theta, omega


def draw_pendulum(ax, th, om, label, L, v_max):
    """Draw pivot, string, bob, angle arc and velocity arrow.
    th = 0 means hanging straight down."""
    bob = (L * np.sin(th), -L * np.cos(th))
    ax.plot([0, 0], [0, -L * 1.15], color="lightgray", lw=1.2, ls="--")
    ax.plot([0, bob[0]], [0, bob[1]], color="black", lw=3)
    ax.plot(0, 0, "ko", ms=8)
    r = 0.1 * max(L, 0.5)
    ax.add_patch(plt.Circle(bob, r, color="tab:blue", zorder=3))

    arc_t = np.linspace(0, th, 40)
    arc_r = 0.3 * L
    ax.plot(arc_r * np.sin(arc_t), -arc_r * np.cos(arc_t), color="tab:red", lw=1.5)
    ax.text(arc_r * np.sin(th / 2) * 1.6, -arc_r * np.cos(th / 2) * 1.6,
            f"{np.degrees(th):.1f}°", color="tab:red", fontsize=13,
            ha="center", va="center")

    v_t = L * om
    length = 0.6 * L * (v_t / v_max)
    dx, dy = np.cos(th), np.sin(th)
    if abs(length) > 1e-6:
        tip = (bob[0] + length * dx, bob[1] + length * dy)
        ax.annotate("", xy=tip, xytext=bob,
                    arrowprops=dict(arrowstyle="-|>", color="tab:green", lw=3))
        ax.text(tip[0] + 0.05 * L, tip[1] + 0.05 * L,
                f"v = {v_t:+.2f} m/s", color="tab:green",
                fontsize=13, ha="left", va="bottom")
    else:
        ax.text(bob[0] + 0.1 * L, bob[1] + 0.1 * L, "v = 0 m/s",
                color="tab:green", fontsize=13, ha="left", va="bottom")

    lim = 1.7 * L
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-1.5 * L, 0.5 * L)
    ax.set_aspect("equal")
    ax.set_title(label, fontsize=14, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


# ----------------------------------------------------------------
# Page header
# ----------------------------------------------------------------
st.title("Simple pendulum")
st.caption("Units: length L in m · gravity g in m/s² · angle in degrees · time in s · "
           "energy per kg in J/kg.")
st.markdown(
    "**How to use this page:** set the pendulum and the starting conditions in the first boxes, "
    "then read the **Result status** and **Summary** sections. Each section below has a short "
    "brief and opens when you click it. Colours: 🟡 Input · 🔴 Essential · 🟠 Important · "
    "🔵 Core · 🟢 Supporting · 🟣 Advanced · ⚪ Optional.")

# ----------------------------------------------------------------
# INPUT SECTIONS (open by default)
# ----------------------------------------------------------------
with section("Pendulum properties", "Input",
             "Set the string length and the local gravity, as a multiple of Earth's g.",
             expanded=True):
    p1, p2 = st.columns(2)
    with p1:
        L = synced_input("Length L (m)", "pen_L", 0.1, 5.0, 1.0, 0.05, "%.2f", HELP_L)
    with p2:
        g_mult = synced_input("Gravity (multiple of Earth g)", "pen_g", 0.1, 3.0, 1.0, 0.01,
                              "%.2f", HELP_G)

with section("Starting conditions and damping", "Input",
             "Choose how far the bob is pulled back at the start, and how much friction "
             "or air resistance slows it.", expanded=True):
    d1, d2 = st.columns(2)
    with d1:
        theta0 = synced_input("Starting angle (degrees)", "pen_th", 1.0, 90.0, 20.0, 1.0,
                              "%.1f", HELP_TH)
    with d2:
        damping = synced_input("Damping b (1/s)", "pen_b", 0.0, 1.0, 0.0, 0.01, "%.2f", HELP_B)

with section("Simulation time", "Input",
             "How long the simulation runs. Use at least two periods to measure the period.",
             expanded=True):
    t_end = synced_input("Time to simulate (s)", "pen_tend", 5.0, 60.0, 20.0, 1.0, "%.1f",
                         HELP_TEND)

with section("Plot settings", "Input",
             "Choose which plots and tables are drawn, then press Apply plot settings.",
             expanded=True):
    with st.form("plots_form"):
        c_a, c_b, c_c, c_d = st.columns(4)
        show_moments = c_a.checkbox("Four-moment diagrams", value=True, key="pl_moments",
                                    help="Pendulum drawn at t = 0, T/4, T/2 and 3T/4.")
        show_table = c_b.checkbox("Moments table", value=True, key="pl_table",
                                  help="The angle, time and speed at each of the four moments.")
        show_energy = c_c.checkbox("Angle and energy plots", value=True, key="pl_energy",
                                   help="Angle and energy against time.")
        show_curve = c_d.checkbox("Period against amplitude", value=True, key="pl_curve",
                                  help="How the period grows with the starting angle.")
        st.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

# ----------------------------------------------------------------
# Validation of impossible inputs
# ----------------------------------------------------------------
errors = []
if L <= 0:
    errors.append("Length L must be above 0 m. Enter L = 1 m, for example.")
if g_mult <= 0:
    errors.append("Gravity must be above 0. Enter a multiple of Earth's g, for example 1.0.")
if theta0 <= 0:
    errors.append("Starting angle must be above 0°. Enter an angle between 1° and 90°.")
if errors:
    for msg_ in errors:
        st.error(msg_)
    st.stop()

g = g_mult * G_EARTH
th0 = np.radians(theta0)

t, theta, omega = simulate(L, g, th0, damping, t_end)
n = len(t) - 1
v = L * omega
h = L * (1 - np.cos(theta))
E_kin = 0.5 * v**2
E_pot = g * h
E_tot = E_kin + E_pot

crossings = np.where((theta[:-1] < 0) & (theta[1:] >= 0))[0]
period = float(np.mean(np.diff(t[crossings]))) if len(crossings) >= 2 else None
T_small = 2 * np.pi * np.sqrt(L / g)
T_used = period if period is not None else T_small
v_max = float(np.max(np.abs(v))) if np.max(np.abs(v)) > 0 else 1.0

b_crit = 2 * np.sqrt(g / L)                      # critical damping (linearised)
if damping == 0:
    regime = "Undamped (energy conserved)"
elif damping < b_crit:
    regime = "Underdamped (swings decay)"
else:
    regime = "Overdamped or critically damped (no swing)"
half_life = (2 * np.log(2) / damping) if damping > 0 else float("inf")
series_pct = (th0**2 / 16 + 11 * th0**4 / 3072) * 100     # T ≈ T₀(1 + θ²/16 + …)
energy_change_pct = 100 * (E_tot[-1] - E_tot[0]) / E_tot[0]
drift_pct = 100 * (E_tot.max() - E_tot.min()) / E_tot[0]


def state_at(time_s):
    idx = int(np.clip(round(time_s / DT), 0, n))
    return theta[idx], omega[idx]


# Feasibility warnings for impossible or unreliable cases
feas = []
if theta0 > 15:
    if period is not None:
        pct = 100 * (period / T_small - 1)
        feas.append(f"The starting angle {theta0:.0f}° is above 15°, so the small-angle formula "
                    f"is less accurate. The measured period is {pct:.1f}% longer than "
                    f"T₀ = {T_small:.3f} s.")
    else:
        feas.append(f"The starting angle {theta0:.0f}° is above 15°, so the period is longer "
                    f"than the small-angle value by about {series_pct:.1f}%.")
if period is None:
    feas.append("Fewer than two full swings were found in the simulated time. Increase the time "
                "to simulate, or reduce the damping.")
if t_end < 2 * T_small:
    feas.append(f"The simulated time ({t_end:.1f} s) is less than two small-angle periods "
                f"({2 * T_small:.2f} s). Increase the time to simulate.")
if damping >= b_crit:
    feas.append(f"The damping b = {damping:.2f} 1/s is at or above the critical value "
                f"{b_crit:.2f} 1/s. The bob creeps back to the bottom without swinging.")
if damping == 0 and drift_pct > 1.0:
    feas.append(f"Energy changed by {drift_pct:.2f}% in an undamped run, which is more than "
                f"expected. Reduce the time step or the starting angle.")

# ----------------------------------------------------------------
# RESULT SECTIONS
# ----------------------------------------------------------------
with section("Result status", "Essential",
             "Says whether the pendulum swings, how its measured period compares with the "
             "small-angle value, and whether the damping is light or heavy.", expanded=False):
    if period is None:
        st.warning("**No complete swing was found** in the simulated time.")
    else:
        st.success(f"**Oscillating.** Measured period T = {period:.3f} s. "
                   f"Damping regime: {regime}.")
    for msg_ in feas:
        st.warning("⚠️ " + msg_)

with section("Summary values", "Essential",
             "The measured and small-angle periods, and the key damping and energy numbers "
             "at a glance.", expanded=False):
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Measured period T (s)", fmt(period, 3) if period is not None else "—",
              help="Average time between upward crossings of the vertical.")
    k2.metric("Small-angle period T₀ (s)", fmt(T_small, 3),
              help="T₀ = 2π√(L/g). Exact only for small angles.")
    k3.metric("Period ratio T / T₀", fmt(period / T_small, 4) if period is not None else "—",
              help="Above 1 means the bob swings slower than the small-angle formula predicts.")
    k4.metric("Damping regime", regime.split(" (")[0], help="Compared with b = 2√(g/L).")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Critical damping 2√(g/L) (1/s)", fmt(b_crit, 3),
              help="Damping at which the bob returns without swinging.")
    j2.metric("Amplitude half-life (s)",
              fmt(half_life, 2) if np.isfinite(half_life) else "no decay",
              help="Time for the swing amplitude to halve when damping is on.")
    j3.metric("Energy change over run (%)", fmt(energy_change_pct, 3),
              help="Negative means energy was lost to damping.")
    j4.metric("Energy drift, undamped (%)", fmt(drift_pct, 3) if damping == 0 else "not used",
              help="Spread of the total energy over the run, for a check of the solver.")

# ----------------------------------------------------------------
# ANALYSIS SECTIONS
# ----------------------------------------------------------------
st.divider()
st.markdown("## Analysis sections")
st.caption("Each section has a brief above it and opens separately.")

# ---- 1 ------------------------------------------------------------
with section("1. Pendulum at four moments", "Essential",
             "The bob drawn at t = 0, T/4, T/2 and 3T/4, with the angle and the velocity arrow "
             "at each moment.", expanded=False):
    st.markdown(
        "The four diagrams show one full cycle. The red arc is the angle from the vertical, and "
        "the green arrow is the bob's velocity, tangent to the path. Its length is proportional "
        "to speed, so it is zero at the ends of the swing and largest at the bottom.")
    if show_moments:
        moments = [
            (0.0, "t = 0"),
            (T_used / 4, "t = T/4"),
            (T_used / 2, "t = T/2"),
            (3 * T_used / 4, "t = 3T/4"),
        ]
        with st.container(border=True):
            fig_d, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=120)
            for ax, (tm, lab) in zip(axes.flatten(), moments):
                th_m, om_m = state_at(tm)
                draw_pendulum(ax, th_m, om_m, f"{lab} = {tm:.2f} s", L, v_max)
            fig_d.tight_layout()
            show(fig_d)
        if period is None:
            st.caption("Not enough swings were found in the simulated time, so the small-angle "
                       "period is used for T. Increase the time to simulate.")
        else:
            st.caption(f"T is the measured period, {period:.3f} s. The green arrow is the bob's "
                       "velocity, tangent to the path, and its length is proportional to speed.")
    else:
        off_msg("Four-moment diagrams")

# ---- 2 ------------------------------------------------------------
with section("2. Moments table", "Supporting",
             "The time, angle and speed at each of the four moments shown in Section 1.",
             expanded=False):
    st.markdown(
        "The table lists the numbers behind the diagrams. At t = 0 the bob is at its highest "
        "point, so the speed is zero. At T/4 it passes the vertical, where the speed is largest.")
    if show_table:
        moments = [
            (0.0, "t = 0"),
            (T_used / 4, "t = T/4"),
            (T_used / 2, "t = T/2"),
            (3 * T_used / 4, "t = 3T/4"),
        ]
        rows = []
        for tm, lab in moments:
            th_m, om_m = state_at(tm)
            rows.append((lab, [f"{tm:.3f}", f"{float(np.degrees(th_m)):.2f}",
                               f"{float(L * om_m):.3f}"], False))
        st.markdown(results_table(["Moment", "Time (s)", "Angle (deg)", "Speed (m/s)"], rows),
                    unsafe_allow_html=True)
    else:
        off_msg("Moments table")

# ---- 3 ------------------------------------------------------------
with section("3. Angle and energy over time", "Important",
             "The swing angle and the kinetic, potential and total energy per kg against time.",
             expanded=False):
    st.markdown(
        "The angle oscillates about the vertical. Kinetic energy is largest at the bottom, and "
        "potential energy is largest at the ends of the swing. Without damping their sum, the "
        "total energy, stays flat. With damping it falls steadily.")
    if show_energy:
        with st.container(border=True):
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), dpi=120, sharex=True)
            ax1.plot(t, np.degrees(theta), color="tab:blue", lw=2.0)
            ax1.axhline(0, color="gray", lw=0.8)
            style_ax(ax1, "Time t (s)", "Angle θ (degrees)", "Swing angle against time")
            ax2.plot(t, E_kin, label="Kinetic energy per kg", color="tab:red", lw=2.0)
            ax2.plot(t, E_pot, label="Potential energy per kg", color="tab:green", lw=2.0)
            ax2.plot(t, E_tot, label="Total energy per kg", color="black", lw=2.2)
            style_ax(ax2, "Time t (s)", "Energy per kg (J/kg)", "Energy against time")
            ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        c1, c2 = st.columns(2)
        c1.metric("Measured period (s)", fmt(period, 3) if period is not None
                  else "not enough swings")
        c2.metric("Small-angle period (s)", fmt(T_small, 3))
        st.caption("With damping = 0 the total energy stays flat. Large starting angles make the "
                   "period longer than the small-angle value.")
    else:
        off_msg("Angle and energy plots")

# ---- 4 ------------------------------------------------------------
with section("4. Period against amplitude", "Advanced",
             "How the period grows as the starting angle increases, with the current angle "
             "marked on the curve.", expanded=False):
    st.markdown(
        "The small-angle formula T₀ = 2π√(L/g) assumes that sin θ ≈ θ. For larger angles the "
        "period grows. A series for the exact period is T ≈ T₀(1 + θ₀²/16 + 11θ₀⁴/3072), with θ₀ "
        "in radians.")
    st.latex(r"T \approx T_0\left(1+\frac{\theta_0^2}{16}+\frac{11\,\theta_0^4}{3072}+\cdots\right)")
    if show_curve:
        th_grid = np.radians(np.linspace(1.0, 90.0, 300))
        T_grid = T_small * (1 + th_grid**2 / 16 + 11 * th_grid**4 / 3072)
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
            ax.plot(np.degrees(th_grid), T_grid, color=C_VDW, lw=2.6,
                    label="Period from the series")
            ax.axhline(T_small, color=C_IDEAL, ls="--", lw=1.6,
                       label=f"Small-angle period T₀ = {T_small:.3f} s")
            ax.plot(theta0, T_small * (1 + th0**2 / 16 + 11 * th0**4 / 3072), "o",
                    color=C_CRIT, ms=11, zorder=5, label=f"Current angle {theta0:.1f}°")
            style_ax(ax, "Starting angle θ₀ (degrees)", "Period T (s)",
                     "Period against starting angle")
            ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
            fig.tight_layout()
            show(fig)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Small-angle period T₀ (s)", [f"{T_small:.4f}"], True),
            ("Series correction at this angle (%)", [f"{series_pct:.2f}"], True),
            ("Measured period from the simulation (s)",
             [fmt(period, 4) if period is not None else "—"], False),
        ]), unsafe_allow_html=True)
    else:
        off_msg("Period against amplitude")

# ----------------------------------------------------------------
# Equations, collapsed by default
# ----------------------------------------------------------------
st.divider()
with section("Full equation list", "Optional",
             "Every equation used on this page, with the symbols and units.", expanded=False):
    st.markdown("**1. Equation of motion with damping**")
    st.latex(r"\ddot\theta = -\frac{g}{L}\sin\theta - b\,\dot\theta")
    st.markdown("**2. Small-angle approximation**")
    st.latex(r"\sin\theta \approx \theta \;\Rightarrow\; \ddot\theta = -\frac{g}{L}\,\theta")
    st.markdown("**3. Small-angle period**")
    st.latex(r"T_0 = 2\pi\sqrt{\frac{L}{g}}")
    st.latex(rf"T_0 = 2\pi\sqrt{{\frac{{{L:.2f}}}{{{g:.2f}}}}} = {T_small:.3f}\ \mathrm{{s}}")
    st.markdown("**4. Speed and height**")
    st.latex(r"v = L\,\dot\theta, \qquad h = L(1-\cos\theta)")
    st.markdown("**5. Energy per kg**")
    st.latex(r"E_k = \tfrac{1}{2}v^2, \qquad E_p = g\,h, \qquad E_{\text{total}} = E_k + E_p")
    st.markdown("**6. Critical damping and amplitude decay**")
    st.latex(r"b_{crit} = 2\sqrt{\frac{g}{L}}, \qquad A(t) = A_0\,e^{-bt/2}")
    st.markdown("**7. Numerical method**")
    st.markdown(
        "The equation of motion is solved with the fourth-order Runge–Kutta (RK4) method, "
        f"with a fixed time step Δt = {DT} s.")
    st.markdown("**8. Symbols and units**")
    st.markdown(
        "| Symbol | Meaning | Unit |\n"
        "|---|---|---|\n"
        "| $L$ | string length | m |\n"
        "| $g$ | gravitational acceleration | m/s² |\n"
        "| $\\theta$ | angle from the vertical | rad (or degrees on the page) |\n"
        "| $b$ | damping coefficient | 1/s |\n"
        "| $T_0$ | small-angle period | s |\n"
        "| $v$, $h$ | speed and height of the bob | m/s, m |\n"
        "| $E_k$, $E_p$ | kinetic and potential energy per kg | J/kg |\n")
