import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from lib.ui import (add_download, apply_css, check_mark, fmt, get_palette, off_msg, page_header, read_param, render_footer, results_table, section,
                    share_link_bar, show, style_ax, style_legend, synced_input, theme_toggle, trap)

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

C_USER = "#E6EDF3"
C_GREEN = "#16A34A"
C_ORANGE = "#EA580C"
C_CRIT = "#DC2626"
C_VDW = "#2563EB"
C_IDEAL = "#64748B"

PENDULUM_PRESETS = {
    "Custom (use sliders below)": None,
    "Small-angle limit (θ₀ = 5°, b = 0)": dict(L=1.0, g=1.0, th=5.0, b=0.0, tend=20.0),
    "Large-angle nonlinearity (θ₀ = 80°, b = 0)": dict(L=1.0, g=1.0, th=80.0, b=0.0, tend=20.0),
    "Critical damping (b = 2√(g/L))": dict(L=1.0, g=1.0, th=30.0, b=1.0, tend=10.0),
    "Moon gravity (0.17 × g_Earth)": dict(L=1.0, g=0.17, th=20.0, b=0.0, tend=30.0),
    "Energy loss vs damping (b = 0.35)": dict(L=1.0, g=1.0, th=45.0, b=0.35, tend=20.0),
}

def _apply_pen_preset():
    pr = PENDULUM_PRESETS.get(st.session_state["pen_preset"])
    if pr is None:
        return
    for k_ui, k_pr in [("pen_L", "L"), ("pen_g", "g"), ("pen_th", "th"), ("pen_b", "b"), ("pen_tend", "tend")]:
        st.session_state[f"{k_ui}_num"] = float(pr[k_pr])
        st.session_state[f"{k_ui}_sl"] = float(pr[k_pr])

DT = 0.001      # RK4 time step (s)
G_EARTH = 9.81  # m/s²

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

top_l, top_r = st.columns([4.2, 1.1])
with top_r:
    theme_toggle(key='pen_theme_toggle')
p = get_palette()
C_USER = p["text"]
apply_css()
C_HEAD = p['text']
C_PANEL = p['surface']
plt.rcParams.update({'figure.facecolor': p['bg'], 'axes.facecolor': p['surface'], 'text.color': p['text'], 'axes.labelcolor': p['muted'], 'xtick.color': p['muted'], 'ytick.color': p['muted']})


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
    ax.plot([0, 0], [0, -L * 1.15], color=p["border"], lw=1.2, ls="--")
    ax.plot([0, bob[0]], [0, bob[1]], color=p["text"], lw=3)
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
with top_l:
    page_header("Simple Pendulum & Damped Oscillations", "Simulate large-angle pendulum swings, damping, energy exchange, and period dependence.", topic="Mechanics", difficulty="Beginner")
st.caption("Units: length L in m · gravity g in m/s² · angle in degrees · time in s · "
           "energy per kg in J/kg.")


# ----------------------------------------------------------------
# INPUT SECTIONS (open by default)
# ----------------------------------------------------------------
st.selectbox("Experiment preset", list(PENDULUM_PRESETS.keys()), key="pen_preset", on_change=_apply_pen_preset, help="Load a classic pendulum experiment or choose Custom.")
# Read initial defaults from URL query parameters (short, stable keys; invalid values fall back cleanly)
_def_L = read_param("L", 1.0, float, 0.1, 5.0)
_def_g = read_param("g", 1.0, float, 0.1, 3.0)
_def_th = read_param("th", 20.0, float, 1.0, 90.0)
_def_b = read_param("b", 0.0, float, 0.0, 1.0)
_def_t = read_param("t", 20.0, float, 5.0, 60.0)
_def_pm = read_param("pm", True, bool)
_def_pt = read_param("pt", True, bool)
_def_pe = read_param("pe", True, bool)
_def_pc = read_param("pc", True, bool)

with section("Pendulum properties", "Input",
             "Set the string length and the local gravity, as a multiple of Earth's g.",
             expanded=True):
    p1, p2 = st.columns(2)
    with p1:
        L = synced_input("Length L (m)", "pen_L", 0.1, 5.0, _def_L, 0.05, "%.2f", HELP_L)
    with p2:
        g_mult = synced_input("Gravity (multiple of Earth g)", "pen_g", 0.1, 3.0, _def_g, 0.01,
                              "%.2f", HELP_G)

with section("Starting conditions and damping", "Input",
             "Choose how far the bob is pulled back at the start, and how much friction "
             "or air resistance slows it.", expanded=True):
    d1, d2 = st.columns(2)
    with d1:
        theta0 = synced_input("Starting angle (degrees)", "pen_th", 1.0, 90.0, _def_th, 1.0,
                              "%.1f", HELP_TH)
    with d2:
        damping = synced_input("Damping b (1/s)", "pen_b", 0.0, 1.0, _def_b, 0.01, "%.2f", HELP_B)
        st.latex(r"\ddot{\theta} = -\frac{g}{L}\sin\theta - b\dot{\theta}, \qquad b_{\text{crit}} = 2\sqrt{\frac{g}{L}}")

with section("Simulation time", "Input",
             "How long the simulation runs. Use at least two periods to measure the period.",
             expanded=True):
    t_end = synced_input("Time to simulate (s)", "pen_tend", 5.0, 60.0, _def_t, 1.0, "%.1f",
                         HELP_TEND)

with section("Plot settings", "Input",
             "Choose which plots and tables are drawn (updates immediately).",
             expanded=True):
    c_a, c_b, c_c, c_d = st.columns(4)
    show_moments = c_a.checkbox("Four-moment diagrams", value=_def_pm, key="pl_moments",
                                help="Pendulum drawn at t = 0, T/4, T/2 and 3T/4.")
    show_table = c_b.checkbox("Moments table", value=_def_pt, key="pl_table",
                              help="The angle, time and tangential velocity at each of the four moments.")
    show_energy = c_c.checkbox("Angle and energy plots", value=_def_pe, key="pl_energy",
                               help="Angle and energy against time.")
    show_curve = c_d.checkbox("Period against amplitude", value=_def_pc, key="pl_curve",
                              help="How the period grows with the starting angle.")

# Sync inputs back to URL query parameters (inputs only, never results)
share_link_bar(
    {"L": L, "g": g_mult, "th": theta0, "b": damping, "t": t_end,
     "pm": show_moments, "pt": show_table, "pe": show_energy, "pc": show_curve},
    label="Share this pendulum scenario",
    key="pen_share",
)

# Initial state preview (t = 0) beside inputs
if L > 0 and g_mult > 0 and theta0 > 0:
    with section("Initial pendulum state (t = 0)", "Essential",
                 "Live diagram of the starting configuration: length L, release angle θ₀, gravity, and damping.",
                 expanded=True):
        pc_l, pc_r = st.columns([1.2, 1])
        with pc_l:
            with st.container(border=True):
                fig_p0, ax_p0 = plt.subplots(figsize=(5.5, 4.4), dpi=120)
                draw_pendulum(ax_p0, np.radians(theta0), 0.0, f"Initial state (t = 0, θ₀ = {theta0:.1f}°)", L, 1.0)
                fig_p0.tight_layout()
                add_download(fig=fig_p0, name="pendulum_initial_state", key_prefix="pen_init_fig")
                show(fig_p0)
        with pc_r:
            st.markdown(
                results_table(
                    ["Input parameter", "Value"],
                    [
                        ("String length L", [f"{L:.2f} m"], True),
                        ("Release angle θ₀", [f"{theta0:.1f}°"], True),
                        ("Gravity", [f"{g_mult:.2f} × g_Earth ({g_mult * G_EARTH:.2f} m/s²)"], False),
                        ("Damping b", [f"{damping:.2f} 1/s"], False),
                        ("Duration", [f"{t_end:.1f} s"], False),
                    ],
                ),
                unsafe_allow_html=True,
            )
            add_download(
                df=pd.DataFrame([
                    {"Parameter": "String length L", "Value": f"{L:.2f}", "Unit": "m"},
                    {"Parameter": "Release angle theta0", "Value": f"{theta0:.1f}", "Unit": "deg"},
                    {"Parameter": "Gravity multiple", "Value": f"{g_mult:.2f}", "Unit": "g_Earth"},
                    {"Parameter": "Gravity g", "Value": f"{g_mult * G_EARTH:.2f}", "Unit": "m/s^2"},
                    {"Parameter": "Damping b", "Value": f"{damping:.2f}", "Unit": "1/s"},
                    {"Parameter": "Duration", "Value": f"{t_end:.1f}", "Unit": "s"},
                ]),
                name="pendulum_initial_parameters",
                key_prefix="pen_init_tbl",
            )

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
             "at a glance.", expanded=True):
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
# Conservation / accuracy checks (independent of the sections above)
# ----------------------------------------------------------------
E_end = float(E_tot[-1])
E_diss = trap(damping * v**2, t) if damping > 0 else 0.0      # energy removed by damping
diss_err_pct = (100 * abs((E_tot[0] - E_end) - E_diss) / E_tot[0]) if damping > 0 else None
T_series = T_small * (1 + th0**2 / 16 + 11 * th0**4 / 3072)
period_err_pct = (100 * abs(period - T_series) / T_series) if period is not None else None

with section("Conservation and accuracy checks", "Core",
             "Independent checks of the solver. With damping off, total energy must stay "
             "flat; with damping on, the lost energy must equal the work done by friction; "
             "and the measured period must match the analytic series value.", expanded=False):
    rows_chk = [
        ("Energy conservation, undamped run (drift of E_total)",
         ["0.000 %", f"{drift_pct:.4f} %" if damping == 0 else "not used",
          f"{drift_pct:.4f} %" if damping == 0 else "—",
          check_mark(drift_pct < 0.5) if damping == 0 else "n/a"],
         True),
    ]
    if damping > 0:
        rows_chk.append(
            ("Damping work–energy balance: E lost vs ∫b·v² dt",
             ["E₀ − E_end", fmt(E_tot[0] - E_end, 3) + " J/kg",
              f"{diss_err_pct:.4f} % of E₀",
              check_mark(diss_err_pct < 1.0)],
             False))
    rows_chk.append(
        ("Measured period vs analytic series T₀(1 + θ₀²/16 + 11θ₀⁴/3072)",
         [fmt(T_series, 4) + " s",
          fmt(period, 4) + " s" if period is not None else "—",
          f"{period_err_pct:.3f} %" if period_err_pct is not None else "—",
          check_mark(period_err_pct is not None and period_err_pct < 1.0)],
         False))
    st.markdown(results_table(["Check", "Expected", "Measured", "Error", "Verdict"],
                              rows_chk), unsafe_allow_html=True)
    _chk_csv = pd.DataFrame([
        {
            "Check": lbl,
            "Expected": vals[0],
            "Measured": vals[1],
            "Error": vals[2],
            "Verdict": ("PASS" if "PASS" in vals[3] else ("REVIEW" if "REVIEW" in vals[3] else vals[3])),
        }
        for lbl, vals, _ in rows_chk
    ])
    add_download(df=_chk_csv, name="pendulum_conservation_checks", key_prefix="pen_chk_tbl")
    if damping == 0:
        st.caption("With b = 0 no energy should be removed, so the first row is the "
                   "solver check: the RK4 run must keep the total energy flat to within "
                   "its truncation error.")
    else:
        st.caption(f"The damping removes energy at the rate b·v² per kg. The run lost "
                   f"{E_tot[0] - E_end:.3f} J/kg and the integral accounts for all but "
                   f"{diss_err_pct:.4f} % of the initial energy.")
    if period_err_pct is not None:
        st.caption("The series is truncated, so it is itself slightly below the exact "
                   "period at large angles; agreement within 1 % confirms the integration.")

# ----------------------------------------------------------------
# ANALYSIS SECTIONS
# ----------------------------------------------------------------
st.divider()

_tab_0, _tab_1, _tab_2, _tab_3, _tab_4 = st.tabs(['🔴 Four-Moment Snapshots', '🟠 Angle & Energy', '🟣 Period vs Amplitude', '🔵 Conservation Checks', '⚪ Derivations & Equations'])

with _tab_0:
    with section("1. Pendulum at four moments", "Essential",
                 "The bob drawn at t = 0, T/4, T/2 and 3T/4, with the angle and the velocity arrow "
                 "at each moment.", expanded=True):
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
                add_download(fig=fig_d, name="pendulum_four_moments", key_prefix="pen_moments_fig")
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
            st.markdown(results_table(["Moment", "Time (s)", "Angle (deg)", "Tangential velocity (m/s)"], rows),
                        unsafe_allow_html=True)
            _mom_csv = pd.DataFrame([
                {"Moment": lab, "Time (s)": vals[0], "Angle (deg)": vals[1], "Tangential velocity (m/s)": vals[2]}
                for lab, vals, _ in rows
            ])
            add_download(df=_mom_csv, name="pendulum_moments_table", key_prefix="pen_moments_tbl")
        else:
            off_msg("Moments table")

    # ---- 3 ------------------------------------------------------------

with _tab_1:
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
                ax2.plot(t, E_tot, label="Total energy per kg", color=p["text"], lw=2.2)
                style_ax(ax2, "Time t (s)", "Energy per kg (J/kg)", "Energy against time")
                style_legend(ax2)
                fig.tight_layout()
                add_download(fig=fig, name="pendulum_angle_vs_time", key_prefix="pen_energy_fig")
                show(fig)
            c1, c2 = st.columns(2)
            c1.metric("Measured period (s)", fmt(period, 3) if period is not None
                      else "not enough swings")
            c2.metric("Small-angle period (s)", fmt(T_small, 3))
            st.caption("With damping = 0 the total energy stays flat. Large starting angles make the "
                       "period longer than the small-angle value.")
            with st.container(border=True):
                fig_ph, ax_ph = plt.subplots(figsize=(8.2, 4.2), dpi=120)
                sc_ph = ax_ph.scatter(np.degrees(theta), omega, c=t, cmap="plasma", s=8, alpha=0.85)
                ax_ph.plot(np.degrees(theta[0]), omega[0], "o", color="#10B981", ms=8, label="Start (t = 0)")
                ax_ph.plot(np.degrees(theta[-1]), omega[-1], "s", color="#F59E0B", ms=7, label="End")
                cbar_ph = fig_ph.colorbar(sc_ph, ax=ax_ph)
                cbar_ph.set_label("Time t (s)", color=p["muted"], fontsize=9)
                cbar_ph.ax.tick_params(colors=p["muted"], labelsize=8)
                style_ax(ax_ph, "Angle θ (degrees)", "Angular velocity θ̇ (rad/s)", "Phase-space portrait (θ̇ vs θ)")
                style_legend(ax_ph, loc="upper right")
                fig_ph.tight_layout()
                show(fig_ph, download_name="pendulum_phase_space")
            st.markdown("**Live animation**")
            if "pen_anim_idx" not in st.session_state:
                st.session_state["pen_anim_idx"] = 0
            pa_l, pa_r = st.columns([1.2, 3.8], vertical_alignment="center")
            with pa_l:
                play_pen = st.button("▶ Play / Replay", key="pen_play_btn", use_container_width=True)
            with pa_r:
                st.caption("Steps through the simulated swing showing real-time damping decay.")
            anim_slot = st.empty()
            if play_pen:
                import time as _time
                step_p = max(1, len(t) // 36)
                for _i in range(0, len(t), step_p):
                    fig_a, ax_a = plt.subplots(figsize=(4.4, 3.6), dpi=85)
                    bx = L * np.sin(theta[_i])
                    by = -L * np.cos(theta[_i])
                    ax_a.plot([0, bx], [0, by], color=p["primary"], lw=2.4)
                    ax_a.scatter([0], [0], color=p["muted"], s=35, zorder=4)
                    ax_a.scatter([bx], [by], color="#F59E0B", s=160, zorder=5)
                    ax_a.set_xlim(-1.2 * L, 1.2 * L)
                    ax_a.set_ylim(-1.25 * L, 0.25 * L)
                    ax_a.set_aspect("equal", adjustable="box")
                    style_ax(ax_a, "x (m)", "y (m)", f"t = {t[_i]:.2f} s  |  θ = {np.degrees(theta[_i]):.1f}°")
                    fig_a.tight_layout()
                    with anim_slot.container():
                        st.pyplot(fig_a, use_container_width=False)
                    plt.close(fig_a)
                    _time.sleep(0.03)
        else:
            off_msg("Angle and energy plots")

    # ---- 4 ------------------------------------------------------------

with _tab_2:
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
                ax.legend(frameon=True, facecolor="white", edgecolor=p["border"])
                fig.tight_layout()
                add_download(fig=fig, name="pendulum_period_vs_amplitude", key_prefix="pen_period_fig")
                show(fig)
            st.markdown(results_table(["Quantity", "Value"], [
                ("Small-angle period T₀ (s)", [f"{T_small:.4f}"], True),
                ("Series correction at this angle (%)", [f"{series_pct:.2f}"], True),
                ("Measured period from the simulation (s)",
                 [fmt(period, 4) if period is not None else "—"], False),
            ]), unsafe_allow_html=True)
            add_download(
                df=pd.DataFrame([
                    {"Quantity": "Small-angle period T0 (s)", "Value": f"{T_small:.4f}"},
                    {"Quantity": "Series correction (%)", "Value": f"{series_pct:.2f}"},
                    {"Quantity": "Measured period (s)", "Value": fmt(period, 4) if period is not None else "—"},
                ]),
                name="pendulum_period_summary",
                key_prefix="pen_period_tbl",
            )
        else:
            off_msg("Period against amplitude")

    # ----------------------------------------------------------------
    # Equations, collapsed by default
    # ----------------------------------------------------------------

with _tab_3:
    st.info('No items in this tab.')

with _tab_4:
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


render_footer()
