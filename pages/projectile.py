"""Projectile Lab: bouncing trajectories with wind and linear/quadratic drag."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from lib.ui import (
    apply_css,
    check_mark,
    fmt,
    get_palette,
    off_msg,
    page_header,
    render_footer,
    results_table,
    show,
    style_ax,
    synced_input,
    theme_toggle,
)

st.set_page_config(
    page_title="Projectile Lab — PhysSim",
    page_icon="🎯",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
G_EARTH = 9.81
MIN_BOUNCE_H = 0.01
MAX_ARCS = 10000
EPS = 1e-12
QUAD_DT = 0.001
SCAN_ARCS = 2000


# ---------------------------------------------------------------------------
# Physics Models
# ---------------------------------------------------------------------------
def arc_apex(u: float, g: float, k: float) -> float:
    if u <= 0:
        return 0.0
    if k <= EPS:
        return (u * u) / (2.0 * g)
    t_top = np.log(1.0 + (k * u) / g) / k
    return ((u + g / k) * (1.0 - np.exp(-k * t_top)) - g * t_top) / k


def drag_arc(x_start: float, vx_s: float, u: float, g: float, k: float, e: float, w: float = 0.0, n_points: int = 80):
    if k <= EPS:
        t_f = 2.0 * u / g
        t = np.linspace(0.0, t_f, n_points)
        x = x_start + vx_s * t
        y = np.maximum(0.0, u * t - 0.5 * g * t * t)
        return x, y, float(x[-1]), float(vx_s), float(u), float(t_f)

    # Solve y(t)=0 numerically for linear drag
    dt = 0.002
    ts, xs, ys = [0.0], [x_start], [0.0]
    t_cur = 0.0
    for _ in range(100000):
        t_cur += dt
        ek = np.exp(-k * t_cur)
        y_cur = ((u + g / k) * (1.0 - ek) - g * t_cur) / k
        x_cur = x_start + w * t_cur + ((vx_s - w) / k) * (1.0 - ek)
        if y_cur <= 0.0 and t_cur > dt:
            y_prev = ys[-1]
            frac = y_prev / max(y_prev - y_cur, 1e-15)
            t_hit = (t_cur - dt) + frac * dt
            ek_h = np.exp(-k * t_hit)
            x_hit = x_start + w * t_hit + ((vx_s - w) / k) * (1.0 - ek_h)
            vx_end = w + (vx_s - w) * ek_h
            vy_end = abs((u + g / k) * ek_h - g / k)
            ts.append(t_hit)
            xs.append(x_hit)
            ys.append(0.0)
            idx = np.linspace(0, len(xs) - 1, min(n_points, len(xs))).astype(int)
            return np.array(xs)[idx], np.array(ys)[idx], float(x_hit), float(vx_end), float(vy_end), float(t_hit)
        ts.append(t_cur)
        xs.append(x_cur)
        ys.append(y_cur)
    return np.array(xs), np.array(ys), float(xs[-1]), float(vx_s), float(u), float(t_cur)


def quad_arc(x_start: float, vx_s: float, u: float, g: float, c: float, e: float, w: float = 0.0, dt: float = QUAD_DT):
    def acc(vx_, vy_):
        rx = vx_ - w
        sp = np.hypot(rx, vy_)
        return -c * sp * rx, -g - c * sp * vy_

    x, y, vx, vy = x_start, 0.0, vx_s, u
    xs, ys = [x], [y]
    t_cur = 0.0
    apex = 0.0
    for _ in range(200000):
        ax1, ay1 = acc(vx, vy)
        vx2, vy2 = vx + 0.5 * dt * ax1, vy + 0.5 * dt * ay1
        ax2, ay2 = acc(vx2, vy2)
        vx3, vy3 = vx + 0.5 * dt * ax2, vy + 0.5 * dt * ay2
        ax3, ay3 = acc(vx3, vy3)
        vx4, vy4 = vx + dt * ax3, vy + dt * ay3
        ax4, ay4 = acc(vx4, vy4)

        x_next = x + (dt / 6.0) * (vx + 2 * vx2 + 2 * vx3 + vx4)
        y_next = y + (dt / 6.0) * (vy + 2 * vy2 + 2 * vy3 + vy4)
        vx_next = vx + (dt / 6.0) * (ax1 + 2 * ax2 + 2 * ax3 + ax4)
        vy_next = vy + (dt / 6.0) * (ay1 + 2 * ay2 + 2 * ay3 + ay4)

        if y_next > apex:
            apex = y_next
        if y_next <= 0.0 and t_cur > 0.0:
            frac = y / max(y - y_next, 1e-15)
            x_hit = x + frac * (x_next - x)
            vx_h = vx + frac * (vx_next - vx)
            vy_h = abs(vy + frac * (vy_next - vy))
            xs.append(x_hit)
            ys.append(0.0)
            return np.array(xs), np.array(ys), float(x_hit), float(vx_h), float(vy_h), float(t_cur + frac * dt), float(apex)

        x, y, vx, vy = x_next, y_next, vx_next, vy_next
        t_cur += dt
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys), float(x), float(vx), float(abs(vy)), float(t_cur), float(apex)


def run_simulation(v0: float, angle: float, g: float, e: float, k: float, c_q: float, w: float):
    th = np.radians(angle)
    vx0, vy0 = v0 * np.cos(th), v0 * np.sin(th)
    out = {}

    for label, mode in [("No drag", "none"), ("Linear drag", "lin"), ("Quadratic drag", "quad")]:
        if mode == "lin" and k <= EPS:
            continue
        if mode == "quad" and c_q <= EPS:
            continue

        xs_all, ys_all = [], []
        x_cur, vx_cur, vy_cur = 0.0, vx0, vy0
        bounces = 0
        first_t = first_apex = first_v = 0.0
        max_h = 0.0

        for arc_i in range(MAX_ARCS):
            if mode == "quad":
                xa, ya, x_end, vx_end, vy_end, tf, ap = quad_arc(x_cur, vx_cur, vy_cur, g, c_q, e, w)
            else:
                k_use = 0.0 if mode == "none" else k
                xa, ya, x_end, vx_end, vy_end, tf = drag_arc(x_cur, vx_cur, vy_cur, g, k_use, e, w)
                ap = arc_apex(vy_cur, g, k_use)

            xs_all.append(xa)
            ys_all.append(ya)
            max_h = max(max_h, ap)
            if arc_i == 0:
                first_t = tf
                first_apex = ap
                first_v = float(np.hypot(vx_end, vy_end))

            vy_next = e * vy_end
            if vy_next <= 0 or arc_apex(vy_next, g, 0.0 if mode != "lin" else k) < MIN_BOUNCE_H:
                x_cur = x_end
                break
            bounces += 1
            x_cur, vx_cur, vy_cur = x_end, vx_end, vy_next

        out[label] = {
            "x": np.concatenate(xs_all),
            "y": np.concatenate(ys_all),
            "range": float(x_cur),
            "bounces": bounces,
            "first_t": first_t,
            "first_apex": first_apex,
            "first_v": first_v,
            "max_h": max_h,
        }
    return out


@st.cache_data(show_spinner=False)
def cached_run(v0, angle, g, e, k, c_q, w):
    return run_simulation(v0, angle, g, e, k, c_q, w)


@st.cache_data(show_spinner=False)
def cached_scan(step_deg: float, v0: float, g: float, e: float, k: float, c_q: float, w: float):
    angles = np.arange(5.0, 86.0, step_deg)
    r_none, h_none, r_lin, h_lin, r_quad, h_quad = [], [], [], [], [], []
    for a in angles:
        res = run_simulation(v0, float(a), g, e, k, c_q, w)
        r_none.append(res["No drag"]["range"])
        h_none.append(res["No drag"]["max_h"])
        if "Linear drag" in res:
            r_lin.append(res["Linear drag"]["range"])
            h_lin.append(res["Linear drag"]["max_h"])
        if "Quadratic drag" in res:
            r_quad.append(res["Quadratic drag"]["range"])
            h_quad.append(res["Quadratic drag"]["max_h"])
    return angles, np.array(r_none), np.array(h_none), np.array(r_lin), np.array(h_lin), np.array(r_quad), np.array(h_quad)


# ---------------------------------------------------------------------------
# Header & Theme
# ---------------------------------------------------------------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="proj_theme_toggle")

p = get_palette()
apply_css()

with top_l:
    page_header(
        "Projectile Lab",
        "Compare bouncing trajectories under gravity, wind, and linear or quadratic air drag.",
        topic="Mechanics",
        difficulty="Beginner",
    )

# ---------------------------------------------------------------------------
# 1. Top Control Card
# ---------------------------------------------------------------------------
with st.container(border=True):
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Launch conditions**")
        v0 = synced_input("Launch speed v₀ (m/s)", "p_v0", 1.0, 100.0, 20.0, 1.0, "%.1f", "Initial speed.")
        angle = synced_input("Launch angle θ (deg)", "p_angle", 1.0, 89.0, 45.0, 1.0, "%.1f", "Launch angle above horizontal.")
        g_mult = synced_input("Gravity (× g_Earth)", "p_g", 0.1, 3.0, 1.0, 0.1, "%.2f", "Multiple of 9.81 m/s².")
        e = synced_input("Restitution e", "p_e", 0.0, 0.95, 0.60, 0.05, "%.2f", "Bounce restitution coefficient.")
    with c2:
        st.markdown("**Drag & wind**")
        k = synced_input("Linear drag k (1/s)", "p_k", 0.0, 1.0, 0.20, 0.02, "%.2f", "Set to 0 to disable linear drag.")
        c_q = synced_input("Quadratic drag c (1/m)", "p_c", 0.0, 0.05, 0.005, 0.001, "%.3f", "Set to 0 to disable quadratic drag.")
        w = synced_input("Wind w (m/s)", "p_w", -20.0, 20.0, 0.0, 0.5, "%.1f", "Horizontal wind (+ tailwind, − headwind).")

    with st.form("proj_plots_form"):
        pf1, pf2, pf3, pf4, pf5 = st.columns(5, vertical_alignment="center")
        p_show_w = pf1.checkbox("With wind", value=True, key="p_show_w")
        p_show_nw = pf2.checkbox("Without wind", value=True, key="p_show_nw")
        p_show_tab = pf3.checkbox("Results table", value=True, key="p_show_tab")
        p_show_scan = pf4.checkbox("Angle scan", value=False, key="p_show_scan")
        pf5.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

g = g_mult * G_EARTH
res_w = cached_run(v0, angle, g, e, k, c_q, w)
res_nw = cached_run(v0, angle, g, e, k, c_q, 0.0) if abs(w) > EPS else res_w

MODEL_COLORS = {
    "No drag": p["exact"],
    "Linear drag": p["highlight"],
    "Quadratic drag": p["approx"],
}


def plot_trajectories(res, title_str: str):
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=130)
    for name, d in res.items():
        lw = 2.4 if name == "Quadratic drag" else (2.0 if name == "Linear drag" else 1.5)
        ls = "--" if name == "No drag" else "-"
        ax.plot(d["x"], d["y"], color=MODEL_COLORS[name], lw=lw, ls=ls, label=f"{name} (R={d['range']:.1f} m)")
    ax.axhline(0, color=p["border"], lw=1.0)
    style_ax(ax, "Horizontal distance x (m)", "Height y (m)", title_str)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=p["surface_alt"],
        edgecolor=p["border"],
        labelcolor=p["text"],
        fontsize=9.5,
    )
    fig.tight_layout()
    show(fig)


# ---------------------------------------------------------------------------
# 2. Main Visualization
# ---------------------------------------------------------------------------
if p_show_w:
    with st.container(border=True):
        plot_trajectories(res_w, f"Bouncing Trajectories (v₀={v0:.1f} m/s, θ={angle:.1f}°, w={w:+.1f} m/s)")
else:
    off_msg("Trajectories with wind")

# ---------------------------------------------------------------------------
# 3. Four Key Metric Cards
# ---------------------------------------------------------------------------
primary_key = "Quadratic drag" if "Quadratic drag" in res_w else ("Linear drag" if "Linear drag" in res_w else "No drag")
d_pri = res_w[primary_key]
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric(f"Range ({primary_key})", f"{fmt(d_pri['range'], 2)} m")
m2.metric("Ideal range (no drag)", f"{fmt(res_w['No drag']['range'], 2)} m")
m3.metric("First apex height", f"{fmt(d_pri['first_apex'], 2)} m")
m4.metric("Bounces", f"{d_pri['bounces']}")

st.write("")

# ---------------------------------------------------------------------------
# 4. Detailed Analysis Tabs
# ---------------------------------------------------------------------------
tab_tbl, tab_nw, tab_scan, tab_chk, tab_eq = st.tabs(
    ["Results table", "No-wind comparison", "Best launch angle", "Checks", "Equations"]
)

with tab_tbl:
    if p_show_tab:
        rows = []
        for name, d in res_w.items():
            rows.append(
                (
                    name,
                    [fmt(d["range"], 2), str(d["bounces"]), fmt(d["first_t"], 2), fmt(d["first_apex"], 2), fmt(d["first_v"], 2)],
                    name == primary_key,
                )
            )
        st.markdown(
            results_table(
                ["Model", "Total range (m)", "Bounces", "1st flight (s)", "1st apex (m)", "Impact speed (m/s)"],
                rows,
            ),
            unsafe_allow_html=True,
        )
    else:
        off_msg("Results table")

with tab_nw:
    if p_show_nw:
        with st.container(border=True):
            plot_trajectories(res_nw, "Trajectories Without Wind (w = 0 m/s)")
    else:
        off_msg("Trajectories without wind")

with tab_scan:
    if p_show_scan:
        step_choice = st.radio("Angle step", ["1°", "0.5°"], horizontal=True, key="p_step")
        step_deg = 1.0 if step_choice == "1°" else 0.5
        angs, rn, hn, rl, hl, rq, hq = cached_scan(step_deg, v0, g, e, k, c_q, w)
        with st.container(border=True):
            fig_s, ax_s = plt.subplots(figsize=(10.5, 4.0), dpi=130)
            ax_s.plot(angs, rn, color=MODEL_COLORS["No drag"], ls="--", lw=1.6, label="No drag")
            if len(rl):
                ax_s.plot(angs, rl, color=MODEL_COLORS["Linear drag"], lw=2.0, label="Linear drag")
            if len(rq):
                ax_s.plot(angs, rq, color=MODEL_COLORS["Quadratic drag"], lw=2.2, label="Quadratic drag")
            style_ax(ax_s, "Launch angle θ (deg)", "Total range R (m)", "Total Range vs. Launch Angle")
            ax_s.legend(
                loc="best",
                frameon=True,
                facecolor=p["surface_alt"],
                edgecolor=p["border"],
                labelcolor=p["text"],
                fontsize=9.5,
            )
            fig_s.tight_layout()
            show(fig_s)
    else:
        st.info("Enable **Angle scan** in the top control card and click **Apply plot settings** to run the sweep.")

with tab_chk:
    ideal_first_r = (v0**2) * np.sin(2.0 * np.radians(angle)) / g
    nd_ok = res_nw["No drag"]["range"] >= ideal_first_r - 1e-6
    chk_rows = [
        ("No-drag first-arc range check", [f"R ≥ {fmt(ideal_first_r, 2)} m", check_mark(nd_ok)], True),
    ]
    st.markdown(results_table(["Check", "Reference", "Status"], chk_rows), unsafe_allow_html=True)

with tab_eq:
    st.markdown("**Equations of Motion**")
    st.latex(r"\text{Linear drag:}\quad \mathbf{a} = \mathbf{g} - k(\mathbf{v} - \mathbf{w})")
    st.latex(r"\text{Quadratic drag:}\quad \mathbf{a} = \mathbf{g} - c\,|\mathbf{v} - \mathbf{w}|(\mathbf{v} - \mathbf{w})")
    st.markdown("**Bounce Rule**")
    st.latex(r"v_{y,\text{after}} = e\,v_{y,\text{impact}}, \qquad v_{x,\text{after}} = v_{x,\text{impact}}")

render_footer()
