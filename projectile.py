import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Projectile Lab", layout="wide")

# ------------------------------------------------------------------
# Constants and colours
# ------------------------------------------------------------------
G_EARTH = 9.81
MIN_BOUNCE_H = 0.01    # stop when a bounce would climb less than this (m)
MAX_ARCS = 10000       # safety cap on the number of arcs
EPS = 1e-12            # below this, a drag coefficient counts as "off"
QUAD_DT = 0.001        # RK4 step for the single trajectory (s)
SCAN_ARCS = 2000       # arc cap during the angle scan

C_NONE = "#16A34A"     # green: no drag
C_LIN = "#DC2626"      # red: linear drag
C_QUAD = "#2563EB"     # blue: quadratic drag
C_HEAD = "#1E293B"
C_PANEL = "#F8FAFC"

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
.res-table tr.key td {background:#FEF2F2; font-weight:700; color:#991B1B;}
.big-card {background:#F8FAFC; border-radius:12px; padding:14px 16px;
           border:1px solid #E2E8F0; border-left-width:6px; margin-bottom:8px;}
.big-card .title {font-weight:700; font-size:1.05rem;}
.big-card .value {font-size:1.9rem; font-weight:800; color:#1E293B; line-height:1.2;}
.big-card .sub {color:#64748B; font-size:0.9rem; margin-bottom:8px;}
.big-card .row {font-size:0.98rem; line-height:1.7; color:#1E293B;}
@media (max-width: 640px) {
  .res-table {font-size:0.9rem;}
  .res-table th, .res-table td {padding:7px 8px;}
  .big-card .value {font-size:1.5rem;}
}
</style>
""".replace("HEAD", C_HEAD)
st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Physics functions
# ------------------------------------------------------------------
def arc_apex(u, g, k):
    """Highest point of one flight arc launched upward at speed u."""
    if k < EPS:
        return u**2 / (2 * g)
    A = 1.0 + k * u / g
    return (g / k**2) * (A - 1.0 - np.log(A))


def drag_arc(x_start, vx_s, u, g, k, e, w=0.0, n_points=120):
    """One flight arc under linear drag F = -k*(v - w), from ground level.
    With k = 0 it is a plain parabola that ignores wind."""
    if k < EPS:
        t_land = 2.0 * u / g
        apex = u**2 / (2.0 * g)
        t = np.linspace(0.0, t_land, n_points)
        x = x_start + vx_s * t                   # no drag: wind has no effect
        y = u * t - 0.5 * g * t**2
        u_next = e * u
        vx_next = vx_s
        vy_land = -u
    else:
        A = 1.0 + k * u / g
        lo, hi = 0.0, A
        for _ in range(100):                     # bisection for the landing time
            mid = 0.5 * (lo + hi)
            if A * (1.0 - np.exp(-mid)) - mid > 0.0:
                lo = mid
            else:
                hi = mid
        t_land = 0.5 * (lo + hi) / k
        apex = (g / k**2) * (A - 1.0 - np.log(A))

        t = np.linspace(0.0, t_land, n_points)
        x = x_start + w * t + ((vx_s - w) / k) * (1.0 - np.exp(-k * t))
        y = ((u + g / k) / k) * (1.0 - np.exp(-k * t)) - (g / k) * t
        vy_land = (u + g / k) * np.exp(-k * t_land) - g / k
        u_next = -e * vy_land
        vx_next = w + (vx_s - w) * np.exp(-k * t_land)

    end = dict(x_end=x[-1], apex=apex, u_next=u_next, vx_next=vx_next,
               t_land=t_land, vy_land=vy_land)
    return t, x, y, end


def quad_arc(x_start, vx_s, u, g, c, e, w=0.0, dt=QUAD_DT):
    """One flight arc under quadratic drag a = -c*|v - w|*(v - w), RK4."""
    if c < EPS:
        t_land = 2.0 * u / g
        tt = np.linspace(0.0, t_land, 120)
        return (x_start + vx_s * tt, u * tt - 0.5 * g * tt**2,
                dict(x_end=x_start + vx_s * t_land, apex=u * u / (2 * g),
                     u_next=e * u, vx_next=vx_s, t_land=t_land, vy_land=-u))

    def acc(vx_, vy_):
        vx_rel = vx_ - w
        v_rel = math.sqrt(vx_rel * vx_rel + vy_ * vy_)
        return -c * v_rel * vx_rel, -g - c * v_rel * vy_

    x_c, y_c, vx_c, vy_c = float(x_start), 0.0, float(vx_s), float(u)
    xs, ys = [x_c], [0.0]
    apex = 0.0
    for i in range(int(400 / dt)):
        a1x, a1y = acc(vx_c, vy_c)
        vx2, vy2 = vx_c + 0.5 * dt * a1x, vy_c + 0.5 * dt * a1y
        a2x, a2y = acc(vx2, vy2)
        vx3, vy3 = vx_c + 0.5 * dt * a2x, vy_c + 0.5 * dt * a2y
        a3x, a3y = acc(vx3, vy3)
        vx4, vy4 = vx_c + dt * a3x, vy_c + dt * a3y
        a4x, a4y = acc(vx4, vy4)
        x_n = x_c + dt * vx_c + dt * dt / 6.0 * (a1x + a2x + a3x)
        y_n = y_c + dt * vy_c + dt * dt / 6.0 * (a1y + a2y + a3y)
        vx_n = vx_c + dt / 6.0 * (a1x + 2 * a2x + 2 * a3x + a4x)
        vy_n = vy_c + dt / 6.0 * (a1y + 2 * a2y + 2 * a3y + a4y)
        if y_n < 0.0:                            # crossed the ground in this step
            frac = y_c / (y_c - y_n)
            x_land = x_c + frac * (x_n - x_c)
            xs.append(x_land)
            ys.append(0.0)
            vy_land = vy_c + frac * (vy_n - vy_c)
            vx_land = vx_c + frac * (vx_n - vx_c)
            t_land = (i + frac) * dt
            return (np.array(xs), np.array(ys),
                    dict(x_end=x_land, apex=apex, u_next=-e * vy_land,
                         vx_next=vx_land, t_land=t_land, vy_land=vy_land))
        apex = max(apex, y_n)
        x_c, y_c, vx_c, vy_c = x_n, y_n, vx_n, vy_n
        xs.append(x_c)
        ys.append(y_c)
    return (np.array(xs), np.array(ys),
            dict(x_end=x_c, apex=apex, u_next=0.0, vx_next=vx_c,
                 t_land=float("nan"), vy_land=float("nan")))


def first_stats(end):
    """Flight time, apex and impact speed of the first flight."""
    return dict(t=end["t_land"], apex=end["apex"],
                v=math.hypot(end["vx_next"], end["vy_land"]))


def run_simulation(v0, angle, g, e, k, c_q, w):
    """Full bouncing trajectories for the three models, with wind w."""
    theta = np.radians(angle)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)
    quad_on = c_q >= EPS

    # 1. No drag: exact parabolas, wind has no effect
    t0 = 2 * vy0 / g
    arcs_nd = [(0.0, t0, vy0, vy0**2 / (2 * g))]
    u = e * vy0
    x_pos = vx0 * t0
    while arc_apex(u, g, 0.0) >= MIN_BOUNCE_H and len(arcs_nd) < MAX_ARCS:
        arcs_nd.append((x_pos, 2 * u / g, u, u**2 / (2 * g)))
        x_pos += vx0 * (2 * u / g)
        u *= e
    n_bounces_nd = len(arcs_nd) - 1
    total_range_nd = x_pos
    first_nd = dict(t=t0, apex=vy0**2 / (2 * g), v=v0)

    # 2. Linear drag with wind
    arcs_drag, first_lin = [], None
    u, vx_s, x_pos = vy0, vx0, 0.0
    while arc_apex(u, g, k) >= MIN_BOUNCE_H and len(arcs_drag) < MAX_ARCS:
        _, xd, yd, end = drag_arc(x_pos, vx_s, u, g, k, e, w=w)
        if first_lin is None:
            first_lin = first_stats(end)
        arcs_drag.append((xd, yd))
        x_pos = end["x_end"]
        vx_s = end["vx_next"]
        u = end["u_next"]
    n_bounces_drag = len(arcs_drag) - 1
    total_range_drag = x_pos

    # 3. Quadratic drag with wind
    arcs_quad, first_quad = [], None
    if quad_on:
        u, vx_s, x_pos = vy0, vx0, 0.0
        while True:
            xq, yq, end = quad_arc(x_pos, vx_s, u, g, c_q, e, w=w)
            if first_quad is None:
                first_quad = first_stats(end)
            arcs_quad.append((xq, yq))
            x_pos, vx_s = end["x_end"], end["vx_next"]
            u = end["u_next"]
            if arc_apex(u, g, 0.0) < MIN_BOUNCE_H or len(arcs_quad) >= MAX_ARCS:
                break
        n_bounces_quad = len(arcs_quad) - 1
        total_range_quad = x_pos
    else:
        n_bounces_quad = n_bounces_nd
        total_range_quad = total_range_nd

    return dict(
        vx0=vx0, vy0=vy0,
        arcs_nd=arcs_nd, n_bounces_nd=n_bounces_nd,
        total_range_nd=total_range_nd, first_nd=first_nd,
        arcs_drag=arcs_drag, n_bounces_drag=n_bounces_drag,
        total_range_drag=total_range_drag, first_lin=first_lin,
        arcs_quad=arcs_quad, n_bounces_quad=n_bounces_quad,
        total_range_quad=total_range_quad, first_quad=first_quad,
        quad_on=quad_on,
    )


def simulate_metrics(ang_deg, speed, g, e, k, w):
    """(apex_nd, range_nd, apex_drag, range_drag) for one launch angle (scan use)."""
    th = np.radians(ang_deg)
    vxc, vyc = speed * np.cos(th), speed * np.sin(th)

    apex_nd = vyc**2 / (2 * g)
    u, x_pos, cnt = vyc, 0.0, 0
    if apex_nd >= MIN_BOUNCE_H:
        x_pos = vxc * (2 * u / g)
        u *= e
        while arc_apex(u, g, 0.0) >= MIN_BOUNCE_H and cnt < SCAN_ARCS:
            x_pos += vxc * (2 * u / g)
            u *= e
            cnt += 1
    range_nd = x_pos

    throw_apex_d = arc_apex(vyc, g, k)
    next_apex = throw_apex_d
    u, vx_s, x_pos, cnt = vyc, vxc, 0.0, 0
    while next_apex >= MIN_BOUNCE_H and cnt < SCAN_ARCS:
        end = drag_arc(x_pos, vx_s, u, g, k, e, w=w, n_points=2)[3]
        x_pos, vx_s, u = end["x_end"], end["vx_next"], end["u_next"]
        next_apex = arc_apex(u, g, k)
        cnt += 1
    range_d = x_pos
    return apex_nd, range_nd, throw_apex_d, range_d


def scan_quadratic(angles_deg, speed, g, c, e, w, dt=0.002):
    """Ranges and throw apexes for many angles at once (vectorised RK4)."""
    th = np.radians(np.asarray(angles_deg, dtype=float))
    n = len(th)
    vx = speed * np.cos(th)
    vy = speed * np.sin(th)
    x = np.zeros(n)
    y = np.zeros(n)
    active = np.ones(n, dtype=bool)
    landed_once = np.zeros(n, dtype=bool)
    ranges = np.zeros(n)
    apexes = vy**2 / (2 * g)
    below = apexes < MIN_BOUNCE_H
    active &= ~below
    apexes = np.where(below, apexes, 0.0)

    def acc(vx_, vy_):
        vx_rel = vx_ - w
        v_rel = np.sqrt(vx_rel * vx_rel + vy_ * vy_)
        return -c * v_rel * vx_rel, -g - c * v_rel * vy_

    for _ in range(int(400 / dt)):
        if not active.any():
            break
        ia = np.where(active)[0]
        xa, ya, vxa, vya = x[ia], y[ia], vx[ia], vy[ia]
        a1x, a1y = acc(vxa, vya)
        vx2, vy2 = vxa + 0.5 * dt * a1x, vya + 0.5 * dt * a1y
        a2x, a2y = acc(vx2, vy2)
        vx3, vy3 = vxa + 0.5 * dt * a2x, vya + 0.5 * dt * a2y
        a3x, a3y = acc(vx3, vy3)
        vx4, vy4 = vxa + dt * a3x, vya + dt * a3y
        a4x, a4y = acc(vx4, vy4)
        x_new = xa + dt * vxa + dt * dt / 6.0 * (a1x + a2x + a3x)
        y_new = ya + dt * vya + dt * dt / 6.0 * (a1y + a2y + a3y)
        vx_new = vxa + dt / 6.0 * (a1x + 2 * a2x + 2 * a3x + a4x)
        vy_new = vya + dt / 6.0 * (a1y + 2 * a2y + 2 * a3y + a4y)

        flying = ~landed_once[ia]
        apexes[ia[flying]] = np.maximum(apexes[ia[flying]], y_new[flying])

        hit = y_new < 0.0
        if hit.any():
            ih = ia[hit]
            frac = y[ih] / (y[ih] - y_new[hit])
            x_land = x[ih] + frac * (x_new[hit] - x[ih])
            vx_land = vx[ih] + frac * (vx_new[hit] - vx[ih])
            vy_land = vy[ih] + frac * (vy_new[hit] - vy[ih])
            ranges[ih] = x_land
            landed_once[ih] = True
            u_next = -e * vy_land
            cont = u_next**2 / (2 * g) >= MIN_BOUNCE_H
            ic = ih[cont]
            x[ic], y[ic] = x_land[cont], 0.0
            vx[ic], vy[ic] = vx_land[cont], u_next[cont]
            active[ih[~cont]] = False
        air = ~hit
        x[ia[air]], y[ia[air]] = x_new[air], y_new[air]
        vx[ia[air]], vy[ia[air]] = vx_new[air], vy_new[air]
    return apexes, ranges


def best_from(vals, grid, col):
    i = int(np.argmax(vals[:, col]))
    return float(grid[i]), float(vals[i, col])


# ------------------------------------------------------------------
# Cached computations: they rerun only when their inputs change
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_run(v0, angle, g_mult, e, k, c_q, w):
    return run_simulation(v0, angle, g_mult * G_EARTH, e, k, c_q, w)


@st.cache_data(show_spinner=False)
def cached_scan_basic(v0, g_mult, e, k, w, step):
    g = g_mult * G_EARTH
    grid = np.arange(step, 90.0 + 1e-9, step)
    vals = np.array([simulate_metrics(a, v0, g, e, k, w) for a in grid])

    ang_r_nd, val_r_nd = best_from(vals, grid, 1)
    ang_h_nd, val_h_nd = best_from(vals, grid, 0)
    ang_h_d, val_h_d = best_from(vals, grid, 2)

    if k >= EPS:
        ang_r_d, val_r_d = best_from(vals, grid, 3)
        fine = np.arange(max(0.5, ang_r_d - 1.0),
                         min(90.0, ang_r_d + 1.0) + 1e-9, 0.02)
        fine_vals = np.array([simulate_metrics(a, v0, g, e, k, w) for a in fine])
        a2, v2 = best_from(fine_vals, fine, 3)
        if v2 >= val_r_d:
            ang_r_d, val_r_d = a2, v2
    else:
        ang_r_d, val_r_d = ang_r_nd, val_r_nd

    return dict(grid=grid, vals=vals,
                ang_r_nd=ang_r_nd, val_r_nd=val_r_nd,
                ang_h_nd=ang_h_nd, val_h_nd=val_h_nd,
                ang_h_d=ang_h_d, val_h_d=val_h_d,
                ang_r_d=ang_r_d, val_r_d=val_r_d)


@st.cache_data(show_spinner=False)
def cached_scan_quad(v0, g_mult, e, c_q, w, step):
    g = g_mult * G_EARTH
    grid = np.arange(step, 90.0 + 1e-9, step)
    q_apex, q_range = scan_quadratic(grid, v0, g, c_q, e, w)
    qv = np.column_stack([q_apex, q_range])
    ang_h_q, val_h_q = best_from(qv, grid, 0)
    ang_r_q, val_r_q = best_from(qv, grid, 1)
    fine_q = np.arange(max(0.5, ang_r_q - 1.0),
                       min(90.0, ang_r_q + 1.0) + 1e-9, 0.02)
    _, fr_q = scan_quadratic(fine_q, v0, g, c_q, e, w)
    iq = int(np.argmax(fr_q))
    if fr_q[iq] >= val_r_q:
        ang_r_q, val_r_q = float(fine_q[iq]), float(fr_q[iq])
    return dict(q_apex=q_apex, q_range=q_range, grid=grid,
                ang_r_q=ang_r_q, val_r_q=val_r_q,
                ang_h_q=ang_h_q, val_h_q=val_h_q)


# ------------------------------------------------------------------
# Display helpers
# ------------------------------------------------------------------
def fmt(x, unit):
    if x is None or not math.isfinite(x):
        return "—"
    return f"{x:.2f} {unit}"


def big_card(col, title, color, total_range, first, n_bounces):
    """Summary card for one model with large key numbers."""
    first = first or {}
    col.markdown(
        f"""
<div class="big-card" style="border-left-color:{color};">
  <div class="title" style="color:{color};">{title}</div>
  <div class="value">{total_range:.2f} m</div>
  <div class="sub">total range, {n_bounces} bounce(s)</div>
  <div class="row">
    Flight time: <b>{fmt(first.get('t'), 's')}</b><br>
    Apex height: <b>{fmt(first.get('apex'), 'm')}</b><br>
    Impact speed: <b>{fmt(first.get('v'), 'm/s')}</b>
  </div>
</div>""",
        unsafe_allow_html=True)


def results_table(headers, rows):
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


def plot_trajectories(res, title, v0, angle, g, e, k, c_q, w):
    """All active models on one figure, with the ground markers labelled in the legend."""
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=120)
    ax.set_facecolor(C_PANEL)
    vx0, vy0 = res["vx0"], res["vy0"]
    top = 0.0

    for i, (x_start, t_arc, u_i, _) in enumerate(res["arcs_nd"]):
        t = np.linspace(0.0, t_arc, 100)
        yy = u_i * t - 0.5 * g * t**2
        top = max(top, float(np.max(yy)))
        ax.plot(x_start + vx0 * t, yy, color=C_NONE, lw=2.0, alpha=0.85,
                label="No drag" if i == 0 else None)
    ax.plot(res["total_range_nd"], 0, "s", color=C_NONE, ms=9,
            label=f"No drag: {res['n_bounces_nd']} bounces, "
                  f"R = {res['total_range_nd']:.2f} m")

    if res["arcs_drag"]:
        for i, (xd, yd) in enumerate(res["arcs_drag"]):
            top = max(top, float(np.max(yd)))
            ax.plot(xd, yd, color=C_LIN, lw=2.2, alpha=0.85,
                    label=f"Linear drag (k = {k:g})" if i == 0 else None)
        ax.plot(res["total_range_drag"], 0, "s", color=C_LIN, ms=9,
                label=f"Linear: {res['n_bounces_drag']} bounces, "
                      f"R = {res['total_range_drag']:.2f} m")

    if res["quad_on"] and res["arcs_quad"]:
        for i, (xq, yq) in enumerate(res["arcs_quad"]):
            top = max(top, float(np.max(yq)))
            ax.plot(xq, yq, color=C_QUAD, lw=2.0, alpha=0.85,
                    label=f"Quadratic drag (c = {c_q:g})" if i == 0 else None)
        ax.plot(res["total_range_quad"], 0, "s", color=C_QUAD, ms=9,
                label=f"Quadratic: {res['n_bounces_quad']} bounces, "
                      f"R = {res['total_range_quad']:.2f} m")

    x_hi = max([res["total_range_nd"], res["total_range_drag"]]
               + ([res["total_range_quad"]] if res["quad_on"] else []))
    ax.axhline(0, color="#64748B", lw=1.4)
    ax.set_xlim(-0.02 * max(x_hi, 1.0), 1.06 * max(x_hi, 1.0))
    ax.set_ylim(0, max(top * 1.25, 1.0))
    ax.set_xlabel("Horizontal distance x (m)", fontsize=11)
    ax.set_ylabel("Height y (m)", fontsize=11)
    ax.set_title(f"{title}\n"
                 f"v₀ = {v0:g} m/s at {angle:g}°,  e = {e:g},  "
                 f"k = {k:g} 1/s,  c = {c_q:g} 1/m,  w = {w:g} m/s",
                 fontsize=11, fontweight="bold", color=C_HEAD)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True,
              facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    return fig


def plot_critical(basic, quad, v0, w, k, c_q):
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=120)
    ax.set_facecolor(C_PANEL)
    grid, vals = basic["grid"], basic["vals"]

    ax.plot(grid, vals[:, 1], color=C_NONE, lw=2.2, label="Range R, no drag")
    ax.plot(grid, vals[:, 3], color=C_LIN, lw=2.2, label=f"Range R, linear drag (k = {k:g})")
    ax.plot(grid, vals[:, 0], "--", color=C_NONE, lw=1.8, label="Max height H, no drag")
    ax.plot(grid, vals[:, 2], "--", color=C_LIN, lw=1.8, label="Max height H, linear drag")

    opt_points = [(basic["ang_r_nd"], basic["val_r_nd"], C_NONE),
                  (basic["ang_r_d"], basic["val_r_d"], C_LIN),
                  (basic["ang_h_nd"], basic["val_h_nd"], C_NONE),
                  (basic["ang_h_d"], basic["val_h_d"], C_LIN)]
    y_max = max(basic["val_r_nd"], basic["val_h_nd"], basic["val_r_d"])

    if quad is not None:
        ax.plot(quad["grid"], quad["q_range"], color=C_QUAD, lw=2.2,
                label=f"Range R, quadratic drag (c = {c_q:g})")
        ax.plot(quad["grid"], quad["q_apex"], "--", color=C_QUAD, lw=1.8,
                label="Max height H, quadratic drag")
        opt_points += [(quad["ang_r_q"], quad["val_r_q"], C_QUAD),
                       (quad["ang_h_q"], quad["val_h_q"], C_QUAD)]
        y_max = max(y_max, quad["val_r_q"])

    for ang_b, val_b, c in opt_points:
        ax.plot(ang_b, val_b, "o", color=c, ms=8, zorder=5)
        ax.axvline(ang_b, color=c, lw=0.8, alpha=0.35)

    ax.set_title(f"Range and max height vs launch angle\n"
                 f"v₀ = {v0:g} m/s,  w = {w:g} m/s  (circles mark the optima)",
                 fontsize=11, fontweight="bold", color=C_HEAD)
    ax.set_xlabel("Launch angle θ (degrees)", fontsize=11)
    ax.set_ylabel("Range R or max height H (m)", fontsize=11)
    ax.set_xlim(0, 92)
    ax.set_ylim(0, max(y_max, 1.0) * 1.15)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True,
              facecolor="white", edgecolor="#CBD5E1")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Page header
# ------------------------------------------------------------------
st.title("Projectile Lab")
st.caption("Bouncing projectiles with no drag, linear drag, quadratic drag and wind.")

# ------------------------------------------------------------------
# Inputs: grouped boxes, submitted together with one Simulate button
# ------------------------------------------------------------------
with st.form("proj_form"):
    with st.container(border=True):
        st.markdown("**Launch**")
        a1, a2, a3, a4 = st.columns(4)
        v0 = a1.number_input("Launch speed v₀ (m/s)", min_value=1.0, max_value=100.0,
                             value=20.0, step=0.01, key="p_v0")
        angle = a2.number_input("Launch angle θ (°)", min_value=1.0, max_value=89.0,
                                value=45.0, step=0.01, key="p_angle")
        g_mult = a3.number_input("Gravity (× Earth g)", min_value=0.1, max_value=3.0,
                                 value=1.0, step=0.01, key="p_g")
        e = a4.number_input("Restitution e (per bounce)", min_value=0.0, max_value=0.95,
                            value=0.6, step=0.01, key="p_e")

    with st.container(border=True):
        st.markdown("**Drag and wind**")
        b1, b2, b3 = st.columns(3)
        k = b1.number_input("Linear drag k (1/s)", min_value=0.0, max_value=1.0,
                            value=0.2, step=0.01, key="p_k")
        c_q = b2.number_input("Quadratic drag c (1/m)", min_value=0.0, max_value=0.05,
                              value=0.005, step=0.0005, format="%.4f", key="p_c")
        w = b3.number_input("Wind w (m/s, + = tailwind)", min_value=-20.0, max_value=20.0,
                            value=0.0, step=0.01, key="p_w")

    with st.container(border=True):
        st.markdown("**What to show**")
        o1, o2, o3, o4 = st.columns(4)
        show_w = o1.checkbox("Trajectories with wind", value=True, key="p_show_w")
        show_nw = o2.checkbox("Trajectories without wind", value=True, key="p_show_nw")
        show_tab = o3.checkbox("Results table", value=True, key="p_show_tab")
        show_scan = o4.checkbox("Angle scan (slow)", value=False, key="p_show_scan")
        scan_step = st.radio("Angle step for the scan", ["1°", "0.5°"],
                             horizontal=True, key="p_step")

    submitted = st.form_submit_button("▶ Simulate", type="primary",
                                      use_container_width=True)

if submitted or "proj_run" not in st.session_state:
    st.session_state["proj_run"] = dict(
        v0=float(v0), angle=float(angle), g_mult=float(g_mult), e=float(e),
        k=float(k), c_q=float(c_q), w=float(w),
        show_w=bool(show_w), show_nw=bool(show_nw), show_tab=bool(show_tab),
        show_scan=bool(show_scan), step=1.0 if scan_step == "1°" else 0.5,
    )

p = st.session_state["proj_run"]
g = p["g_mult"] * G_EARTH
quad_on = p["c_q"] >= EPS

st.caption(f"Last run: v₀ = {p['v0']:g} m/s at {p['angle']:g}°, g = {g:.2f} m/s², "
           f"e = {p['e']:g}, k = {p['k']:g} 1/s, c = {p['c_q']:g} 1/m, w = {p['w']:g} m/s.")

res_w = cached_run(p["v0"], p["angle"], p["g_mult"], p["e"], p["k"], p["c_q"], p["w"])

# ------------------------------------------------------------------
# Summary cards
# ------------------------------------------------------------------
st.divider()
st.subheader("Summary (with wind)")
n_cards = 3 if quad_on else 2
cards = st.columns(n_cards)
big_card(cards[0], "No drag", C_NONE, res_w["total_range_nd"],
         res_w["first_nd"], res_w["n_bounces_nd"])
big_card(cards[1], "Linear drag", C_LIN, res_w["total_range_drag"],
         res_w["first_lin"], res_w["n_bounces_drag"])
if quad_on:
    big_card(cards[2], "Quadratic drag", C_QUAD, res_w["total_range_quad"],
             res_w["first_quad"], res_w["n_bounces_quad"])
st.caption("Total range is the distance until the ball stops. Flight time, apex and "
           "impact speed refer to the first flight, from launch to first landing.")

# ------------------------------------------------------------------
# Results table
# ------------------------------------------------------------------
if p["show_tab"]:
    st.divider()
    st.subheader("Results")

    def cell(v, nd=2):
        return f"{v:.{nd}f}" if v is not None and math.isfinite(v) else "—"

    fn, fl = res_w["first_nd"], res_w["first_lin"] or {}
    fq = res_w["first_quad"] or {}
    q_cols = (
        [cell(res_w["total_range_quad"]), str(res_w["n_bounces_quad"]),
         cell(fq.get("t")), cell(fq.get("apex")), cell(fq.get("v"))]
        if quad_on else ["—"] * 5
    )
    rows = [
        ("Total range (m)",
         [cell(res_w["total_range_nd"]), cell(res_w["total_range_drag"]), q_cols[0]], True),
        ("Number of bounces",
         [str(res_w["n_bounces_nd"]), str(res_w["n_bounces_drag"]), q_cols[1]], False),
        ("First-flight time (s)",
         [cell(fn["t"]), cell(fl.get("t")), q_cols[2]], False),
        ("First-flight apex (m)",
         [cell(fn["apex"]), cell(fl.get("apex")), q_cols[3]], False),
        ("Impact speed, first landing (m/s)",
         [cell(fn["v"]), cell(fl.get("v")), q_cols[4]], False),
    ]
    st.markdown(results_table(["Quantity", "No drag", "Linear drag", "Quadratic drag"],
                              rows), unsafe_allow_html=True)
    st.caption("Wind acts only through drag, so the no-drag column does not change "
               "when w is changed.")

# ------------------------------------------------------------------
# Trajectory figures
# ------------------------------------------------------------------
if p["show_w"] or p["show_nw"]:
    st.divider()
    st.subheader("Trajectories")

if p["show_w"]:
    fig = plot_trajectories(res_w, f"With wind (w = {p['w']:g} m/s)",
                            p["v0"], p["angle"], g, p["e"], p["k"], p["c_q"], p["w"])
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

if p["show_nw"]:
    res_nw = cached_run(p["v0"], p["angle"], p["g_mult"], p["e"],
                        p["k"], p["c_q"], 0.0)
    fig = plot_trajectories(res_nw, "Without wind (w = 0 m/s)",
                            p["v0"], p["angle"], g, p["e"], p["k"], p["c_q"], 0.0)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ------------------------------------------------------------------
# Angle scan (opt-in, computed only when ticked)
# ------------------------------------------------------------------
if p["show_scan"]:
    st.divider()
    st.subheader("Best launch angle")
    with st.spinner("Scanning launch angles (this can take a while)..."):
        basic = cached_scan_basic(p["v0"], p["g_mult"], p["e"], p["k"], p["w"], p["step"])
        quad = (cached_scan_quad(p["v0"], p["g_mult"], p["e"], p["c_q"], p["w"], p["step"])
                if quad_on else None)

    fig = plot_critical(basic, quad, p["v0"], p["w"], p["k"], p["c_q"])
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    def comp(ang, speed):
        th = math.radians(ang)
        return f"{speed * math.cos(th):.2f}", f"{speed * math.sin(th):.2f}"

    scan_rows = []
    for label, ang, val, key in [
        ("Max range, no drag", basic["ang_r_nd"], basic["val_r_nd"], "r_nd"),
        ("Max height, no drag", basic["ang_h_nd"], basic["val_h_nd"], "h_nd"),
        ("Max range, linear drag", basic["ang_r_d"], basic["val_r_d"], "r_d"),
        ("Max height, linear drag", basic["ang_h_d"], basic["val_h_d"], "h_d"),
    ]:
        vx_c, vy_c = comp(ang, p["v0"])
        scan_rows.append((label, [f"{ang:.2f}", vx_c, vy_c, f"{val:.2f}"], key == "r_nd"))
    if quad is not None:
        for label, ang, val in [
            ("Max range, quadratic drag", quad["ang_r_q"], quad["val_r_q"]),
            ("Max height, quadratic drag", quad["ang_h_q"], quad["val_h_q"]),
        ]:
            vx_c, vy_c = comp(ang, p["v0"])
            scan_rows.append((label, [f"{ang:.2f}", vx_c, vy_c, f"{val:.2f}"], False))

    st.markdown(results_table(["Goal", "Angle θ (°)", "vₓ₀ (m/s)", "v_y₀ (m/s)",
                               "Maximum (m)"], scan_rows),
                unsafe_allow_html=True)
    st.caption("For the height rows, the maximum value is the apex height in metres.")

# ------------------------------------------------------------------
# Notes, collapsed by default
# ------------------------------------------------------------------
st.divider()
with st.expander("Model assumptions and integration method"):
    st.markdown(
        "- **Drag models:** no drag; linear drag, acceleration = -k(v - w); "
        "quadratic drag, acceleration = -c|v - w|(v - w), per unit mass.\n"
        "- **Wind:** a constant horizontal air velocity w (positive = tailwind). "
        "It acts only through drag, so the no-drag ball is unaffected by wind.\n"
        "- **Ground and bounces:** the ground is flat and rigid. At each impact the "
        "vertical velocity is reversed and multiplied by e. The horizontal velocity "
        "is unchanged, since there is no friction. Bouncing stops when the next "
        "bounce would rise less than 1 cm.\n"
        "- **Integration:** no drag and linear drag use exact arc solutions "
        "(linear drag finds the landing time by bisection). Quadratic drag uses "
        "4th-order Runge-Kutta with a 1 ms step in the trajectory and 2 ms in the "
        "angle scan, with the landing point interpolated inside the final step.\n"
        "- **Angle scan:** a grid of 1° or 0.5° steps, refined near the best angle "
        "to 0.02°."
    )

with st.expander("Show the equations (optional)"):
    st.latex(r"x(t) = x_0 + v_{x0}\,t \quad \text{(no drag)}")
    st.latex(r"y(t) = v_{y0}\,t - \tfrac{1}{2}g t^2 \quad \text{(no drag)}")
    st.latex(r"H = \frac{v_{y0}^2}{2g}, \qquad R = \frac{v_0^2 \sin 2\theta}{g}")
    st.latex(r"\dot v_x = -k(v_x - w), \qquad \dot v_y = -g - k\,v_y \quad \text{(linear drag)}")
    st.latex(r"\dot{\vec v} = -c\,|\vec v - \vec w|\,(\vec v - \vec w) - g\,\hat y \quad \text{(quadratic drag)}")
    st.latex(r"v_{\text{after}} = -e\,v_{\text{before}} \quad \text{(vertical, at each bounce)}")
