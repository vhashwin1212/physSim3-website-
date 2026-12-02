import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ------------------------------------------------------------------
# Constants, colours and plot fonts
# ------------------------------------------------------------------
G_EARTH = 9.81
MIN_BOUNCE_H = 0.01
MAX_ARCS = 10000
EPS = 1e-12
QUAD_DT = 0.001
SCAN_ARCS = 2000

C_NONE = "#2E7D32"
C_LIN = "#C62828"
C_QUAD = "#1565C0"
C_TEXT = "#263238"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

st.set_page_config(page_title="Projectile Lab", page_icon="🚀", layout="wide")


# ------------------------------------------------------------------
# Physics functions
# ------------------------------------------------------------------
def arc_apex(u, g, k):
    """Highest point of one flight arc launched upward at speed u."""
    if g <= EPS:
        return float("inf")

    if k < EPS:
        return u**2 / (2 * g)

    A = 1.0 + k * u / g
    return (g / k**2) * (A - 1.0 - np.log(A))


def drag_arc(x_start, vx_s, u, g, k, e, w=0.0, n_points=120):
    """One flight arc under linear drag F = -k(v - w), from ground level."""
    if k < EPS:
        t_land = 2.0 * u / g
        apex = u**2 / (2.0 * g)
        t = np.linspace(0.0, t_land, n_points)
        x = x_start + vx_s * t
        y = u * t - 0.5 * g * t**2
        u_next = e * u
        vx_next = vx_s
        vy_land = -u
    else:
        A = 1.0 + k * u / g
        lo, hi = 0.0, A

        for _ in range(100):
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

    end = dict(
        x_end=x[-1],
        apex=apex,
        u_next=u_next,
        vx_next=vx_next,
        t_land=t_land,
        vy_land=vy_land,
    )

    return t, x, y, end


def quad_arc(x_start, vx_s, u, g, c, e, w=0.0, dt=QUAD_DT):
    """One flight arc under quadratic drag a = -c|v - w|(v - w), using RK4."""
    if c < EPS:
        t_land = 2.0 * u / g
        tt = np.linspace(0.0, t_land, 120)

        return (
            x_start + vx_s * tt,
            u * tt - 0.5 * g * tt**2,
            dict(
                x_end=x_start + vx_s * t_land,
                apex=u * u / (2 * g),
                u_next=e * u,
                vx_next=vx_s,
                t_land=t_land,
                vy_land=-u,
            ),
        )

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

        vx3, vy3 = vx_c + 0.5 * dt * a2x, vya_c + 0.5 * dt * a2y
        a3x, a3y = acc(vx3, vy3)

        vx4, vy4 = vx_c + dt * a3x, vy_c + dt * a3y
        a4x, a4y = acc(vx4, vy4)

        x_n = x_c + dt * vx_c + dt * dt / 6.0 * (a1x + a2x + a3x)
        y_n = y_c + dt * vy_c + dt * dt / 6.0 * (a1y + a2y + a3y)
        vx_n = vx_c + dt / 6.0 * (a1x + 2 * a2x + 2 * a3x + a4x)
        vy_n = vy_c + dt / 6.0 * (a1y + 2 * a2y + 2 * a3y + a4y)

        if y_n < 0.0:
            frac = y_c / (y_c - y_n)
            x_land = x_c + frac * (x_n - x_c)
            xs.append(x_land)
            ys.append(0.0)

            vy_land = vy_c + frac * (vy_n - vy_c)
            vx_land = vx_c + frac * (vx_n - vx_c)
            t_land = (i + frac) * dt

            return (
                np.array(xs),
                np.array(ys),
                dict(
                    x_end=x_land,
                    apex=apex,
                    u_next=-e * vy_land,
                    vx_next=vx_land,
                    t_land=t_land,
                    vy_land=vy_land,
                ),
            )

        apex = max(apex, y_n)
        x_c, y_c, vx_c, vy_c = x_n, y_n, vx_n, vy_n
        xs.append(x_c)
        ys.append(y_c)

    return (
        np.array(xs),
        np.array(ys),
        dict(
            x_end=x_c,
            apex=apex,
            u_next=0.0,
            vx_next=vx_c,
            t_land=float("nan"),
            vy_land=float("nan"),
        ),
    )


def simulate_metrics(ang_deg, speed, g, e, k, w):
    """Return apex/range values for no-drag and linear-drag models."""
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
    """Vectorized RK4 scan for quadratic drag."""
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


def first_stats(end):
    """Flight time, apex and impact speed of the first flight."""
    return dict(
        t=end["t_land"],
        apex=end["apex"],
        v=math.hypot(end["vx_next"], end["vy_land"]),
    )


def run_simulation(v0, angle, g, e, k, c_q, w):
    """Full trajectories for no drag, linear drag and quadratic drag."""
    theta = np.radians(angle)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)
    quad_on = c_q >= EPS

    # 1. No drag; wind has no effect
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
    arcs_drag, info_drag = [], []
    first_lin = None
    u, vx_s, x_pos = vy0, vx0, 0.0

    while arc_apex(u, g, k) >= MIN_BOUNCE_H and len(arcs_drag) < MAX_ARCS:
        _, xd, yd, end = drag_arc(x_pos, vx_s, u, g, k, e, w=w)

        if first_lin is None:
            first_lin = first_stats(end)

        arcs_drag.append((xd, yd))
        info_drag.append((end["apex"], end["x_end"] - x_pos))

        x_pos = end["x_end"]
        vx_s = end["vx_next"]
        u = end["u_next"]

    n_bounces_drag = len(arcs_drag) - 1
    total_range_drag = x_pos

    # 3. Quadratic drag with wind
    arcs_quad, info_quad = [], []
    first_quad = None

    if quad_on:
        u, vx_s, x_pos = vy0, vx0, 0.0

        while True:
            xq, yq, end = quad_arc(x_pos, vx_s, u, g, c_q, e, w=w)

            if first_quad is None:
                first_quad = first_stats(end)

            arcs_quad.append((xq, yq))
            info_quad.append((end["apex"], end["x_end"] - x_pos))

            x_pos, vx_s = end["x_end"], end["vx_next"]
            u = end["u_next"]

            if (
                arc_apex(u, g, 0.0) < MIN_BOUNCE_H * 2.0
                or len(arcs_quad) >= MAX_ARCS
            ):
                break

        n_bounces_quad = len(arcs_quad) - 1
        total_range_quad = x_pos
    else:
        n_bounces_quad = n_bounces_nd
        total_range_quad = total_range_nd

    return dict(
        vx0=vx0,
        vy0=vy0,
        arcs_nd=arcs_nd,
        n_bounces_nd=n_bounces_nd,
        total_range_nd=total_range_nd,
        first_nd=first_nd,
        arcs_drag=arcs_drag,
        info_drag=info_drag,
        n_bounces_drag=n_bounces_drag,
        total_range_drag=total_range_drag,
        first_lin=first_lin,
        arcs_quad=arcs_quad,
        info_quad=info_quad,
        n_bounces_quad=n_bounces_quad,
        total_range_quad=total_range_quad,
        first_quad=first_quad,
    )


def best_from(vals, grid, col):
    i = int(np.argmax(vals[:, col]))
    return float(grid[i]), float(vals[i, col])


# ------------------------------------------------------------------
# Cached computations
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Running trajectories...")
def cached_run(v0, angle, g_mult, e, k, c_q, w):
    return run_simulation(v0, angle, g_mult * G_EARTH, e, k, c_q, w)


@st.cache_data(
    show_spinner="Scanning angles for the no-drag and linear-drag models..."
)
def cached_scan_basic(v0, g_mult, e, k, w, step):
    g = g_mult * G_EARTH
    grid = np.arange(step, 90.0 + 1e-9, step)

    vals = []
    progress = st.progress(
        0.0,
        text="Scanning launch angles for no-drag and linear-drag models...",
    )

    for idx, angle in enumerate(grid):
        vals.append(simulate_metrics(angle, v0, g, e, k, w))
        progress.progress((idx + 1) / len(grid))

    progress.empty()
    vals = np.array(vals)

    ang_r_nd, val_r_nd = best_from(vals, grid, 1)
    ang_h_nd, val_h_nd = best_from(vals, grid, 0)
    ang_h_d, val_h_d = best_from(vals, grid, 2)

    if k >= EPS:
        ang_r_d, val_r_d = best_from(vals, grid, 3)

        fine = np.arange(
            max(0.5, ang_r_d - 1.0),
            min(90.0, ang_r_d + 1.0) + 1e-9,
            0.02,
        )

        fine_vals = np.array(
            [simulate_metrics(a, v0, g, e, k, w) for a in fine]
        )
        a2, v2 = best_from(fine_vals, fine, 3)

        if v2 >= val_r_d:
            ang_r_d, val_r_d = a2, v2
    else:
        ang_r_d, val_r_d = ang_r_nd, val_r_nd

    return dict(
        grid=grid,
        vals=vals,
        ang_r_nd=ang_r_nd,
        val_r_nd=val_r_nd,
        ang_h_nd=ang_h_nd,
        val_h_nd=val_h_nd,
        ang_h_d=ang_h_d,
        val_h_d=val_h_d,
        ang_r_d=ang_r_d,
        val_r_d=val_r_d,
    )


@st.cache_data(
    show_spinner="Scanning angles for quadratic drag (slowest part)..."
)
def cached_scan_quad(v0, g_mult, e, c_q, w, step):
    g = g_mult * G_EARTH
    grid = np.arange(step, 90.0 + 1e-9, step)

    q_apex, q_range = scan_quadratic(grid, v0, g, c_q, e, w)
    qv = np.column_stack([q_apex, q_range])

    ang_h_q, val_h_q = best_from(qv, grid, 0)
    ang_r_q, val_r_q = best_from(qv, grid, 1)

    fine_q = np.arange(
        max(0.5, ang_r_q - 1.0),
        min(90.0, ang_r_q + 1.0) + 1e-9,
        0.02,
    )
    _, fr_q = scan_quadratic(fine_q, v0, g, c_q, e, w)

    iq = int(np.argmax(fr_q))
    if fr_q[iq] >= val_r_q:
        ang_r_q, val_r_q = float(fine_q[iq]), float(fr_q[iq])

    return dict(
        q_apex=q_apex,
        q_range=q_range,
        grid=grid,
        ang_r_q=ang_r_q,
        val_r_q=val_r_q,
        ang_h_q=ang_h_q,
        val_h_q=val_h_q,
    )


# ------------------------------------------------------------------
# Display helpers
# ------------------------------------------------------------------
def fmt(x, unit, nd=2):
    if x is None or not math.isfinite(x):
        return "—"
    return f"{x:.{nd}f} {unit}"


def big_card(col, title, color, total_range, first, n_bounces):
    """Summary card for one model."""
    first = first or {}
    tf = fmt(first.get("t"), "s")
    ap = fmt(first.get("apex"), "m")
    vi = fmt(first.get("v"), "m/s")

    col.markdown(
        f"""
<div style="border-left:6px solid {color}; background:#F7F9FB;
            border-radius:10px; padding:12px 16px; margin-bottom:8px;">
  <div style="color:{color}; font-weight:700; font-size:1.15rem;">{title}</div>
  <div style="font-size:2.2rem; font-weight:800; color:{C_TEXT};">
    {total_range:.2f} m
  </div>
  <div style="color:#607D8B; font-size:0.95rem;">
    total range, {n_bounces} bounce(s)
  </div>
  <div style="margin-top:10px; font-size:1.1rem; line-height:1.8; color:{C_TEXT};">
    Flight time: <b>{tf}</b><br>
    Apex height: <b>{ap}</b><br>
    Impact speed: <b>{vi}</b>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def annotate_landing(ax, x, label, color, slot):
    """Place landing labels in alternating vertical slots."""
    offsets = [22, 48, 74, 100]
    offset = offsets[slot % len(offsets)]

    ax.plot(x, 0, "s", color=color, ms=9, zorder=5)
    ax.annotate(
        label,
        (x, 0),
        textcoords="offset points",
        xytext=(-10, offset),
        ha="right",
        fontsize=10,
        color=color,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            fc="white",
            ec=color,
            alpha=0.85,
        ),
    )


def plot_trajectories(res, title, v0, angle, g, g_mult, e, k, c_q, w):
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=120)
    quad_on = c_q >= EPS
    vx0, vy0 = res["vx0"], res["vy0"]

    def alphas(n):
        return np.linspace(0.35, 1.0, max(n, 1))

    top = 0.0

    # No drag
    a_nd = alphas(len(res["arcs_nd"]))

    for i, (x_start, t_arc, u_i, h_i) in enumerate(res["arcs_nd"]):
        t = np.linspace(0.0, t_arc, 100)
        yy = u_i * t - 0.5 * g * t**2
        top = max(top, float(np.max(yy)))

        ax.plot(
            x_start + vx0 * t,
            yy,
            color=C_NONE,
            lw=1.8,
            alpha=a_nd[i],
            label="No drag" if i == 0 else None,
        )

    apex_nd = vy0**2 / (2 * g)
    ax.plot(
        vx0 * vy0 / g,
        apex_nd,
        marker="^",
        color=C_NONE,
        ms=8,
        ls="none",
        zorder=6,
    )

    # Linear drag
    a_d = alphas(len(res["arcs_drag"]))

    for i, (xd, yd) in enumerate(res["arcs_drag"]):
        top = max(top, float(np.max(yd)))
        ax.plot(
            xd,
            yd,
            color=C_LIN,
            lw=2.4,
            alpha=a_d[i],
            label=f"Linear drag (k = {k:g} 1/s)" if i == 0 else None,
        )

    if res["arcs_drag"]:
        xd, yd = res["arcs_drag"][0]
        j = int(np.argmax(yd))
        ax.plot(
            xd[j],
            yd[j],
            marker="^",
            color=C_LIN,
            ms=8,
            ls="none",
            zorder=6,
        )

    # Quadratic drag
    if quad_on and res["arcs_quad"]:
        a_q = alphas(len(res["arcs_quad"]))

        for i, (xq, yq) in enumerate(res["arcs_quad"]):
            top = max(top, float(np.max(yq)))
            ax.plot(
                xq,
                yq,
                color=C_QUAD,
                lw=2.0,
                alpha=a_q[i],
                label=f"Quadratic drag (c = {c_q:g} 1/m)" if i == 0 else None,
            )

        xq, yq = res["arcs_quad"][0]
        j = int(np.argmax(yq))
        ax.plot(
            xq[j],
            yq[j],
            marker="^",
            color=C_QUAD,
            ms=8,
            ls="none",
            zorder=6,
        )

    # Landing annotations
    slot = 0

    annotate_landing(
        ax,
        res["total_range_nd"],
        f"No drag: {res['n_bounces_nd']} bounces, "
        f"R = {res['total_range_nd']:.1f} m",
        C_NONE,
        slot,
    )
    slot += 1

    annotate_landing(
        ax,
        res["total_range_drag"],
        f"Linear drag: {res['n_bounces_drag']} bounces, "
        f"R = {res['total_range_drag']:.1f} m",
        C_LIN,
        slot,
    )
    slot += 1

    if quad_on:
        annotate_landing(
            ax,
            res["total_range_quad"],
            f"Quadratic drag: {res['n_bounces_quad']} bounces, "
            f"R = {res['total_range_quad']:.1f} m",
            C_QUAD,
            slot,
        )

    ax.plot([], [], "^", color="gray", label="Apex of first flight")
    ax.plot([], [], "s", color="gray", label="Final resting point")

    all_x = [0.0, res["total_range_nd"], res["total_range_drag"]]

    if quad_on:
        all_x.append(res["total_range_quad"])

    x_min, x_max = min(all_x), max(all_x)
    x_span = max(x_max - x_min, 1.0)

    ax.set_xlim(x_min - 0.05 * x_span, x_max + 0.05 * x_span)
    ax.set_ylim(0, max(top * 1.25, 1.0))

    ax.set_title(
        f"{title}\n"
        f"v0 = {v0:g} m/s at {angle:g}°,  g = {g:.2f} m/s²,  "
        f"e = {e:g},  k = {k:g} 1/s,  c = {c_q:g} 1/m,  w = {w:g} m/s"
    )
    ax.set_xlabel("Horizontal distance x (m)")
    ax.set_ylabel("Height y (m)")
    ax.axhline(0, color="gray", lw=1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()

    return fig


def plot_critical(basic, quad, v0, w, k, c_q):
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=120)
    grid, vals = basic["grid"], basic["vals"]

    ax.plot(grid, vals[:, 1], color=C_NONE, lw=2.2, label="Range R, no drag")
    ax.plot(
        grid,
        vals[:, 3],
        color=C_LIN,
        lw=2.2,
        label=f"Range R, linear drag (k = {k:g})",
    )
    ax.plot(
        grid,
        vals[:, 0],
        "--",
        color=C_NONE,
        lw=1.8,
        label="Max height H, no drag",
    )
    ax.plot(
        grid,
        vals[:, 2],
        "--",
        color=C_LIN,
        lw=1.8,
        label="Max height H, linear drag",
    )

    opt_points = [
        (basic["ang_r_nd"], basic["val_r_nd"], C_NONE),
        (basic["ang_r_d"], basic["val_r_d"], C_LIN),
        (basic["ang_h_nd"], basic["val_h_nd"], C_NONE),
        (basic["ang_h_d"], basic["val_h_d"], C_LIN),
    ]

    y_max = max(
        basic["val_r_nd"],
        basic["val_h_nd"],
        basic["val_r_d"],
    )

    if quad is not None:
        ax.plot(
            quad["grid"],
            quad["q_range"],
            color=C_QUAD,
            lw=2.2,
            label=f"Range R, quadratic drag (c = {c_q:g})",
        )
        ax.plot(
            quad["grid"],
            quad["q_apex"],
            "--",
            color=C_QUAD,
            lw=1.8,
            label="Max height H, quadratic drag",
        )

        opt_points += [
            (quad["ang_r_q"], quad["val_r_q"], C_QUAD),
            (quad["ang_h_q"], quad["val_h_q"], C_QUAD),
        ]
        y_max = max(y_max, quad["val_r_q"])

    for ang_b, val_b, c in opt_points:
        ax.plot(ang_b, val_b, "o", color=c, ms=8, zorder=5)
        ax.axvline(ang_b, color=c, lw=0.8, alpha=0.35)

    ax.set_title(
        "Range and max height vs launch angle\n"
        f"v0 = {v0:g} m/s,  w = {w:g} m/s  (circles mark the optima)"
    )
    ax.set_xlabel("Launch angle θ (degrees)")
    ax.set_ylabel("Range R or max height H (m)")
    ax.set_xlim(0, 92)
    ax.set_ylim(0, max(y_max, 1.0) * 1.15)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    """
<div style="background: linear-gradient(90deg, #1565C0, #2E7D32);
            padding: 18px 20px; border-radius: 14px; margin-bottom: 14px;">
  <div style="color: white; font-size: clamp(1.6rem, 5vw, 2.3rem);
              font-weight: 800; line-height: 1.2;">
    🚀 Projectile Lab
  </div>
  <div style="color: #E3F2FD; font-size: clamp(0.9rem, 2.5vw, 1.1rem);
              margin-top: 4px;">
    Bouncing projectiles with no drag, linear drag, quadratic drag and wind
  </div>
</div>
""",
    unsafe_allow_html=True,
)

st.caption(
    "Adjust the inputs in the sidebar, then press **Run simulation**. "
    "Angle scans are optional because they take longer."
)

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    with st.form("inputs"):
        st.header("Launch inputs")

        v0 = st.slider("Launch speed v0 (m/s)", 1.0, 50.0, 20.0, 0.5)
        angle = st.slider("Launch angle θ (degrees)", 1.0, 89.0, 45.0, 1.0)
        g_mult = st.slider(
            "Gravity (multiple of Earth g)", 0.1, 3.0, 1.0, 0.01
        )
        e = st.slider(
            "Restitution e (vertical speed kept per bounce)",
            0.0,
            0.95,
            0.6,
            0.05,
        )
        k = st.slider("Linear drag k (1/s)", 0.0, 1.0, 0.2, 0.01)
        c_q = st.slider(
            "Quadratic drag c (1/m)", 0.0, 0.05, 0.005, 0.0005
        )
        w = st.slider(
            "Wind w (m/s, + = tailwind)", -10.0, 10.0, 0.0, 0.5
        )

        st.header("What to show")

        show_traj_w = st.checkbox(
            "Figure 1: trajectories with wind", value=True
        )
        show_traj_nw = st.checkbox(
            "Figure 2: trajectories without wind", value=True
        )
        show_table = st.checkbox(
            "Summary cards and results table", value=True
        )
        show_scan = st.checkbox(
            "Figure 3: range and height vs angle", value=False
        )
        show_opt = st.checkbox("Best-angle table", value=False)

        st.header("Angle scan")

        scan_choice = st.selectbox(
            "Angle step (used by Figure 3 and the best-angle table)",
            [
                "1 degree (recommended)",
                "0.5 degree (slower, finer)",
            ],
        )

        st.caption(
            "The scan runs only after pressing Run simulation. "
            "Use 1° for normal exploration; use 0.5° only when you need a "
            "more precise optimum."
        )

        submitted = st.form_submit_button(
            "Run simulation", type="primary"
        )

# Run once on first load, then only when the button is pressed
if submitted or "ran_once" not in st.session_state:
    st.session_state["ran_once"] = True
    st.session_state["params"] = dict(
        v0=v0,
        angle=angle,
        g_mult=g_mult,
        e=e,
        k=k,
        c_q=c_q,
        w=w,
        show_traj_w=show_traj_w,
        show_traj_nw=show_traj_nw,
        show_table=show_table,
        show_scan=show_scan,
        show_opt=show_opt,
        step=1.0 if scan_choice.startswith("1") else 0.5,
    )

if "params" not in st.session_state:
    st.info("Set the inputs in the sidebar, then press Run simulation.")
    st.stop()

p = st.session_state["params"]
g = p["g_mult"] * G_EARTH
quad_on = p["c_q"] >= EPS
need_scan = p["show_scan"] or p["show_opt"]
need_traj = (
    p["show_traj_w"] or p["show_traj_nw"] or p["show_table"]
)

res_wind = None
res_nowind = None

if need_traj:
    res_wind = cached_run(
        p["v0"],
        p["angle"],
        p["g_mult"],
        p["e"],
        p["k"],
        p["c_q"],
        p["w"],
    )

# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------
if p["show_table"] and res_wind is not None:
    st.subheader("Summary for this launch (with wind)")

    cols = st.columns(3 if quad_on else 2)

    big_card(
        cols[0],
        "No drag",
        C_NONE,
        res_wind["total_range_nd"],
        res_wind.get("first_nd"),
        res_wind["n_bounces_nd"],
    )

    big_card(
        cols[1],
        "Linear drag",
        C_LIN,
        res_wind["total_range_drag"],
        res_wind.get("first_lin"),
        res_wind["n_bounces_drag"],
    )

    if quad_on:
        big_card(
            cols[2],
            "Quadratic drag",
            C_QUAD,
            res_wind["total_range_quad"],
            res_wind.get("first_quad"),
            res_wind["n_bounces_quad"],
        )

    st.caption(
        "Total range is the distance until the ball stops. Flight time, "
        "apex height and impact speed refer to the first flight, from "
        "launch to first landing. Impact speed is the speed at first contact."
    )

    base_range = res_wind["total_range_nd"]

    rows = [
        {
            "Model": "No drag",
            "Bounces": res_wind["n_bounces_nd"],
            "Total range (m)": round(res_wind["total_range_nd"], 2),
            "Change vs no drag": "—",
        },
        {
            "Model": f"Linear drag (k = {p['k']:g} 1/s)",
            "Bounces": res_wind["n_bounces_drag"],
            "Total range (m)": round(res_wind["total_range_drag"], 2),
            "Change vs no drag": (
                f"{100 * (res_wind['total_range_drag'] / base_range - 1):+.1f}%"
            ),
        },
    ]

    if quad_on:
        rows.append(
            {
                "Model": f"Quadratic drag (c = {p['c_q']:g} 1/m)",
                "Bounces": res_wind["n_bounces_quad"],
                "Total range (m)": round(res_wind["total_range_quad"], 2),
                "Change vs no drag": (
                    f"{100 * (res_wind['total_range_quad'] / base_range - 1):+.1f}%"
                ),
            }
        )

    st.table(rows)

    csv_data = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download results as CSV",
        data=csv_data,
        file_name="projectile_results.csv",
        mime="text/csv",
    )

    best_model = max(
        [
            ("No drag", res_wind["total_range_nd"]),
            ("Linear drag", res_wind["total_range_drag"]),
        ],
        key=lambda item: item[1],
    )

    if quad_on:
        best_model = max(
            best_model,
            ("Quadratic drag", res_wind["total_range_quad"]),
            key=lambda item: item[1],
        )

    st.success(
        f"For these settings, **{best_model[0]}** gives the greatest total "
        f"range: **{best_model[1]:.2f} m**."
    )

# ------------------------------------------------------------------
# Assumptions
# ------------------------------------------------------------------
with st.expander("Model assumptions and integration method"):
    st.markdown(
        "- **Drag models:** no drag; linear drag, acceleration = "
        "-k(v - w); quadratic drag, acceleration = "
        "-c|v - w|(v - w), per unit mass.\n"
        "- **Wind:** a constant horizontal air velocity w "
        "(positive = tailwind). It acts only through drag, so the no-drag "
        "ball is unaffected by wind.\n"
        "- **Ground and bounces:** the ground is flat and rigid. At each "
        "impact the vertical velocity is reversed and multiplied by e. The "
        "horizontal velocity is unchanged, since there is no friction. "
        "Bouncing stops when the next bounce would rise less than 1 cm.\n"
        "- **Integration:** no drag and linear drag use exact arc solutions. "
        "Linear drag finds the landing time by bisection. Quadratic drag "
        "uses fourth-order Runge-Kutta with a 1 ms step for the trajectory "
        "and 2 ms for the angle scan, with the landing point interpolated "
        "inside the final step.\n"
        "- **Angle scan:** a grid of 1° or 0.5° steps, refined near the "
        "best angle to 0.02°."
    )

# ------------------------------------------------------------------
# Figures 1 and 2
# ------------------------------------------------------------------
if p["show_traj_w"] and res_wind is not None:
    st.subheader("Figure 1: trajectories with wind")
    show(
        plot_trajectories(
            res_wind,
            "Figure 1: With wind",
            p["v0"],
            p["angle"],
            g,
            p["g_mult"],
            p["e"],
            p["k"],
            p["c_q"],
            p["w"],
        )
    )

if p["show_traj_nw"]:
    res_nowind = cached_run(
        p["v0"],
        p["angle"],
        p["g_mult"],
        p["e"],
        p["k"],
        p["c_q"],
        0.0,
    )

    st.subheader("Figure 2: trajectories without wind")
    show(
        plot_trajectories(
            res_nowind,
            "Figure 2: Without wind",
            p["v0"],
            p["angle"],
            g,
            p["g_mult"],
            p["e"],
            p["k"],
            p["c_q"],
            0.0,
        )
    )

# ------------------------------------------------------------------
# Angle scan
# ------------------------------------------------------------------
if need_scan:
    basic = cached_scan_basic(
        p["v0"],
        p["g_mult"],
        p["e"],
        p["k"],
        p["w"],
        p["step"],
    )

    quad = (
        cached_scan_quad(
            p["v0"],
            p["g_mult"],
            p["e"],
            p["c_q"],
            p["w"],
            p["step"],
        )
        if quad_on
        else None
    )

    if p["show_scan"]:
        st.subheader("Figure 3: range and max height vs launch angle")
        show(
            plot_critical(
                basic,
                quad,
                p["v0"],
                p["w"],
                p["k"],
                p["c_q"],
            )
        )

    if p["show_opt"]:
        st.subheader("Best angles")

        opt_rows = [
            {
                "Goal": "Max range, no drag",
                "Best angle θ (deg)": round(basic["ang_r_nd"], 2),
                "Maximum value (m)": round(basic["val_r_nd"], 2),
            },
            {
                "Goal": "Max height, no drag",
                "Best angle θ (deg)": round(basic["ang_h_nd"], 2),
                "Maximum value (m)": round(basic["val_h_nd"], 2),
            },
            {
                "Goal": "Max range, linear drag",
                "Best angle θ (deg)": round(basic["ang_r_d"], 2),
                "Maximum value (m)": round(basic["val_r_d"], 2),
            },
            {
                "Goal": "Max height, linear drag",
                "Best angle θ (deg)": round(basic["ang_h_d"], 2),
                "Maximum value (m)": round(basic["val_h_d"], 2),
            },
        ]

        if quad is not None:
            opt_rows.append(
                {
                    "Goal": "Max range, quadratic drag",
                    "Best angle θ (deg)": round(quad["ang_r_q"], 2),
                    "Maximum value (m)": round(quad["val_r_q"], 2),
                }
            )
            opt_rows.append(
                {
                    "Goal": "Max height, quadratic drag",
                    "Best angle θ (deg)": round(quad["ang_h_q"], 2),
                    "Maximum value (m)": round(quad["val_h_q"], 2),
                }
            )

        st.table(opt_rows)
        st.caption(
            "For 'Max height' rows, the maximum value is the height in metres."
        )

if not any(
    [
        p["show_traj_w"],
        p["show_traj_nw"],
        p["show_table"],
        need_scan,
    ]
):
    st.info(
        "Nothing is selected. Tick at least one output in the sidebar and "
        "press Run simulation."
    )
