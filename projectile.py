import math
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
G_EARTH = 9.81
MIN_BOUNCE_H = 0.01    # stop when a bounce would climb less than this (m)
MAX_ARCS = 10000       # safety cap
EPS = 1e-12            # below this, a drag coefficient counts as "off"
QUAD_DT = 0.001        # RK4 step for the single trajectory (s)
SCAN_ARCS = 2000       # arc cap during the angle scan

st.set_page_config(page_title="Projectile simulator", layout="wide")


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
    else:
        A = 1.0 + k * u / g
        lo, hi = 0.0, A
        for _ in range(100):                     # bisection for landing time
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

    end = dict(x_end=x[-1], apex=apex, u_next=u_next, vx_next=vx_next)
    return t, x, y, end


def quad_arc(x_start, vx_s, u, g, c, e, w=0.0, dt=QUAD_DT):
    """One flight arc under quadratic drag a = -c*|v - w|*(v - w), RK4."""
    if c < EPS:
        t_land = 2.0 * u / g
        tt = np.linspace(0.0, t_land, 120)
        return (x_start + vx_s * tt, u * tt - 0.5 * g * tt**2,
                dict(x_end=x_start + vx_s * t_land, apex=u * u / (2 * g),
                     u_next=e * u, vx_next=vx_s))

    def acc(vx_, vy_):
        vx_rel = vx_ - w
        v_rel = math.sqrt(vx_rel * vx_rel + vy_ * vy_)
        return -c * v_rel * vx_rel, -g - c * v_rel * vy_

    x_c, y_c, vx_c, vy_c = float(x_start), 0.0, float(vx_s), float(u)
    xs, ys = [x_c], [0.0]
    apex = 0.0
    for _ in range(int(400 / dt)):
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
            return (np.array(xs), np.array(ys),
                    dict(x_end=x_land, apex=apex,
                         u_next=-e * vy_land, vx_next=vx_land))
        apex = max(apex, y_n)
        x_c, y_c, vx_c, vy_c = x_n, y_n, vx_n, vy_n
        xs.append(x_c)
        ys.append(y_c)
    return (np.array(xs), np.array(ys),
            dict(x_end=x_c, apex=apex, u_next=0.0, vx_next=vx_c))


def simulate_metrics(ang_deg, speed, g, e, k, w):
    """(apex_nd, range_nd, apex_drag, range_drag) for one launch angle."""
    th = np.radians(ang_deg)
    vxc, vyc = speed * np.cos(th), speed * np.sin(th)

    # no drag: wind has no effect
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

    # linear drag with wind
    throw_apex_d = arc_apex(vyc, g, k)
    next_apex = throw_apex_d
    u, vx_s, x_pos, cnt = vyc, vxc, 0.0, 0
    while next_apex >= MIN_BOUNCE_H and cnt < SCAN_ARCS:
        end = drag_arc(x_pos, vx_s, u, g, k, e, w=w, n_points=2)[3]
        x_pos, vx_s, u = end['x_end'], end['vx_next'], end['u_next']
        next_apex = arc_apex(u, g, k)
        cnt += 1
    range_d = x_pos

    return apex_nd, range_nd, throw_apex_d, range_d


def scan_quadratic(angles_deg, speed, g, c, e, w, dt=0.002):
    """Ranges and throw apexes for many angles at once (vectorized RK4).
    Returns (apexes, ranges)."""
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


def run_simulation(v0, angle, g, e, k, c_q, w):
    """Full trajectories for all three models with wind w."""
    theta = np.radians(angle)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)
    quad_on = c_q >= EPS

    # 1. No drag: wind has no effect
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

    # 2. Linear drag
    arcs_drag, info_drag = [], []
    u, vx_s, x_pos = vy0, vx0, 0.0
    while arc_apex(u, g, k) >= MIN_BOUNCE_H and len(arcs_drag) < MAX_ARCS:
        _, xd, yd, end = drag_arc(x_pos, vx_s, u, g, k, e, w=w)
        arcs_drag.append((xd, yd))
        info_drag.append((end['apex'], end['x_end'] - x_pos))
        x_pos = end['x_end']
        vx_s = end['vx_next']
        u = end['u_next']
    n_bounces_drag = len(arcs_drag) - 1
    total_range_drag = x_pos

    # 3. Quadratic drag
    arcs_quad, info_quad = [], []
    if quad_on:
        u, vx_s, x_pos = vy0, vx0, 0.0
        while True:
            xq, yq, end = quad_arc(x_pos, vx_s, u, g, c_q, e, w=w)
            arcs_quad.append((xq, yq))
            info_quad.append((end['apex'], end['x_end'] - x_pos))
            x_pos, vx_s = end['x_end'], end['vx_next']
            u = end['u_next']
            if arc_apex(u, g, 0.0) < MIN_BOUNCE_H or len(arcs_quad) >= MAX_ARCS:
                break
        n_bounces_quad = len(arcs_quad) - 1
        total_range_quad = x_pos
    else:
        n_bounces_quad = n_bounces_nd
        total_range_quad = total_range_nd

    return dict(
        vx0=vx0, vy0=vy0,
        arcs_nd=arcs_nd, n_bounces_nd=n_bounces_nd, total_range_nd=total_range_nd,
        arcs_drag=arcs_drag, info_drag=info_drag,
        n_bounces_drag=n_bounces_drag, total_range_drag=total_range_drag,
        arcs_quad=arcs_quad, info_quad=info_quad,
        n_bounces_quad=n_bounces_quad, total_range_quad=total_range_quad,
    )


def best_from(vals, grid, col):
    i = int(np.argmax(vals[:, col]))
    return float(grid[i]), float(vals[i, col])


# ------------------------------------------------------------------
# Cached computations (Streamlit reruns the script on every slider move,
# so caching keeps repeated visits fast)
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Running the trajectories...")
def cached_run(v0, angle, g_mult, e, k, c_q, w):
    g = g_mult * G_EARTH
    return run_simulation(v0, angle, g, e, k, c_q, w)


@st.cache_data(show_spinner="Scanning launch angles (this can take a while)...")
def cached_scan(v0, g_mult, e, k, c_q, w):
    g = g_mult * G_EARTH
    coarse_grid = np.arange(0.5, 90.001, 0.5)
    coarse_vals = np.array(
        [simulate_metrics(a, v0, g, e, k, w) for a in coarse_grid])

    ang_r_nd, val_r_nd = best_from(coarse_vals, coarse_grid, 1)
    ang_h_nd, val_h_nd = best_from(coarse_vals, coarse_grid, 0)
    ang_h_d, val_h_d = best_from(coarse_vals, coarse_grid, 2)

    if k >= EPS:
        ang_r_d, val_r_d = best_from(coarse_vals, coarse_grid, 3)
        fine = np.arange(max(0.5, ang_r_d - 1.0),
                         min(90.0, ang_r_d + 1.0) + 1e-9, 0.02)
        fine_vals = np.array([simulate_metrics(a, v0, g, e, k, w) for a in fine])
        a2, v2 = best_from(fine_vals, fine, 3)
        if v2 >= val_r_d:
            ang_r_d, val_r_d = a2, v2
    else:
        ang_r_d, val_r_d = ang_r_nd, val_r_nd

    out = dict(coarse_grid=coarse_grid, coarse_vals=coarse_vals,
               ang_r_nd=ang_r_nd, val_r_nd=val_r_nd,
               ang_h_nd=ang_h_nd, val_h_nd=val_h_nd,
               ang_h_d=ang_h_d, val_h_d=val_h_d,
               ang_r_d=ang_r_d, val_r_d=val_r_d,
               q_apex=None, q_range=None,
               ang_r_q=None, val_r_q=None, ang_h_q=None, val_h_q=None)

    if c_q >= EPS:
        q_apex, q_range = scan_quadratic(coarse_grid, v0, g, c_q, e, w)
        qv = np.column_stack([q_apex, q_range])
        ang_h_q, val_h_q = best_from(qv, coarse_grid, 0)
        ang_r_q, val_r_q = best_from(qv, coarse_grid, 1)
        fine_q = np.arange(max(0.5, ang_r_q - 1.0),
                           min(90.0, ang_r_q + 1.0) + 1e-9, 0.02)
        _, fr_q = scan_quadratic(fine_q, v0, g, c_q, e, w)
        iq = int(np.argmax(fr_q))
        if fr_q[iq] >= val_r_q:
            ang_r_q, val_r_q = float(fine_q[iq]), float(fr_q[iq])
        out.update(q_apex=q_apex, q_range=q_range, ang_r_q=ang_r_q,
                   val_r_q=val_r_q, ang_h_q=ang_h_q, val_h_q=val_h_q)
    return out


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------
def plot_trajectories(res, title, v0, angle, g, g_mult, e, k, c_q, w):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    quad_on = c_q >= EPS
    vx0 = res['vx0']

    colors_nd = plt.cm.viridis(np.linspace(0.0, 0.85, len(res['arcs_nd'])))
    for i, (x_start, t_arc, u_i, h_i) in enumerate(res['arcs_nd']):
        t = np.linspace(0.0, t_arc, 100)
        ax.plot(x_start + vx0 * t, u_i * t - 0.5 * g * t**2,
                color=colors_nd[i], lw=1.8, alpha=0.55,
                label='without drag' if i == 0 else None)

    colors_d = plt.cm.Reds(np.linspace(0.45, 0.9, max(len(res['arcs_drag']), 1)))
    for i, (xd, yd) in enumerate(res['arcs_drag']):
        ax.plot(xd, yd, color=colors_d[i], lw=2.4,
                label=f'linear drag (k = {k:g} 1/s)' if i == 0 else None)

    if quad_on:
        colors_q = plt.cm.Blues(np.linspace(0.45, 0.9, len(res['arcs_quad'])))
        for i, (xq, yq) in enumerate(res['arcs_quad']):
            ax.plot(xq, yq, color=colors_q[i], lw=2.0,
                    label=f'quadratic drag (c = {c_q:g} 1/m)' if i == 0 else None)

    ax.plot(res['total_range_nd'], 0, 's', color=colors_nd[-1], ms=9, zorder=5)
    ax.annotate(f"no drag: {res['n_bounces_nd']} bounces, "
                f"range {res['total_range_nd']:.1f} m",
                (res['total_range_nd'], 0), textcoords='offset points',
                xytext=(-10, 22), ha='right', fontsize=9, color=colors_nd[-1])

    ax.plot(res['total_range_drag'], 0, 's', color=colors_d[-1], ms=9, zorder=6)
    ax.annotate(f"linear drag: {res['n_bounces_drag']} bounces, "
                f"range {res['total_range_drag']:.1f} m",
                (res['total_range_drag'], 0), textcoords='offset points',
                xytext=(-10, 48), ha='right', fontsize=9, color=colors_d[-1])

    if quad_on:
        ax.plot(res['total_range_quad'], 0, 's', color=colors_q[-1], ms=9, zorder=7)
        ax.annotate(f"quadratic drag: {res['n_bounces_quad']} bounces, "
                    f"range {res['total_range_quad']:.1f} m",
                    (res['total_range_quad'], 0), textcoords='offset points',
                    xytext=(-10, 74), ha='right', fontsize=9, color=colors_q[-1])

    all_x = [0.0, res['total_range_nd'], res['total_range_drag'],
             res['total_range_quad']]
    x_min, x_max = min(all_x), max(all_x)
    x_span = max(x_max - x_min, 1.0)

    ax.set_title(f'{title}\n'
                 f'Launched at {angle:g} degrees, speed {v0:g} m/s, '
                 f'wind w = {w:g} m/s\n'
                 f'e = {e:g} per bounce, gravity = {g_mult:g} x Earth g '
                 f'= {g:.2f} m/s$^2$')
    ax.set_xlabel('Horizontal distance x (m)')
    ax.set_ylabel('Height y (m)')
    ax.axhline(0, color='gray', lw=1)
    ax.set_xlim(x_min - 0.05 * x_span, x_max + 0.05 * x_span)
    ax.set_ylim(0, res['arcs_nd'][0][3] * 1.2)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    fig.tight_layout()
    return fig


def plot_critical(scan, v0, w, k, c_q):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    grid = scan['coarse_grid']
    vals = scan['coarse_vals']
    ax.plot(grid, vals[:, 1], color='tab:green', label='total range, no drag')
    ax.plot(grid, vals[:, 3], color='tab:red', label=f'total range, drag k = {k:g}')
    ax.plot(grid, vals[:, 0], '--', color='tab:blue', label='max height, no drag')
    ax.plot(grid, vals[:, 2], '--', color='tab:orange', label='max height, linear drag')
    if c_q >= EPS:
        ax.plot(grid, scan['q_range'], color='tab:purple',
                label=f'total range, quadratic drag c = {c_q:g}')
        ax.plot(grid, scan['q_apex'], '-.', color='slategray',
                label='max height, quadratic drag')

    opt_points = [(scan['ang_r_nd'], scan['val_r_nd'], 'tab:green'),
                  (scan['ang_r_d'], scan['val_r_d'], 'tab:red'),
                  (scan['ang_h_nd'], scan['val_h_nd'], 'tab:blue'),
                  (scan['ang_h_d'], scan['val_h_d'], 'tab:orange')]
    if c_q >= EPS:
        opt_points += [(scan['ang_r_q'], scan['val_r_q'], 'tab:purple'),
                       (scan['ang_h_q'], scan['val_h_q'], 'slategray')]
    for ang_b, val_b, c in opt_points:
        ax.plot(ang_b, val_b, 'o', color=c, ms=7, zorder=5)
        ax.axvline(ang_b, color=c, lw=0.8, alpha=0.4)

    ax.set_title(f'Range and height vs launch angle (v0 = {v0:g} m/s, w = {w:g} m/s)\n'
                 '(circles = optima)')
    ax.set_xlabel('Launch angle (degrees)')
    ax.set_ylabel('Distance or height (m)')
    ax.set_xlim(0, 92)
    y_max = max(scan['val_r_nd'], scan['val_h_nd'], scan['val_r_d'],
                scan['val_r_q'] if c_q >= EPS else 0.0)
    ax.set_ylim(0, max(y_max, 1.0) * 1.15)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Sidebar inputs (replace the old input() prompts)
# ------------------------------------------------------------------
st.title("Projectile with bounces, drag and wind")

with st.sidebar:
    st.header("Inputs")
    v0 = st.slider("Launch speed v0 (m/s)", 1.0, 50.0, 20.0, 0.5)
    angle = st.slider("Launch angle (degrees)", 1.0, 89.0, 45.0, 1.0)
    g_mult = st.slider("Gravity (multiple of Earth g)", 0.1, 3.0, 1.0, 0.01)
    e = st.slider("Vertical speed kept per bounce (e)", 0.0, 0.95, 0.6, 0.05)
    k = st.slider("Linear drag k (1/s)", 0.0, 1.0, 0.2, 0.01)
    c_q = st.slider("Quadratic drag c (1/m)", 0.0, 0.05, 0.005, 0.0005)
    w = st.slider("Wind w (m/s, + = tailwind)", -10.0, 10.0, 0.0, 0.5)

g = g_mult * G_EARTH
quad_on = c_q >= EPS

# ------------------------------------------------------------------
# Figure 1 and 2: trajectories with and without wind
# ------------------------------------------------------------------
res_wind = cached_run(v0, angle, g_mult, e, k, c_q, w)
res_nowind = cached_run(v0, angle, g_mult, e, k, c_q, 0.0)

st.subheader("Trajectories with wind")
st.pyplot(plot_trajectories(res_wind, f'FIGURE 1: WITH WIND (w = {w:g} m/s)',
                            v0, angle, g, g_mult, e, k, c_q, w))

st.subheader("Trajectories without wind")
st.pyplot(plot_trajectories(res_nowind, 'FIGURE 2: WITHOUT WIND (w = 0 m/s)',
                            v0, angle, g, g_mult, e, k, c_q, 0.0))

# ------------------------------------------------------------------
# Results table for the chosen launch
# ------------------------------------------------------------------
st.subheader("Results for this launch (with wind)")
rows = [
    {"Model": "No drag", "Bounces": res_wind['n_bounces_nd'],
     "Total range (m)": round(res_wind['total_range_nd'], 2)},
    {"Model": f"Linear drag (k = {k:g})", "Bounces": res_wind['n_bounces_drag'],
     "Total range (m)": round(res_wind['total_range_drag'], 2)},
]
if quad_on:
    rows.append({"Model": f"Quadratic drag (c = {c_q:g})",
                 "Bounces": res_wind['n_bounces_quad'],
                 "Total range (m)": round(res_wind['total_range_quad'], 2)})
st.table(rows)

if k < EPS:
    st.caption("Linear drag is off (k = 0), so it matches the no-drag run.")
if not quad_on:
    st.caption("Quadratic drag is off (c = 0).")

# ------------------------------------------------------------------
# Figure 3: optimum-angle scan
# ------------------------------------------------------------------
st.subheader("Figure 3: critical values (best angles)")
st.caption("The scan runs every angle from 0 to 90 degrees. The first load for "
           "new slider values can take a minute, especially with quadratic drag on.")

scan = cached_scan(v0, g_mult, e, k, c_q, w)
st.pyplot(plot_critical(scan, v0, w, k, c_q))

opt_rows = [
    {"Goal": "Max range, no drag", "Best angle (deg)": round(scan['ang_r_nd'], 2),
     "Max range (m)": round(scan['val_r_nd'], 2)},
    {"Goal": "Max height, no drag", "Best angle (deg)": round(scan['ang_h_nd'], 2),
     "Max range (m)": round(scan['val_h_nd'], 2)},
    {"Goal": "Max range, linear drag", "Best angle (deg)": round(scan['ang_r_d'], 2),
     "Max range (m)": round(scan['val_r_d'], 2)},
    {"Goal": "Max height, linear drag", "Best angle (deg)": round(scan['ang_h_d'], 2),
     "Max range (m)": round(scan['val_h_d'], 2)},
]
if quad_on:
    opt_rows.append({"Goal": "Max range, quadratic drag",
                     "Best angle (deg)": round(scan['ang_r_q'], 2),
                     "Max range (m)": round(scan['val_r_q'], 2)})
    opt_rows.append({"Goal": "Max height, quadratic drag",
                     "Best angle (deg)": round(scan['ang_h_q'], 2),
                     "Max range (m)": round(scan['val_h_q'], 2)})
st.table(opt_rows)
st.caption("For 'Max height' rows, the value column is the height in metres, "
           "not the range.")
