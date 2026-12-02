"""
Bouncing projectile with optional linear air drag, F = -k*(v - w),
quadratic drag, and a constant horizontal wind speed w (m/s).

Generates 3 separate single-axes figures:
  1. Figure 1: With Wind (w)    - all 3 drag trajectories overlaid on 1 plot
  2. Figure 2: Without Wind (0) - all 3 drag trajectories overlaid on 1 plot
  3. Figure 3: Critical Values  - original range & height vs launch angle plot
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# 1. Constants & Input Helper
# ------------------------------------------------------------------
G_EARTH      = 9.81    # gravitational acceleration on Earth (m/s^2)
MIN_BOUNCE_H = 0.01    # stop when a bounce would climb less than this (m)
MAX_ARCS     = 10000   # safety cap for extreme parameter values
EPS          = 1e-12   # k below this counts as "no drag"
QUAD_DT      = 0.001   # RK4 step (s)
SCAN_ARCS    = 2000    # arc cap during the scan


def ask_float(prompt, default):
    """Ask for a number; Enter alone keeps the default."""
    try:
        raw = input(f'{prompt} [{default}]: ').strip()
    except EOFError:
        raw = ''
    if raw == '':
        return default
    try:
        return float(raw)
    except ValueError:
        print(f'   "{raw}" is not a number, using {default} instead')
        return default


def arc_apex(u, g, k):
    """Highest point of one flight arc launched upward at speed u."""
    if k < EPS:
        return u**2 / (2 * g)
    A = 1.0 + k * u / g
    return (g / k**2) * (A - 1.0 - np.log(A))


def drag_arc(x_start, vx_s, u, g, k, e, w=0.0, n_points=120):
    """One full flight arc launched from ground level at (x_start, 0)
    with velocity (vx_s, u) in horizontal wind w."""
    if k < EPS:
        t_land = 2.0 * u / g
        apex   = u**2 / (2.0 * g)
        t = np.linspace(0.0, t_land, n_points)
        x = x_start + (vx_s + w) * t
        y = u * t - 0.5 * g * t**2
        u_next  = e * u
        vx_next = vx_s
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
        apex   = (g / k**2) * (A - 1.0 - np.log(A))

        t = np.linspace(0.0, t_land, n_points)
        x = x_start + w * t + ((vx_s - w) / k) * (1.0 - np.exp(-k * t))
        y = ((u + g / k) / k) * (1.0 - np.exp(-k * t)) - (g / k) * t
        vy_land = (u + g / k) * np.exp(-k * t_land) - g / k
        u_next  = -e * vy_land
        vx_next = w + (vx_s - w) * np.exp(-k * t_land)

    end = dict(x_end=x[-1], apex=apex, u_next=u_next, vx_next=vx_next)
    return t, x, y, end


def quad_arc(x_start, vx_s, u, g, c, e, w=0.0, dt=QUAD_DT):
    """One full flight arc under quadratic drag with wind w, RK4-integrated."""
    if c < EPS:
        t_land = 2.0 * u / g
        tt = np.linspace(0.0, t_land, 120)
        return (x_start + (vx_s + w) * tt, u * tt - 0.5 * g * tt**2,
                dict(x_end=x_start + (vx_s + w) * t_land, apex=u * u / (2 * g),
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
        if y_n < 0.0:
            frac = y_c / (y_c - y_n)
            x_land = x_c + frac * (x_n - x_c)
            xs.append(x_land); ys.append(0.0)
            vy_land = vy_c + frac * (vy_n - vy_c)
            vx_land = vx_c + frac * (vx_n - vx_c)
            return (np.array(xs), np.array(ys),
                    dict(x_end=x_land, apex=apex,
                         u_next=-e * vy_land, vx_next=vx_land))
        apex = max(apex, y_n)
        x_c, y_c, vx_c, vy_c = x_n, y_n, vx_n, vy_n
        xs.append(x_c); ys.append(y_c)
    return (np.array(xs), np.array(ys),
            dict(x_end=x_c, apex=apex, u_next=0.0, vx_next=vx_c))


def run_simulation(v0, angle, g, e, k, c_q, w):
    """Runs no-drag, linear-drag, and quadratic-drag trajectories for wind w."""
    theta = np.radians(angle)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)
    quad_on = c_q >= EPS

    # 1. No drag
    t0 = 2 * vy0 / g
    arcs_nd = [(0.0, t0, vy0, vy0**2 / (2 * g))]
    u = e * vy0
    x_pos = (vx0 + w) * t0
    while arc_apex(u, g, 0.0) >= MIN_BOUNCE_H and len(arcs_nd) < MAX_ARCS:
        arcs_nd.append((x_pos, 2 * u / g, u, u**2 / (2 * g)))
        x_pos += (vx0 + w) * (2 * u / g)
        u *= e
    n_bounces_nd = len(arcs_nd) - 1
    total_range_nd = x_pos

    # 2. Linear drag
    arcs_drag = []
    info_drag = []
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
    if quad_on:
        arcs_quad = []
        info_quad = []
        u, vx_s, x_pos = vy0, vx0, 0.0
        while True:
            xq, yq, end = quad_arc(x_pos, vx_s, u, g, c_q, e, w=w)
            arcs_quad.append((xq, yq))
            info_quad.append((end['apex'], end['x_end'] - x_pos))
            x_pos, vx_s = end['x_end'], end['vx_next']
            u = end['u_next']
            if (arc_apex(u, g, 0.0) < MIN_BOUNCE_H
                    or len(arcs_quad) >= MAX_ARCS):
                break
        n_bounces_quad = len(arcs_quad) - 1
        total_range_quad = x_pos
    else:
        arcs_quad = []
        info_quad = []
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


def plot_single_trajectory_figure(res, title_tag, v0, angle, g_mult, g, e, k, c_q, w, filename):
    """Plots all 3 models overlaid on ONE single plot, just like the original code."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5), constrained_layout=True)
    quad_on = c_q >= EPS

    arcs_nd = res['arcs_nd']
    arcs_drag = res['arcs_drag']
    arcs_quad = res['arcs_quad']
    vx0 = res['vx0']

    total_range_nd = res['total_range_nd']
    total_range_drag = res['total_range_drag']
    total_range_quad = res['total_range_quad']

    colors_nd = plt.cm.viridis(np.linspace(0.0, 0.85, len(arcs_nd)))
    for i, (x_start, t_arc, u_i, h_i) in enumerate(arcs_nd):
        t = np.linspace(0.0, t_arc, 100)
        ax.plot(x_start + (vx0 + w) * t, u_i * t - 0.5 * g * t**2,
                color=colors_nd[i], lw=1.8, alpha=0.55,
                label='without drag' if i == 0 else None)

    colors_d = plt.cm.Reds(np.linspace(0.45, 0.9, len(arcs_drag)))
    for i, (xd, yd) in enumerate(arcs_drag):
        ax.plot(xd, yd, color=colors_d[i], lw=2.4,
                label=f'linear drag (k = {k:g} 1/s)' if i == 0 else None)

    if quad_on:
        colors_q = plt.cm.Blues(np.linspace(0.45, 0.9, len(arcs_quad)))
        for i, (xq, yq) in enumerate(arcs_quad):
            ax.plot(xq, yq, color=colors_q[i], lw=2.0,
                    label=f'quadratic drag (c = {c_q:g} 1/m)' if i == 0 else None)

    # Resting points of the balls
    ax.plot(total_range_nd, 0, 's', color=colors_nd[-1], ms=9, zorder=5)
    ax.annotate(f"no drag: {res['n_bounces_nd']} bounces, range {total_range_nd:.1f} m",
                (total_range_nd, 0), textcoords='offset points',
                xytext=(-10, 22), ha='right', fontsize=9, color=colors_nd[-1])

    ax.plot(total_range_drag, 0, 's', color=colors_d[-1], ms=9, zorder=6)
    ax.annotate(f"linear drag: {res['n_bounces_drag']} bounces, range {total_range_drag:.1f} m",
                (total_range_drag, 0), textcoords='offset points',
                xytext=(-10, 48), ha='right', fontsize=9, color=colors_d[-1])

    if quad_on:
        ax.plot(total_range_quad, 0, 's', color=colors_q[-1], ms=9, zorder=7)
        ax.annotate(f"quadratic drag: {res['n_bounces_quad']} bounces, "
                    f"range {total_range_quad:.1f} m",
                    (total_range_quad, 0), textcoords='offset points',
                    xytext=(-10, 74), ha='right', fontsize=9, color=colors_q[-1])

    all_x = [0.0, total_range_nd, total_range_drag, total_range_quad]
    x_min, x_max = min(all_x), max(all_x)
    x_span = max(x_max - x_min, 1.0)

    ax.set_title(f'{title_tag}\n'
                 f'Ball launched at {angle:g} degrees with speed {v0:g} m/s, '
                 f'wind w = {w:g} m/s\n'
                 f'e = {e:g} per bounce, gravity = {g_mult:g} x Earth g = {g:.2f} m/s$^2$')
    ax.set_xlabel('Horizontal distance x (m)')
    ax.set_ylabel('Height y (m)')
    ax.axhline(0, color='gray', lw=1)
    ax.axvline(0, color='gray', lw=0.8, ls=':')
    ax.set_xlim(x_min - 0.05 * x_span, x_max + 0.05 * x_span)
    ax.set_ylim(0, arcs_nd[0][3] * 1.2)
    ax.grid(alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)

    plt.savefig(filename, dpi=150)
    plt.show()


# ------------------------------------------------------------------
# Main Execution & User Inputs
# ------------------------------------------------------------------
print('=== Bouncing projectile launcher (with optional air drag & wind) ===')
v0     = ask_float('Launch speed (m/s)', 20.0)
angle  = ask_float('Launch angle (degrees)', 45.0)
g_mult = ask_float('Gravity in multiples of Earth g '
                   '(1 = Earth, 0.17 = Moon, 0.38 = Mars)', 1.0)
e      = ask_float('Fraction of vertical speed kept per bounce '
                   '(restitution, e.g. 0.6)', 0.6)
k      = ask_float('Drag coefficient k in F = -k*(v - w), per unit mass (1/s)', 0.2)
c_q    = ask_float('Quadratic drag coefficient c in a = -c*|v - w|*(v - w), per unit '
                   'mass (1/m; 0.005 ~ a baseball, 0 = off)', 0.005)
w      = ask_float('Horizontal wind speed w (m/s; positive = tailwind)', 0.0)

if v0 <= 0:
    print('   Speed must be positive - using 20 m/s')
    v0 = 20.0
if not 0 < angle < 90:
    print('   Angle must be between 0 and 90 degrees - using 45')
    angle = 45.0
if g_mult <= 0:
    print('   Gravity multiplier must be positive - using 1.0 (Earth)')
    g_mult = 1.0
if not 0 <= e < 1:
    print('   Restitution must be in [0, 1) - e = 1 would never stop. Using 0.6')
    e = 0.6
if k < 0:
    print('   Drag coefficient cannot be negative - using 0.2')
    k = 0.2
if c_q < 0:
    print('   Quadratic drag coefficient cannot be negative - using 0.005')
    c_q = 0.005
QUAD_ON = c_q >= EPS
g = g_mult * G_EARTH

print(f'\nLaunching: {v0:g} m/s at {angle:g} degrees, '
      f'g = {g_mult:g} x Earth g = {g:.2f} m/s^2, e = {e:g}, '
      f'k = {k:g} 1/s, c = {c_q:g} 1/m, w = {w:g} m/s\n')

# ------------------------------------------------------------------
# FIGURE 1: WITH WIND (all 3 models on a single plot)
# ------------------------------------------------------------------
res_wind = run_simulation(v0, angle, g, e, k, c_q, w=w)
plot_single_trajectory_figure(
    res_wind, f'FIGURE 1: WITH WIND (w = {w:g} m/s)',
    v0, angle, g_mult, g, e, k, c_q, w=w, filename='figure1_with_wind.png'
)

# ------------------------------------------------------------------
# FIGURE 2: WITHOUT WIND (all 3 models on a single plot)
# ------------------------------------------------------------------
res_nowind = run_simulation(v0, angle, g, e, k, c_q, w=0.0)
plot_single_trajectory_figure(
    res_nowind, 'FIGURE 2: WITHOUT WIND (w = 0 m/s)',
    v0, angle, g_mult, g, e, k, c_q, w=0.0, filename='figure2_without_wind.png'
)

# ------------------------------------------------------------------
# 3. Optimum-angle scan (for the given wind w)
# ------------------------------------------------------------------
def simulate_metrics(ang_deg, speed=None):
    if speed is None:
        speed = v0
    th = np.radians(ang_deg)
    vxc, vyc = speed * np.cos(th), speed * np.sin(th)

    apex_nd = vyc**2 / (2 * g)
    u, x_pos, cnt = vyc, 0.0, 0
    if apex_nd >= MIN_BOUNCE_H:
        x_pos = (vxc + w) * (2 * u / g)
        u *= e
        while arc_apex(u, g, 0.0) >= MIN_BOUNCE_H and cnt < SCAN_ARCS:
            x_pos += (vxc + w) * (2 * u / g)
            u *= e
            cnt += 1
    range_nd = x_pos

    throw_apex_d = arc_apex(vyc, g, k)
    next_apex    = throw_apex_d
    u, vx_s, x_pos, cnt = vyc, vxc, 0.0, 0
    while next_apex >= MIN_BOUNCE_H and cnt < SCAN_ARCS:
        end = drag_arc(x_pos, vx_s, u, g, k, e, w=w, n_points=2)[3]
        x_pos, vx_s, u = end['x_end'], end['vx_next'], end['u_next']
        next_apex = arc_apex(u, g, k)
        cnt += 1
    range_d = x_pos

    return apex_nd, range_nd, throw_apex_d, range_d


def best_from(vals, grid, col):
    i = int(np.argmax(vals[:, col]))
    return grid[i], vals[i, col]


print('Scanning launch angles 0-90 degrees for the optima ...', end='', flush=True)
coarse_grid = np.arange(0.5, 90.001, 0.5)
coarse_vals = np.array([simulate_metrics(a) for a in coarse_grid])

ang_r_nd, val_r_nd = best_from(coarse_vals, coarse_grid, 1)
ang_h_nd, val_h_nd = best_from(coarse_vals, coarse_grid, 0)
ang_h_d,  val_h_d  = best_from(coarse_vals, coarse_grid, 2)

if abs(w) >= EPS:
    fine_nd = np.arange(max(0.5, ang_r_nd - 1.0), min(90.0, ang_r_nd + 1.0) + 1e-9, 0.02)
    fine_vals_nd = np.array([simulate_metrics(a) for a in fine_nd])
    a_nd2, v_nd2 = best_from(fine_vals_nd, fine_nd, 1)
    if v_nd2 >= val_r_nd:
        ang_r_nd, val_r_nd = a_nd2, v_nd2

if k >= EPS:
    ang_r_d, val_r_d = best_from(coarse_vals, coarse_grid, 3)
    fine = np.arange(max(0.5, ang_r_d - 1.0), min(90.0, ang_r_d + 1.0) + 1e-9, 0.02)
    fine_vals = np.array([simulate_metrics(a) for a in fine])
    a2, v2 = best_from(fine_vals, fine, 3)
    if v2 >= val_r_d:
        ang_r_d, val_r_d = a2, v2
else:
    ang_r_d, val_r_d = ang_r_nd, val_r_nd
print(' done.')

if QUAD_ON:
    print('Scanning quadratic-drag optima (vectorized RK4) ...', end='', flush=True)

    def scan_quadratic(angles_deg, speed, dt=0.002):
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
        c = c_q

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

    q_apex_c, q_range_c = scan_quadratic(coarse_grid, v0)
    qv = np.column_stack([q_apex_c, q_range_c])
    ang_h_q, val_h_q = best_from(qv, coarse_grid, 0)
    ang_r_q, val_r_q = best_from(qv, coarse_grid, 1)
    fine_q = np.arange(max(0.5, ang_r_q - 1.0), min(90.0, ang_r_q + 1.0) + 1e-9, 0.02)
    fa_q, fr_q = scan_quadratic(fine_q, v0)
    iq = int(np.argmax(fr_q))
    if fr_q[iq] >= val_r_q:
        ang_r_q, val_r_q = fine_q[iq], fr_q[iq]
    print(' done.')

print()
print(f'=== BEST RANGE ANGLES FOR WIND w = {w:g} m/s ===')
print(f'  No drag       : {ang_r_nd:.2f} deg  (max range = {val_r_nd:.2f} m)')
if k >= EPS:
    print(f'  Linear drag   : {ang_r_d:.2f} deg  (max range = {val_r_d:.2f} m)')
if QUAD_ON:
    print(f'  Quadratic drag: {ang_r_q:.2f} deg  (max range = {val_r_q:.2f} m)')

# ------------------------------------------------------------------
# FIGURE 3: CRITICAL VALUES (original range & height vs launch angle)
# ------------------------------------------------------------------
fig3, ax_opt = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)

ax_opt.plot(coarse_grid, coarse_vals[:, 1], color='tab:green',
            label='total range, no drag')
ax_opt.plot(coarse_grid, coarse_vals[:, 3], color='tab:red',
            label=f'total range, drag k = {k:g}')
ax_opt.plot(coarse_grid, coarse_vals[:, 0], '--', color='tab:blue',
            label='max height, no drag')
ax_opt.plot(coarse_grid, coarse_vals[:, 2], '--', color='tab:orange',
            label='max height, linear drag')
if QUAD_ON:
    ax_opt.plot(coarse_grid, q_range_c, color='tab:purple',
                label=f'total range, quadratic drag c = {c_q:g}')
    ax_opt.plot(coarse_grid, q_apex_c, '-.', color='slategray',
                label='max height, quadratic drag')

opt_points = [(ang_r_nd, val_r_nd, 'tab:green'),
              (ang_r_d,  val_r_d,  'tab:red'),
              (ang_h_nd, val_h_nd, 'tab:blue'),
              (ang_h_d,  val_h_d,  'tab:orange')]
if QUAD_ON:
    opt_points += [(ang_r_q, val_r_q, 'tab:purple'),
                   (ang_h_q, val_h_q, 'slategray')]
for ang_b, val_b, c in opt_points:
    ax_opt.plot(ang_b, val_b, 'o', color=c, ms=7, zorder=5)
    ax_opt.axvline(ang_b, color=c, lw=0.8, alpha=0.4)

range_lbl = (f'best range (w={w:g} m/s)\n{ang_r_nd:.1f} deg (no drag)\n'
             f'{ang_r_d:.1f} deg (linear)')
if QUAD_ON:
    range_lbl += f'\n{ang_r_q:.1f} deg (quadratic)'
ax_opt.annotate(range_lbl,
                (ang_r_nd, val_r_nd), textcoords='offset points',
                xytext=(12, -18), fontsize=8)
ax_opt.annotate(f'best height:\n{ang_h_nd:.1f} deg',
                (ang_h_nd, val_h_nd), textcoords='offset points',
                xytext=(-70, -5), fontsize=8)

ax_opt.set_title('FIGURE 3: CRITICAL VALUES — Range and height vs launch angle\n'
                 f'(circles = optima; v0 = {v0:g} m/s, w = {w:g} m/s)')
ax_opt.set_xlabel('Launch angle (degrees)')
ax_opt.set_ylabel('Distance or height (m)')
ax_opt.set_xlim(0, 92)
y_max_opt = max(val_r_nd, val_h_nd, val_r_d, val_r_q if QUAD_ON else 0.0)
ax_opt.set_ylim(min(0.0, np.min(coarse_vals[:, 1])) * 1.1, max(y_max_opt, 1.0) * 1.15)
ax_opt.grid(alpha=0.3)
ax_opt.legend(loc='upper left', fontsize=8)

plt.savefig('figure3_critical_values.png', dpi=150)
plt.show()
