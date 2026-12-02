import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import streamlit as st
from matplotlib.patches import Circle, Ellipse, Rectangle

st.set_page_config(page_title="Collisions: 1D & 2D Simulator", layout="wide")

BALL_COLORS = ["#2563EB", "#EA580C", "#16A34A", "#9333EA", "#0891B2", "#DB2777"]
C_IMPACT = "#DC2626"
C_HEAD = "#1E293B"
MAX_BALLS = 6
MAX_EVENTS = 5000          # safety cap on the number of collisions

TABLE_CSS = """
<style>
.res-card{background:#F8FAFC;border-radius:14px;padding:18px 22px;box-shadow:0 2px 10px rgba(15,23,42,0.06);border:1px solid #E2E8F0;}
.res-table{width:100%;border-collapse:collapse;font-size:1.15rem;}
.res-table th{background:HEAD;color:white;text-align:left;padding:13px 16px;font-size:1.1rem;}
.res-table th.num{text-align:right;}
.res-table td{padding:12px 16px;border-bottom:1px solid #E2E8F0;color:#1E293B;}
.res-table td.num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;}
.res-table tr.key td{background:#FEF2F2;font-weight:800;font-size:1.22rem;color:#991B1B;}
</style>
""".replace("HEAD", C_HEAD)

# Column names of the input table (one row per ball)
COL_M, COL_R = "Mass (kg)", "Radius (m)"
COL_X, COL_Y = "Position x (m)", "Position y (m)"
COL_VX, COL_VY = "Velocity x (m/s)", "Velocity y (m/s)"
COLS_1D = [COL_M, COL_X, COL_VX]
COLS_2D = [COL_M, COL_R, COL_X, COL_Y, COL_VX, COL_VY]

# Default values for ball 1 to 6
DEF = {
    COL_M: [2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    COL_R: [0.5] * 6,
    COL_X: [-5.0, 5.0, -5.0, 5.0, 0.0, 0.0],
    COL_Y: [0.0, 0.0, 4.0, 4.0, -6.0, 6.0],
    COL_VX: [4.0, -2.0, 0.0, 0.0, 0.0, 0.0],
    COL_VY: [0.5, 0.0, 0.0, 0.0, 2.0, -2.0],
}

# ------------------------------------------------------------------
# Presets
# ------------------------------------------------------------------
PRESETS_1D = {
    "Custom (use the table)": None,
    "Two balls, equal masses, elastic": dict(
        n=2, m=[1.0, 1.0], x=[-5.0, 5.0], u=[3.0, -1.0], e=1.0, t_end=10.0),
    "Heavy ball hits light ball": dict(
        n=2, m=[5.0, 1.0], x=[-5.0, 0.0], u=[3.0, 0.0], e=0.8, t_end=10.0),
    "Two balls, perfectly inelastic": dict(
        n=2, m=[2.0, 1.0], x=[-5.0, 5.0], u=[4.0, -2.0], e=0.0, t_end=10.0),
    "Three balls in a row": dict(
        n=3, m=[1.0, 2.0, 1.0], x=[-6.0, -3.0, 4.0], u=[3.0, 0.0, -1.0],
        e=0.8, t_end=15.0),
    "Newton's cradle (5 balls)": dict(
        n=5, m=[1.0, 1.0, 1.0, 1.0, 1.0], x=[-6.0, -2.0, -1.0, 0.0, 1.0],
        u=[4.0, 0.0, 0.0, 0.0, 0.0], e=1.0, t_end=10.0),
    "Velocity slingshot (mass hierarchy)": dict(
        n=3, m=[9.0, 3.0, 1.0], x=[-6.0, -2.0, 1.0], u=[2.0, 0.0, 0.0],
        e=1.0, t_end=10.0),
}

PRESETS_2D = {
    "Custom (use the table)": None,
    "Two balls, glancing hit": dict(
        n=2, m=[2.0, 1.0], r=[0.5, 0.5], px=[-5.0, 5.0], py=[0.0, 1.0],
        vx=[4.0, -2.0], vy=[0.5, 0.0], e=0.8, t_end=10.0, walls=False),
    "Three balls, chain of hits": dict(
        n=3, m=[1.0, 1.0, 1.0], r=[0.5, 0.5, 0.5], px=[-6.0, 4.0, 4.0],
        py=[0.0, 0.0, 2.5], vx=[4.0, 0.0, -1.0], vy=[0.0, 0.0, -1.0],
        e=0.8, t_end=10.0, walls=False),
    "Billiards break (4 balls)": dict(
        n=4, m=[1.0, 1.0, 1.0, 1.0], r=[0.45, 0.45, 0.45, 0.45],
        px=[-6.0, 2.0, 3.0, 3.0], py=[0.05, 0.0, 0.55, -0.55],
        vx=[6.0, 0.0, 0.0, 0.0], vy=[0.0, 0.0, 0.0, 0.0],
        e=0.95, t_end=8.0, walls=True),
    "Box gas thermalization (6 balls)": dict(
        n=6, m=[2.5, 1.0, 1.0, 1.5, 0.8, 1.2], r=[0.6, 0.45, 0.45, 0.5, 0.4, 0.45],
        px=[-4.0, 3.0, -2.0, 4.0, 0.0, -3.5], py=[2.5, -2.0, -3.0, 3.0, 0.5, 0.0],
        vx=[3.5, -4.0, 2.5, -3.0, 1.5, 3.0], vy=[-2.0, 3.0, 3.5, -2.5, -4.0, 1.0],
        e=1.0, t_end=12.0, walls=True),
}


def default_table():
    """Full 6-row table with default values."""
    return pd.DataFrame({k: list(v) for k, v in DEF.items()}, dtype=float)


def apply_preset(key, presets):
    """Fill the table, the number of balls, e and time from a preset."""
    p = presets[st.session_state[key]]
    if p is None:
        return
    st.session_state["col_n"] = p["n"]
    st.session_state["col_e"] = p["e"]
    st.session_state["col_t_end"] = p["t_end"]
    if "walls" in p:
        st.session_state["col_use_walls"] = p["walls"]
    tbl = default_table()
    for i in range(p["n"]):
        tbl.loc[i, COL_M] = p["m"][i]
        if "x" in p:                        # 1D preset
            tbl.loc[i, COL_X] = p["x"][i]
            tbl.loc[i, COL_VX] = p["u"][i]
            tbl.loc[i, COL_R] = 0.0
            tbl.loc[i, COL_Y] = 0.0
            tbl.loc[i, COL_VY] = 0.0
        else:                               # 2D preset
            tbl.loc[i, COL_R] = p["r"][i]
            tbl.loc[i, COL_X] = p["px"][i]
            tbl.loc[i, COL_Y] = p["py"][i]
            tbl.loc[i, COL_VX] = p["vx"][i]
            tbl.loc[i, COL_VY] = p["vy"][i]
    st.session_state["col_table"] = tbl
    st.session_state["col_ver"] = st.session_state.get("col_ver", 0) + 1
    st.session_state["col_force_run"] = True


st.session_state.setdefault("col_table", default_table())
st.session_state.setdefault("col_ver", 0)
st.session_state.setdefault("col_n", 2)
st.session_state.setdefault("col_e", 0.8)
st.session_state.setdefault("col_t_end", 10.0)
st.session_state.setdefault("col_use_walls", False)
st.session_state.setdefault("col_wall_half", 8.0)
st.session_state.setdefault("col_e_wall", 1.0)


# ------------------------------------------------------------------
# Physics: event-driven simulation for N balls (1D or 2D + optional walls)
# ------------------------------------------------------------------
def simulate(m, r, P0, V0, e, t_end, walls=None, e_wall=1.0):
    """Returns (sim, None) on success or (None, message) if the start is invalid."""
    N, D = P0.shape

    for i in range(N):
        if walls is not None and D == 2:
            L = walls
            if (P0[i, 0] - r[i] < -L - 1e-9 or P0[i, 0] + r[i] > L + 1e-9 or
                    P0[i, 1] - r[i] < -L - 1e-9 or P0[i, 1] + r[i] > L + 1e-9):
                return None, (f"Ball {i + 1} starts outside the arena box "
                              f"[-{L:.1f}, {L:.1f}] m. Move it inside or widen the walls.")
        for j in range(i + 1, N):
            gap = np.linalg.norm(P0[j] - P0[i])
            R = r[i] + r[j]
            if gap < R - 1e-9 or gap < 1e-9:
                return None, (f"Balls {i + 1} and {j + 1} overlap at the start. "
                              "Move them apart so that their gap is positive.")

    T = [0.0]
    P = [P0.copy()]
    Vint = [V0.copy()]
    pos = P0.copy()
    vel = V0.copy()
    t_now = 0.0
    events = []

    while len(events) < MAX_EVENTS:
        best = None  # (tc, kind, i, j_or_axis)

        # 1. Ball-ball collision candidates
        for i in range(N):
            for j in range(i + 1, N):
                d = pos[j] - pos[i]
                w = vel[i] - vel[j]
                a = w @ w
                if a < 1e-14:
                    continue
                b = d @ w
                if b <= 1e-12:
                    continue
                R = r[i] + r[j]
                c = d @ d - R * R
                disc = b * b - a * c
                if disc < -1e-9 * (b * b + abs(a * c) + 1.0):
                    continue
                tc = (b - np.sqrt(max(disc, 0.0))) / a
                tc = max(tc, 0.0)
                if best is None or tc < best[0]:
                    best = (tc, "ball", i, j)

        # 2. Optional 2D arena wall collision candidates
        if walls is not None and D == 2:
            L = walls
            for i in range(N):
                for ax_idx in range(2):
                    v_comp = vel[i, ax_idx]
                    if v_comp > 1e-12:
                        tc = (L - r[i] - pos[i, ax_idx]) / v_comp
                        if tc >= -1e-12:
                            tc = max(tc, 0.0)
                            if best is None or tc < best[0]:
                                best = (tc, "wall", i, (ax_idx, 1))
                    elif v_comp < -1e-12:
                        tc = (-L + r[i] - pos[i, ax_idx]) / v_comp
                        if tc >= -1e-12:
                            tc = max(tc, 0.0)
                            if best is None or tc < best[0]:
                                best = (tc, "wall", i, (ax_idx, -1))

        if best is None or t_now + best[0] > t_end:
            break

        tc, kind, i, target = best
        d_pre = pos[target] - pos[i] if kind == "ball" else None
        pos = pos + vel * tc
        t_now += tc

        if kind == "ball":
            j = target
            if D == 1:
                n_hat = np.array([1.0 if d_pre[0] > 0 else -1.0])
                pt = (pos[i] + pos[j]) / 2.0
            else:
                d_c = pos[j] - pos[i]
                n_hat = d_c / max(np.linalg.norm(d_c), 1e-12)
                pt = pos[i] + (r[i] / max(r[i] + r[j], 1e-12)) * d_c

            vn = (vel[i] - vel[j]) @ n_hat
            J = (1.0 + e) * vn
            mi, mj = m[i], m[j]
            vel[i] = vel[i] - J * mj / (mi + mj) * n_hat
            vel[j] = vel[j] + J * mi / (mi + mj) * n_hat
            e_meas = ((vel[j] - vel[i]) @ n_hat) / vn if vn > 1e-12 else float("nan")
            events.append(dict(t=t_now, kind="ball", i=i, j=j,
                               label=f"Ball {i + 1} & Ball {j + 1}",
                               point=pt, e=e_meas))
        else:
            ax_idx, sign = target
            vel[i, ax_idx] = -e_wall * vel[i, ax_idx]
            pt = pos[i].copy()
            pt[ax_idx] += sign * r[i]
            wall_name = (
                ("Right" if sign > 0 else "Left")
                if ax_idx == 0
                else ("Top" if sign > 0 else "Bottom")
            )
            events.append(dict(t=t_now, kind="wall", i=i, j=-1,
                               label=f"Ball {i + 1} & {wall_name} wall",
                               point=pt, e=e_wall))

        T.append(t_now)
        P.append(pos.copy())
        Vint.append(vel.copy())

    capped = len(events) >= MAX_EVENTS
    pos = pos + vel * (t_end - t_now)
    T.append(t_end)
    P.append(pos.copy())
    Vint.append(vel.copy())

    T = np.array(T)
    P = np.array(P)
    Vint = np.array(Vint)
    ke_int = [0.5 * float(np.sum(m * np.sum(Vk**2, axis=1))) for Vk in Vint[:-1]]
    KE0_ball = 0.5 * m * np.sum(V0**2, axis=1)
    KEF_ball = 0.5 * m * np.sum(vel**2, axis=1)

    P0_tot = (m[:, None] * V0).sum(axis=0)
    v_com = P0_tot / np.sum(m)

    sim = dict(
        T=T, P=P, Vint=Vint, events=events, ke_int=ke_int, m=m,
        V0=V0, VF=vel.copy(), KE0_ball=KE0_ball, KEF_ball=KEF_ball,
        P0_tot=P0_tot, PF_tot=(m[:, None] * vel).sum(axis=0),
        v_com=v_com, walls=walls,
        KE0=float(KE0_ball.sum()), KEF=float(KEF_ball.sum()),
        capped=capped, t_end=t_end,
    )
    return sim, None


def state_at_time(sim, t_query, com_frame=False):
    """Exact piecewise-linear interpolation of positions and velocities at t_query."""
    T, P, Vint = sim["T"], sim["P"], sim["Vint"]
    idx = int(np.clip(np.searchsorted(T, t_query, side="right") - 1, 0, len(T) - 2))
    dt = t_query - T[idx]
    pos = P[idx] + Vint[idx] * dt
    vel = Vint[idx].copy()
    if com_frame:
        pos = pos - sim["v_com"] * t_query
        vel = vel - sim["v_com"]
    return pos, vel


def ke_series(T, ke_int):
    """Step-shaped points for a kinetic energy that is constant between events."""
    xs, ys = [], []
    for k in range(len(ke_int)):
        xs += [T[k], T[k + 1]]
        ys += [ke_int[k], ke_int[k]]
    return xs, ys


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def results_table(headers, rows):
    """Large, styled HTML table. Rows are (label, [cells], is_key)."""
    head = "".join(
        f"<th>{h}</th>" if i == 0 else f"<th class='num'>{h}</th>"
        for i, h in enumerate(headers))
    body = ""
    for label, cells, key in rows:
        cls = " class='key'" if key else ""
        tds = f"<td>{label}</td>" + "".join(
            f"<td class='num'>{c}</td>" for c in cells)
        body += f"<tr{cls}>{tds}</tr>"
    return (TABLE_CSS + "<div class='res-card'><table class='res-table'><thead><tr>"
            + head + "</tr></thead><tbody>" + body + "</tbody></table></div>")


f2 = lambda v: f"{v:.2f}"


# ------------------------------------------------------------------
# 3D Sphere Shader & Diagram Geometry
# ------------------------------------------------------------------
@st.cache_data
def _sphere_texture(hex_color, size=96):
    """Generates an RGBA radial-shaded 3D sphere sprite with specular highlight."""
    rgb = np.array(mcolors.to_rgb(hex_color), dtype=float)
    y, x = np.ogrid[-1.0:1.0:complex(0, size), -1.0:1.0:complex(0, size)]
    r2 = x * x + y * y
    mask = r2 <= 1.0
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    # Light source from upper-left-front (-0.42, -0.45, 0.79)
    lx, ly, lz = -0.42, -0.45, 0.788
    ndotl = np.clip(x * lx + y * ly + z * lz, 0.0, 1.0)

    # Phong specular highlight
    rx = 2.0 * ndotl * x - lx
    ry = 2.0 * ndotl * y - ly
    rz = 2.0 * ndotl * z - lz
    spec = np.clip(rz, 0.0, 1.0) ** 28

    # Rim darkening for spherical depth
    shade = 0.32 + 0.68 * (ndotl ** 0.85)
    img = np.zeros((size, size, 4), dtype=float)
    for c_idx in range(3):
        channel = rgb[c_idx] * shade + 0.65 * spec
        img[..., c_idx] = np.clip(channel, 0.0, 1.0)
    img[..., 3] = np.where(mask, 1.0, 0.0)
    return img


def draw_sphere(ax, center, radius, hex_color, idx, mass, is2d, alpha=1.0, show_labels=True):
    """Renders a realistic 3D shaded ball with ground/ambient shadow and crisp text."""
    cx, cy = float(center[0]), float(center[1])

    # 1. Ground / ambient shadow
    if is2d:
        ax.add_patch(Circle(
            (cx + 0.08 * radius, cy - 0.09 * radius), radius * 0.98,
            facecolor="#0F172A", edgecolor="none", alpha=0.16 * alpha, zorder=2
        ))
    else:
        # Elliptical contact shadow directly on the y=0 track beneath the ball
        ax.add_patch(Ellipse(
            (cx, 0.0), width=radius * 1.85, height=radius * 0.24,
            facecolor="#0F172A", edgecolor="none", alpha=0.22 * alpha, zorder=2
        ))

    # 2. Shaded 3D sphere sprite clipped to a crisp circle
    tex = _sphere_texture(hex_color)
    im = ax.imshow(
        tex,
        extent=(cx - radius, cx + radius, cy - radius, cy + radius),
        origin="upper",
        interpolation="bilinear",
        alpha=alpha,
        zorder=3,
    )
    clip_circle = Circle((cx, cy), radius, transform=ax.transData)
    im.set_clip_path(clip_circle)

    # Thin outer rim stroke to keep edges razor-sharp on light backgrounds
    ax.add_patch(Circle(
        (cx, cy), radius,
        facecolor="none", edgecolor=hex_color, lw=1.0, alpha=0.55 * alpha, zorder=4
    ))

    # 3. High-contrast labels inside the sphere
    if show_labels:
        outline = [pe.withStroke(linewidth=2.2, foreground="#0F172A", alpha=0.55 * alpha)]
        t_num = ax.text(
            cx, cy + 0.16 * radius, f"#{idx + 1}",
            ha="center", va="center", color="white",
            fontsize=10.5, fontweight="bold", alpha=alpha, zorder=5
        )
        t_num.set_path_effects(outline)

        t_mass = ax.text(
            cx, cy - 0.34 * radius, f"{mass:.1f} kg",
            ha="center", va="center", color="#F8FAFC",
            fontsize=7.3, fontweight="semibold", alpha=0.95 * alpha, zorder=5
        )
        t_mass.set_path_effects(outline)


def make_geometry(P_list, V_list, m, r, is2d, walls=None):
    """Calculate shared plot limits and velocity-arrow scale for all panels."""
    m = np.asarray(m, dtype=float)
    rd = np.asarray(r, dtype=float) if is2d else 0.32 + 0.10 * np.sqrt(m)
    rmax = float(np.max(rd))
    vmax = max(
        max(float(np.max(np.linalg.norm(V, axis=1))) for V in V_list),
        1e-9,
    )
    arrow = 2.1 * rmax if is2d else 1.8
    s = arrow / vmax

    # P_list includes the displayed snapshots and, when available, every
    # simulated event position. This prevents paths/markers being cropped.
    allP = np.vstack(P_list)

    if is2d:
        xs, ys = allP[:, 0], allP[:, 1]
        label_margin = max(0.9, 1.2 * rmax)
        margin = rmax + arrow + label_margin

        if walls is not None:
            # Keep the whole arena visible, but leave room outside it for
            # velocity arrows and their labels.
            extent = walls + margin
            lim = (-extent, extent, -extent, extent)
        else:
            xlo, xhi = xs.min() - margin, xs.max() + margin
            ylo, yhi = ys.min() - margin, ys.max() + margin
            span = max(xhi - xlo, yhi - ylo)
            cx = (xlo + xhi) / 2
            cy = (ylo + yhi) / 2
            half = span / 2
            lim = (cx - half, cx + half, cy - half, cy + half)
    else:
        xs = allP[:, 0]
        margin = rmax + arrow + 1.3
        xlo, xhi = xs.min() - margin, xs.max() + margin
        if xhi - xlo < 6.0:
            mid = (xlo + xhi) / 2
            xlo, xhi = mid - 3.0, mid + 3.0
        lim = (xlo, xhi, -0.45, 2 * rmax + 2.15)

    return lim, s, rd


def draw_scene(ax, P, V, m, r, is2d, title, lim, s, rd,
               trajectories=None, events=None, walls=None):
    """Draws one clean scene with 3D shaded balls and non-overlapping pill badges."""
    ax.set_facecolor("#F8FAFC")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1E293B", pad=11)
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])

    if not is2d:
        # Subtle floor surface beneath the track
        ax.axhspan(lim[2], 0.0, color="#E2E8F0", alpha=0.55, zorder=0)
        ax.axhline(0, color="#475569", lw=2.2, zorder=1)
        ax.set_yticks([])
        ax.set_xlabel("Position x (m)", fontsize=9.5, color="#334155")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#94A3B8")
        # Preserve circular balls without expanding the y-limits into empty space.\n        ax.set_aspect("equal", adjustable="box")
    else:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)", fontsize=9.5, color="#334155")
        ax.set_ylabel("y (m)", fontsize=9.5, color="#334155")
        ax.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color("#CBD5E1")
        if walls is not None:
            ax.add_patch(Rectangle((-walls, -walls), 2 * walls, 2 * walls,
                                   fill=False, edgecolor="#334155", lw=2.2,
                                   ls="-", zorder=2))

    # Optional trajectories and impact crosshairs
    if trajectories is not None and is2d:
        for i in range(len(m)):
            ax.plot(trajectories[:, i, 0], trajectories[:, i, 1],
                    color=BALL_COLORS[i], ls=":", lw=1.5, alpha=0.6, zorder=1)
    if events:
        for ev in events:
            pt = ev["point"]
            ex, ey = (pt[0], pt[1]) if is2d else (pt[0], 0.0)
            ax.scatter([ex], [ey], marker="x", s=55, linewidths=2.0,
                       color=C_IMPACT, zorder=7)

    badge_style = dict(boxstyle="round,pad=0.22", facecolor="white",
                       edgecolor="#CBD5E1", alpha=0.92)

    for i in range(len(m)):
        col = BALL_COLORS[i]
        R = rd[i]
        c = np.array(P[i], dtype=float) if is2d else np.array([P[i, 0], R])

        draw_sphere(ax, c, R, col, i, m[i], is2d=is2d)

        speed = float(np.linalg.norm(V[i]))
        if is2d:
            if speed > 1e-9:
                vec = V[i] * s
                tip = c + vec
                ax.annotate("", xy=tip, xytext=c,
                            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35",
                                            color=col, lw=2.2, shrinkA=0, shrinkB=0),
                            zorder=6)
                v_txt = f"v{i + 1}=({V[i, 0]:+.1f}, {V[i, 1]:+.1f})"
                # Place compact labels just beyond the arrow tip. Different
                # point offsets reduce collisions when several balls are shown.
                offsets = [(0, 10), (0, -13), (12, 9), (-12, -11),
                           (14, 0), (-14, 0)]
                offset = offsets[i % len(offsets)]
                ax.annotate(
                    v_txt, xy=tip, xytext=offset, textcoords="offset points",
                    ha="center", va="center", fontsize=7.5, color=col,
                    fontweight="bold", bbox=badge_style, zorder=7,
                )
            else:
                v_txt = f"v{i + 1}=0"
                offsets = [(0, 13), (0, -13), (12, 10), (-12, -10),
                           (14, 0), (-14, 0)]
                ax.annotate(
                    v_txt, xy=c, xytext=offsets[i % len(offsets)],
                    textcoords="offset points", ha="center", va="center",
                    fontsize=7.5, color=col, fontweight="bold",
                    bbox=badge_style, zorder=7,
                )
        else:
            # Three label lanes are clearer than alternating only two lanes
            # when the user displays four to six balls.
            track_y = 2 * R + 0.32 + (i % 3) * 0.48
            anchor = np.array([c[0], track_y])
            dx = V[i, 0] * s
            if abs(V[i, 0]) > 1e-9:
                ax.annotate("", xy=(anchor[0] + dx, anchor[1]), xytext=anchor,
                            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35",
                                            color=col, lw=2.2, shrinkA=0, shrinkB=0),
                            zorder=6)
                v_txt = f"v{i + 1}={V[i, 0]:+.2f} m/s"
            else:
                v_txt = f"v{i + 1}=0.00 m/s"

            ax.text(anchor[0] + dx / 2, anchor[1] + 0.16, v_txt,
                    ha="center", va="bottom", fontsize=7.5, color=col,
                    fontweight="bold", bbox=badge_style, zorder=7)


# ------------------------------------------------------------------
# Sidebar: mode, number of balls, preset, collision settings
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Simulation type")
    mode = st.radio("Choose the simulation",
                    ["1D (balls on a line)", "2D (balls in a plane)"],
                    key="col_mode")
    is2d = mode.startswith("2D")

    st.header("Number of balls")
    n = st.number_input("Number of balls", min_value=2, max_value=MAX_BALLS,
                        step=1, key="col_n")

    st.header("Preset scenario")
    if is2d:
        st.selectbox("Choose a preset (fills the table)", list(PRESETS_2D),
                     key="col_preset_2d", on_change=apply_preset,
                     args=("col_preset_2d", PRESETS_2D))
    else:
        st.selectbox("Choose a preset (fills the table)", list(PRESETS_1D),
                     key="col_preset_1d", on_change=apply_preset,
                     args=("col_preset_1d", PRESETS_1D))

    st.header("Collision settings")
    e = st.number_input("Restitution e (0 = sticks, 1 = elastic)",
                        min_value=0.0, max_value=1.0, step=0.01, key="col_e")
    t_end = st.number_input("Time to simulate (s)", min_value=1.0,
                            max_value=30.0, step=0.5, key="col_t_end")

    if is2d:
        st.header("Arena walls (2D)")
        use_walls = st.checkbox("Enclose balls in a square box", key="col_use_walls")
        if use_walls:
            wall_half = st.number_input("Box half-width L (m)", min_value=2.0,
                                        max_value=20.0, step=0.5, key="col_wall_half")
            e_wall = st.number_input("Wall restitution e_wall", min_value=0.0,
                                     max_value=1.0, step=0.05, key="col_e_wall")
        else:
            wall_half, e_wall = None, 1.0
    else:
        use_walls, wall_half, e_wall = False, None, 1.0

# ------------------------------------------------------------------
# Page title and ball input table
# ------------------------------------------------------------------
st.title("Collisions of balls: 1D and 2D")

st.subheader("Ball inputs")
st.caption("Each row is one ball. Edit the cells, then press **Simulate**. "
           "Use the sidebar to change the number of balls, restitution, "
           "arena walls, simulation time, or to pick a preset.")

cols = COLS_2D if is2d else COLS_1D
base = st.session_state["col_table"]
shown = base.iloc[:n][cols].copy()
shown.index = [f"Ball {i + 1}" for i in range(n)]

column_config = {
    COL_M: st.column_config.NumberColumn(COL_M, min_value=0.01, max_value=20.0,
                                         step=0.01, format="%.2f"),
    COL_R: st.column_config.NumberColumn(COL_R, min_value=0.01, max_value=3.0,
                                         step=0.01, format="%.2f"),
    COL_X: st.column_config.NumberColumn(COL_X, min_value=-15.0, max_value=15.0,
                                         step=0.01, format="%.2f"),
    COL_Y: st.column_config.NumberColumn(COL_Y, min_value=-15.0, max_value=15.0,
                                         step=0.01, format="%.2f"),
    COL_VX: st.column_config.NumberColumn(COL_VX, min_value=-15.0, max_value=15.0,
                                          step=0.01, format="%.2f"),
    COL_VY: st.column_config.NumberColumn(COL_VY, min_value=-15.0, max_value=15.0,
                                          step=0.01, format="%.2f"),
}

with st.form("col_inputs_form"):
    edited = st.data_editor(
        shown,
        column_config=column_config,
        num_rows="fixed",
        key=f"col_editor_{int(is2d)}_{n}_{st.session_state['col_ver']}",
    )
    run_clicked = st.form_submit_button("▶ Simulate", type="primary")

force_run = st.session_state.pop("col_force_run", False)
stale_cache = (
    "col_last_run" not in st.session_state
    or not isinstance(st.session_state["col_last_run"], dict)
    or "walls" not in st.session_state["col_last_run"]
)

if run_clicked or force_run or stale_cache:
    clean_edited = edited.fillna(shown)
    full = base.copy()
    for c in cols:
        full.loc[full.index[:n], c] = clean_edited[c].to_numpy(dtype=float)
    st.session_state["col_table"] = full
    st.session_state["col_last_run"] = dict(
        edited=clean_edited.copy(),
        e=float(e),
        t_end=float(t_end),
        is2d=bool(is2d),
        n=int(n),
        walls=float(wall_half) if (is2d and use_walls and wall_half is not None) else None,
        e_wall=float(e_wall),
    )

run = st.session_state["col_last_run"]
edited = run["edited"]
e = run.get("e", 0.8)
t_end = run.get("t_end", 10.0)
is2d = run.get("is2d", False)
n = run.get("n", 2)
walls = run.get("walls", None)
e_wall = run.get("e_wall", 1.0)

m = edited[COL_M].to_numpy(dtype=float)
if is2d:
    r = edited[COL_R].to_numpy(dtype=float)
    P0 = np.column_stack([edited[COL_X].to_numpy(dtype=float),
                          edited[COL_Y].to_numpy(dtype=float)])
    V0 = np.column_stack([edited[COL_VX].to_numpy(dtype=float),
                          edited[COL_VY].to_numpy(dtype=float)])
else:
    r = np.zeros(n)
    P0 = edited[[COL_X]].to_numpy(dtype=float)
    V0 = edited[[COL_VX]].to_numpy(dtype=float)

sim, msg = simulate(m, r, P0, V0, e, t_end, walls=walls, e_wall=e_wall)

wall_desc = f", box = ±{walls:.1f} m (e_wall = {e_wall:.2f})" if walls else ""
st.caption(f"Last simulated: {n} balls, {'2D' if is2d else '1D'}, "
           f"e = {e:.2f}, time = {t_end:.2f} s{wall_desc}.")

if msg:
    st.error(msg)
elif sim is not None and sim["capped"]:
    st.warning(f"More than {MAX_EVENTS} collisions occurred. The results stop there.")

# ------------------------------------------------------------------
# 1. Interactive Diagrams: Start, Time Scrubber, and End
# ------------------------------------------------------------------
st.subheader("Diagrams")

if sim is not None:
    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        t_inspect = st.slider(
            "Inspect intermediate time t (s)",
            min_value=0.0, max_value=float(t_end),
            value=round(float(t_end) / 2.0, 2), step=0.05,
            key="col_t_inspect",
        )
    with ctrl_col2:
        st.write("")
        com_frame = st.checkbox(
            "Center-of-Mass (COM) frame",
            value=False,
            disabled=(walls is not None),
            key="col_com_frame",
            help="Transform positions and velocities so total momentum is zero (disabled when arena walls are active).",
        )
        if walls is not None:
            com_frame = False

    P_start, V_start = state_at_time(sim, 0.0, com_frame=com_frame)
    P_mid, V_mid = state_at_time(sim, t_inspect, com_frame=com_frame)
    P_end, V_end = state_at_time(sim, t_end, com_frame=com_frame)

    if com_frame:
        trajs_com = sim["P"] - sim["v_com"][None, None, :] * sim["T"][:, None, None]
        evs_com = [
            dict(**ev, point=ev["point"] - sim["v_com"] * ev["t"])
            for ev in sim["events"]
        ]
    else:
        trajs_com = sim["P"]
        evs_com = sim["events"]

    Ps = [P_start, P_mid, P_end]
    # Include every event-time centre position in both 1D and 2D bounds.
    Ps.append(trajs_com.reshape(-1, 2 if is2d else 1))
    Vs = [V_start, V_mid, V_end]
    lim, s, rd = make_geometry(Ps, Vs, m, r, is2d, walls=walls)

    fig_d, (ax_a, ax_m, ax_b) = plt.subplots(
        1, 3, figsize=(16, 4.8 if not is2d else 5.4), dpi=160
    )
    frame_tag = " [COM frame]" if com_frame else ""
    draw_scene(ax_a, P_start, V_start, m, r, is2d,
               f"Start (t = 0.00 s){frame_tag}", lim, s, rd, walls=walls)
    draw_scene(ax_m, P_mid, V_mid, m, r, is2d,
               f"Inspect (t = {t_inspect:.2f} s){frame_tag}", lim, s, rd,
               trajectories=trajs_com,
               events=[ev for ev in evs_com if ev["t"] <= t_inspect],
               walls=walls)
    draw_scene(ax_b, P_end, V_end, m, r, is2d,
               f"End (t = {t_end:.2f} s){frame_tag}", lim, s, rd,
               trajectories=trajs_com, events=evs_com, walls=walls)
    fig_d.suptitle("Arrow length = speed  •  Dotted lines = paths  •  Red × = impact points",
                   fontsize=9.5, color="#475569", y=0.01)
    fig_d.tight_layout()
    st.pyplot(fig_d)
    plt.close(fig_d)
else:
    Ps = [P0, P0]
    Vs = [V0, V0]
    lim, s, rd = make_geometry(Ps, Vs, m, r, is2d, walls=walls)
    fig_d, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13, 4.8 if not is2d else 5.5), dpi=160
    )
    draw_scene(ax_a, P0, V0, m, r, is2d, "At t = 0 (start)", lim, s, rd, walls=walls)
    draw_scene(ax_b, P0, V0, m, r, is2d, "No simulation (see message above)",
               lim, s, rd, walls=walls)
    fig_d.tight_layout()
    st.pyplot(fig_d)
    plt.close(fig_d)

# ------------------------------------------------------------------
# 2. Results table
# ------------------------------------------------------------------
st.subheader("Collision results")

if sim is not None:
    events = sim["events"]
    ball_events = [ev for ev in events if ev["kind"] == "ball"]
    es = [ev["e"] for ev in ball_events if not np.isnan(ev["e"])]
    loss = 100 * (1 - sim["KEF"] / sim["KE0"]) if sim["KE0"] > 0 else 0.0
    mean_e = float(np.mean(es)) if es else None
    V0s, VFs = sim["V0"], sim["VF"]

    if not is2d:
        rows = []
        for i in range(n):
            rows.append((f"Ball {i + 1} velocity (m/s)",
                         [f2(V0s[i, 0]), f2(VFs[i, 0])], False))
        for i in range(n):
            rows.append((f"Ball {i + 1} kinetic energy (J)",
                         [f2(sim["KE0_ball"][i]), f2(sim["KEF_ball"][i])], False))
        rows += [
            ("Momentum (kg·m/s)",
             [f2(sim["P0_tot"][0]), f2(sim["PF_tot"][0])], False),
            ("Center-of-mass velocity (m/s)",
             [f2(sim["v_com"][0]), f2(sim["v_com"][0])], False),
            ("Total kinetic energy (J)",
             [f2(sim["KE0"]), f2(sim["KEF"])], False),
            ("Number of collisions", ["—", str(len(events))], True),
            ("Kinetic energy lost (%)", ["—", f2(loss)], True),
            ("Restitution check (mean measured e)",
             ["—", f2(mean_e) if mean_e is not None else "—"], True),
        ]
        headers = ["Quantity", "Before (t = 0)", f"After (t = {t_end:.2f} s)"]
    else:
        rows = []
        for i in range(n):
            b, a = V0s[i], VFs[i]
            rows.append((f"Ball {i + 1} velocity, before (m/s)",
                         [f2(b[0]), f2(b[1]), f2(np.hypot(*b))], False))
            rows.append((f"Ball {i + 1} velocity, after (m/s)",
                         [f2(a[0]), f2(a[1]), f2(np.hypot(*a))], False))
        for i in range(n):
            rows.append((f"Ball {i + 1} kinetic energy, before / after (J)",
                         ["—", "—",
                          f"{sim['KE0_ball'][i]:.2f} / {sim['KEF_ball'][i]:.2f}"],
                         False))
        P0t, PFt = sim["P0_tot"], sim["PF_tot"]
        dP = PFt - P0t
        rows += [
            ("Momentum, before (kg·m/s)",
             [f2(P0t[0]), f2(P0t[1]), f2(np.hypot(*P0t))], False),
            ("Momentum, after (kg·m/s)",
             [f2(PFt[0]), f2(PFt[1]), f2(np.hypot(*PFt))], False),
            ("Momentum change" + (" (0 without walls)" if walls is None else " (wall impulse)"),
             [f2(dP[0]), f2(dP[1]), f2(np.hypot(*dP))], False),
            ("Total kinetic energy, before / after (J)",
             ["—", "—", f"{sim['KE0']:.2f} / {sim['KEF']:.2f}"], False),
            ("Number of collisions (ball-ball / total)",
             ["—", "—", f"{len(ball_events)} / {len(events)}"], True),
            ("Kinetic energy lost (%)", ["—", "—", f2(loss)], True),
            ("Restitution along normal (mean ball-ball e)",
             ["—", "—", f2(mean_e) if mean_e is not None else "—"], True),
        ]
        headers = ["Quantity", "x component", "y component", "Resultant"]

    st.markdown(results_table(headers, rows), unsafe_allow_html=True)
    st.caption("Momentum is conserved in every ball-to-ball collision. "
               "Kinetic energy decreases only during inelastic impacts (e < 1).")
    if not is2d:
        st.caption("In the 1D diagram, ball sizes are illustrative only; the 1D model treats balls as points.")

    if events:
        st.subheader("Collision log")
        log_rows = []
        csv_records = []
        for k, ev in enumerate(events):
            pt = ev["point"]
            pt_text = (f"x = {pt[0]:.2f} m" if not is2d
                       else f"({pt[0]:.2f}, {pt[1]:.2f}) m")
            log_rows.append((f"#{k + 1}",
                             [f"{ev['t']:.3f}", ev["label"],
                              pt_text, f2(ev["e"])], False))
            csv_records.append({
                "Collision": k + 1,
                "Time_s": round(ev["t"], 4),
                "Participants": ev["label"],
                "Contact_x_m": round(float(pt[0]), 4),
                "Contact_y_m": round(float(pt[1]), 4) if is2d else 0.0,
                "Restitution_e": round(float(ev["e"]), 4),
            })
        st.markdown(results_table(["Collision", "Time (s)", "Participants",
                                   "Contact point", "Measured e"], log_rows),
                    unsafe_allow_html=True)
        st.download_button(
            "⬇ Download collision log (CSV)",
            data=pd.DataFrame(csv_records).to_csv(index=False).encode("utf-8"),
            file_name=f"collisions_{'2d' if is2d else '1d'}.csv",
            mime="text/csv",
            key="col_download_csv",
        )
    else:
        st.info("No collisions happen within the simulated time, so every ball "
                "moves in a straight line.")
else:
    st.info("No results, because the start positions are not valid. "
            "See the message above.")

# ------------------------------------------------------------------
# 3. Motion plots
# ------------------------------------------------------------------
if sim is not None:
    st.subheader("Motion over time")
    T = sim["T"]
    Pa = sim["P"]

    if not is2d:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True, dpi=160)
        for ax in (ax1, ax2):
            ax.set_facecolor("#F8FAFC")
            ax.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.7)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

        for i in range(n):
            ax1.plot(T, Pa[:, i, 0], color=BALL_COLORS[i], lw=2.2,
                     label=f"Ball {i + 1} (m={m[i]:.1f} kg)")
        for ev in sim["events"]:
            ax1.scatter([ev["t"]], [ev["point"][0]], color=C_IMPACT, s=45, zorder=5)
        ax1.axvline(t_inspect, color="#6366F1", ls="--", lw=1.2, alpha=0.8, label="Inspect t")
        ax1.set_title("Position against time (red dots = collisions)",
                      fontsize=11, fontweight="bold", color="#1E293B")
        ax1.set_ylabel("Position x (m)", color="#334155")
        ax1.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

        kt, kk = ke_series(T, sim["ke_int"])
        ax2.plot(kt, kk, color="#0F172A", lw=2.2, label="Total kinetic energy")
        ax2.fill_between(kt, kk, sim["KE0"], color="#FCA5A5", alpha=0.22,
                         label="Energy dissipated")
        for ev in sim["events"]:
            ax2.axvline(ev["t"], color="#94A3B8", ls=":", lw=1.0)
        ax2.axvline(t_inspect, color="#6366F1", ls="--", lw=1.2, alpha=0.8)
        ax2.set_ylim(0, max(sim["KE0"] * 1.15, 1.0))
        ax2.set_xlabel("Time t (s)", color="#334155")
        ax2.set_ylabel("Kinetic energy (J)", color="#334155")
        ax2.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        fig, (ax_xy, ax_ke) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=160)
        for ax in (ax_xy, ax_ke):
            ax.set_facecolor("#F8FAFC")
            ax.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=0.7)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

        if walls is not None:
            ax_xy.add_patch(Rectangle((-walls, -walls), 2 * walls, 2 * walls,
                                      fill=False, edgecolor="#334155", lw=2.0))
        for i in range(n):
            col = BALL_COLORS[i]
            ax_xy.plot(Pa[:, i, 0], Pa[:, i, 1], color=col, lw=2.2,
                       label=f"Ball {i + 1} path")
            # Ghost sphere at start (t=0) and solid 3D sphere at end (t=t_end)
            draw_sphere(ax_xy, Pa[0, i], r[i], col, i, m[i], is2d=True,
                        alpha=0.38, show_labels=False)
            draw_sphere(ax_xy, Pa[-1, i], r[i], col, i, m[i], is2d=True,
                        alpha=0.95, show_labels=True)
        for ev in sim["events"]:
            ax_xy.scatter([ev["point"][0]], [ev["point"][1]], marker="x",
                          color=C_IMPACT, s=55, linewidths=2.0, zorder=6)
        ax_xy.set_aspect("equal")
        ax_xy.set_xlabel("x (m)", color="#334155")
        ax_xy.set_ylabel("y (m)", color="#334155")
        ax_xy.set_title("Ball trajectories (faded = start, solid = end, × = impact)",
                        fontsize=10.5, fontweight="bold", color="#1E293B")
        ax_xy.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

        kt, kk = ke_series(T, sim["ke_int"])
        ax_ke.plot(kt, kk, color="#0F172A", lw=2.2, label="Total kinetic energy")
        ax_ke.fill_between(kt, kk, sim["KE0"], color="#FCA5A5", alpha=0.22,
                           label="Energy dissipated")
        for ev in sim["events"]:
            ax_ke.axvline(ev["t"], color="#94A3B8", ls=":", lw=1.0)
        ax_ke.axvline(t_inspect, color="#6366F1", ls="--", lw=1.2, alpha=0.8, label="Inspect t")
        ax_ke.set_ylim(0, max(sim["KE0"] * 1.15, 1.0))
        ax_ke.set_xlabel("Time t (s)", color="#334155")
        ax_ke.set_ylabel("Kinetic energy (J)", color="#334155")
        ax_ke.set_title("Kinetic energy over time",
                        fontsize=11, fontweight="bold", color="#1E293B")
        ax_ke.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ------------------------------------------------------------------
# 4. Equations: optional, collapsed by default
# ------------------------------------------------------------------
with st.expander("Show the equations (optional)"):
    st.latex(r"\sum_i m_i \vec u_i = \sum_i m_i \vec v_i \quad \text{(momentum is conserved in ball-ball impacts)}")
    st.latex(r"v_n = (\vec u_i - \vec u_j)\cdot\hat n \quad \text{(approach speed along the normal)}")
    st.latex(r"\vec v_i = \vec u_i - \frac{(1+e)\,m_j}{m_i+m_j}\,v_n\,\hat n")
    st.latex(r"\vec v_j = \vec u_j + \frac{(1+e)\,m_i}{m_i+m_j}\,v_n\,\hat n")
    st.latex(r"e = \frac{(\vec v_j - \vec v_i)\cdot\hat n}{v_n} \quad \text{(restitution)}")
    st.latex(r"|\vec r_j(t) - \vec r_i(t)| = r_i + r_j \quad \text{(impact time, first root)}")
    st.caption("In 1D the balls are points, so the normal is +1 or -1 and the radii are 0. "
               "In 2D the normal points along the line of centres at contact, so the "
               "velocity components tangent to it do not change (no friction).")
