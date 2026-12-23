import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Circle, Rectangle
from lib.ui import (
    get_palette, page_header, render_footer, style_legend, theme_toggle, apply_css, check_mark, off_msg, results_table, section, show, synced_input, C_HEAD, C_PANEL, add_download, read_param, rows_to_df, share_link_bar,
)

st.set_page_config(page_title="Collisions: 1D & 2D Simulator", layout="wide")

# Larger, clearer plot text for first-time users (same as the other pages)
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

BALL_COLORS = ["#2563EB", "#EA580C", "#16A34A", "#9333EA", "#0891B2", "#DB2777"]
C_IMPACT = "#DC2626"
MAX_BALLS = 6
MAX_EVENTS = 5000
SIMULTANEOUS_TOL = 1e-9

f2 = lambda v: f"{v:.2f}"
top_l, top_r = st.columns([4.2, 1.1])
with top_r:
    theme_toggle(key='col_theme_toggle')
p = get_palette()
apply_css()
C_HEAD = p['text']
C_PANEL = p['surface']
plt.rcParams.update({'figure.facecolor': p['bg'], 'axes.facecolor': p['surface'], 'text.color': p['text'], 'axes.labelcolor': p['muted'], 'xtick.color': p['muted'], 'ytick.color': p['muted']})

COL_M, COL_R = "Mass (kg)", "Radius (m)"
COL_X, COL_Y = "Position x (m)", "Position y (m)"
COL_VX, COL_VY = "Velocity x (m/s)", "Velocity y (m/s)"
COLS_1D = [COL_M, COL_X, COL_VX]
COLS_2D = [COL_M, COL_R, COL_X, COL_Y, COL_VX, COL_VY]

DEF = {
    COL_M: [2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    COL_R: [0.5] * 6,
    COL_X: [-5.0, 5.0, -5.0, 5.0, 0.0, 0.0],
    COL_Y: [0.0, 0.0, 4.0, 4.0, -6.0, 6.0],
    COL_VX: [4.0, -2.0, 0.0, 0.0, 0.0, 0.0],
    COL_VY: [0.5, 0.0, 0.0, 0.0, 2.0, -2.0],
}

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
        n=6, m=[2.5, 1.0, 1.0, 1.5, 0.8, 1.2],
        r=[0.6, 0.45, 0.45, 0.5, 0.4, 0.45],
        px=[-4.0, 3.0, -2.0, 4.0, 0.0, -3.5],
        py=[2.5, -2.0, -3.0, 3.0, 0.5, 0.0],
        vx=[3.5, -4.0, 2.5, -3.0, 1.5, 3.0],
        vy=[-2.0, 3.0, 3.5, -2.5, -4.0, 1.0],
        e=1.0, t_end=12.0, walls=True),
}


def default_table():
    return pd.DataFrame({k: list(v) for k, v in DEF.items()}, dtype=float)


def apply_preset(key, presets):
    p = presets[st.session_state[key]]
    if p is None:
        return

    st.session_state["col_n"] = p["n"]
    st.session_state["col_e_num"] = p["e"]
    st.session_state["col_e_sl"] = p["e"]
    st.session_state["col_t_end_num"] = p["t_end"]
    st.session_state["col_t_end_sl"] = p["t_end"]

    if "walls" in p:
        st.session_state["col_use_walls"] = p["walls"]

    tbl = default_table()

    for i in range(p["n"]):
        tbl.loc[i, COL_M] = p["m"][i]

        if "x" in p:
            tbl.loc[i, COL_X] = p["x"][i]
            tbl.loc[i, COL_VX] = p["u"][i]
            tbl.loc[i, COL_R] = 0.0
            tbl.loc[i, COL_Y] = 0.0
            tbl.loc[i, COL_VY] = 0.0
        else:
            tbl.loc[i, COL_R] = p["r"][i]
            tbl.loc[i, COL_X] = p["px"][i]
            tbl.loc[i, COL_Y] = p["py"][i]
            tbl.loc[i, COL_VX] = p["vx"][i]
            tbl.loc[i, COL_VY] = p["vy"][i]

    st.session_state["col_table"] = tbl
    st.session_state["col_ver"] = st.session_state.get("col_ver", 0) + 1
    st.session_state["col_force_run"] = True


def randomize_table(n, is2d, wall_half):
    rng = np.random.default_rng()
    tbl = default_table()

    if is2d:
        half = float(wall_half) if wall_half is not None else 8.0
        positions = []

        for _ in range(n):
            while True:
                candidate = rng.uniform(-half + 1.0, half - 1.0, size=2)
                if all(
                    np.linalg.norm(candidate - other) > 1.5
                    for other in positions
                ):
                    positions.append(candidate)
                    break

        positions = np.array(positions)

        for i in range(n):
            tbl.loc[i, COL_X] = positions[i, 0]
            tbl.loc[i, COL_Y] = positions[i, 1]
            tbl.loc[i, COL_VX] = rng.uniform(-5.0, 5.0)
            tbl.loc[i, COL_VY] = rng.uniform(-5.0, 5.0)

    else:
        xs = np.sort(rng.uniform(-8.0, 8.0, size=n))

        for i in range(n):
            tbl.loc[i, COL_X] = xs[i]
            tbl.loc[i, COL_VX] = rng.uniform(-5.0, 5.0)

    st.session_state["col_table"] = tbl
    st.session_state["col_ver"] = st.session_state.get("col_ver", 0) + 1
    st.session_state["col_force_run"] = True


def reset_state():
    """Restore defaults. Runs as an on_click callback, i.e. before the
    widgets whose keys are written below are instantiated, so writing to
    their session-state keys is allowed."""
    st.session_state["col_table"] = default_table()
    st.session_state["col_n"] = 2
    st.session_state["col_e_num"] = 0.8
    st.session_state["col_e_sl"] = 0.8
    st.session_state["col_t_end_num"] = 10.0
    st.session_state["col_t_end_sl"] = 10.0
    st.session_state["col_use_walls"] = False
    st.session_state["col_ver"] = st.session_state.get("col_ver", 0) + 1
    st.session_state["col_force_run"] = True


st.session_state.setdefault("col_table", default_table())
st.session_state.setdefault("col_ver", 0)
st.session_state.setdefault("col_n", 2)
st.session_state.setdefault("col_e_num", 0.8)
st.session_state.setdefault("col_e_sl", 0.8)
st.session_state.setdefault("col_t_end_num", 10.0)
st.session_state.setdefault("col_t_end_sl", 10.0)
st.session_state.setdefault("col_use_walls", False)
st.session_state.setdefault("col_wall_half_num", 8.0)
st.session_state.setdefault("col_wall_half_sl", 8.0)
st.session_state.setdefault("col_e_wall_num", 1.0)
st.session_state.setdefault("col_e_wall_sl", 1.0)
st.session_state.setdefault("col_vector_scale", 1.0)


def simulate(m, r, P0, V0, e, t_end, walls=None, e_wall=1.0):
    N, D = P0.shape

    for i in range(N):
        if walls is not None and D == 2:
            L = walls
            if (
                P0[i, 0] - r[i] < -L - 1e-9
                or P0[i, 0] + r[i] > L + 1e-9
                or P0[i, 1] - r[i] < -L - 1e-9
                or P0[i, 1] + r[i] > L + 1e-9
            ):
                return None, (
                    f"Ball {i + 1} starts outside the arena box "
                    f"[-{L:.1f}, {L:.1f}] m. Move it inside or widen the walls."
                )

        for j in range(i + 1, N):
            gap = np.linalg.norm(P0[j] - P0[i])
            required_gap = r[i] + r[j]

            if gap < required_gap - 1e-9 or gap < 1e-9:
                return None, (
                    f"Balls {i + 1} and {j + 1} overlap at the start. "
                    "Move them apart so that their gap is positive."
                )

    T = [0.0]
    P = [P0.copy()]
    Vint = [V0.copy()]
    pos = P0.copy()
    vel = V0.copy()
    t_now = 0.0
    events = []

    while len(events) < MAX_EVENTS:
        candidates = []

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
                candidates.append((tc, "ball", i, j))

        if walls is not None and D == 2:
            L = walls

            for i in range(N):
                for ax_idx in range(2):
                    v_comp = vel[i, ax_idx]

                    if v_comp > 1e-12:
                        tc = (L - r[i] - pos[i, ax_idx]) / v_comp
                        if tc >= -1e-12:
                            candidates.append(
                                (max(tc, 0.0), "wall", i, (ax_idx, 1))
                            )

                    elif v_comp < -1e-12:
                        tc = (-L + r[i] - pos[i, ax_idx]) / v_comp
                        if tc >= -1e-12:
                            candidates.append(
                                (max(tc, 0.0), "wall", i, (ax_idx, -1))
                            )

        if not candidates:
            break

        min_tc = min(candidate[0] for candidate in candidates)
        simultaneous = [
            candidate
            for candidate in candidates
            if candidate[0] <= min_tc + SIMULTANEOUS_TOL
        ]

        if t_now + min_tc > t_end:
            break

        tc = min_tc
        pos = pos + vel * tc
        t_now += tc

        for kind, i, target in [
            (candidate[1], candidate[2], candidate[3])
            for candidate in simultaneous
        ]:
            if kind == "ball":
                j = target

                if D == 1:
                    # Normal along the approach direction. Using the position
                    # difference is unreliable when the balls meet exactly (the
                    # float difference can be zero or the wrong sign, which made
                    # head-on collisions get skipped). Approaching balls always
                    # have vel[i] > vel[j] along the line, by the candidate filter.
                    n_hat = np.array([1.0 if vel[i, 0] > vel[j, 0] else -1.0])
                    pt = (pos[i] + pos[j]) / 2.0
                else:
                    d_c = pos[j] - pos[i]
                    n_hat = d_c / max(np.linalg.norm(d_c), 1e-12)
                    pt = pos[i] + (
                        r[i] / max(r[i] + r[j], 1e-12)
                    ) * d_c

                vn = (vel[i] - vel[j]) @ n_hat

                if vn <= 1e-12:
                    continue

                mi, mj = m[i], m[j]
                reduced_mass = mi * mj / (mi + mj)
                impulse_scalar = (1.0 + e) * vn
                impulse = impulse_scalar * reduced_mass * n_hat

                ke_before = (
                    0.5 * mi * np.dot(vel[i], vel[i])
                    + 0.5 * mj * np.dot(vel[j], vel[j])
                )

                vel[i] = vel[i] - impulse_scalar * mj / (mi + mj) * n_hat
                vel[j] = vel[j] + impulse_scalar * mi / (mi + mj) * n_hat

                ke_after = (
                    0.5 * mi * np.dot(vel[i], vel[i])
                    + 0.5 * mj * np.dot(vel[j], vel[j])
                )
                energy_lost = ke_before - ke_after

                e_meas = (
                    ((vel[j] - vel[i]) @ n_hat) / vn
                    if vn > 1e-12
                    else float("nan")
                )

                events.append(dict(
                    t=t_now,
                    kind="ball",
                    i=i,
                    j=j,
                    label=f"Ball {i + 1} & Ball {j + 1}",
                    point=pt,
                    e=e_meas,
                    impulse=impulse,
                    energy_lost=energy_lost,
                ))

            else:
                ax_idx, sign = target
                v_ax = vel[i, ax_idx]
                vel[i, ax_idx] = -e_wall * v_ax

                pos[i, ax_idx] -= sign * 1e-9

                pt = pos[i].copy()
                pt[ax_idx] += sign * r[i]

                wall_name = (
                    ("Right" if sign > 0 else "Left")
                    if ax_idx == 0
                    else ("Top" if sign > 0 else "Bottom")
                )

                wall_imp = np.zeros(D)
                wall_imp[ax_idx] = m[i] * (-e_wall * v_ax - v_ax)
                wall_ke_loss = (
                    0.5 * m[i] * v_ax**2 - 0.5 * m[i] * (e_wall * v_ax)**2
                )

                events.append(dict(
                    t=t_now,
                    kind="wall",
                    i=i,
                    j=-1,
                    label=f"Ball {i + 1} & {wall_name} wall",
                    point=pt,
                    e=e_wall,
                    impulse=wall_imp,
                    energy_lost=wall_ke_loss,
                ))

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

    ke_int = [
        0.5 * float(np.sum(m * np.sum(Vk**2, axis=1)))
        for Vk in Vint[:-1]
    ]

    KE0_ball = 0.5 * m * np.sum(V0**2, axis=1)
    KEF_ball = 0.5 * m * np.sum(vel**2, axis=1)

    P0_tot = (m[:, None] * V0).sum(axis=0)
    v_com = P0_tot / np.sum(m)

    sim = dict(
        T=T,
        P=P,
        Vint=Vint,
        events=events,
        ke_int=ke_int,
        m=m,
        V0=V0,
        VF=vel.copy(),
        KE0_ball=KE0_ball,
        KEF_ball=KEF_ball,
        P0_tot=P0_tot,
        PF_tot=(m[:, None] * vel).sum(axis=0),
        v_com=v_com,
        walls=walls,
        KE0=float(KE0_ball.sum()),
        KEF=float(KEF_ball.sum()),
        capped=capped,
        t_end=t_end,
    )

    return sim, None


def state_at_time(sim, t_query, com_frame=False):
    T, P, Vint = sim["T"], sim["P"], sim["Vint"]
    idx = int(
        np.clip(
            np.searchsorted(T, t_query, side="right") - 1,
            0,
            len(T) - 2,
        )
    )

    dt = t_query - T[idx]
    pos = P[idx] + Vint[idx] * dt
    vel = Vint[idx].copy()

    if com_frame:
        pos = pos - sim["v_com"] * t_query
        vel = vel - sim["v_com"]

    return pos, vel


def ke_series(T, ke_int):
    xs, ys = [], []

    for k in range(len(ke_int)):
        xs += [T[k], T[k + 1]]
        ys += [ke_int[k], ke_int[k]]

    return xs, ys


def make_geometry(P_list, V_list, m, r, is2d, walls=None):
    m = np.asarray(m, dtype=float)
    vmax = max(
        max(float(np.max(np.linalg.norm(V, axis=1))) for V in V_list),
        1e-9,
    )
    allP = np.vstack(P_list)

    if is2d:
        rd = np.asarray(r, dtype=float)
        rmax = float(np.max(rd))
        arrow = 2.1 * rmax
        s = arrow / vmax

        xs, ys = allP[:, 0], allP[:, 1]
        label_margin = max(1.4, 1.8 * rmax)
        margin = rmax + arrow + label_margin

        if walls is not None:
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
        span = max(float(xs.max() - xs.min()), 4.0)
        base = 0.07 * span
        rd = base * (0.8 + 0.2 * np.sqrt(m / m.max()))
        rmax = float(np.max(rd))
        arrow = 0.22 * span
        s = arrow / vmax

        xlo = float(xs.min()) - 0.08 * span - rmax
        xhi = float(xs.max()) + 0.08 * span + rmax + arrow * 0.5
        W = xhi - xlo
        H = max(0.45 * W, 7.0 * rmax)
        ylo = -0.2 * H
        yhi = ylo + H
        lim = (xlo, xhi, ylo, yhi)

    return lim, s, rd


def draw_scene(
    ax, P, V, m, r, is2d, title, lim, s, rd,
    trajectories=None, events=None, walls=None
):
    ax.set_facecolor(C_PANEL)
    ax.set_title(title, fontsize=13, fontweight="bold", color=C_HEAD, pad=10)
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    rmax = float(np.max(rd))

    if not is2d:
        ax.axhline(0, color="#64748B", lw=2.0, zorder=1)
        ax.set_yticks([])
        ax.set_xlabel("Position x (m)", fontsize=10, color=p["muted"])

        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

        ax.spines["bottom"].set_color("#94A3B8")
        ax.set_aspect("equal", adjustable="box")

    else:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)", fontsize=10, color=p["muted"])
        ax.set_ylabel("y (m)", fontsize=10, color=p["muted"])
        ax.grid(
            True,
            linestyle="--",
            linewidth=0.5,
            color=p["grid"],
            alpha=0.9,
        )

        for spine in ax.spines.values():
            spine.set_color("#CBD5E1")

        if walls is not None:
            ax.add_patch(Rectangle(
                (-walls, -walls),
                2 * walls,
                2 * walls,
                fill=False,
                edgecolor=p["muted"],
                lw=1.6,
                zorder=2,
            ))

    if trajectories is not None and is2d:
        for i in range(len(m)):
            ax.plot(
                trajectories[:, i, 0],
                trajectories[:, i, 1],
                color=BALL_COLORS[i],
                ls=":",
                lw=1.0,
                alpha=0.35,
                zorder=1,
            )

    if events:
        for ev in events:
            pt = ev["point"]
            ex, ey = (pt[0], pt[1]) if is2d else (pt[0], 0.0)
            ax.scatter(
                [ex],
                [ey],
                marker="x",
                s=36,
                linewidths=1.4,
                color=C_IMPACT,
                alpha=0.7,
                zorder=2,
            )

    P_arr = np.asarray(P, dtype=float)
    m_arr = np.asarray(m, dtype=float)
    com_pt = (m_arr[:, None] * P_arr).sum(axis=0) / max(float(m_arr.sum()), 1e-12)
    cx_com = float(com_pt[0])
    cy_com = float(com_pt[1]) if is2d else 0.0
    ax.scatter([cx_com], [cy_com], marker="+", s=110, linewidths=2.0, color="#F59E0B", zorder=6)

    for i in range(len(m)):
        col = BALL_COLORS[i]
        R = rd[i]
        c = (
            np.array(P[i], dtype=float)
            if is2d
            else np.array([P[i, 0], R])
        )
        v = np.array(V[i], dtype=float)
        speed = float(np.linalg.norm(v))

        ax.add_patch(Circle(
            c,
            R,
            facecolor=col,
            edgecolor=C_HEAD,
            lw=1.2,
            zorder=3,
        ))
        ax.text(
            c[0],
            c[1],
            f"{i + 1}",
            ha="center",
            va="center",
            color="white",
            fontsize=15 if is2d else 18,
            fontweight="bold",
            zorder=4,
        )

        arrow_style = dict(
            arrowstyle="-|>,head_length=0.7,head_width=0.4",
            color=col,
            lw=3.0,
            shrinkA=0,
            shrinkB=0,
        )

        if is2d:
            ax.text(
                c[0],
                c[1] - R - 0.08 * rmax,
                f"m{i + 1} = {m[i]:.2f} kg",
                ha="center",
                va="top",
                fontsize=9,
                color=p["muted"],
            )

            if speed > 1e-9:
                unit = v / speed
                start = c + unit * R
                tip = start + unit * (s * speed)

                ax.annotate(
                    "",
                    xy=tip,
                    xytext=start,
                    arrowprops=arrow_style,
                    zorder=5,
                )
                ax.annotate(
                    f"{speed:.2f} m/s",
                    xy=tip,
                    xytext=(
                        10 * np.sign(unit[0]) if unit[0] != 0 else 0,
                        10 * np.sign(unit[1]) if unit[1] != 0 else 10,
                    ),
                    textcoords="offset points",
                    ha="left" if unit[0] >= 0 else "right",
                    va="bottom" if unit[1] >= 0 else "top",
                    fontsize=10,
                    color=col,
                    fontweight="bold",
                    zorder=6,
                )
            else:
                ax.text(
                    c[0],
                    c[1] + R + 0.12 * rmax,
                    "0.00 m/s",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    color=col,
                    fontweight="bold",
                    zorder=6,
                )

        else:
            lane_y = 2 * R + 0.4 * R + (i % 3) * 0.9 * R

            if abs(v[0]) > 1e-9:
                dx = v[0] * s
                ax.annotate(
                    "",
                    xy=(c[0] + dx, lane_y),
                    xytext=(c[0], lane_y),
                    arrowprops=arrow_style,
                    zorder=5,
                )
                label_x = c[0] + dx / 2
            else:
                label_x = c[0]

            ax.text(
                label_x,
                lane_y + 0.2 * R,
                f"{abs(v[0]):.2f} m/s",
                ha="center",
                va="bottom",
                fontsize=12,
                color=col,
                fontweight="bold",
                zorder=6,
            )
            ax.text(
                c[0],
                -0.1 * rmax,
                f"m{i + 1} = {m[i]:.2f} kg",
                ha="center",
                va="top",
                fontsize=10,
                color=p["muted"],
            )


with top_l:
    page_header("Collisions: 1D & 2D Simulator", "Simulate 1D and 2D collisions of 2 to 6 balls with optional enclosing walls.", topic="Mechanics", difficulty="Intermediate")
st.caption("Units: mass in kg · position in m · velocity in m/s · time in s · energy in J.")
share_link_bar({"e": st.session_state.get("col_e_num", 1.0), "t": st.session_state.get("col_t_end_num", 10.0)}, label="Share collision parameters", key="col_share")


with section("Setup", "Input",
             "Choose 1D (line) or 2D (plane), how many balls, a preset, or randomize the "
             "table. Presets and the Randomize and Reset buttons apply immediately.",
             expanded=True):
    c1, c2, c3 = st.columns([1.2, 0.58, 2.0])

    mode = c1.radio(
        "Simulation",
        ["1D (line)", "2D (plane)"],
        horizontal=True,
        key="col_mode",
    )
    is2d = mode.startswith("2D")

    last_run = st.session_state.get("col_last_run")
    if last_run and last_run.get("is2d") != is2d:
        st.session_state.pop("col_last_run", None)

    n = c2.number_input(
        "Number of balls",
        min_value=2,
        max_value=MAX_BALLS,
        step=1,
        key="col_n",
    )

    if is2d:
        c3.selectbox(
            "Preset",
            list(PRESETS_2D),
            key="col_preset_2d",
            on_change=apply_preset,
            args=("col_preset_2d", PRESETS_2D),
        )
    else:
        c3.selectbox(
            "Preset",
            list(PRESETS_1D),
            key="col_preset_1d",
            on_change=apply_preset,
            args=("col_preset_1d", PRESETS_1D),
        )

    b1, b2, _ = st.columns([1, 1, 3])

    if b1.button("🎲 Randomize", width="stretch"):
        randomize_table(
            int(st.session_state["col_n"]),
            is2d,
            st.session_state.get("col_wall_half_num", 8.0),
        )
        st.rerun()

    b2.button("↩ Reset", width="stretch", on_click=reset_state)

cols = COLS_2D if is2d else COLS_1D
base = st.session_state["col_table"]
shown = base.iloc[:n][cols].copy()
shown.index = [f"Ball {i + 1}" for i in range(n)]

column_config = {
    COL_M: st.column_config.NumberColumn(
        COL_M,
        min_value=0.01,
        max_value=20.0,
        step=0.01,
        format="%.2f",
        width="medium",
    ),
    COL_R: st.column_config.NumberColumn(
        COL_R,
        min_value=0.01,
        max_value=3.0,
        step=0.01,
        format="%.2f",
        width="medium",
    ),
    COL_X: st.column_config.NumberColumn(
        COL_X,
        min_value=-15.0,
        max_value=15.0,
        step=0.01,
        format="%.2f",
        width="medium",
    ),
    COL_Y: st.column_config.NumberColumn(
        COL_Y,
        min_value=-15.0,
        max_value=15.0,
        step=0.01,
        format="%.2f",
        width="medium",
    ),
    COL_VX: st.column_config.NumberColumn(
        COL_VX,
        min_value=-15.0,
        max_value=15.0,
        step=0.01,
        format="%.2f",
        width="medium",
    ),
    COL_VY: st.column_config.NumberColumn(
        COL_VY,
        min_value=-15.0,
        max_value=15.0,
        step=0.01,
        format="%.2f",
        width="medium",
    ),
}

HELP_E = ("Restitution e of every ball-ball collision: how much of the normal closing "
          "speed survives. 1 = perfectly elastic (no kinetic energy lost), 0 = the balls "
          "stick together. Used the next time you press Simulate.")
HELP_TEND = ("How long to simulate, in seconds. Make it long enough for the balls to "
             "actually meet.")
HELP_WALL = ("Half-width of the square arena. Balls bounce off the four walls.")
HELP_EWALL = ("Restitution of the walls: 1 = bounces off the box with no energy lost, "
              "below 1 = each wall hit also removes some energy.")

with section("Ball inputs", "Input",
             "Edit one row per ball. Nothing is recalculated until you press Simulate.",
             expanded=True), st.form("col_inputs_form"):
    st.caption("One row per ball. Edit the cells, then press Simulate.")

    edited = st.data_editor(
        shown,
        column_config=column_config,
        num_rows="fixed",
        width="content",
        key=(
            f"col_editor_{int(is2d)}_{n}_"
            f"{st.session_state['col_ver']}"
        ),
    )

    run_clicked = st.form_submit_button(
        "▶ Simulate",
        type="primary",
        width="stretch",
    )

with section("Collision settings", "Input",
             "Set the restitution e and the time to simulate, and in 2D enclose the balls "
             "in a square box with its own restitution. These values are used the next "
             "time you press Simulate.",
             expanded=True):
    s1, s2 = st.columns(2)
    with s1:
        _def_ce = read_param("e", 1.0, float, 0.0, 1.0)
        _def_ct = read_param("t", 10.0, float, 1.0, 30.0)
        e = synced_input("Restitution e (0 = sticks, 1 = elastic)", "col_e",
                         0.0, 1.0, _def_ce, 0.01, "%.2f", HELP_E)
    with s2:
        t_end = synced_input("Time to simulate (s)", "col_t_end",
                             1.0, 30.0, _def_ct, 0.5, "%.1f", HELP_TEND)

    if is2d:
        use_walls = st.checkbox(
            "Enclose balls in a square box",
            key="col_use_walls",
        )

        if use_walls:
            w1, w2 = st.columns(2)
            with w1:
                wall_half = synced_input("Box half-width L (m)", "col_wall_half",
                                         2.0, 20.0, 8.0, 0.5, "%.1f", HELP_WALL)
            with w2:
                e_wall = synced_input("Wall restitution e_wall", "col_e_wall",
                                      0.0, 1.0, 1.0, 0.05, "%.2f", HELP_EWALL)
        else:
            wall_half, e_wall = None, 1.0
    else:
        use_walls, wall_half, e_wall = False, None, 1.0


with section("Plot settings", "Input",
             "Choose which diagrams, tables and graphs are drawn, then press "
             "Apply plot settings.",
             expanded=True):
    with st.form("col_plots_form"):
        pc1, pc2, pc3, pc4 = st.columns(4)
        show_diagrams = pc1.checkbox(
            "Scene diagrams", value=True, key="pl_diagrams",
            help="The start / inspect / end diagrams with the inspect-time slider.")
        show_table = pc2.checkbox(
            "Results table", value=True, key="pl_table",
            help="Before and after velocities, momenta and energies.")
        show_log = pc3.checkbox(
            "Collision log", value=True, key="pl_log",
            help="Every collision with its time, contact point, e and energy lost.")
        show_graphs = pc4.checkbox(
            "Motion graphs", value=True, key="pl_graphs",
            help="Positions or paths and kinetic energy against time.")
        st.form_submit_button("Apply plot settings", type="primary", width="stretch")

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
        walls=(
            float(wall_half)
            if (is2d and use_walls and wall_half is not None)
            else None
        ),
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
    P0 = np.column_stack([
        edited[COL_X].to_numpy(dtype=float),
        edited[COL_Y].to_numpy(dtype=float),
    ])
    V0 = np.column_stack([
        edited[COL_VX].to_numpy(dtype=float),
        edited[COL_VY].to_numpy(dtype=float),
    ])
else:
    r = np.zeros(n)
    P0 = edited[[COL_X]].to_numpy(dtype=float)
    V0 = edited[[COL_VX]].to_numpy(dtype=float)

if not np.all(np.isfinite(m)) or np.any(m <= 0):
    st.error("All masses must be positive finite numbers.")
    st.stop()

if is2d:
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        st.error("All 2D radii must be positive finite numbers.")
        st.stop()

if not np.all(np.isfinite(P0)) or not np.all(np.isfinite(V0)):
    st.error("Positions and velocities must be finite numbers.")
    st.stop()

sim, msg = simulate(
    m,
    r,
    P0,
    V0,
    e,
    t_end,
    walls=walls,
    e_wall=e_wall,
)

if sim is not None:
    with section("Initial setup (t = 0)", "Essential",
                 "Live preview of the starting positions, radii, masses, and initial velocities at t = 0.",
                 expanded=True):
        P_init, V_init = state_at_time(sim, 0.0, com_frame=False)
        lim0, s0, rd0 = make_geometry([P_init], [V_init], m, r, is2d, walls=walls)
        with st.container(border=True):
            fig_c0, ax_c0 = plt.subplots(figsize=(6.6, 4.4) if is2d else (9.8, 3.6), dpi=120)
            draw_scene(ax_c0, P_init, V_init, m, r, is2d, "Initial setup (t = 0.00 s)", lim0, s0, rd0, walls=walls)
            fig_c0.tight_layout()
            show(fig_c0, download_name="collisions_diagram")

if msg:
    st.error(msg)
elif sim is not None and sim["capped"]:
    st.warning(
        f"More than {MAX_EVENTS} collisions occurred. "
        "The results stop there."
    )

if sim is not None:
    ball_events_all = [
        ev for ev in sim["events"] if ev["kind"] == "ball"
    ]
    es_all = [
        ev["e"] for ev in ball_events_all if not np.isnan(ev["e"])
    ]
    loss_all = (
        100 * (1 - sim["KEF"] / sim["KE0"])
        if sim["KE0"] > 0
        else 0.0
    )
    mean_e_all = float(np.mean(es_all)) if es_all else None
    dP_all = np.linalg.norm(sim["PF_tot"] - sim["P0_tot"])

    with section("Result status", "Essential",
                 "The headline numbers for the run: how many collisions happened, how much "
                 "kinetic energy was lost, the mean measured restitution, and how well "
                 "momentum was conserved.", expanded=True):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Collisions", len(sim["events"]))
        k2.metric("Energy lost", f"{loss_all:.1f} %")
        k3.metric(
            "Mean measured e",
            f"{mean_e_all:.2f}" if mean_e_all is not None else "—",
        )
        k4.metric("Momentum change", f"{dP_all:.2f}")

        st.caption(
            f"{n} balls · {'2D' if is2d else '1D'} · e = {e:.2f} · "
            f"t = {t_end:.2f} s"
            + (f" · box ±{walls:.1f} m" if walls else "")
        )

    with section("Conservation checks", "Core",
                 "The event log keeps its own books: every collision records the momentum "
                 "impulse it applied and the kinetic energy it removed. Adding those up "
                 "must reproduce the total change between the first and last frame.",
                 expanded=True):
        D_dim = 2 if is2d else 1
        imp_sum = np.zeros(D_dim)
        for ev_ in sim["events"]:
            if ev_["kind"] == "wall":
                imp_sum = imp_sum + np.asarray(ev_["impulse"], dtype=float)
        dP_vec = np.asarray(sim["PF_tot"], dtype=float) - np.asarray(
            sim["P0_tot"], dtype=float)
        imp_err = float(np.linalg.norm(dP_vec - imp_sum))
        p_scale = max(float(np.sum(m * np.linalg.norm(V0, axis=1))), 1e-9)
        ke_loss = sim["KE0"] - sim["KEF"]
        ke_books = float(sum(ev_["energy_lost"] for ev_ in sim["events"]))
        ke_err = abs(ke_loss - ke_books)
        ke_rel = 100 * ke_err / max(sim["KE0"], 1e-9)

        rows_chk = [
            ("Event-log balance: |ΔP − Σ collision impulses|",
             ["0 (exact)", f"{imp_err:.2e}",
              check_mark(imp_err <= 1e-6 * p_scale)],
             True),
            ("Event-log balance: |ΔKE − Σ collision losses|",
             ["0 (exact)", f"{ke_err:.2e} J", check_mark(ke_rel < 0.01)],
             False),
        ]
        if walls is None:
            rows_chk.insert(0, (
                "Momentum conservation (no walls): |P_end − P_start|",
                ["0", f"{float(np.linalg.norm(dP_vec)):.2e}",
                 check_mark(float(np.linalg.norm(dP_vec)) <= 1e-6 * p_scale)],
                False))
            if abs(e - 1.0) < 1e-9:
                ke_drop_pct = 100 * (sim["KE0"] - sim["KEF"]) / max(sim["KE0"], 1e-9)
                rows_chk.append((
                    "Elastic run (e = 1, no walls): kinetic energy kept",
                    ["100 %", f"{100 - ke_drop_pct:.4f} %",
                     check_mark(abs(ke_drop_pct) < 0.5)],
                    False))
        ev_times = [ev["t"] for ev in sim["events"]]
        dt_gaps = np.diff(ev_times) if len(ev_times) >= 2 else np.array([])
        min_gap = float(np.min(dt_gaps)) if dt_gaps.size else float("nan")
        n_rapid = int(np.sum(dt_gaps < 1e-5)) if dt_gaps.size else 0
        rows_chk.append((
            f"Solver diagnostics: {len(sim['events'])}/{MAX_EVENTS} events · rapid hits (Δt < 10⁻⁵ s): {n_rapid}",
            ["—", f"min Δt = {min_gap:.2e} s" if np.isfinite(min_gap) else "no pairs", check_mark(not sim["capped"])],
            False,
        ))
        st.markdown(results_table(["Check", "Expected", "Measured", "Verdict"],
                                  rows_chk), unsafe_allow_html=True)
        if walls is not None:
            st.caption("The arena walls exert external impulses, so total momentum changes "
                       "by design. The balance rows still pass because the log records each "
                       "wall impulse and wall energy loss too.")
        if e < 1.0:
            st.caption(f"e = {e:.2f} < 1, so every ball-ball collision removes some "
                       "kinetic energy; the balance rows confirm the books match the "
                       "net loss between the first and last frame.")

st.divider()

FIG_1D = (10, 3.8)
FIG_2D = (7.5, 7.5)

_tab_0, _tab_1, _tab_2, _tab_3, _tab_4 = st.tabs(['🔴 Scene Diagrams', '🔵 Results Table', '🟠 Collision Log & CSV', '🟢 Motion Graphs', '⚪ Derivations & Equations'])

with _tab_0:
    with section("1. Start, inspect and end diagrams", "Essential",
                 "Arrow = direction and length (longer = faster). Label = speed in m/s. Dotted "
                 "lines = paths. × = impacts. Move the inspect-time slider to see any moment, "
                 "or switch to the centre-of-mass frame.", expanded=True):
        if not show_diagrams:
            off_msg("Scene diagrams")
        elif sim is None:
            st.info("No simulation to draw. See the message above.")
        else:
            with st.container(border=True):
                d1, d2, d3 = st.columns([3, 1, 1])

                t_inspect = d1.slider(
                    "Inspect time t (s)",
                    min_value=0.0,
                    max_value=float(t_end),
                    value=round(float(t_end) / 2.0, 2),
                    step=0.05,
                    key="col_t_inspect",
                )

                com_frame = d2.checkbox(
                    "Centre-of-mass frame",
                    value=False,
                    disabled=(walls is not None),
                    key="col_com_frame",
                    help=(
                        "Shift positions and velocities so total momentum is zero "
                        "(disabled when arena walls are active)."
                    ),
                )

                vector_scale = d3.slider(
                    "Arrow scale",
                    min_value=0.5,
                    max_value=3.0,
                    value=1.0,
                    step=0.1,
                    key="col_vector_scale",
                )

                if walls is not None:
                    com_frame = False

            P_start, V_start = state_at_time(sim, 0.0, com_frame=com_frame)
            P_mid, V_mid = state_at_time(sim, t_inspect, com_frame=com_frame)
            P_end, V_end = state_at_time(sim, t_end, com_frame=com_frame)

            if com_frame:
                trajs_com = (
                    sim["P"]
                    - sim["v_com"][None, None, :] * sim["T"][:, None, None]
                )
                evs_com = [
                    {
                        **ev,
                        "point": (
                            np.asarray(ev["point"])
                            - sim["v_com"] * ev["t"]
                        ),
                    }
                    for ev in sim["events"]
                ]
            else:
                trajs_com = sim["P"]
                evs_com = sim["events"]

            Ps = [
                P_start,
                P_mid,
                P_end,
                trajs_com.reshape(-1, 2 if is2d else 1),
            ]
            Vs = [V_start, V_mid, V_end]

            lim, s, rd = make_geometry(Ps, Vs, m, r, is2d, walls=walls)
            s *= float(st.session_state.get("col_vector_scale", 1.0))

            figsize = FIG_2D if is2d else FIG_1D
            frame_tag = " (COM frame)" if com_frame else ""

            panels = [
                (
                    P_start,
                    V_start,
                    f"Start, t = 0.00 s{frame_tag}",
                    None,
                    None,
                ),
                (
                    P_mid,
                    V_mid,
                    f"Inspect, t = {t_inspect:.2f} s{frame_tag}",
                    trajs_com,
                    [ev for ev in evs_com if ev["t"] <= t_inspect],
                ),
                (
                    P_end,
                    V_end,
                    f"End, t = {t_end:.2f} s{frame_tag}",
                    trajs_com,
                    evs_com,
                ),
            ]

            for P_pan, V_pan, title_pan, tr_pan, ev_pan in panels:
                fig, ax = plt.subplots(figsize=figsize, dpi=120)
                draw_scene(
                    ax,
                    P_pan,
                    V_pan,
                    m,
                    r,
                    is2d,
                    title_pan,
                    lim,
                    s,
                    rd,
                    trajectories=tr_pan,
                    events=ev_pan,
                    walls=walls,
                )
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)


with _tab_1:
    with section("2. Results table", "Core",
                 "Before and after velocities, momenta and kinetic energies for every ball, "
                 "with the number of collisions, the energy lost and the restitution check at "
                 "the bottom.", expanded=True):
        if not show_table:
            off_msg("Results table")
        elif sim is None:
            st.info("No simulation to show. See the message above.")
        else:
            events = sim["events"]
            ball_events = [ev for ev in events if ev["kind"] == "ball"]
            es = [ev["e"] for ev in ball_events if not np.isnan(ev["e"])]
            loss = (
                100 * (1 - sim["KEF"] / sim["KE0"])
                if sim["KE0"] > 0
                else 0.0
            )
            mean_e = float(np.mean(es)) if es else None
            V0s, VFs = sim["V0"], sim["VF"]

            if not is2d:
                rows = []

                for i in range(n):
                    rows.append((
                        f"Ball {i + 1} velocity (m/s)",
                        [f2(V0s[i, 0]), f2(VFs[i, 0])],
                        False,
                    ))

                for i in range(n):
                    rows.append((
                        f"Ball {i + 1} kinetic energy (J)",
                        [
                            f2(sim["KE0_ball"][i]),
                            f2(sim["KEF_ball"][i]),
                        ],
                        False,
                    ))

                rows += [
                    (
                        "Momentum (kg·m/s)",
                        [
                            f2(sim["P0_tot"][0]),
                            f2(sim["PF_tot"][0]),
                        ],
                        False,
                    ),
                    (
                        "Centre-of-mass velocity (m/s)",
                        [f2(sim["v_com"][0]), f2(sim["v_com"][0])],
                        False,
                    ),
                    (
                        "Total kinetic energy (J)",
                        [f2(sim["KE0"]), f2(sim["KEF"])],
                        False,
                    ),
                    (
                        "Number of collisions",
                        ["—", str(len(events))],
                        True,
                    ),
                    (
                        "Kinetic energy lost (%)",
                        ["—", f2(loss)],
                        True,
                    ),
                    (
                        "Restitution check (mean measured e)",
                        [
                            "—",
                            f2(mean_e) if mean_e is not None else "—",
                        ],
                        True,
                    ),
                ]

                headers = [
                    "Quantity",
                    "Before (t = 0)",
                    f"After (t = {t_end:.2f} s)",
                ]

            else:
                rows = []

                for i in range(n):
                    b, a = V0s[i], VFs[i]
                    rows.append((
                        f"Ball {i + 1} velocity, before (m/s)",
                        [
                            f2(b[0]),
                            f2(b[1]),
                            f2(np.hypot(*b)),
                        ],
                        False,
                    ))
                    rows.append((
                        f"Ball {i + 1} velocity, after (m/s)",
                        [
                            f2(a[0]),
                            f2(a[1]),
                            f2(np.hypot(*a)),
                        ],
                        False,
                    ))

                for i in range(n):
                    rows.append((
                        f"Ball {i + 1} kinetic energy, before / after (J)",
                        [
                            "—",
                            "—",
                            (
                                f"{sim['KE0_ball'][i]:.2f} / "
                                f"{sim['KEF_ball'][i]:.2f}"
                            ),
                        ],
                        False,
                    ))

                P0t, PFt = sim["P0_tot"], sim["PF_tot"]
                dP = PFt - P0t

                rows += [
                    (
                        "Momentum, before (kg·m/s)",
                        [
                            f2(P0t[0]),
                            f2(P0t[1]),
                            f2(np.hypot(*P0t)),
                        ],
                        False,
                    ),
                    (
                        "Momentum, after (kg·m/s)",
                        [
                            f2(PFt[0]),
                            f2(PFt[1]),
                            f2(np.hypot(*PFt)),
                        ],
                        False,
                    ),
                    (
                        "Momentum change"
                        + (
                            " (0 without walls)"
                            if walls is None
                            else " (wall impulse)"
                        ),
                        [
                            f2(dP[0]),
                            f2(dP[1]),
                            f2(np.hypot(*dP)),
                        ],
                        False,
                    ),
                    (
                        "Total kinetic energy, before / after (J)",
                        [
                            "—",
                            "—",
                            f"{sim['KE0']:.2f} / {sim['KEF']:.2f}",
                        ],
                        False,
                    ),
                    (
                        "Number of collisions (ball-ball / total)",
                        [
                            "—",
                            "—",
                            f"{len(ball_events)} / {len(events)}",
                        ],
                        True,
                    ),
                    (
                        "Kinetic energy lost (%)",
                        ["—", "—", f2(loss)],
                        True,
                    ),
                    (
                        "Restitution along normal (mean ball-ball e)",
                        [
                            "—",
                            "—",
                            f2(mean_e) if mean_e is not None else "—",
                        ],
                        True,
                    ),
                ]

                headers = [
                    "Quantity",
                    "x component",
                    "y component",
                    "Resultant",
                ]

            st.markdown(results_table(headers, rows), unsafe_allow_html=True)
            st.caption(
                "Momentum is conserved in every ball-to-ball collision. "
                "Kinetic energy falls only in inelastic impacts (e < 1)."
            )



with _tab_2:
    with section("3. Collision log and download", "Important",
                 "Every collision in order: the time, the participants, the contact point, the "
                 "measured restitution and the energy lost, with a CSV download.",
                 expanded=True):
        if not show_log:
            off_msg("Collision log")
        elif sim is None:
            st.info("No simulation, so there are no collisions to log.")
        else:
            if events:
                log_rows = []
                csv_records = []

                for k, ev in enumerate(events):
                    pt = ev["point"]
                    pt_text = (
                        f"x = {pt[0]:.2f} m"
                        if not is2d
                        else f"({pt[0]:.2f}, {pt[1]:.2f}) m"
                    )

                    impulse = ev.get(
                        "impulse",
                        np.zeros(2 if is2d else 1),
                    )
                    energy_lost = ev.get("energy_lost", 0.0)

                    log_rows.append((
                        f"#{k + 1}",
                        [
                            f"{ev['t']:.3f}",
                            ev["label"],
                            pt_text,
                            f2(ev["e"]),
                            f2(energy_lost),
                        ],
                        False,
                    ))

                    csv_records.append({
                        "Collision": k + 1,
                        "Time_s": round(ev["t"], 4),
                        "Participants": ev["label"],
                        "Contact_x_m": round(float(pt[0]), 4),
                        "Contact_y_m": (
                            round(float(pt[1]), 4) if is2d else 0.0
                        ),
                        "Restitution_e": round(float(ev["e"]), 4),
                        "Impulse_x_Ns": round(float(impulse[0]), 4),
                        "Impulse_y_Ns": (
                            round(float(impulse[1]), 4) if is2d else 0.0
                        ),
                        "Energy_lost_J": round(float(energy_lost), 4),
                    })

                st.markdown(
                    results_table(
                        [
                            "#",
                            "Time (s)",
                            "Participants",
                            "Contact point",
                            "Measured e",
                            "Energy lost (J)",
                        ],
                        log_rows,
                    ),
                    unsafe_allow_html=True,
                )

                st.download_button(
                    "⬇ Download collision log (CSV)",
                    data=pd.DataFrame(csv_records).to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name=(
                        f"collisions_{'2d' if is2d else '1d'}.csv"
                    ),
                    mime="text/csv",
                    key="col_download_csv",
                )

            else:
                st.info(
                    "No collisions happen within the simulated time, so every "
                    "ball moves in a straight line."
                )


with _tab_3:
    with section("4. Motion graphs", "Supporting",
                 "Position against time (1D) or the paths (2D), and the total kinetic energy "
                 "over the run, with every collision marked.",
                 expanded=True):
        if not show_graphs:
            off_msg("Motion graphs")
        elif sim is None:
            st.info("No simulation to graph. See the message above.")
        else:
            t_inspect = float(st.session_state.get(
                "col_t_inspect", round(float(t_end) / 2.0, 2)))
            T = sim["T"]
            Pa = sim["P"]

            if not is2d:
                fig, (ax1, ax2) = plt.subplots(
                    2,
                    1,
                    figsize=(8.2, 4.6),
                    sharex=True,
                    dpi=120,
                )
            else:
                fig, (ax_xy, ax2) = plt.subplots(
                    2,
                    1,
                    figsize=(7.6, 6.8),
                    dpi=120,
                )

            for ax in (
                (ax1, ax2) if not is2d else (ax_xy, ax2)
            ):
                ax.set_facecolor(C_PANEL)
                ax.grid(
                    True,
                    linestyle="--",
                    linewidth=0.5,
                    color=p["grid"],
                    alpha=0.9,
                )

                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)

            if not is2d:
                for i in range(n):
                    ax1.plot(
                        T,
                        Pa[:, i, 0],
                        color=BALL_COLORS[i],
                        lw=2.0,
                        label=f"Ball {i + 1} ({m[i]:.1f} kg)",
                    )

                for ev in sim["events"]:
                    ax1.scatter(
                        [ev["t"]],
                        [ev["point"][0]],
                        color=C_IMPACT,
                        s=25,
                        alpha=0.7,
                        zorder=5,
                    )

                ax1.axvline(
                    t_inspect,
                    color="#6366F1",
                    ls="--",
                    lw=1.0,
                    alpha=0.7,
                    label="Inspect t",
                )
                ax1.set_title(
                    "Position against time (red dots = collisions)",
                    fontsize=11,
                    fontweight="bold",
                    color=C_HEAD,
                )
                ax1.set_ylabel("Position x (m)", color=p["muted"])
                ax1.legend(
                    fontsize=8,
                    frameon=True,
                    facecolor="white",
                    edgecolor=p["border"],
                )

            else:
                if walls is not None:
                    ax_xy.add_patch(Rectangle(
                        (-walls, -walls),
                        2 * walls,
                        2 * walls,
                        fill=False,
                        edgecolor=p["muted"],
                        lw=1.6,
                    ))

                for i in range(n):
                    col = BALL_COLORS[i]
                    ax_xy.plot(
                        Pa[:, i, 0],
                        Pa[:, i, 1],
                        color=col,
                        lw=1.2,
                        ls=":",
                        alpha=0.5,
                        label=f"Ball {i + 1}",
                    )
                    ax_xy.add_patch(Circle(
                        Pa[0, i],
                        r[i],
                        facecolor="none",
                        edgecolor=col,
                        lw=1.0,
                        ls="--",
                        alpha=0.6,
                        zorder=3,
                    ))
                    ax_xy.add_patch(Circle(
                        Pa[-1, i],
                        r[i],
                        facecolor=col,
                        edgecolor=C_HEAD,
                        lw=1.0,
                        zorder=4,
                    ))
                    ax_xy.text(
                        Pa[-1, i, 0],
                        Pa[-1, i, 1],
                        f"{i + 1}",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=10,
                        fontweight="bold",
                        zorder=5,
                    )

                for ev in sim["events"]:
                    ax_xy.scatter(
                        [ev["point"][0]],
                        [ev["point"][1]],
                        marker="x",
                        color=C_IMPACT,
                        s=30,
                        linewidths=1.2,
                        alpha=0.7,
                        zorder=6,
                    )

                ax_xy.set_aspect("equal")
                ax_xy.set_xlabel("x (m)", color=p["muted"])
                ax_xy.set_ylabel("y (m)", color=p["muted"])
                ax_xy.set_title(
                    "Paths (dashed ring = start, solid = end, × = impact)",
                    fontsize=11,
                    fontweight="bold",
                    color=C_HEAD,
                )
                ax_xy.legend(
                    fontsize=8,
                    frameon=True,
                    facecolor="white",
                    edgecolor=p["border"],
                )

            kt, kk = ke_series(T, sim["ke_int"])
            ax2.plot(
                kt,
                kk,
                color=p["text"],
                lw=2.0,
                label="Total kinetic energy",
            )
            ax2.fill_between(
                kt,
                kk,
                sim["KE0"],
                color="#FCA5A5",
                alpha=0.22,
                label="Energy dissipated",
            )

            for ev in sim["events"]:
                ax2.axvline(
                    ev["t"],
                    color="#94A3B8",
                    ls=":",
                    lw=0.9,
                )

            ax2.axvline(
                t_inspect,
                color="#6366F1",
                ls="--",
                lw=1.0,
                alpha=0.7,
            )
            ax2.set_ylim(0, max(sim["KE0"] * 1.15, 1.0))
            ax2.set_xlabel("Time t (s)", color=p["muted"])
            ax2.set_ylabel("Kinetic energy (J)", color=p["muted"])
            ax2.set_title(
                "Kinetic energy over time",
                fontsize=11,
                fontweight="bold",
                color=C_HEAD,
            )
            ax2.legend(
                fontsize=8,
                frameon=True,
                facecolor="white",
                edgecolor=p["border"],
            )

            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)


with _tab_4:
    with section("Full equation list", "Optional",
                 "Every equation used on this page: momentum conservation, the restitution "
                 "law and the impact-time condition.", expanded=True):
        st.latex(
            r"\sum_i m_i \vec u_i = \sum_i m_i \vec v_i "
            r"\quad \text{(momentum is conserved in ball-ball impacts)}"
        )
        st.latex(
            r"v_n = (\vec u_i - \vec u_j)\cdot\hat n "
            r"\quad \text{(approach speed along the normal)}"
        )
        st.latex(
            r"\vec v_i = \vec u_i - "
            r"\frac{(1+e)\,m_j}{m_i+m_j}\,v_n\,\hat n"
        )
        st.latex(
            r"\vec v_j = \vec u_j + "
            r"\frac{(1+e)\,m_i}{m_i+m_j}\,v_n\,\hat n"
        )
        st.latex(
            r"e = \frac{(\vec v_j - \vec v_i)\cdot\hat n}{v_n} "
            r"\quad \text{(restitution)}"
        )
        st.latex(
            r"|\vec r_j(t) - \vec r_i(t)| = r_i + r_j "
            r"\quad \text{(impact time, first root)}"
        )
        st.caption(
            "In 1D the balls are points, so the normal is +1 or -1 and the "
            "radii are 0. In 2D the normal points along the line of centres "
            "at contact, so the velocity components tangent to it do not "
            "change (no friction)."
        )


render_footer()
