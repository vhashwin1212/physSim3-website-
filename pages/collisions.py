"""Collisions: 1D & 2D event-driven rigid-sphere simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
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
    page_title="Collisions: 1D & 2D — PhysSim",
    page_icon="⚛️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------
BALL_COLORS = ["#4C8BF5", "#F59E0B", "#22C55E", "#A855F7", "#06B6D4", "#EC4899"]
MAX_BALLS = 6
MAX_EVENTS = 5000
SIMULTANEOUS_TOL = 1e-9

PRESETS_1D = {
    "Head-on unequal masses": [
        {"Mass (kg)": 2.0, "Radius (m)": 0.4, "x (m)": -3.0, "vx (m/s)": 2.5},
        {"Mass (kg)": 1.0, "Radius (m)": 0.3, "x (m)": 2.0, "vx (m/s)": -1.5},
    ],
    "Newton's cradle (4 balls)": [
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": -3.5, "vx (m/s)": 3.0},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 0.0, "vx (m/s)": 0.0},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 0.72, "vx (m/s)": 0.0},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 1.44, "vx (m/s)": 0.0},
    ],
    "Velocity slingshot (3 balls)": [
        {"Mass (kg)": 9.0, "Radius (m)": 0.5, "x (m)": -3.0, "vx (m/s)": 2.0},
        {"Mass (kg)": 3.0, "Radius (m)": 0.4, "x (m)": 0.0, "vx (m/s)": 0.0},
        {"Mass (kg)": 1.0, "Radius (m)": 0.3, "x (m)": 2.0, "vx (m/s)": 0.0},
    ],
}

PRESETS_2D = {
    "Glancing 2-ball collision": [
        {"Mass (kg)": 1.5, "Radius (m)": 0.4, "x (m)": -3.0, "y (m)": -0.3, "vx (m/s)": 2.5, "vy (m/s)": 0.1},
        {"Mass (kg)": 1.5, "Radius (m)": 0.4, "x (m)": 1.5, "y (m)": 0.25, "vx (m/s)": -1.2, "vy (m/s)": 0.0},
    ],
    "Billiards break (4 balls)": [
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": -3.5, "y (m)": 0.0, "vx (m/s)": 4.0, "vy (m/s)": 0.0},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 1.0, "y (m)": 0.0, "vx (m/s)": 0.0, "vy (m/s)": 0.0},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 1.7, "y (m)": 0.42, "vx (m/s)": 0.0, "vy (m/s)": 0.0},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 1.7, "y (m)": -0.42, "vx (m/s)": 0.0, "vy (m/s)": 0.0},
    ],
    "Box gas thermalization (5 balls)": [
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": -3.0, "y (m)": 2.0, "vx (m/s)": 2.5, "vy (m/s)": -1.2},
        {"Mass (kg)": 1.5, "Radius (m)": 0.4, "x (m)": 2.0, "y (m)": -2.0, "vx (m/s)": -1.8, "vy (m/s)": 2.1},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 0.0, "y (m)": 0.0, "vx (m/s)": 1.0, "vy (m/s)": 1.5},
        {"Mass (kg)": 2.0, "Radius (m)": 0.45, "x (m)": -2.5, "y (m)": -2.5, "vx (m/s)": 1.4, "vy (m/s)": 0.9},
        {"Mass (kg)": 1.0, "Radius (m)": 0.35, "x (m)": 3.0, "y (m)": 2.5, "vx (m/s)": -2.0, "vy (m/s)": -1.4},
    ],
}


# ---------------------------------------------------------------------------
# Event-Driven Physics Engine
# ---------------------------------------------------------------------------
def simulate(m, r, P0, V0, e: float, t_end: float, walls=None, e_wall: float = 1.0):
    """Simulate rigid spheres in 1D/2D up to t_end."""
    n = len(m)
    P = P0.astype(float).copy()
    V = V0.astype(float).copy()
    t = 0.0
    times = [0.0]
    P_hist = [P.copy()]
    V_hist = [V.copy()]
    events = []

    for _ in range(MAX_EVENTS):
        t_min = t_end - t
        hit_pair = None
        hit_wall = None

        # Ball-ball collisions
        for i in range(n):
            for j in range(i + 1, n):
                dp = P[i] - P[j]
                dv = V[i] - V[j]
                b = float(np.dot(dp, dv))
                if b >= 0.0:
                    continue
                a = float(np.dot(dv, dv))
                if a < 1e-14:
                    continue
                c = float(np.dot(dp, dp)) - (r[i] + r[j]) ** 2
                disc = b * b - a * c
                if disc < 0.0:
                    continue
                dt_ij = (-b - np.sqrt(disc)) / a
                if 1e-11 < dt_ij < t_min:
                    t_min = dt_ij
                    hit_pair = (i, j)
                    hit_wall = None

        # Wall collisions (2D square box [-L, L] x [-L, L])
        if walls is not None:
            L = float(walls)
            for i in range(n):
                for ax in (0, 1):
                    if V[i, ax] > 1e-12:
                        dt_w = (L - r[i] - P[i, ax]) / V[i, ax]
                    elif V[i, ax] < -1e-12:
                        dt_w = (-L + r[i] - P[i, ax]) / V[i, ax]
                    else:
                        continue
                    if 1e-11 < dt_w < t_min:
                        t_min = dt_w
                        hit_wall = (i, ax)
                        hit_pair = None

        if hit_pair is None and hit_wall is None:
            P = P + V * (t_end - t)
            times.append(t_end)
            P_hist.append(P.copy())
            V_hist.append(V.copy())
            break

        P = P + V * t_min
        t += t_min
        if hit_pair is not None:
            i, j = hit_pair
            n_hat = P[i] - P[j]
            dist = float(np.linalg.norm(n_hat))
            if dist > 1e-12:
                n_hat = n_hat / dist
            else:
                n_hat = np.array([1.0, 0.0])
            v_rel_n = float(np.dot(V[i] - V[j], n_hat))
            if v_rel_n < 0.0:
                jn = -(1.0 + e) * v_rel_n / (1.0 / m[i] + 1.0 / m[j])
                V[i] = V[i] + (jn / m[i]) * n_hat
                V[j] = V[j] - (jn / m[j]) * n_hat
                events.append(
                    {
                        "t": t,
                        "type": f"Ball {i+1} – Ball {j+1}",
                        "pos": 0.5 * (P[i] + P[j]),
                        "e_eff": e,
                    }
                )
        elif hit_wall is not None:
            i, ax = hit_wall
            V[i, ax] = -e_wall * V[i, ax]
            events.append(
                {
                    "t": t,
                    "type": f"Ball {i+1} – Wall ({'x' if ax == 0 else 'y'})",
                    "pos": P[i].copy(),
                    "e_eff": e_wall,
                }
            )

        times.append(t)
        P_hist.append(P.copy())
        V_hist.append(V.copy())

    ke_int = [0.5 * float(np.sum(m[:, None] * (vh**2))) for vh in V_hist]
    return {
        "times": np.array(times),
        "P": P_hist,
        "V": V_hist,
        "m": m,
        "r": r,
        "events": events,
        "ke_int": np.array(ke_int),
    }


def state_at_time(sim, t_q: float, com_frame: bool = False):
    times = sim["times"]
    idx = int(np.searchsorted(times, t_q, side="right")) - 1
    idx = max(0, min(idx, len(times) - 2))
    dt = t_q - times[idx]
    P = sim["P"][idx] + sim["V"][idx] * dt
    V = sim["V"][idx].copy()
    if com_frame:
        M = float(np.sum(sim["m"]))
        P_com = np.sum(sim["m"][:, None] * P, axis=0) / M
        V_com = np.sum(sim["m"][:, None] * V, axis=0) / M
        P = P - P_com
        V = V - V_com
    return P, V


# ---------------------------------------------------------------------------
# Header & Theme
# ---------------------------------------------------------------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="col_theme_toggle")

p = get_palette()
apply_css()

with top_l:
    page_header(
        "Collisions: 1D & 2D Simulator",
        "Simulate elastic and inelastic collisions for up to six balls with momentum, energy, and centre-of-mass views.",
        topic="Mechanics",
        difficulty="Intermediate",
    )

if "col_ver" not in st.session_state:
    st.session_state["col_ver"] = 0

# ---------------------------------------------------------------------------
# 1. Top Control Card
# ---------------------------------------------------------------------------
with st.container(border=True):
    s1, s2 = st.columns(2, gap="large")
    with s1:
        st.markdown("**Setup & scenario**")
        mode = st.radio("Dimensions", ["1D (line)", "2D (plane)"], horizontal=True, key="col_mode")
        is2d = mode.startswith("2D")
        preset_map = PRESETS_2D if is2d else PRESETS_1D
        preset_name = st.selectbox(
            "Preset scenario",
            list(preset_map.keys()),
            key="col_preset_2d" if is2d else "col_preset_1d",
        )
        preset_df = pd.DataFrame(preset_map[preset_name])
        n_balls = len(preset_df)
    with s2:
        st.markdown("**Collision & wall settings**")
        e = synced_input("Ball-ball restitution e", "col_e", 0.0, 1.0, 1.0, 0.05, "%.2f", "1.0 = elastic.")
        t_end = synced_input("Simulation time (s)", "col_t_end", 1.0, 30.0, 8.0, 0.5, "%.1f", "Total duration.")
        use_walls = st.checkbox("Enclose balls in a square box", value=False, key="col_use_walls") if is2d else False
        if use_walls:
            w_c1, w_c2 = st.columns(2)
            with w_c1:
                wall_half = synced_input("Box half-width L (m)", "col_wall_half", 2.0, 20.0, 6.0, 0.5, "%.1f", "Walls at ±L.")
            with w_c2:
                e_wall = synced_input("Wall restitution e_wall", "col_e_wall", 0.0, 1.0, 1.0, 0.05, "%.2f", "Wall bounce restitution.")
        else:
            wall_half, e_wall = None, 1.0

    with st.expander("Edit ball masses, positions & velocities", expanded=False):
        edited_df = st.data_editor(
            preset_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"col_editor_{int(is2d)}_{n_balls}_{st.session_state['col_ver']}",
        )

    with st.form("col_plots_form"):
        pf1, pf2, pf3, pf4, pf5 = st.columns(5, vertical_alignment="center")
        pl_diagrams = pf1.checkbox("Scene diagrams", value=True, key="pl_diagrams")
        pl_table = pf2.checkbox("Results table", value=True, key="pl_table")
        pl_log = pf3.checkbox("Collision log", value=True, key="pl_log")
        pl_graphs = pf4.checkbox("Motion graphs", value=True, key="pl_graphs")
        pf5.form_submit_button("Apply plot settings", type="primary", use_container_width=True)

# Parse table into arrays
clean_df = edited_df.dropna().head(MAX_BALLS)
m = clean_df["Mass (kg)"].to_numpy(dtype=float)
r = clean_df["Radius (m)"].to_numpy(dtype=float)
if is2d:
    P0 = clean_df[["x (m)", "y (m)"]].to_numpy(dtype=float)
    V0 = clean_df[["vx (m/s)", "vy (m/s)"]].to_numpy(dtype=float)
else:
    P0 = np.column_stack([clean_df["x (m)"].to_numpy(dtype=float), np.zeros(len(clean_df))])
    V0 = np.column_stack([clean_df["vx (m/s)"].to_numpy(dtype=float), np.zeros(len(clean_df))])

sim = simulate(m, r, P0, V0, e, t_end, walls=wall_half if use_walls else None, e_wall=e_wall)

ke0 = sim["ke_int"][0]
ke_end = sim["ke_int"][-1]
loss_pct = 100.0 * max(0.0, ke0 - ke_end) / max(ke0, 1e-12)
P_tot_0 = np.sum(m[:, None] * sim["V"][0], axis=0)
P_tot_end = np.sum(m[:, None] * sim["V"][-1], axis=0)
dP_all = float(np.linalg.norm(P_tot_end - P_tot_0))

# ---------------------------------------------------------------------------
# 2. Main Visualization (Start, Inspect & End Diagrams)
# ---------------------------------------------------------------------------
ic1, ic2 = st.columns([3, 1], vertical_alignment="center")
with ic1:
    t_inspect = st.slider("Inspect time t (s)", 0.0, float(t_end), float(t_end) * 0.5, 0.05, key="col_t_inspect")
with ic2:
    com_frame = st.checkbox("Centre-of-mass frame", value=False, key="col_com_frame")

if pl_diagrams:
    with st.container(border=True):
        fig_s, axes_s = plt.subplots(1, 3, figsize=(11.2, 3.8 if is2d else 2.8), dpi=130)
        all_P = np.vstack(sim["P"])
        lim = max(float(np.max(np.abs(all_P))) + 1.2, (wall_half + 0.5) if use_walls else 5.0)
        for ax_s, (lbl, t_q) in zip(axes_s, [("Start (t = 0)", 0.0), (f"Inspect (t = {t_inspect:.2f} s)", t_inspect), (f"End (t = {t_end:.1f} s)", t_end)]):
            Pq, Vq = state_at_time(sim, t_q, com_frame=com_frame)
            if use_walls and not com_frame:
                ax_s.add_patch(Rectangle((-wall_half, -wall_half), 2 * wall_half, 2 * wall_half, fill=False, edgecolor=p["muted"], lw=1.4, ls="--"))
            for bi in range(len(m)):
                col_b = BALL_COLORS[bi % len(BALL_COLORS)]
                ax_s.add_patch(Circle((Pq[bi, 0], Pq[bi, 1]), r[bi], facecolor=col_b, edgecolor=p["text"], lw=1.0, alpha=0.88, zorder=3))
                ax_s.text(Pq[bi, 0], Pq[bi, 1], str(bi + 1), color="#FFFFFF", ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=4)
                if np.linalg.norm(Vq[bi]) > 1e-4:
                    ax_s.annotate("", xy=(Pq[bi, 0] + 0.45 * Vq[bi, 0], Pq[bi, 1] + 0.45 * Vq[bi, 1]), xytext=(Pq[bi, 0], Pq[bi, 1]), arrowprops=dict(arrowstyle="->", color=p["text"], lw=1.6), zorder=5)
            ax_s.set_xlim(-lim, lim)
            ax_s.set_ylim(-lim if is2d else -1.5, lim if is2d else 1.5)
            if is2d:
                ax_s.set_aspect("equal")
            style_ax(ax_s, "x (m)", "y (m)" if is2d else "", lbl, title_size=11)
        fig_s.tight_layout()
        show(fig_s)
else:
    off_msg("Scene diagrams")

# ---------------------------------------------------------------------------
# 3. Four Key Metric Cards
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("Collisions", len(sim["events"]))
m2.metric("Energy lost", f"{loss_pct:.1f} %")
m3.metric("Initial KE (J)", fmt(ke0, 2))
m4.metric("Momentum change", f"{dP_all:.2e}")

st.write("")

# ---------------------------------------------------------------------------
# 4. Detailed Analysis Tabs
# ---------------------------------------------------------------------------
tab_g, tab_tbl, tab_log, tab_chk = st.tabs(["Motion graphs", "Results table", "Collision log", "Conservation checks"])

with tab_g:
    if pl_graphs:
        with st.container(border=True):
            fig_g, (ax_g1, ax_g2) = plt.subplots(2, 1, figsize=(11, 5.2), dpi=130)
            ts = sim["times"]
            for bi in range(len(m)):
                col_b = BALL_COLORS[bi % len(BALL_COLORS)]
                if is2d:
                    xs_b = [P[bi, 0] for P in sim["P"]]
                    ys_b = [P[bi, 1] for P in sim["P"]]
                    ax_g1.plot(xs_b, ys_b, color=col_b, lw=1.8, label=f"Ball {bi+1}")
                else:
                    xs_b = [P[bi, 0] for P in sim["P"]]
                    ax_g1.plot(ts, xs_b, color=col_b, lw=1.8, label=f"Ball {bi+1}")
            style_ax(
                ax_g1,
                "x (m)" if is2d else "Time t (s)",
                "y (m)" if is2d else "Position x (m)",
                "2D Particle Paths" if is2d else "1D Position vs. Time",
            )
            ax_g1.legend(loc="upper right", frameon=True, facecolor=p["surface_alt"], edgecolor=p["border"], labelcolor=p["text"], fontsize=8.5)

            ax_g2.step(ts, sim["ke_int"], where="post", color=p["approx"], lw=2.2, label="Total KE(t)")
            style_ax(ax_g2, "Time t (s)", "Kinetic energy (J)", "Total Kinetic Energy Over Time")
            ax_g2.legend(loc="upper right", frameon=True, facecolor=p["surface_alt"], edgecolor=p["border"], labelcolor=p["text"], fontsize=9)
            fig_g.tight_layout()
            show(fig_g)
    else:
        off_msg("Motion graphs")

with tab_tbl:
    if pl_table:
        P_fin, V_fin = state_at_time(sim, t_end, com_frame=com_frame)
        rows = []
        for bi in range(len(m)):
            sp = float(np.linalg.norm(V_fin[bi]))
            rows.append((f"Ball {bi+1}", [fmt(m[bi], 2), fmt(P_fin[bi, 0], 2), fmt(P_fin[bi, 1], 2), fmt(sp, 2)], False))
        st.markdown(results_table(["Ball", "Mass (kg)", "Final x (m)", "Final y (m)", "Final speed (m/s)"], rows), unsafe_allow_html=True)
    else:
        off_msg("Results table")

with tab_log:
    if pl_log:
        if sim["events"]:
            log_df = pd.DataFrame(
                [{"Time (s)": round(ev["t"], 4), "Event": ev["type"], "Restitution": ev["e_eff"]} for ev in sim["events"]]
            )
            st.dataframe(log_df, use_container_width=True, hide_index=True)
            st.download_button("Download collision log (CSV)", log_df.to_csv(index=False), "collision_log.csv", "text/csv", key="col_download_csv")
        else:
            st.info("No collisions occurred within the simulation window.")
    else:
        off_msg("Collision log")

with tab_chk:
    mom_ok = (dP_all < 1e-6) or use_walls
    chk_rows = [
        ("Linear momentum conservation", [f"|ΔP| = {dP_all:.2e} kg·m/s", check_mark(mom_ok)], True),
    ]
    st.markdown(results_table(["Check", "Value", "Status"], chk_rows), unsafe_allow_html=True)

render_footer()
