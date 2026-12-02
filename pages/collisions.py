import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Circle

st.set_page_config(page_title="Collisions", layout="wide")

BALL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
C_IMPACT = "#d62728"
C_HEAD = "#263238"
MAX_BALLS = 6
MAX_EVENTS = 5000          # safety cap on the number of collisions

TABLE_CSS = """
<style>
.res-card{background:#F7F9FB;border-radius:14px;padding:18px 22px;box-shadow:0 2px 8px rgba(0,0,0,0.08);}
.res-table{width:100%;border-collapse:collapse;font-size:1.25rem;}
.res-table th{background:HEAD;color:white;text-align:left;padding:14px 16px;font-size:1.2rem;}
.res-table th.num{text-align:right;}
.res-table td{padding:13px 16px;border-bottom:1px solid #E0E6EB;color:#263238;}
.res-table td.num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;}
.res-table tr.key td{background:#FFF3E0;font-weight:800;font-size:1.35rem;color:#B71C1C;}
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
}

PRESETS_2D = {
    "Custom (use the table)": None,
    "Two balls, glancing hit": dict(
        n=2, m=[2.0, 1.0], r=[0.5, 0.5], px=[-5.0, 5.0], py=[0.0, 1.0],
        vx=[4.0, -2.0], vy=[0.5, 0.0], e=0.8, t_end=10.0),
    "Three balls, chain of hits": dict(
        n=3, m=[1.0, 1.0, 1.0], r=[0.5, 0.5, 0.5], px=[-6.0, 4.0, 4.0],
        py=[0.0, 0.0, 2.5], vx=[4.0, 0.0, -1.0], vy=[0.0, 0.0, -1.0],
        e=0.8, t_end=10.0),
}


def default_table():
    """Full 6-row table with default values."""
    return pd.DataFrame({k: list(v) for k, v in DEF.items()}, dtype=float)


def apply_preset(key, presets):
    """Fill the table, the number of balls, e and time from a preset."""
    p = presets[st.session_state[key]]
    if p is None:
        return
    st.session_state["n"] = p["n"]
    st.session_state["e"] = p["e"]
    st.session_state["t_end"] = p["t_end"]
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
    st.session_state["table"] = tbl
    st.session_state["ver"] = st.session_state.get("ver", 0) + 1
    st.session_state["force_run"] = True    # run the preset straight away


st.session_state.setdefault("table", default_table())
st.session_state.setdefault("ver", 0)
st.session_state.setdefault("n", 2)
st.session_state.setdefault("e", 0.8)
st.session_state.setdefault("t_end", 10.0)


# ------------------------------------------------------------------
# Physics: event-driven simulation for N balls (1D or 2D)
#   Two balls i, j meet when |d - w t| = r_i + r_j, where
#   d = p_j - p_i and w = u_i - u_j.
#   At each impact, along the normal n:
#       v_i' = u_i - (1+e) m_j/(m_i+m_j) * v_n * n
#       v_j' = u_j + (1+e) m_i/(m_i+m_j) * v_n * n
#   with v_n = (u_i - u_j).n the approach speed.
# ------------------------------------------------------------------
def simulate(m, r, P0, V0, e, t_end):
    """Returns (sim, None) on success or (None, message) if the start is invalid."""
    N, D = P0.shape

    for i in range(N):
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
        best = None
        for i in range(N):
            for j in range(i + 1, N):
                d = pos[j] - pos[i]
                w = vel[i] - vel[j]
                a = w @ w
                if a < 1e-14:
                    continue                    # same velocity: gap never closes
                b = d @ w
                if b <= 1e-12:
                    continue                    # moving apart
                R = r[i] + r[j]
                c = d @ d - R * R
                disc = b * b - a * c
                if disc < -1e-9 * (b * b + abs(a * c) + 1.0):
                    continue                    # paths miss
                tc = (b - np.sqrt(max(disc, 0.0))) / a
                tc = max(tc, 0.0)
                if best is None or tc < best[0]:
                    best = (tc, i, j)

        if best is None or t_now + best[0] > t_end:
            break

        tc, i, j = best
        d_pre = pos[j] - pos[i]
        pos = pos + vel * tc
        t_now += tc

        if D == 1:
            n_hat = np.array([1.0 if d_pre[0] > 0 else -1.0])
        else:
            d_c = pos[j] - pos[i]
            n_hat = d_c / max(np.linalg.norm(d_c), 1e-12)

        vn = (vel[i] - vel[j]) @ n_hat
        J = (1.0 + e) * vn
        mi, mj = m[i], m[j]
        vel[i] = vel[i] - J * mj / (mi + mj) * n_hat
        vel[j] = vel[j] + J * mi / (mi + mj) * n_hat
        e_meas = ((vel[j] - vel[i]) @ n_hat) / vn if vn > 1e-12 else float("nan")

        events.append(dict(t=t_now, i=i, j=j,
                           point=(pos[i] + pos[j]) / 2, e=e_meas))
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
    ke_int = [0.5 * float(np.sum(m * np.sum(Vk**2, axis=1))) for Vk in Vint[:-1]]
    KE0_ball = 0.5 * m * np.sum(V0**2, axis=1)
    KEF_ball = 0.5 * m * np.sum(vel**2, axis=1)

    sim = dict(
        T=T, P=P, events=events, ke_int=ke_int, m=m,
        V0=V0, VF=vel.copy(), KE0_ball=KE0_ball, KEF_ball=KEF_ball,
        P0_tot=(m[:, None] * V0).sum(axis=0),
        PF_tot=(m[:, None] * vel).sum(axis=0),
        KE0=float(KE0_ball.sum()), KEF=float(KEF_ball.sum()),
        capped=capped, t_end=t_end,
    )
    return sim, None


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
# Diagram geometry and drawing
# All panels on one figure share the same limits and arrow scale, so the
# start and end pictures can be compared directly.
# ------------------------------------------------------------------
def make_geometry(P_list, V_list, m, r, is2d):
    """Returns (limits, arrow scale, display radii) shared by all panels."""
    m = np.asarray(m, dtype=float)
    rd = np.asarray(r, dtype=float) if is2d else 0.25 + 0.08 * np.sqrt(m)
    rmax = float(np.max(rd))
    vmax = max(max(float(np.max(np.linalg.norm(V, axis=1))) for V in V_list), 1e-9)
    arrow = 2.0 * rmax if is2d else 1.6        # longest arrow, in metres on the plot
    s = arrow / vmax
    allP = np.vstack(P_list)

    if is2d:
        xs, ys = allP[:, 0], allP[:, 1]
        margin = rmax + arrow + 0.9
        span = max(xs.max() - xs.min(), ys.max() - ys.min()) + 2 * margin
        cx = (xs.max() + xs.min()) / 2
        cy = (ys.max() + ys.min()) / 2
        half = span / 2
        lim = (cx - half, cx + half, cy - half, cy + half)
    else:
        xs = allP[:, 0]
        margin = rmax + arrow + 0.8
        xlo, xhi = xs.min() - margin, xs.max() + margin
        if xhi - xlo < 6.0:
            mid = (xlo + xhi) / 2
            xlo, xhi = mid - 3.0, mid + 3.0
        lim = (xlo, xhi, -0.7, 2 * rmax + 1.5)
    return lim, s, rd


def draw_scene(ax, P, V, m, r, is2d, title, lim, s, rd):
    """One panel: balls at their positions, sized by radius (2D) or a fixed
    display size (1D), with velocity arrows whose length shows speed."""
    ax.set_facecolor("#FAFBFC")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])

    if not is2d:
        ax.axhline(0, color="#90A4AE", lw=1.5, zorder=1)   # the track
        ax.set_yticks([])
        ax.set_xlabel("Position x (m)")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        # Equal scaling keeps the balls round. The y-range expands to match.
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(alpha=0.25)

    for i in range(len(m)):
        col = BALL_COLORS[i]
        R = rd[i]
        if is2d:
            c = np.array(P[i], dtype=float)
        else:
            c = np.array([P[i, 0], R])
        ax.add_patch(Circle(c, R, facecolor=col, edgecolor="white",
                            lw=1.5, alpha=0.92, zorder=3))
        ax.text(c[0], c[1], f"{i + 1}", ha="center", va="center",
                color="white", fontsize=12, fontweight="bold", zorder=4)

        # Mass label under each ball
        if is2d:
            ax.text(c[0], c[1] - R - 0.12 * np.max(rd), f"m{i + 1} = {m[i]:.2f} kg",
                    ha="center", va="top", fontsize=9, color="#37474F")
        else:
            ax.text(c[0], -0.45, f"m{i + 1} = {m[i]:.2f} kg",
                    ha="center", va="top", fontsize=9, color="#37474F")

        speed = float(np.linalg.norm(V[i]))
        if is2d:
            tip = c + V[i] * s
            if speed > 1e-9:
                ax.annotate("", xy=tip, xytext=c,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6,
                                            shrinkA=0, shrinkB=0), zorder=5)
            ax.text(tip[0], tip[1] + 0.08 * np.max(rd),
                    f"v{i + 1} = ({V[i, 0]:+.2f}, {V[i, 1]:+.2f}) m/s",
                    ha="center", va="bottom", fontsize=9, color=col,
                    fontweight="bold", zorder=6)
        else:
            anchor = np.array([c[0], 2 * R + 0.2])
            dx = V[i, 0] * s
            if abs(V[i, 0]) > 1e-9:
                ax.annotate("", xy=(anchor[0] + dx, anchor[1]), xytext=anchor,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6,
                                            shrinkA=0, shrinkB=0), zorder=5)
            ax.text(anchor[0] + dx / 2, anchor[1] + 0.12,
                    f"v{i + 1} = {V[i, 0]:+.2f} m/s",
                    ha="center", va="bottom", fontsize=9, color=col,
                    fontweight="bold", zorder=6)


# ------------------------------------------------------------------
# Sidebar: mode, number of balls, preset, collision settings
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Simulation type")
    mode = st.radio("Choose the simulation",
                    ["1D (balls on a line)", "2D (balls in a plane)"],
                    key="mode")
    is2d = mode.startswith("2D")

    st.header("Number of balls")
    n = st.number_input("Number of balls", min_value=2, max_value=MAX_BALLS,
                        step=1, key="n")

    st.header("Preset scenario")
    if is2d:
        st.selectbox("Choose a preset (fills the table)", list(PRESETS_2D),
                     key="preset_2d", on_change=apply_preset,
                     args=("preset_2d", PRESETS_2D))
    else:
        st.selectbox("Choose a preset (fills the table)", list(PRESETS_1D),
                     key="preset_1d", on_change=apply_preset,
                     args=("preset_1d", PRESETS_1D))

    st.header("Collision settings")
    e = st.number_input("Restitution e (0 = sticks, 1 = elastic)",
                        min_value=0.0, max_value=1.0, step=0.01, key="e")
    t_end = st.number_input("Time to simulate (s)", min_value=1.0,
                            max_value=30.0, step=0.01, key="t_end")

# ------------------------------------------------------------------
# Page title and ball input table (inside a form, so only Simulate runs it)
# ------------------------------------------------------------------
st.title("Collisions of balls: 1D and 2D")

st.subheader("Ball inputs")
st.caption("Each row is one ball. Edit the cells, then press **Simulate**. "
           "Use the sidebar to change the number of balls, the restitution, "
           "the time, or to pick a preset.")

cols = COLS_2D if is2d else COLS_1D
base = st.session_state["table"]
shown = base.iloc[:n][cols].copy()
shown.index = [f"Ball {i + 1}" for i in range(n)]

column_config = {
    COL_M: st.column_config.NumberColumn(COL_M, min_value=0.01, max_value=10.0,
                                         step=0.01, format="%.2f"),
    COL_R: st.column_config.NumberColumn(COL_R, min_value=0.01, max_value=3.0,
                                         step=0.01, format="%.2f"),
    COL_X: st.column_config.NumberColumn(COL_X, min_value=-10.0, max_value=10.0,
                                         step=0.01, format="%.2f"),
    COL_Y: st.column_config.NumberColumn(COL_Y, min_value=-10.0, max_value=10.0,
                                         step=0.01, format="%.2f"),
    COL_VX: st.column_config.NumberColumn(COL_VX, min_value=-10.0, max_value=10.0,
                                          step=0.01, format="%.2f"),
    COL_VY: st.column_config.NumberColumn(COL_VY, min_value=-10.0, max_value=10.0,
                                          step=0.01, format="%.2f"),
}

with st.form("inputs_form"):
    edited = st.data_editor(
        shown,
        column_config=column_config,
        num_rows="fixed",
        key=f"editor_{int(is2d)}_{n}_{st.session_state['ver']}",
    )
    run_clicked = st.form_submit_button("▶ Simulate", type="primary")

force_run = st.session_state.pop("force_run", False)
if run_clicked or force_run or "last_run" not in st.session_state:
    # Save the typed values and the settings used for this run
    full = base.copy()
    for c in cols:
        full.loc[full.index[:n], c] = edited[c].to_numpy(dtype=float)
    st.session_state["table"] = full
    st.session_state["last_run"] = dict(edited=edited.copy(), e=float(e),
                                        t_end=float(t_end), is2d=is2d, n=int(n))

# Everything below uses the values from the last Simulate press
run = st.session_state["last_run"]
edited = run["edited"]
e = run["e"]
t_end = run["t_end"]
is2d = run["is2d"]
n = run["n"]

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

sim, msg = simulate(m, r, P0, V0, e, t_end)

st.caption(f"Last simulated: {n} balls, {'2D' if is2d else '1D'}, "
           f"e = {e:.2f}, time = {t_end:.2f} s.")

if msg:
    st.error(msg)
elif sim is not None and sim["capped"]:
    st.warning(f"More than {MAX_EVENTS} collisions occurred. The results stop there.")

# ------------------------------------------------------------------
# 1. Diagrams: start and end of the simulation, same scale
# ------------------------------------------------------------------
st.subheader("Diagrams")
if sim is not None:
    Ps = [sim["P"][0], sim["P"][-1]]
    Vs = [sim["V0"], sim["VF"]]
    end_title = f"At t = {t_end:.2f} s (after all collisions)"
else:
    Ps = [P0, P0]
    Vs = [V0, V0]
    end_title = "No simulation (see the message above)"

lim, s, rd = make_geometry(Ps, Vs, m, r, is2d)
fig_d, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 4.8 if not is2d else 5.6))
draw_scene(ax_a, Ps[0], Vs[0], m, r, is2d, "At t = 0 (start)", lim, s, rd)
draw_scene(ax_b, Ps[1], Vs[1], m, r, is2d, end_title, lim, s, rd)
fig_d.suptitle("Arrow length shows speed. Ball size shows radius (2D) or is fixed (1D). "
               "Both panels use the same scale.",
               fontsize=10, color="#546E7A", y=0.02)
fig_d.tight_layout()
st.pyplot(fig_d)
plt.close(fig_d)

# ------------------------------------------------------------------
# 2. Results table
# ------------------------------------------------------------------
st.subheader("Collision results")

if sim is not None:
    events = sim["events"]
    es = [ev["e"] for ev in events if not np.isnan(ev["e"])]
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
            ("Momentum change (should be 0)",
             [f2(dP[0]), f2(dP[1]), f2(np.hypot(*dP))], False),
            ("Total kinetic energy, before / after (J)",
             ["—", "—", f"{sim['KE0']:.2f} / {sim['KEF']:.2f}"], False),
            ("Number of collisions", ["—", "—", str(len(events))], True),
            ("Kinetic energy lost (%)", ["—", "—", f2(loss)], True),
            ("Restitution along normal (mean, should equal e)",
             ["—", "—", f2(mean_e) if mean_e is not None else "—"], True),
        ]
        headers = ["Quantity", "x component", "y component", "Resultant"]

    st.markdown(results_table(headers, rows), unsafe_allow_html=True)
    st.caption("Momentum is conserved in every collision. The restitution check "
               f"should equal e = {e:.2f}. Kinetic energy is lost only at impacts.")

    if events:
        st.subheader("Collision log")
        log_rows = []
        for k, ev in enumerate(events):
            pt = ev["point"]
            pt_text = (f"x = {pt[0]:.2f} m" if not is2d
                       else f"({pt[0]:.2f}, {pt[1]:.2f}) m")
            log_rows.append((f"#{k + 1}",
                             [f"{ev['t']:.2f}", f"{ev['i'] + 1} and {ev['j'] + 1}",
                              pt_text, f2(ev["e"])], False))
        st.markdown(results_table(["Collision", "Time (s)", "Balls",
                                   "Contact point", "Measured e"], log_rows),
                    unsafe_allow_html=True)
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
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        for i in range(n):
            ax1.plot(T, Pa[:, i, 0], color=BALL_COLORS[i], lw=2, label=f"Ball {i + 1}")
        for ev in sim["events"]:
            ax1.plot(ev["t"], ev["point"][0], "o", color=C_IMPACT, ms=7, zorder=5)
        ax1.set_title("Position against time (red dots = collisions)")
        ax1.set_ylabel("Position x (m)")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=9)

        kt, kk = ke_series(T, sim["ke_int"])
        ax2.plot(kt, kk, color="black", lw=2, label="Total kinetic energy")
        for ev in sim["events"]:
            ax2.axvline(ev["t"], color="gray", ls=":", lw=0.8)
        ax2.set_xlabel("Time t (s)")
        ax2.set_ylabel("Kinetic energy (J)")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        fig, (ax_xy, ax_ke) = plt.subplots(1, 2, figsize=(13, 5.5))
        for i in range(n):
            col = BALL_COLORS[i]
            ax_xy.plot(Pa[:, i, 0], Pa[:, i, 1], color=col, lw=2,
                       label=f"Ball {i + 1} centre")
            ax_xy.plot(Pa[0, i, 0], Pa[0, i, 1], "o", color=col, ms=6)
            ax_xy.plot(Pa[-1, i, 0], Pa[-1, i, 1], "s", color=col, ms=6)
            ax_xy.add_patch(Circle(Pa[-1, i], r[i], fill=False, ec=col,
                                   ls="--", lw=1))
        for ev in sim["events"]:
            ax_xy.plot(ev["point"][0], ev["point"][1], "o", color=C_IMPACT,
                       ms=9, zorder=6)
        ax_xy.set_aspect("equal")
        ax_xy.set_xlabel("x (m)")
        ax_xy.set_ylabel("y (m)")
        ax_xy.set_title("Centre paths (circles = start, squares = end, red = collisions)",
                        fontsize=10)
        ax_xy.grid(alpha=0.3)
        ax_xy.legend(fontsize=8)

        kt, kk = ke_series(T, sim["ke_int"])
        ax_ke.plot(kt, kk, color="black", lw=2, label="Total kinetic energy")
        for ev in sim["events"]:
            ax_ke.axvline(ev["t"], color="gray", ls=":", lw=0.8)
        ax_ke.set_xlabel("Time t (s)")
        ax_ke.set_ylabel("Kinetic energy (J)")
        ax_ke.set_title("Kinetic energy over time")
        ax_ke.grid(alpha=0.3)
        ax_ke.legend(fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ------------------------------------------------------------------
# 4. Equations: optional, collapsed by default
# ------------------------------------------------------------------
with st.expander("Show the equations (optional)"):
    st.latex(r"\sum_i m_i \vec u_i = \sum_i m_i \vec v_i \quad \text{(momentum is conserved)}")
    st.latex(r"v_n = (\vec u_i - \vec u_j)\cdot\hat n \quad \text{(approach speed along the normal)}")
    st.latex(r"\vec v_i = \vec u_i - \frac{(1+e)\,m_j}{m_i+m_j}\,v_n\,\hat n")
    st.latex(r"\vec v_j = \vec u_j + \frac{(1+e)\,m_i}{m_i+m_j}\,v_n\,\hat n")
    st.latex(r"e = \frac{(\vec v_j - \vec v_i)\cdot\hat n}{v_n} \quad \text{(restitution)}")
    st.latex(r"|\vec r_j(t) - \vec r_i(t)| = r_i + r_j \quad \text{(impact time, first root)}")
    st.caption("In 1D the balls are points, so the normal is +1 or -1 and the radii are 0. "
               "In 2D the normal points along the line of centres at contact, so the "
               "velocity components tangent to it do not change (no friction).")
