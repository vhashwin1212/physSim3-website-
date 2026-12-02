import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Circle

st.set_page_config(page_title="Collisions", layout="wide")

C1 = "#1f77b4"        # ball 1: blue
C2 = "#ff7f0e"        # ball 2: orange
C_IMPACT = "#d62728"  # collision marker: red
C_HEAD = "#263238"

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

PRESETS_1D = {
    "Custom (use the boxes)": None,
    "Equal masses, elastic (e = 1)": dict(
        m1=1.0, m2=1.0, x1=-5.0, x2=5.0, u1=3.0, u2=-1.0, e=1.0, t_end=10.0),
    "Heavy ball hits light ball": dict(
        m1=5.0, m2=1.0, x1=-5.0, x2=0.0, u1=3.0, u2=0.0, e=0.8, t_end=10.0),
    "Perfectly inelastic (e = 0)": dict(
        m1=2.0, m2=1.0, x1=-5.0, x2=5.0, u1=4.0, u2=-2.0, e=0.0, t_end=10.0),
    "Both moving toward each other": dict(
        m1=1.0, m2=1.0, x1=-6.0, x2=6.0, u1=2.0, u2=-2.0, e=0.5, t_end=10.0),
}

DEFAULTS = dict(
    m1=2.0, m2=1.0, e=0.8, t_end=10.0,                 # shared
    x1=-5.0, x2=5.0, u1=4.0, u2=-2.0,                  # 1D
    r1=0.5, r2=0.5,                                    # 2D radii
    px1=-5.0, py1=0.0, px2=5.0, py2=0.0,               # 2D positions
    vx1=4.0, vy1=0.5, vx2=-2.0, vy2=0.0,               # 2D velocities
)
for key, val in DEFAULTS.items():
    st.session_state.setdefault(key, val)


def apply_preset():
    """Copy a 1D preset into the input boxes."""
    p = PRESETS_1D[st.session_state["preset"]]
    if p is not None:
        for key, val in p.items():
            st.session_state[key] = val


# ------------------------------------------------------------------
# Physics: 1D
#   gap d0 = x2 - x1, closing rate rel = u1 - u2, impact tc = d0 / rel
# ------------------------------------------------------------------
def solve_1d(m1, m2, x1_0, x2_0, u1, u2, e, t_end):
    """Returns (data, message). data is None when no collision happens."""
    d0 = x2_0 - x1_0
    rel = u1 - u2
    if abs(d0) < 1e-9:
        return None, ("The balls start at the same position, so they overlap. "
                      "Move one ball so the gap is not zero.")
    if abs(rel) < 1e-12:
        return None, ("Both balls have the same velocity, so the gap never "
                      "closes and they never collide.")
    if d0 * rel < 0:
        return None, ("The balls are moving apart, so they never collide. "
                      "They must move toward each other.")
    tc = d0 / rel
    if tc > t_end:
        return None, (f"The impact happens at t = {tc:.2f} s, after the simulated "
                      f"time of {t_end:.2f} s. Increase the time to simulate.")

    xc = x1_0 + u1 * tc
    P0 = m1 * u1 + m2 * u2
    v1 = (P0 - m2 * e * rel) / (m1 + m2)
    v2 = v1 + e * rel
    P1 = m1 * v1 + m2 * v2
    K0 = 0.5 * m1 * u1**2 + 0.5 * m2 * u2**2
    K1 = 0.5 * m1 * v1**2 + 0.5 * m2 * v2**2

    t = np.linspace(0.0, t_end, 1200)
    x1 = np.where(t < tc, x1_0 + u1 * t, xc + v1 * (t - tc))
    x2 = np.where(t < tc, x2_0 + u2 * t, xc + v2 * (t - tc))
    KE = np.where(t < tc, K0, K1)

    data = dict(t=t, x1=x1, x2=x2, KE=KE, tc=tc, xc=xc,
                u1=u1, u2=u2, v1=v1, v2=v2, P0=P0, P1=P1, K0=K0, K1=K1,
                loss=100 * (1 - K1 / K0) if K0 > 0 else 0.0,
                restitution=(v2 - v1) / rel)
    return data, None


# ------------------------------------------------------------------
# Physics: 2D (circular balls, frictionless, impulse along the line of centres)
#   relative position r(t) = (p2 - p1) - (u1 - u2) t
#   impact when |r| = r1 + r2
#   v1 = u1 - (1+e) m2/(m1+m2) (rel . n) n
#   v2 = u2 + (1+e) m1/(m1+m2) (rel . n) n
# ------------------------------------------------------------------
def solve_2d(m1, m2, r1, r2, p1, p2, u1, u2, e, t_end):
    """Returns (data, message). data is None when no collision happens."""
    R = r1 + r2
    d = p2 - p1
    rv = u1 - u2

    if np.hypot(d[0], d[1]) < R - 1e-9:
        return None, ("The balls already overlap at the start (their centres are "
                      "closer than r1 + r2). Move them apart.")
    a = rv @ rv
    if a < 1e-12:
        return None, ("Both balls have the same velocity, so the gap never "
                      "closes and they never collide.")
    dr = d @ rv
    c = d @ d - R * R
    disc = dr * dr - a * c
    if disc < 0:
        return None, "The paths miss: the balls pass each other without touching."
    t_hit = (dr - np.sqrt(disc)) / a
    if t_hit < 0:
        return None, "The balls are moving apart, so they never collide."
    if t_hit > t_end:
        return None, (f"The impact happens at t = {t_hit:.2f} s, after the simulated "
                      f"time of {t_end:.2f} s. Increase the time to simulate.")

    p1c = p1 + u1 * t_hit
    p2c = p2 + u2 * t_hit
    n = (p2c - p1c) / R                    # unit normal, from ball 1 to ball 2
    vn = rv @ n                            # approach speed along the normal
    if vn <= 1e-9:
        return None, ("The balls only graze each other with no normal approach, "
                      "so no collision impulse acts.")

    M = m1 + m2
    v1 = u1 - (1 + e) * m2 / M * vn * n
    v2 = u2 + (1 + e) * m1 / M * vn * n

    P0 = m1 * u1 + m2 * u2
    P1 = m1 * v1 + m2 * v2
    K0 = 0.5 * m1 * (u1 @ u1) + 0.5 * m2 * (u2 @ u2)
    K1 = 0.5 * m1 * (v1 @ v1) + 0.5 * m2 * (v2 @ v2)

    t = np.linspace(0.0, t_end, 1200)
    tt = t[:, None]
    pos1 = np.where(tt < t_hit, p1 + tt * u1, p1c + (tt - t_hit) * v1)
    pos2 = np.where(tt < t_hit, p2 + tt * u2, p2c + (tt - t_hit) * v2)
    KE = np.where(t < t_hit, K0, K1)

    data = dict(t=t, pos1=pos1, pos2=pos2, KE=KE, tc=t_hit,
                p1c=p1c, p2c=p2c,
                u1=u1, u2=u2, v1=v1, v2=v2, P0=P0, P1=P1, K0=K0, K1=K1,
                loss=100 * (1 - K1 / K0) if K0 > 0 else 0.0,
                restitution=((v2 - v1) @ n) / vn)
    return data, None


def straight_paths_2d(p1, p2, u1, u2, t_end):
    """Straight-line centre paths when the balls never meet."""
    t = np.linspace(0.0, t_end, 1200)
    tt = t[:, None]
    return t, p1 + tt * u1, p2 + tt * u2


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


def draw_state_1d(ax, vels, masses, colors, title, label_prefix):
    """Schematic 1D balls. Arrow length = speed, ball size = mass."""
    xs = [-1.0, 1.0]
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axhline(0, color="gray", lw=1)
    for idx, (x, v, m, col) in enumerate(zip(xs, vels, masses, colors)):
        r = 0.25 + 0.08 * np.sqrt(m)
        ax.add_patch(plt.Circle((x, r), r, color=col, alpha=0.85))
        ax.text(x, r, f"{idx + 1}", ha="center", va="center",
                color="white", fontsize=13, fontweight="bold")
        ax.text(x, -0.45, f"m{idx + 1} = {m:.2f} kg", ha="center", fontsize=10)
        y_arrow = 2 * r + 0.35
        L = 0.15 * v
        if abs(v) > 1e-9:
            ax.annotate("", xy=(x + L, y_arrow), xytext=(x, y_arrow),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.5))
        ax.text(x + L / 2, y_arrow + 0.25,
                f"{label_prefix}{idx + 1} = {v:+.2f} m/s",
                ha="center", fontsize=10, color=col, fontweight="bold")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-0.8, 2.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_state_2d(ax, pos1, pos2, vel1, vel2, r1, r2, title, tag):
    """Balls at their contact positions, with velocity arrows.
    Arrow length is proportional to speed."""
    R = r1 + r2
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.add_patch(Circle(pos1, r1, color=C1, alpha=0.85))
    ax.add_patch(Circle(pos2, r2, color=C2, alpha=0.85))
    ax.text(pos1[0], pos1[1], "1", ha="center", va="center",
            color="white", fontsize=12, fontweight="bold")
    ax.text(pos2[0], pos2[1], "2", ha="center", va="center",
            color="white", fontsize=12, fontweight="bold")

    vmax = max(np.hypot(*vel1), np.hypot(*vel2), 1e-9)
    scale = 0.8 * R / vmax
    for idx, (pos, vel, col) in enumerate(
            ((pos1, vel1, C1), (pos2, vel2, C2)), start=1):
        tip = pos + vel * scale
        if np.hypot(*vel) > 1e-9:
            ax.annotate("", xy=tip, xytext=pos,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.5))
        ax.text(tip[0], tip[1] + 0.12 * R,
                f"{tag}{idx} = ({vel[0]:+.2f}, {vel[1]:+.2f}) m/s",
                ha="center", fontsize=9, color=col, fontweight="bold")

    mid = (pos1 + pos2) / 2
    half = 2.5 * R + 0.5
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.2)


# ------------------------------------------------------------------
# Sidebar: mode, preset, and input boxes grouped in labeled sections
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Simulation type")
    mode = st.radio("Choose the simulation",
                    ["1D (balls on a line)", "2D (balls in a plane)"],
                    key="mode")
    is2d = mode.startswith("2D")

    if not is2d:
        st.header("Preset scenario")
        st.selectbox("Choose a preset (fills the boxes)",
                     list(PRESETS_1D.keys()),
                     key="preset", on_change=apply_preset)

    with st.expander("Ball masses", expanded=True):
        m1 = st.number_input("Mass of ball 1, m₁ (kg)", 0.01, 10.0,
                             step=0.01, key="m1")
        m2 = st.number_input("Mass of ball 2, m₂ (kg)", 0.01, 10.0,
                             step=0.01, key="m2")

    if not is2d:
        with st.expander("Starting positions and velocities", expanded=True):
            x1_0 = st.number_input("Start position of ball 1, x₁ (m)",
                                   -10.0, 10.0, step=0.01, key="x1")
            x2_0 = st.number_input("Start position of ball 2, x₂ (m)",
                                   -10.0, 10.0, step=0.01, key="x2")
            u1 = st.number_input("Velocity of ball 1, u₁ (m/s)",
                                 -10.0, 10.0, step=0.01, key="u1")
            u2 = st.number_input("Velocity of ball 2, u₂ (m/s)",
                                 -10.0, 10.0, step=0.01, key="u2")
    else:
        with st.expander("Ball radii", expanded=True):
            r1 = st.number_input("Radius of ball 1, r₁ (m)", 0.01, 3.0,
                                 step=0.01, key="r1")
            r2 = st.number_input("Radius of ball 2, r₂ (m)", 0.01, 3.0,
                                 step=0.01, key="r2")
        with st.expander("Positions (x, y)", expanded=True):
            px1 = st.number_input("Ball 1, x (m)", -10.0, 10.0,
                                  step=0.01, key="px1")
            py1 = st.number_input("Ball 1, y (m)", -10.0, 10.0,
                                  step=0.01, key="py1")
            px2 = st.number_input("Ball 2, x (m)", -10.0, 10.0,
                                  step=0.01, key="px2")
            py2 = st.number_input("Ball 2, y (m)", -10.0, 10.0,
                                  step=0.01, key="py2")
        with st.expander("Velocities (x, y)", expanded=True):
            vx1 = st.number_input("Ball 1, x-velocity (m/s)", -10.0, 10.0,
                                  step=0.01, key="vx1")
            vy1 = st.number_input("Ball 1, y-velocity (m/s)", -10.0, 10.0,
                                  step=0.01, key="vy1")
            vx2 = st.number_input("Ball 2, x-velocity (m/s)", -10.0, 10.0,
                                  step=0.01, key="vx2")
            vy2 = st.number_input("Ball 2, y-velocity (m/s)", -10.0, 10.0,
                                  step=0.01, key="vy2")

    with st.expander("Collision and time", expanded=True):
        e = st.number_input("Restitution e (0 = sticks, 1 = elastic)",
                            0.0, 1.0, step=0.01, key="e")
        t_end = st.number_input("Time to simulate (s)", 1.0, 30.0,
                                step=0.01, key="t_end")


# ------------------------------------------------------------------
# Solve
# ------------------------------------------------------------------
msg = None
data = None
if not is2d:
    data, msg = solve_1d(m1, m2, x1_0, x2_0, u1, u2, e, t_end)
    t_vec = np.linspace(0.0, t_end, 1200)
    if data is None:
        straight_x1 = x1_0 + u1 * t_vec
        straight_x2 = x2_0 + u2 * t_vec
        KE_nc = np.full_like(t_vec, 0.5 * m1 * u1**2 + 0.5 * m2 * u2**2)
else:
    p1 = np.array([px1, py1])
    p2 = np.array([px2, py2])
    u1v = np.array([vx1, vy1])
    u2v = np.array([vx2, vy2])
    data, msg = solve_2d(m1, m2, r1, r2, p1, p2, u1v, u2v, e, t_end)
    if data is None:
        t_nc, path1, path2 = straight_paths_2d(p1, p2, u1v, u2v, t_end)
        KE_nc = np.full_like(t_nc, 0.5 * m1 * (u1v @ u1v) + 0.5 * m2 * (u2v @ u2v))

collide = data is not None


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
st.title("Collision of two balls (1D or 2D)")

if msg:
    st.warning(msg)

# ------------------------------------------------------------------
# 1. Diagrams first
# ------------------------------------------------------------------
st.subheader("Diagrams")
if not is2d:
    fig_d, (ax_b, ax_a) = plt.subplots(1, 2, figsize=(12, 3.8))
    colors = [C1, C2]
    if collide:
        draw_state_1d(ax_b, [u1, u2], [m1, m2], colors,
                      "Just before collision", "u")
        draw_state_1d(ax_a, [data['v1'], data['v2']], [m1, m2], colors,
                      "Just after collision", "v")
    else:
        draw_state_1d(ax_b, [u1, u2], [m1, m2], colors,
                      "Before (no collision)", "u")
        draw_state_1d(ax_a, [u1, u2], [m1, m2], colors,
                      "Velocities stay the same", "u")
    fig_d.suptitle("Schematic, not to scale. Arrow length = speed, "
                   "ball size = mass.", fontsize=10, y=0.02)
else:
    fig_d, (ax_b, ax_a) = plt.subplots(1, 2, figsize=(12, 5))
    if collide:
        pc1, pc2 = data['p1c'], data['p2c']
        draw_state_2d(ax_b, pc1, pc2, u1v, u2v, r1, r2,
                      "Just before collision", "u")
        draw_state_2d(ax_a, pc1, pc2, data['v1'], data['v2'], r1, r2,
                      "Just after collision", "v")
    else:
        draw_state_2d(ax_b, p1, p2, u1v, u2v, r1, r2,
                      "Before (no collision)", "u")
        draw_state_2d(ax_a, p1, p2, u1v, u2v, r1, r2,
                      "Velocities stay the same", "u")
    fig_d.suptitle("Schematic at the moment of contact. Arrow length = speed; "
                   "circle size = radius.", fontsize=10, y=0.02)
fig_d.tight_layout()
st.pyplot(fig_d)
plt.close(fig_d)

# ------------------------------------------------------------------
# 2. Results table: the main data of the simulation
# ------------------------------------------------------------------
st.subheader("Collision results")

f2 = lambda v: f"{v:.2f}"

if collide and not is2d:
    rows = [
        ("Momentum (kg·m/s)", [f2(data['P0']), f2(data['P1'])], False),
        ("Kinetic energy (J)", [f2(data['K0']), f2(data['K1'])], False),
        ("Ball 1 velocity (m/s)", [f2(u1), f2(data['v1'])], False),
        ("Ball 2 velocity (m/s)", [f2(u2), f2(data['v2'])], False),
        ("Collision time (s)", ["—", f2(data['tc'])], True),
        ("Kinetic energy lost (%)", ["—", f2(data['loss'])], True),
        ("Restitution check (v₂−v₁)/(u₁−u₂)", ["—", f2(data['restitution'])], True),
    ]
    st.markdown(results_table(["Quantity", "Before collision", "After collision"],
                              rows), unsafe_allow_html=True)
    st.caption(f"Momentum change = {data['P1'] - data['P0']:.2f} kg·m/s (should be 0). "
               f"The restitution check should equal e = {e:.2f}.")

elif collide and is2d:
    u1v_, u2v_ = data['u1'], data['u2']
    v1v, v2v = data['v1'], data['v2']
    P0, P1 = data['P0'], data['P1']
    dP = P1 - P0
    xmid = (data['p1c'] + data['p2c']) / 2    # midpoint of the two centres at contact
    rows = [
        ("Ball 1 velocity, before (m/s)",
         [f2(u1v_[0]), f2(u1v_[1]), f2(np.hypot(*u1v_))], False),
        ("Ball 1 velocity, after (m/s)",
         [f2(v1v[0]), f2(v1v[1]), f2(np.hypot(*v1v))], False),
        ("Ball 2 velocity, before (m/s)",
         [f2(u2v_[0]), f2(u2v_[1]), f2(np.hypot(*u2v_))], False),
        ("Ball 2 velocity, after (m/s)",
         [f2(v2v[0]), f2(v2v[1]), f2(np.hypot(*v2v))], False),
        ("Momentum, before (kg·m/s)",
         [f2(P0[0]), f2(P0[1]), f2(np.hypot(*P0))], False),
        ("Momentum, after (kg·m/s)",
         [f2(P1[0]), f2(P1[1]), f2(np.hypot(*P1))], False),
        ("Momentum change (should be 0)",
         [f2(dP[0]), f2(dP[1]), f2(np.hypot(*dP))], False),
        ("Kinetic energy, before (J)", ["—", "—", f2(data['K0'])], False),
        ("Kinetic energy, after (J)", ["—", "—", f2(data['K1'])], False),
        ("Collision time (s)", ["—", "—", f2(data['tc'])], True),
        ("Collision point (m)", [f2(xmid[0]), f2(xmid[1]), "—"], True),
        ("Kinetic energy lost (%)", ["—", "—", f2(data['loss'])], True),
        ("Restitution along normal (should equal e)",
         ["—", "—", f2(data['restitution'])], True),
    ]
    st.markdown(results_table(["Quantity", "x component", "y component",
                               "Resultant"], rows), unsafe_allow_html=True)
    st.caption("Resultant = magnitude of the vector. Momentum is conserved in "
               "both components. The restitution check uses the normal direction "
               "at contact.")
else:
    st.info("No collision with these settings, so there is no result table. "
            "See the warning above.")

# ------------------------------------------------------------------
# 3. Motion plots
# ------------------------------------------------------------------
if not is2d:
    st.subheader("Positions and kinetic energy over time")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    if collide:
        ax1.plot(data['t'], data['x1'], color=C1, lw=2, label="ball 1")
        ax1.plot(data['t'], data['x2'], color=C2, lw=2, label="ball 2")
        ax1.axvline(data['tc'], color="gray", ls=":", lw=1)
        ax1.plot(data['tc'], data['xc'], "o", color=C_IMPACT, ms=9, zorder=5,
                 label=f"collision at t = {data['tc']:.2f} s, "
                       f"x = {data['xc']:.2f} m")
        ax2.plot(data['t'], data['KE'], color="black", lw=2,
                 label="total kinetic energy")
        ax2.axvline(data['tc'], color="gray", ls=":", lw=1)
    else:
        ax1.plot(t_vec, straight_x1, color=C1, lw=2, label="ball 1")
        ax1.plot(t_vec, straight_x2, color=C2, lw=2, label="ball 2")
        ax2.plot(t_vec, KE_nc, color="black", lw=2,
                 label="total kinetic energy")
    ax1.set_ylabel("Position x (m)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=9)
    ax2.set_xlabel("Time t (s)")
    ax2.set_ylabel("Kinetic energy (J)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
else:
    st.subheader("Paths in the plane and kinetic energy over time")
    fig, (ax_xy, ax_ke) = plt.subplots(1, 2, figsize=(13, 5.5))
    if collide:
        t_plot, pos1, pos2 = data['t'], data['pos1'], data['pos2']
        KE_plot = data['KE']
        p1c, p2c = data['p1c'], data['p2c']
        ax_xy.add_patch(Circle(p1c, r1, fill=False, ec=C1, ls="--", lw=1.2))
        ax_xy.add_patch(Circle(p2c, r2, fill=False, ec=C2, ls="--", lw=1.2))
        mid_contact = (p1c + p2c) / 2
        ax_xy.plot(mid_contact[0], mid_contact[1], "o", color=C_IMPACT, ms=9,
                   zorder=6, label=f"collision at t = {data['tc']:.2f} s")
        ax_ke.axvline(data['tc'], color="gray", ls=":", lw=1)
    else:
        t_plot, pos1, pos2 = t_nc, path1, path2
        KE_plot = KE_nc

    ax_xy.plot(pos1[:, 0], pos1[:, 1], color=C1, lw=2, label="ball 1 centre")
    ax_xy.plot(pos2[:, 0], pos2[:, 1], color=C2, lw=2, label="ball 2 centre")
    ax_xy.plot(p1[0], p1[1], "o", color=C1, ms=7)
    ax_xy.plot(p2[0], p2[1], "o", color=C2, ms=7)
    ax_xy.plot(pos1[-1, 0], pos1[-1, 1], "s", color=C1, ms=7)
    ax_xy.plot(pos2[-1, 0], pos2[-1, 1], "s", color=C2, ms=7)
    ax_xy.set_aspect("equal")
    ax_xy.set_xlabel("x (m)")
    ax_xy.set_ylabel("y (m)")
    ax_xy.set_title("Centre paths (circles = start, squares = end)")
    ax_xy.grid(alpha=0.3)
    ax_xy.legend(fontsize=9)

    ax_ke.plot(t_plot, KE_plot, color="black", lw=2, label="total kinetic energy")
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
    if not is2d:
        st.latex(r"m_1 u_1 + m_2 u_2 = m_1 v_1 + m_2 v_2 \quad \text{(momentum)}")
        st.latex(r"e = \frac{v_2 - v_1}{u_1 - u_2} \quad \text{(restitution)}")
        st.latex(r"t_c = \frac{x_2(0) - x_1(0)}{u_1 - u_2} \quad \text{(impact time)}")
        if collide:
            st.latex(rf"v_1 = {data['v1']:.2f}\ \mathrm{{m/s}}, \qquad "
                     rf"v_2 = {data['v2']:.2f}\ \mathrm{{m/s}}")
    else:
        st.latex(r"\vec P = m_1\vec u_1 + m_2\vec u_2 = m_1\vec v_1 + m_2\vec v_2"
                 r"\quad \text{(momentum, both components)}")
        st.latex(r"\hat n = \frac{\vec r_2 - \vec r_1}{r_1 + r_2}\quad"
                 r"\text{(unit normal at contact)}")
        st.latex(r"e = \frac{(\vec v_2 - \vec v_1)\cdot\hat n}{(\vec u_1 - \vec u_2)\cdot\hat n}"
                 r"\quad \text{(restitution)}")
        st.latex(r"\vec v_1 = \vec u_1 - \frac{(1+e)\,m_2}{m_1+m_2}\,"
                 r"[(\vec u_1-\vec u_2)\cdot\hat n]\,\hat n")
        st.latex(r"\vec v_2 = \vec u_2 + \frac{(1+e)\,m_1}{m_1+m_2}\,"
                 r"[(\vec u_1-\vec u_2)\cdot\hat n]\,\hat n")
        st.latex(r"|\vec r_2(t) - \vec r_1(t)| = r_1 + r_2 \quad \text{(impact time)}")
        st.caption("Tangential components of velocity do not change, because the "
                   "contact force acts only along the line of centres (no friction).")
