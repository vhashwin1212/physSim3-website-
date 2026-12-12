"""Nuclear physics: the nucleus, alpha, beta and gamma radiation, radioactive decay chains chosen by the user,
binding energy from the semi-empirical mass formula and from atomic masses, and fission and fusion."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Circle
from lib.ui import (
    apply_css, check_mark, fmt, get_palette, page_header, render_footer,
    results_table, section, show, style_ax, style_legend, synced_input, theme_toggle,
)

st.set_page_config(page_title="Nuclear Physics — PhysSim", layout="wide")

# ----------------------------------------------------------------
# Constants and help text
# ----------------------------------------------------------------
U_MEV = 931.494                 # MeV per atomic mass unit
NA = 6.02214076e23              # Avogadro constant, 1/mol
QE = 1.602176634e-13            # J per MeV
M_H = 1.007825                  # hydrogen atom, u
M_N = 1.008665                  # neutron, u
M_E_MEV = 0.51099895            # electron rest energy, MeV
M_ALPHA_MEV = 3727.379          # alpha particle rest energy, MeV
YEAR = 3.15576e7                # s
LN2 = np.log(2.0)
R_0 = 1.2                       # fm, radius constant in R = R0 A^(1/3)
SEMF = dict(aV=15.75, aS=17.8, aC=0.711, aA=23.7, aP=11.2)   # MeV
COAL_J_PER_KG = 3.0e7           # approximate, for comparison only

C_A = "#0072B2"
C_B = "#E69F00"
C_G = "#009E73"
C_POS = "#D55E00"
C_NEU = "#8C8C8C"
C_HI = "#7C3AED"

HELP_B = "Magnetic field B (T). The radius of a charged particle's path is r = p/(qB), so a stronger field bends it more."
HELP_M = "Sample mass (g) of the starting radionuclide. The number of atoms N₀ = m·N_A/A, using A as the molar mass."

ELEM_Z = {
    "H": 1, "He": 2, "Li": 3, "C": 6, "N": 7, "O": 8, "Ne": 10, "Na": 11, "Ca": 20, "Fe": 26, "Co": 27,
    "Ni": 28, "Kr": 36, "Ba": 56, "Cs": 55, "Ra": 88, "Rn": 86, "Po": 84, "Bi": 83, "Pb": 82, "Pa": 91,
    "Th": 90, "U": 92,
}

# Atomic masses (u), rounded, from standard mass tables
MASS = {
    "H-2": 2.014102, "H-3": 3.016049, "He-3": 3.016029, "He-4": 4.002602, "Li-6": 6.015122,
    "C-12": 12.000000, "O-16": 15.994915, "Ca-40": 39.962591, "Fe-56": 55.934937,
    "Ni-62": 61.928345, "Pb-208": 207.976650, "U-235": 235.043929, "U-238": 238.050788,
    "Ba-141": 140.914411, "Kr-92": 91.926156,
}

# Decay data: half-life t (s), decay mode, daughter. Stable nuclides have t = None.
STABLE = dict(t=None, mode=None, next=None)
DECAY = {
    "U-238": dict(t=1.41e17, mode="α", next="Th-234"),
    "Th-234": dict(t=2.082e6, mode="β⁻", next="Pa-234m"),
    "Pa-234m": dict(t=70.2, mode="β⁻", next="U-234"),
    "U-234": dict(t=7.75e12, mode="α", next="Th-230"),
    "Th-230": dict(t=2.38e12, mode="α", next="Ra-226"),
    "Ra-226": dict(t=5.05e10, mode="α", next="Rn-222"),
    "Rn-222": dict(t=3.30e5, mode="α", next="Po-218"),
    "Po-218": dict(t=183.0, mode="α", next="Pb-214"),
    "Pb-214": dict(t=1608.0, mode="β⁻", next="Bi-214"),
    "Bi-214": dict(t=1194.0, mode="β⁻", next="Po-214"),
    "Po-214": dict(t=1.64e-4, mode="α", next="Pb-210"),
    "Pb-210": dict(t=7.0e8, mode="β⁻", next="Bi-210"),
    "Bi-210": dict(t=4.33e5, mode="β⁻", next="Po-210"),
    "Po-210": dict(t=1.20e7, mode="α", next="Pb-206"),
    "Pb-206": STABLE,
    "C-14": dict(t=1.809e11, mode="β⁻", next="N-14"),
    "N-14": STABLE,
    "Co-60": dict(t=1.663e8, mode="β⁻", next="Ni-60"),
    "Ni-60": STABLE,
    "Cs-137": dict(t=9.5e8, mode="β⁻", next="Ba-137"),
    "Ba-137": STABLE,
    "Na-22": dict(t=8.2e7, mode="β⁺", next="Ne-22"),
    "Ne-22": STABLE,
}
UNSTABLE = [k for k, v in DECAY.items() if v["t"] is not None]

# Reactions: reactants and products as (name, count). "n" is the neutron.
REACTIONS = {
    "Fusion: D + T → He-4 + n": dict(
        kind="fusion", reac=[("H-2", 1), ("H-3", 1)], prod=[("He-4", 1), ("n", 1)],
        grams_per_reaction=2.014102 + 3.016049),
    "Fission: n + U-235 → Ba-141 + Kr-92 + 3n": dict(
        kind="fission", reac=[("U-235", 1), ("n", 1)], prod=[("Ba-141", 1), ("Kr-92", 1), ("n", 3)],
        grams_per_reaction=235.043929),
}


# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------
def parse_nuc(name):
    """Return (Z, A) from a name such as 'Fe-56' or 'Pa-234m'."""
    m = re.match(r"([A-Za-z]+)-(\d+)", name)
    return ELEM_Z[m.group(1)], int(m.group(2))


def mass_of(name):
    return M_N if name == "n" else MASS[name]


ZA_MASS = {}
for _nm, _M in MASS.items():
    ZA_MASS[parse_nuc(_nm)] = (_nm, _M)


def exp_binding(Z, A, M):
    """Binding energy (MeV) from the atomic mass: B = [Z m_H + (A − Z) m_n − M] c²."""
    return (Z * M_H + (A - Z) * M_N - M) * U_MEV


def semf_terms(A, Z):
    """Semi-empirical mass formula, term by term (MeV). Pairing is +, 0 or − as in the standard form."""
    N = A - Z
    if A % 2 == 1:
        pair = 0.0
    elif Z % 2 == 0 and N % 2 == 0:
        pair = SEMF["aP"] / np.sqrt(A)
    else:
        pair = -SEMF["aP"] / np.sqrt(A)
    t = dict(
        volume=SEMF["aV"] * A,
        surface=-SEMF["aS"] * A ** (2 / 3),
        coulomb=-SEMF["aC"] * Z * (Z - 1) / A ** (1 / 3),
        asymmetry=-SEMF["aA"] * (A - 2 * Z) ** 2 / A,
        pairing=pair,
    )
    t["total"] = float(sum(t.values()))
    return t


def fmt_t(s):
    """Half-life in the most natural unit."""
    if s is None:
        return "stable"
    if s < 60:
        return f"{s:.3g} s"
    if s < 3600:
        return f"{s / 60:.3g} min"
    if s < 86400:
        return f"{s / 3600:.3g} h"
    if s < YEAR:
        return f"{s / 86400:.3g} d"
    return f"{s / YEAR:.3g} y"


def build_chain(start, steps):
    """Follow the decay path from the start nuclide for up to `steps` decays. The user chooses the start."""
    chain = [start]
    for _ in range(steps):
        cur = chain[-1]
        if DECAY[cur]["t"] is None:
            break
        chain.append(DECAY[cur]["next"])
    return chain


def expm_taylor(A):
    """Matrix exponential by scaling and squaring with a Taylor series. Accurate for small chain matrices."""
    n = np.linalg.norm(A, np.inf)
    s = max(0, int(np.ceil(np.log2(n / 0.5)))) if n > 0 else 0
    As = A / (2.0 ** s)
    E = np.eye(A.shape[0])
    term = np.eye(A.shape[0])
    for k in range(1, 25):
        term = term @ As / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def chain_N(chain, N0, t_years):
    """Atoms of every nuclide in the chain at each time (years), from the Bateman equations.
    The chain obeys dN_i/dt = −λ_i N_i + λ_{i−1} N_{i−1}, solved exactly with a matrix exponential."""
    n = len(chain)
    lam = [LN2 * YEAR / DECAY[c]["t"] if DECAY[c]["t"] else 0.0 for c in chain]   # per year
    M = np.zeros((n, n))
    for i in range(n):
        M[i, i] = -lam[i]
        if i > 0:
            M[i, i - 1] = lam[i - 1]
    t_years = np.atleast_1d(np.asarray(t_years, dtype=float))
    out = np.zeros((n, t_years.size))
    for j, tj in enumerate(t_years):
        out[:, j] = expm_taylor(M * tj)[:, 0] * N0
    return out


def draw_chart(ax, names):
    """Nuclear chart: N against Z, with the approximate valley of stability and the decay arrows."""
    Zs = [parse_nuc(n)[0] for n in names]
    As = [parse_nuc(n)[1] for n in names]
    Ns = [a - z for a, z in zip(As, Zs)]
    a_line = np.arange(max(1, min(As) - 10), max(As) + 11)
    Zv = a_line / (1.98 + 0.0155 * a_line ** (2 / 3))
    ax.plot(a_line - Zv, Zv, color=p["dim"], lw=1.4, ls="--", label="Approx. valley of stability")
    for nm, N_, Z_ in zip(names, Ns, Zs):
        stable = DECAY.get(nm, {"t": None})["t"] is None if nm in DECAY else True
        ax.scatter([N_], [Z_], s=170, color=C_G if stable else C_A, zorder=3)
        ax.annotate(nm, (N_, Z_), textcoords="offset points", xytext=(7, 6), fontsize=9)
    for i in range(len(names) - 1):
        ax.annotate("", xy=(Ns[i + 1], Zs[i + 1]), xytext=(Ns[i], Zs[i]),
                    arrowprops=dict(arrowstyle="-|>", color=C_HI, lw=1.6))
        mid_n = 0.5 * (Ns[i] + Ns[i + 1])
        mid_z = 0.5 * (Zs[i] + Zs[i + 1])
        ax.text(mid_n, mid_z, DECAY[names[i]]["mode"], color=C_HI, fontsize=10, fontweight="bold")
    ax.set_xlim(min(Ns) - 4, max(Ns) + 4)
    ax.set_ylim(min(Zs) - 4, max(Zs) + 4)
    style_ax(ax, "Neutron number N", "Proton number Z", "Nuclear chart (zoomed on the chain)")
    ax.grid(False)
    style_legend(ax, loc="upper left", fontsize=8.5)


# ----------------------------------------------------------------
# Theme and page header
# ----------------------------------------------------------------
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
with top_r:
    theme_toggle(key="nuc_theme_toggle")

p = get_palette()
apply_css()
plt.rcParams.update({
    "font.size": 11.5, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.labelsize": 11.5, "legend.fontsize": 9.5, "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5, "figure.facecolor": p["bg"], "axes.facecolor": p["surface"],
    "text.color": p["text"], "axes.labelcolor": p["muted"], "xtick.color": p["muted"],
    "ytick.color": p["muted"],
})

with top_l:
    page_header(
        "Nuclear Physics",
        "The nucleus, alpha, beta and gamma radiation, decay chains you choose, binding energy, "
        "and fission and fusion.",
        topic="Nuclear",
        difficulty="Intermediate",
    )
st.caption("Units: masses in u (atomic) · energies in MeV · radii in fm · activity in Bq · "
           "sample mass in g · time in the most natural unit.")

# ----------------------------------------------------------------
# INPUTS
# ----------------------------------------------------------------
with section("Nucleus", "Input",
             "Choose a nucleus. It sets the picture, its place on the chart, and the binding energy in the "
             "Nucleus and Binding tabs.", expanded=True):
    nuc_name = st.selectbox("Nucleus", list(MASS), index=list(MASS).index("Fe-56"), key="n_nuc")
    Zc, Ac = parse_nuc(nuc_name)
    Nc = Ac - Zc
    st.caption(f"{nuc_name}: Z = {Zc} protons, N = {Nc} neutrons, A = {Ac} nucleons.")

with section("Decay chain", "Input",
             "Choose any radionuclide as the start. The page follows its decay path, with each daughter "
             "decaying in turn, for as many decays as you select. The chain stops at a stable nuclide.",
             expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        start = st.selectbox("Starting radionuclide", UNSTABLE, index=0, key="d_start")
        steps = int(st.number_input("Number of decays to follow", min_value=1, max_value=12,
                                    value=6, step=1, key="d_steps"))
    with c2:
        m_g = synced_input("Sample mass (g)", "d_m", 0.001, 1000.0, 1.0, 0.001, "%.3f", HELP_M)
        span = st.slider("Plot time up to 10^x years", -3.0, 12.0, 7.0, 0.5, key="d_span")
        t_view_log = st.slider("View time: 10^x years", -10.0, 12.0, 1.0, 0.1, key="d_tv")

chain = build_chain(start, steps)
A0 = parse_nuc(start)[1]
N0 = m_g / A0 * NA                       # atoms in the sample
t_view = 10.0 ** t_view_log              # years

# ----------------------------------------------------------------
# ANALYSIS TABS
# ----------------------------------------------------------------
st.divider()
tab_nuc, tab_rad, tab_decay, tab_bind, tab_fuse, tab_checks, tab_eq = st.tabs([
    "🔴 Nucleus",
    "🟠 Radiation",
    "🟢 Decay chains",
    "🔵 Binding energy",
    "🟣 Fission & fusion",
    "✅ Checks",
    "⚪ Equations",
])

# ---------------------------- Nucleus tab ---------------------------
with tab_nuc:
    with section("1. The nucleus: size and composition", "Essential",
                 "A nucleus is a tight ball of protons (red) and neutrons (grey). Its radius grows as A^(1/3), "
                 "so the density of nucleons is almost the same for every nucleus.", expanded=True):
        R_fm = R_0 * Ac ** (1 / 3)
        rng = np.random.default_rng(3)
        pts = []
        while len(pts) < Ac:
            cand = rng.uniform(-R_fm, R_fm, size=(4 * Ac + 20, 2))
            keep = cand[np.hypot(cand[:, 0], cand[:, 1]) <= 0.92 * R_fm]
            pts.extend(keep.tolist())
        pts = np.array(pts[:Ac])

        cl, cr = st.columns(2, gap="medium")
        with cl:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(5.4, 5.0), dpi=120)
                ax.add_patch(Circle((0, 0), R_fm, fill=False, edgecolor=p["muted"], lw=1.6, ls="--"))
                ax.scatter(pts[:Zc, 0], pts[:Zc, 1], s=70, color=C_POS, label=f"Protons, Z = {Zc}")
                ax.scatter(pts[Zc:, 0], pts[Zc:, 1], s=70, color=C_NEU, label=f"Neutrons, N = {Nc}")
                ax.set_aspect("equal")
                ax.set_xlim(-1.15 * R_fm, 1.15 * R_fm)
                ax.set_ylim(-1.15 * R_fm, 1.15 * R_fm)
                style_ax(ax, "", "", f"{nuc_name} as a sphere, R = {R_fm:.2f} fm")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                style_legend(ax, loc="upper right", fontsize=8.5)
                fig.tight_layout()
                show(fig)
        with cr:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(5.4, 5.0), dpi=120)
                draw_chart(ax, [nuc_name])
                fig.tight_layout()
                show(fig)

        density = Ac / (4.0 / 3.0 * np.pi * R_fm ** 3)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Mass number A (nucleons)", [str(Ac)], False),
            ("Radius R = 1.2 A^(1/3) (fm)", [f"{R_fm:.3f}"], True),
            ("Nucleon density A / (4/3 π R³) (nucleons/fm³)", [f"{density:.4f}"], True),
            ("Charge radius scale: R(2A)/R(A)", [f"{R_0 * (2 * Ac) ** (1 / 3) / R_fm:.4f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("The density is about 0.14 nucleons per fm³ for every nucleus. Doubling A multiplies the "
                   "radius by 2^(1/3) ≈ 1.26, not 2, which is why the nucleus is close to incompressible.")

# ---------------------------- Radiation tab -------------------------
with tab_rad:
    with section("2. Alpha, beta and gamma radiation", "Essential",
                 "Three kinds of radiation come from unstable nuclei. Alpha is a helium nucleus, beta is an electron "
                 "or positron, and gamma is a photon. Their charge and mass set how far they travel and what stops them.",
                 expanded=True):
        st.markdown(results_table(
            ["Radiation", "Charge", "Nature", "Typical range", "Stopped by", "Ionising power"], [
                ("α (alpha)", ["+2e", "He-4 nucleus, 3727 MeV", "few cm in air", "paper or skin", "very high"], True),
                ("β⁻ (beta minus)", ["−e", "electron, 0.511 MeV", "about 1 m in air", "a few mm of aluminium", "moderate"], False),
                ("β⁺ (beta plus)", ["+e", "positron, 0.511 MeV", "about 1 m in air",
                                    "a few mm of aluminium, then annihilation γ", "moderate"], False),
                ("γ (gamma)", ["0", "photon, massless", "hundreds of m in air", "thick lead or concrete", "low"], False),
            ]), unsafe_allow_html=True)
        st.caption("Ranges are typical orders of magnitude. β⁺ annihilates with an electron to make two 0.511 MeV "
                   "gamma photons. Gamma rays are neutral, so a magnetic field does not bend them.")

    with section("3. Bending in a magnetic field", "Important",
                 "A charged particle moves on a circle of radius r = p/(qB), with momentum from the kinetic energy: "
                 "pc = √(E_k² + 2E_k mc²). Heavier and more highly charged particles bend less.", expanded=False):
        B_field = synced_input("Magnetic field B (T)", "n_B", 0.01, 5.0, 0.5, 0.01, "%.2f", HELP_B)
        Ek = np.linspace(0.05, 10.0, 400)

        def radius(E, mc2, z):
            pc = np.sqrt(E ** 2 + 2.0 * E * mc2)
            return pc / (299.79 * B_field * abs(z))

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
            ax.plot(Ek, radius(Ek, M_ALPHA_MEV, 2), color=C_A, lw=2.4, label="α (He-4 nucleus, z = 2)")
            ax.plot(Ek, radius(Ek, M_E_MEV, -1), color=C_B, lw=2.4, label="β⁻ electron (z = 1)")
            ax.plot(Ek, radius(Ek, M_E_MEV, 1), color=C_G, lw=2.4, ls="--", label="β⁺ positron (z = 1)")
            ax.set_yscale("log")
            style_ax(ax, "Kinetic energy E_k (MeV)", "Radius of curvature r (m, log scale)",
                     f"Radius of the path in B = {B_field:.2f} T")
            style_legend(ax, loc="upper right", fontsize=9)
            fig.tight_layout()
            show(fig)

        r_a = radius(5.0, M_ALPHA_MEV, 2)
        r_b = radius(1.0, M_E_MEV, 1)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Radius of a 5 MeV alpha in this field (m)", [f"{r_a:.4f}"], True),
            ("Radius of a 1 MeV electron in this field (m)", [f"{r_b:.5f}"], True),
            ("Ratio of the two radii", [f"{r_a / r_b:.1f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("The alpha is about 7000 times heavier than the electron and carries twice its charge, so at the "
                   "same energy it bends far less. Gamma rays would stay on a straight line in any field.")

# ---------------------------- Decay tab -----------------------------
with tab_decay:
    with section("4. Radioactive decay of the chain you chose", "Essential",
                 "N(t) = N₀ e^(−λt) for one nuclide. Along a chain each daughter is fed by its parent and "
                 "loses atoms by its own decay, so the populations rise and fall together. The plot shows the "
                 "fraction of the original atoms in each nuclide.", expanded=True):
        t_grid = np.logspace(-10, span, 600)
        Nall = chain_N(chain, N0, t_grid) / N0
        Nv = chain_N(chain, N0, np.array([t_view]))[:, 0]

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            colours = [C_A, C_B, C_G, C_POS, C_HI, C_NEU, "#56B4E9", "#CC79A7", "#009E73", "#D55E00",
                       "#0072B2", "#E69F00", "#7C3AED"]
            for i, nm in enumerate(chain):
                ax.semilogx(t_grid, Nall[i], lw=2.2, color=colours[i % len(colours)],
                            label=f"{nm} ({DECAY[nm]['mode'] or 'stable'})")
            ax.axvline(t_view, color=p["text"], ls=":", lw=1.4, label=f"View time {fmt_t(t_view * YEAR)}")
            ax.set_ylim(0, 1.05)
            style_ax(ax, "Time t (years, log scale)", "Fraction of original atoms N/N₀",
                     f"Decay chain from {start}")
            style_legend(ax, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5)
            fig.tight_layout()
            show(fig)

        rows = []
        for i, nm in enumerate(chain):
            t_h = DECAY[nm]["t"]
            act = LN2 / t_h * Nv[i] if t_h else 0.0
            rows.append((nm, [DECAY[nm]["mode"] or "—", fmt_t(t_h), f"{Nv[i] / N0:.3e}", f"{act:.3e}"], i == 0))
        st.markdown(results_table(
            ["Nuclide", "Decay", "Half-life", "N / N₀ at view time", "Activity at view time (Bq)"], rows),
            unsafe_allow_html=True)
        st.caption(f"Sample: {N0:.3e} atoms of {start}. Activity A = λN with λ = ln2/T½. Change the view time "
                   "slider to see the chain evolve.")

    with section("5. Nuclear chart of the chain", "Important",
                 "Each nuclide is a point at (N, Z). Alpha decay moves two steps down and left, beta minus moves one "
                 "step up and left, and beta plus moves one step down and right. The dashed curve is an approximate "
                 "valley of stability.", expanded=False):
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.4), dpi=120)
            draw_chart(ax, chain)
            fig.tight_layout()
            show(fig)
        st.caption("Alpha and beta decays follow the arrows, and the chain stops at a green (stable) point. The valley "
                   "is Z ≈ A/(1.98 + 0.0155 A^(2/3)), a standard empirical fit.")

# ---------------------------- Binding tab ---------------------------
with tab_bind:
    with section("6. Binding energy and the semi-empirical mass formula", "Essential",
                 "The binding energy B is the energy needed to split a nucleus into separate protons and neutrons. "
                 "The semi-empirical mass formula (SEMF) estimates it from A and Z. The atomic mass gives the "
                 "measured value.", expanded=True):
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            b_A = st.number_input("Mass number A", min_value=1, max_value=260, value=56, step=1, key="b_A")
        with bcol2:
            b_Z = st.number_input("Proton number Z", min_value=0, max_value=260, value=26, step=1, key="b_Z")

        if not (0 <= b_Z <= b_A):
            st.error("Z must be between 0 and A.")
        else:
            b_N = b_A - b_Z
            terms = semf_terms(int(b_A), int(b_Z))
            match = ZA_MASS.get((int(b_Z), int(b_A)))
            B_semf = terms["total"]
            st.markdown(results_table(["SEMF term", "Energy (MeV)", "Sign and meaning"], [
                ("Volume a_V A", [f"{terms['volume']:.2f}", "+, binding of each nucleon"], False),
                ("Surface −a_S A^(2/3)", [f"{terms['surface']:.2f}", "−, surface nucleons are less bound"], False),
                ("Coulomb −a_C Z(Z−1)/A^(1/3)", [f"{terms['coulomb']:.2f}", "−, proton repulsion"], False),
                ("Asymmetry −a_A (A−2Z)²/A", [f"{terms['asymmetry']:.2f}", "−, N ≠ Z costs energy"], False),
                ("Pairing δ", [f"{terms['pairing']:+.2f}", "+ even–even, − odd–odd, 0 odd A"], False),
                ("Total B (SEMF) (MeV)", [f"{B_semf:.2f}", f"B/A = {B_semf / b_A:.3f} MeV per nucleon"], True),
            ]), unsafe_allow_html=True)

            if match:
                name_m, M_m = match
                B_exp = exp_binding(int(b_Z), int(b_A), M_m)
                st.markdown(results_table(["Measured (atomic mass)", "Value"], [
                    (f"Nucleus {name_m}: atomic mass (u)", [f"{M_m:.6f}"], False),
                    ("Binding energy from the mass defect (MeV)", [f"{B_exp:.3f}"], True),
                    ("Binding energy per nucleon (MeV)", [f"{B_exp / b_A:.4f}"], True),
                    ("SEMF deviation from measured (%)", [f"{100 * (B_semf - B_exp) / B_exp:+.2f}"], False),
                ]), unsafe_allow_html=True)
                st.caption("Mass defect: Δm = Z·m_H + N·m_n − M. Then B = Δm·c², with 1 u·c² = 931.494 MeV.")
            else:
                st.info("No atomic mass for this (A, Z) is stored in the page, so only the SEMF value is shown. "
                        "The presets listed in the Nucleus input have measured masses.")

    with section("7. Binding energy per nucleon against mass number", "Important",
                 "Binding energy per nucleon rises steeply for light nuclei, peaks near iron (A ≈ 56), and falls "
                 "slowly for heavy ones. Energy is released when light nuclei fuse and when heavy nuclei split.",
                 expanded=False):
        A_grid = np.arange(4, 251)
        Bpa = np.array([semf_terms(int(a), int(round(a / (1.98 + 0.0155 * a ** (2 / 3)))))["total"] / a
                        for a in A_grid])
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
            ax.plot(A_grid, Bpa, color=C_A, lw=2.6, label="SEMF along the valley of stability")
            for (Zm, Am), (nm, Mm) in ZA_MASS.items():
                if Am >= 4:
                    ax.scatter([Am], [exp_binding(Zm, Am, Mm) / Am], s=60, color=C_G, zorder=4)
            ax.scatter([], [], s=60, color=C_G, label="Measured (presets)")
            ax.axvline(56, color=C_HI, ls=":", lw=1.4, label="Iron-56 region")
            style_ax(ax, "Mass number A", "Binding energy per nucleon B/A (MeV)",
                     "Binding energy per nucleon")
            style_legend(ax, loc="lower right", fontsize=9)
            fig.tight_layout()
            show(fig)
        st.caption("The curve is the SEMF on the valley of stability, with measured presets as green points. The "
                   "SEMF is less accurate for very light nuclei, where shell effects dominate.")

# ---------------------------- Fission & fusion tab ------------------
with tab_fuse:
    with section("8. Energy released in fission and fusion", "Essential",
                 "The energy released by a reaction is Q = (sum of reactant masses − sum of product masses) c². "
                 "Compared per kilogram of fuel, nuclear reactions release millions of times more energy than "
                 "chemical burning.", expanded=True):
        rows_f = []
        Q_vals = {}
        E_per_kg = {}
        for name, rx in REACTIONS.items():
            m_in = sum(n * mass_of(nm) for nm, n in rx["reac"])
            m_out = sum(n * mass_of(nm) for nm, n in rx["prod"])
            Q = (m_in - m_out) * U_MEV
            reactions_per_kg = 1000.0 / rx["grams_per_reaction"] * NA
            E_kg = reactions_per_kg * Q * QE
            Q_vals[name] = Q
            E_per_kg[name] = E_kg
            rows_f.append((name, [f"{Q:.3f}", f"{E_kg:.3e}", f"{E_kg / COAL_J_PER_KG:.3e}"], rx["kind"] == "fusion"))
        st.markdown(results_table(
            ["Reaction", "Q (MeV)", "Energy per kg of fuel (J)", "Ratio to coal (≈ 3 × 10⁷ J/kg)"], rows_f),
            unsafe_allow_html=True)

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
            labels = ["Fusion D–T", "Fission U-235", "Coal (approx.)"]
            vals = [E_per_kg[list(REACTIONS)[0]], E_per_kg[list(REACTIONS)[1]], COAL_J_PER_KG]
            ax.bar(labels, vals, color=[C_G, C_A, C_B], alpha=0.85)
            ax.set_yscale("log")
            style_ax(ax, "", "Energy per kilogram (J, log scale)", "Energy per kilogram of fuel")
            ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color=p["grid"])
            fig.tight_layout()
            show(fig)

        st.caption("Fusion of deuterium and tritium releases about 17.6 MeV per reaction, and fission of U-235 "
                   "releases about 173 MeV in total, most of it as the kinetic energy of the fragments. Both come "
                   "from the rise of binding energy per nucleon toward iron (section 7).")

    with section("9. Why fission and fusion release energy", "Important",
                 "Heavy nuclei split into two medium-sized fragments, which are more tightly bound per nucleon. Light "
                 "nuclei fuse into a more tightly bound nucleus. In both cases the products have more binding energy "
                 "per nucleon, and the difference is the energy released.", expanded=False):
        st.markdown(
            "- **Fission:** U-235 (B/A ≈ 7.6 MeV) → two fragments (B/A ≈ 8.5 MeV), so about 0.9 MeV per nucleon is released.\n"
            "- **Fusion:** D (B/A ≈ 1.1 MeV) and T (B/A ≈ 2.8 MeV) → He-4 (B/A ≈ 7.1 MeV), a large rise per nucleon.\n"
            "- **Limit:** the rise stops at iron, so fusing iron, or splitting nuclei lighter than iron, absorbs energy."
        )

# ---------------------------- Checks tab ----------------------------
with tab_checks:
    with section("10. Conservation and accuracy checks", "Core",
                 "Independent checks of the decay law, the chain's conservation laws, the SEMF against measured binding "
                 "energies, the reaction Q values, and the radius scaling.", expanded=True):
        rows_chk = []

        # Decay law: after one half-life the first nuclide has half its atoms
        t_half_start = DECAY[start]["t"] / YEAR
        frac_half = chain_N(chain, N0, np.array([t_half_start]))[0, 0] / N0
        rows_chk.append(("Decay law: N(T½)/N₀ of the starting nuclide equals 1/2",
                         ["0.5", f"{frac_half:.9f}", check_mark(abs(frac_half - 0.5) < 1e-9)], True))

        # Conservation of atoms when the chain ends in a stable nuclide
        if DECAY[chain[-1]]["t"] is None:
            tot = chain_N(chain, N0, t_grid).sum(axis=0) / N0
            err_cons = float(np.max(np.abs(tot - 1.0)))
            rows_chk.append(("Atoms conserved along the chain: sum of N_i / N₀ = 1 (max error)",
                             ["0", f"{err_cons:.2e}", check_mark(err_cons < 1e-9)], False))
        else:
            rows_chk.append(("Atoms conserved along the chain", ["—", "n/a (chain stops at an unstable nuclide)",
                                                                check_mark(True)], False))

        # Mass number and charge conservation over the decays made
        n_a = sum(1 for c in chain[:-1] if DECAY[c]["mode"] == "α")
        n_bm = sum(1 for c in chain[:-1] if DECAY[c]["mode"] == "β⁻")
        n_bp = sum(1 for c in chain[:-1] if DECAY[c]["mode"] == "β⁺")
        Z_end, A_end = parse_nuc(chain[-1])
        A_exp = A0 - 4 * n_a
        Z_exp = parse_nuc(start)[0] - 2 * n_a + n_bm - n_bp
        rows_chk.append(("Mass number: A_end = A₀ − 4·(α decays)",
                         [str(A_exp), str(A_end), check_mark(A_end == A_exp)], False))
        rows_chk.append(("Charge: Z_end = Z₀ − 2·(α) + (β⁻) − (β⁺)",
                         [str(Z_exp), str(Z_end), check_mark(Z_end == Z_exp)], False))

        # SEMF against measured binding energies for two reference nuclei
        for key_zA, label in [((26, 56), "Fe-56"), ((82, 208), "Pb-208")]:
            nm_k, M_k = ZA_MASS[key_zA]
            B_s = semf_terms(key_zA[1], key_zA[0])["total"]
            B_e = exp_binding(key_zA[0], key_zA[1], M_k)
            rel = abs(B_s - B_e) / B_e
            rows_chk.append((f"SEMF against measured binding energy, {label} (relative error < 2 %)",
                             [f"{B_e:.2f} MeV", f"{B_s:.2f} MeV", check_mark(rel < 0.02)], False))

        # Reaction Q values
        Q_f = Q_vals[list(REACTIONS)[0]]
        Q_s = Q_vals[list(REACTIONS)[1]]
        rows_chk.append(("Fusion D + T: Q is about 17.6 MeV",
                         ["17.59", f"{Q_f:.3f}", check_mark(17.5 < Q_f < 17.7)], False))
        rows_chk.append(("Fission U-235 + n: Q lies between 165 and 180 MeV",
                         ["≈ 173", f"{Q_s:.2f}", check_mark(165 < Q_s < 180)], False))

        # Radius scaling
        r1 = R_0 * 56 ** (1 / 3)
        r2 = R_0 * 448 ** (1 / 3)
        rows_chk.append(("Radius scaling: R(8A)/R(A) = 2 for A = 56",
                         ["2.000000", f"{r2 / r1:.6f}", check_mark(abs(r2 / r1 - 2.0) < 1e-12)], False))

        st.markdown(results_table(["Check", "Expected", "Measured", "Verdict"], rows_chk), unsafe_allow_html=True)
        st.caption("The decay checks use the exact matrix solution of the chain. The SEMF check uses the coefficients "
                   "listed in the code, so light nuclei can differ by much more than 2 %.")

# ---------------------------- Equations tab -------------------------
with tab_eq:
    with section("Full equation list", "Optional",
                 "Every equation used on this page, each shown once.", expanded=False):
        st.markdown("**1. Nuclear radius and density**")
        st.latex(r"R = R_0 A^{1/3}, \qquad R_0 = 1.2\ \text{fm}, \qquad \rho_{\text{nuc}} = \frac{A}{\tfrac{4}{3}\pi R^3} \approx 0.14\ \text{nucleons/fm}^3")
        st.markdown("**2. Radioactive decay**")
        st.latex(r"N(t) = N_0 e^{-\lambda t}, \qquad \lambda = \frac{\ln 2}{T_{1/2}}, \qquad A = \lambda N = \frac{\ln 2}{T_{1/2}} N, \qquad N_0 = \frac{m N_A}{M}")
        st.markdown("**3. Decay chain (Bateman equations)**")
        st.latex(r"\frac{dN_i}{dt} = -\lambda_i N_i + \lambda_{i-1} N_{i-1}, \qquad \mathbf{N}(t) = e^{\mathbf{M}t}\,\mathbf{N}(0)")
        st.markdown("**4. Alpha, beta and gamma decays**")
        st.latex(r"\alpha: \;{}^{A}_{Z}X \to {}^{A-4}_{Z-2}Y + {}^{4}_{2}\text{He}, \qquad \beta^-: \;{}^{A}_{Z}X \to {}^{A}_{Z+1}Y + e^- + \bar\nu_e, \qquad \beta^+: \;{}^{A}_{Z}X \to {}^{A}_{Z-1}Y + e^+ + \nu_e")
        st.latex(r"\gamma: \;{}^{A}_{Z}X^{*} \to {}^{A}_{Z}X + \gamma")
        st.markdown("**5. Radius of curvature in a magnetic field**")
        st.latex(r"r = \frac{p}{qB}, \qquad pc = \sqrt{E_k^2 + 2E_k\,mc^2}, \qquad r = \frac{pc\,[\text{MeV}]}{299.79\,B\,|z|}\ \text{m}")
        st.markdown("**6. Mass defect and binding energy**")
        st.latex(r"\Delta m = Z m_H + N m_n - M, \qquad B = \Delta m\,c^2 = 931.494\,\Delta m\ \text{MeV}")
        st.markdown("**7. Semi-empirical mass formula**")
        st.latex(r"B = a_V A - a_S A^{2/3} - a_C\frac{Z(Z-1)}{A^{1/3}} - a_A\frac{(A-2Z)^2}{A} + \delta")
        st.latex(r"a_V = 15.75,\; a_S = 17.8,\; a_C = 0.711,\; a_A = 23.7,\; a_P = 11.2\ \text{MeV}, \qquad \delta = \pm\frac{a_P}{\sqrt{A}} \text{ or } 0")
        st.markdown("**8. Valley of stability (approximate)**")
        st.latex(r"Z_s \approx \frac{A}{1.98 + 0.0155\,A^{2/3}}")
        st.markdown("**9. Q value of a reaction and energy per kilogram**")
        st.latex(r"Q = \left(\sum m_{\text{reactants}} - \sum m_{\text{products}}\right)c^2, \qquad E_{\text{per kg}} = \frac{1000}{M_{\text{reaction}}}\,N_A\,Q")
        st.markdown("**10. Symbols and units**")
        st.markdown(
            "| Symbol | Meaning | Unit |\n"
            "|---|---|---|\n"
            "| $A$, $Z$, $N$ | mass, proton and neutron numbers | – |\n"
            "| $R_0$, $R$ | radius constant and nuclear radius | fm |\n"
            "| $\\lambda$, $T_{1/2}$ | decay constant, half-life | 1/s, s |\n"
            "| $N$, $N_0$ | number of atoms | – |\n"
            "| $A$ (activity) | decays per second | Bq |\n"
            "| $m$, $M$ | sample mass, molar mass | g, g/mol |\n"
            "| $M$ (atomic mass) | mass of the neutral atom | u |\n"
            "| $B$ | binding energy | MeV |\n"
            "| $Q$ | energy released in a reaction | MeV |\n"
            "| $E_k$, $p$ | kinetic energy, momentum | MeV, MeV/c |\n"
            "| $B$ (field) | magnetic flux density | T |\n"
        )

render_footer()
