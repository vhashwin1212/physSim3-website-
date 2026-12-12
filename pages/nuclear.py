"""Nuclear physics: the nucleus, alpha, beta and gamma radiation, decay chains you choose from about a hundred
nuclides, a proton-neutron chart, binding energy from the semi-empirical mass formula and from atomic masses,
and fission and fusion."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Circle
from lib.ui import (
    apply_css, check_mark, fmt, get_palette, page_header, render_footer,
    results_table, section, show, style_ax, style_legend, synced_input, theme_toggle,
)

st.set_page_config(page_title="Nuclear Physics — PhysSim", layout="wide")

# ----------------------------------------------------------------
# Constants
# ----------------------------------------------------------------
U_MEV = 931.494                 # MeV per atomic mass unit
NA = 6.02214076e23              # Avogadro constant, 1/mol
QE = 1.602176634e-13            # J per MeV
M_H = 1.007825                  # hydrogen atom, u
M_N = 1.008665                  # neutron, u
M_E_MEV = 0.51099895            # electron rest energy, MeV
M_ALPHA_MEV = 3727.379          # alpha particle rest energy, MeV
YEAR = 3.15576e7                # s
Y, DAY, HOUR, MIN = YEAR, 86400.0, 3600.0, 60.0   # time units in seconds
LN2 = np.log(2.0)
R_0 = 1.2                       # fm, radius constant in R = R0 A^(1/3)
SEMF = dict(aV=15.75, aS=17.8, aC=0.711, aA=23.7, aP=11.2)   # MeV
COAL_J_PER_KG = 3.0e7           # approximate, for comparison only
MAGIC = [2, 8, 20, 28, 50, 82, 126]
CI_BQ = 3.7e10                  # becquerels per curie

C_A = "#0072B2"                 # alpha
C_B = "#E69F00"                 # beta minus
C_G = "#009E73"                 # stable
C_POS = "#D55E00"               # beta plus
C_NEU = "#8C8C8C"
C_HI = "#7C3AED"
MODE_COL = {"α": C_A, "β⁻": C_B, "β⁺": C_POS, "stable": C_G}

HELP_B = "Magnetic field B (T). The radius of a charged particle's path is r = p/(qB), so a stronger field bends it more."
HELP_M = "Sample mass (g) of the starting radionuclide. The number of atoms N₀ = m·N_A/A, using A as the molar mass."

ELEMENTS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
    "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce",
    "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir",
    "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",
]
ELEM_Z = {el: i + 1 for i, el in enumerate(ELEMENTS)}

# Nuclide data: name -> (atomic mass in u or None, half-life in s or None if stable,
#                        decay mode or None, daughter name or None).
# Masses and half-lives are rounded values from standard tables. Check them before graded use.
# Each nuclide follows its main decay branch only.
NUC = {
    # Light nuclides
    "H-1": (1.007825, None, None, None),
    "H-2": (2.014102, None, None, None),
    "H-3": (3.016049, 12.32 * Y, "β⁻", "He-3"),
    "He-3": (3.016029, None, None, None),
    "He-4": (4.002602, None, None, None),
    "Li-6": (6.015122, None, None, None),
    "Li-7": (7.016004, None, None, None),
    "Be-9": (9.012182, None, None, None),
    "Be-10": (10.013534, 1.387e6 * Y, "β⁻", "B-10"),
    "B-10": (10.012937, None, None, None),
    "B-11": (11.009305, None, None, None),
    "C-12": (12.000000, None, None, None),
    "C-14": (14.003242, 5730.0 * Y, "β⁻", "N-14"),
    "N-14": (14.003074, None, None, None),
    "N-15": (15.000109, None, None, None),
    "O-16": (15.994915, None, None, None),
    "O-18": (17.999160, None, None, None),
    "F-19": (18.998403, None, None, None),
    "Ne-20": (19.992440, None, None, None),
    "Ne-22": (21.991385, None, None, None),
    "Na-22": (21.994437, 2.602 * Y, "β⁺", "Ne-22"),
    "Na-23": (22.989770, None, None, None),
    "Mg-24": (23.985042, None, None, None),
    "Al-27": (26.981539, None, None, None),
    "Si-28": (27.976927, None, None, None),
    "P-31": (30.973762, None, None, None),
    "S-32": (31.972071, None, None, None),
    "Cl-35": (34.968853, None, None, None),
    "Ar-40": (39.962383, None, None, None),
    "K-40": (39.963999, 1.248e9 * Y, "β⁻", "Ca-40"),
    "Ca-40": (39.962591, None, None, None),
    # Iron to lead region, medical and reactor nuclides
    "Fe-56": (55.934937, None, None, None),
    "Co-60": (59.933817, 5.271 * Y, "β⁻", "Ni-60"),
    "Ni-60": (59.930786, None, None, None),
    "Ni-62": (61.928345, None, None, None),
    "Zn-64": (63.929142, None, None, None),
    "Rb-87": (86.909181, 4.97e10 * Y, "β⁻", "Sr-87"),
    "Sr-87": (86.908877, None, None, None),
    "Sr-90": (89.907738, 28.8 * Y, "β⁻", "Y-90"),
    "Y-90": (89.907152, 64.05 * HOUR, "β⁻", "Zr-90"),
    "Zr-90": (89.904704, None, None, None),
    "Mo-99": (98.907711, 65.94 * HOUR, "β⁻", "Tc-99"),
    "Tc-99": (98.906254, 2.111e5 * Y, "β⁻", "Ru-99"),
    "Ru-99": (98.905939, None, None, None),
    "I-131": (130.906124, 8.02 * DAY, "β⁻", "Xe-131"),
    "Xe-131": (130.905082, None, None, None),
    "Cs-137": (136.907089, 30.08 * Y, "β⁻", "Ba-137"),
    "Ba-137": (136.905827, None, None, None),
    # Fission products
    "Kr-92": (91.926156, 1.84, "β⁻", "Rb-92"),
    "Rb-92": (91.919729, 4.49, "β⁻", "Sr-92"),
    "Sr-92": (91.911038, 2.66 * HOUR, "β⁻", "Y-92"),
    "Y-92": (91.908949, 3.54 * HOUR, "β⁻", "Zr-92"),
    "Zr-92": (91.905040, None, None, None),
    "Ba-141": (140.914411, 18.3 * MIN, "β⁻", "La-141"),
    "La-141": (140.910949, 3.93 * HOUR, "β⁻", "Ce-141"),
    "Ce-141": (140.908276, 32.5 * DAY, "β⁻", "Pr-141"),
    "Pr-141": (140.907653, None, None, None),
    # Uranium-238 series
    "U-238": (238.050788, 4.468e9 * Y, "α", "Th-234"),
    "Th-234": (234.043601, 24.10 * DAY, "β⁻", "Pa-234m"),
    "Pa-234m": (234.043308, 70.2, "β⁻", "U-234"),
    "U-234": (234.040952, 2.455e5 * Y, "α", "Th-230"),
    "Th-230": (230.033134, 7.54e4 * Y, "α", "Ra-226"),
    "Ra-226": (226.025410, 1600.0 * Y, "α", "Rn-222"),
    "Rn-222": (222.017578, 3.8215 * DAY, "α", "Po-218"),
    "Po-218": (218.008973, 3.10 * MIN, "α", "Pb-214"),
    "Pb-214": (213.999805, 26.8 * MIN, "β⁻", "Bi-214"),
    "Bi-214": (213.998712, 19.9 * MIN, "β⁻", "Po-214"),
    "Po-214": (213.995201, 164e-6, "α", "Pb-210"),
    "Pb-210": (209.984188, 22.2 * Y, "β⁻", "Bi-210"),
    "Bi-210": (209.984120, 5.012 * DAY, "β⁻", "Po-210"),
    "Po-210": (209.982874, 138.4 * DAY, "α", "Pb-206"),
    "Pb-206": (205.974465, None, None, None),
    # Thorium-232 series
    "Th-232": (232.038054, 1.405e10 * Y, "α", "Ra-228"),
    "Ra-228": (228.031070, 5.75 * Y, "β⁻", "Ac-228"),
    "Ac-228": (228.031021, 6.15 * HOUR, "β⁻", "Th-228"),
    "Th-228": (228.028741, 1.9116 * Y, "α", "Ra-224"),
    "Ra-224": (224.020212, 3.66 * DAY, "α", "Rn-220"),
    "Rn-220": (220.011394, 55.6, "α", "Po-216"),
    "Po-216": (216.001915, 0.145, "α", "Pb-212"),
    "Pb-212": (211.991898, 10.64 * HOUR, "β⁻", "Bi-212"),
    "Bi-212": (211.991287, 60.55 * MIN, "β⁻", "Po-212"),
    "Po-212": (211.990688, 0.299e-6, "α", "Pb-208"),
    "Pb-208": (207.976650, None, None, None),
    # Uranium-235 series
    "U-235": (235.043929, 7.04e8 * Y, "α", "Th-231"),
    "Th-231": (231.036298, 25.52 * HOUR, "β⁻", "Pa-231"),
    "Pa-231": (231.035884, 3.276e4 * Y, "α", "Ac-227"),
    "Ac-227": (227.027752, 21.77 * Y, "β⁻", "Th-227"),
    "Th-227": (227.027704, 18.68 * DAY, "α", "Ra-223"),
    "Ra-223": (223.018502, 11.43 * DAY, "α", "Rn-219"),
    "Rn-219": (219.009480, 3.96, "α", "Po-215"),
    "Po-215": (215.006360, 1.781e-3, "α", "Pb-211"),
    "Pb-211": (210.988737, 36.1 * MIN, "β⁻", "Bi-211"),
    "Bi-211": (210.987269, 2.14 * MIN, "α", "Tl-207"),
    "Tl-207": (206.977419, 4.77 * MIN, "β⁻", "Pb-207"),
    "Pb-207": (206.975897, None, None, None),
}

# Derived lookup tables used throughout the page
MASS = {k: v[0] for k, v in NUC.items() if v[0] is not None}
DECAY = {k: dict(t=v[1], mode=v[2], next=v[3]) for k, v in NUC.items()}


def parse_nuc(name):
    """Return (Z, A) from a name such as 'Fe-56' or 'Pa-234m'."""
    m = re.match(r"([A-Za-z]+)-(\d+)", name)
    return ELEM_Z[m.group(1)], int(m.group(2))


def sort_key(name):
    return parse_nuc(name)


UNSTABLE = sorted([k for k, v in DECAY.items() if v["t"] is not None], key=sort_key)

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
def mass_of(name):
    return M_N if name == "n" else MASS[name]


def mode_label(name):
    """Stable nuclides are labelled 'stable'; others by their decay mode."""
    d = DECAY[name]
    return "stable" if d["t"] is None else d["mode"]


def daughter_ZA(Z, A, mode):
    """Daughter (Z, A) from the decay rule. α: A−4, Z−2. β⁻: Z+1. β⁺: Z−1."""
    if mode == "α":
        return Z - 2, A - 4
    if mode == "β⁻":
        return Z + 1, A
    if mode == "β⁺":
        return Z - 1, A
    return None


def exp_binding(Z, A, M):
    """Binding energy (MeV) from the atomic mass: B = [Z m_H + (A − Z) m_n − M] c²."""
    return (Z * M_H + (A - Z) * M_N - M) * U_MEV


def semf_terms(A, Z):
    """Semi-empirical mass formula, term by term (MeV)."""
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
    """Follow the decay path from the start nuclide for up to `steps` decays."""
    chain = [start]
    for _ in range(steps):
        d = DECAY.get(chain[-1])
        if d is None or d["t"] is None:
            break
        chain.append(d["next"])
    return chain


def expm_taylor(A):
    """Matrix exponential by scaling and squaring with a Taylor series."""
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
    """Atoms of each nuclide in the chain at each time (years), from the Bateman equations solved exactly."""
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


def draw_chart(ax, chain, window=None, modes_shown=None, title="Proton–neutron chart"):
    """Proton-neutron chart: Z (protons) against N (neutrons).

    window: (N_min, N_max, Z_min, Z_max) to zoom, or None for the whole table.
    modes_shown: list of mode labels to draw ('stable', 'α', 'β⁻', 'β⁺'), or None for all.
    chain: nuclides joined by decay arrows and ringed on the chart."""
    names = list(NUC)
    Z_all = np.array([parse_nuc(n)[0] for n in names])
    A_all = np.array([parse_nuc(n)[1] for n in names])
    N_all = A_all - Z_all
    modes_all = [mode_label(n) for n in names]

    keep = np.ones(len(names), dtype=bool)
    if window is not None:
        n0, n1, z0, z1 = window
        keep &= (N_all >= n0) & (N_all <= n1) & (Z_all >= z0) & (Z_all <= z1)
    if modes_shown is not None:
        keep &= np.array([m in modes_shown for m in modes_all])

    for i in np.where(keep)[0]:
        ax.scatter(N_all[i], Z_all[i], s=110, color=MODE_COL[modes_all[i]],
                   edgecolors=p["border"], linewidths=0.6, zorder=3)
        if window is not None:
            ax.annotate(names[i], (N_all[i], Z_all[i]), textcoords="offset points",
                        xytext=(6, 5), fontsize=8.5)

    for m in MAGIC:
        ax.axvline(m, color=p["dim"], lw=0.7, ls="--", alpha=0.5, zorder=1)
        ax.axhline(m, color=p["dim"], lw=0.7, ls="--", alpha=0.5, zorder=1)
    ax.plot([0, 130], [0, 130], color=p["dim"], lw=1.0, ls=":", label="N = Z", zorder=1)

    Av = np.arange(4, 260)
    Zv = Av / (1.98 + 0.0155 * Av ** (2 / 3))
    ax.plot(Av - Zv, Zv, color=C_HI, lw=1.3, ls="-.", alpha=0.7, label="Approx. valley", zorder=2)

    if chain:
        Zc_ = [parse_nuc(n)[0] for n in chain]
        Nc_ = [parse_nuc(n)[1] - parse_nuc(n)[0] for n in chain]
        for x, y, nm in zip(Nc_, Zc_, chain):
            ax.scatter(x, y, s=260, facecolors="none", edgecolors=C_HI, linewidths=2.2, zorder=4)
            ax.annotate(nm, (x, y), textcoords="offset points", xytext=(9, -12), fontsize=8.5,
                        color=C_HI, fontweight="bold")
        for i in range(len(chain) - 1):
            ax.annotate("", xy=(Nc_[i + 1], Zc_[i + 1]), xytext=(Nc_[i], Zc_[i]),
                        arrowprops=dict(arrowstyle="-|>", color=C_HI, lw=1.6), zorder=5)
            mode = DECAY[chain[i]]["mode"]
            if mode:
                ax.text(0.5 * (Nc_[i] + Nc_[i + 1]) + 0.3, 0.5 * (Zc_[i] + Zc_[i + 1]), mode,
                        color=C_HI, fontsize=9, fontweight="bold", zorder=5)

    for lbl, col in [("stable", C_G), ("α", C_A), ("β⁻", C_B), ("β⁺", C_POS)]:
        ax.scatter([], [], s=70, color=col, label=lbl)
    if chain:
        ax.scatter([], [], s=200, facecolors="none", edgecolors=C_HI, linewidths=2.0, label="chosen chain")

    if window is not None:
        ax.set_xlim(window[0], window[1])
        ax.set_ylim(window[2], window[3])
    else:
        ax.set_xlim(-2, max(N_all) + 6)
        ax.set_ylim(-2, max(Z_all) + 6)
    style_ax(ax, "Neutron number N", "Proton number Z", title)
    ax.grid(False)
    style_legend(ax, loc="upper left", fontsize=8)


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
    "ytick.color": p["muted"], "text.parse_math": False,
})

with top_l:
    page_header(
        "Nuclear Physics",
        "The nucleus, alpha, beta and gamma radiation, decay chains you choose, the proton–neutron chart, "
        "binding energy, and fission and fusion.",
        topic="Nuclear",
        difficulty="Intermediate",
    )
st.caption("Units: masses in u (atomic) · energies in MeV · radii in fm · activity in Bq · "
           "sample mass in g · time in the most natural unit.")

# ----------------------------------------------------------------
# INPUTS
# ----------------------------------------------------------------
NUC_SORTED = sorted(NUC, key=sort_key)

with section("Nucleus", "Input",
             "Choose a nucleus. It sets the picture, its place on the chart, and the binding energy in the "
             "Nucleus and Binding tabs.", expanded=True):
    nuc_name = st.selectbox("Nucleus", NUC_SORTED, index=NUC_SORTED.index("Fe-56"), key="n_nuc")
    Zc, Ac = parse_nuc(nuc_name)
    Nc = Ac - Zc
    st.caption(f"{nuc_name}: Z = {Zc} protons, N = {Nc} neutrons, A = {Ac} nucleons.")

with section("Decay chain", "Input",
             "Choose any radionuclide as the start. The page follows its decay path, with each daughter decaying "
             "in turn, for as many decays as you select. The chain stops at a stable nuclide.", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        start = st.selectbox("Starting radionuclide", UNSTABLE, index=UNSTABLE.index("U-238"), key="d_start")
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
tab_nuc, tab_rad, tab_decay, tab_pn, tab_bind, tab_fuse, tab_checks, tab_eq = st.tabs([
    "🔴 Nucleus",
    "🟠 Radiation",
    "🟢 Decay chains",
    "🟤 Proton–neutron chart",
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
                win = (max(0, Nc - 7), Nc + 7, max(0, Zc - 7), Zc + 7)
                draw_chart(ax, [nuc_name], window=win, title=f"{nuc_name} on the chart (zoomed)")
                fig.tight_layout()
                show(fig)

        density = Ac / (4.0 / 3.0 * np.pi * R_fm ** 3)
        st.markdown(results_table(["Quantity", "Value"], [
            ("Mass number A (nucleons)", [str(Ac)], False),
            ("Radius R = 1.2 A^(1/3) (fm)", [f"{R_fm:.3f}"], True),
            ("Nucleon density A / (4/3 π R³) (nucleons/fm³)", [f"{density:.4f}"], True),
            ("Radius ratio R(2A)/R(A)", [f"{R_0 * (2 * Ac) ** (1 / 3) / R_fm:.4f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("The density is about 0.14 nucleons per fm³ for every nucleus. Doubling A multiplies the radius "
                   "by 2^(1/3) ≈ 1.26, not 2, which is why the nucleus is close to incompressible.")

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
                 "A charged particle moves on a circle of radius r = p/(qB), with pc = √(E_k² + 2E_k mc²). "
                 "Heavier and more highly charged particles bend less.", expanded=False):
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
    with section("0. What is a half-life?", "Supporting",
                 "A half-life is the time for half of the atoms in a sample to decay. It is the same for any amount of "
                 "the nuclide, so a sample with 1000 atoms and one with a billion lose half in the same time.",
                 expanded=True):
        n_steps = np.arange(0, 5)
        boxes = [2 ** 6 // (2 ** k) for k in n_steps]        # 64, 32, 16, 8, 4 atoms
        fig, ax = plt.subplots(figsize=(10, 2.8), dpi=120)
        for i, b in enumerate(boxes):
            ax.text(i, 0.55, f"{b}", ha="center", va="center", fontsize=16, fontweight="bold", color=C_A)
            ax.text(i, 0.1, f"after {i} half-li{'fe' if i == 1 else 'ves'}" if i else "start",
                    ha="center", va="center", fontsize=10, color=p["muted"])
        ax.annotate("", xy=(4.4, 0.55), xytext=(-0.4, 0.55), arrowprops=dict(arrowstyle="-|>", color=C_NEU, lw=1.2))
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(0, 1)
        ax.axis("off")
        fig.tight_layout()
        with st.container(border=True):
            show(fig)
        st.caption("Each step, half of the atoms left decay, so the count halves: 64 → 32 → 16 → 8 → 4. "
                   "The number of half-lives passed is the exponent, and the fraction left is (1/2)ⁿ.")

    with section("4. Radioactive decay of the chain you chose", "Essential",
                 "N(t) = N₀ e^(−λt) for one nuclide. Along a chain each daughter is fed by its parent and loses atoms "
                 "by its own decay. The plot shows the fraction of the original atoms in each nuclide.", expanded=True):
        t_grid = np.logspace(-10, span, 600)
        Nall = chain_N(chain, N0, t_grid) / N0
        Nv = chain_N(chain, N0, np.array([t_view]))[:, 0]

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.0), dpi=120)
            colours = [C_A, C_B, C_G, C_POS, C_HI, C_NEU, "#56B4E9", "#CC79A7", "#009E73", "#D55E00",
                       "#0072B2", "#E69F00", "#7C3AED"]
            for i, nm in enumerate(chain):
                ax.semilogx(t_grid, Nall[i], lw=2.2, color=colours[i % len(colours)],
                            label=f"{nm} ({mode_label(nm)})")
            ax.axvline(t_view, color=p["text"], ls=":", lw=1.4, label=f"View time {fmt_t(t_view * YEAR)}")
            ax.set_ylim(0, 1.05)
            style_ax(ax, "Time t (years, log scale)", "Fraction of original atoms N/N₀", f"Decay chain from {start}")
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

    with section("5. Chain on the proton–neutron chart (zoomed)", "Important",
                 "Each nuclide in the chain is ringed on the chart. Alpha decay moves two steps down and left, beta "
                 "minus one step up and left, and beta plus one step down and right.", expanded=False):
        Nch = [parse_nuc(n)[1] - parse_nuc(n)[0] for n in chain]
        Zch = [parse_nuc(n)[0] for n in chain]
        win = (max(0, min(Nch) - 5), max(Nch) + 5, max(0, min(Zch) - 5), max(Zch) + 5)
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 5.4), dpi=120)
            draw_chart(ax, chain, window=win, title=f"Decay chain from {start} (zoomed)")
            fig.tight_layout()
            show(fig)
        st.caption("Green points are stable, and the chart shows the other nuclides in the same region for context.")

    with section("6. Activity of a sample", "Essential",
                 "Activity is the number of decays per second, A = λN = ln2·N/T½. Its common units are the becquerel "
                 "(1 Bq = 1 decay per second) and the curie (1 Ci = 3.7 × 10¹⁰ Bq).", expanded=False):
        act_nuc = st.selectbox("Nuclide for the activity", UNSTABLE, index=UNSTABLE.index(start), key="act_nuc")
        act_m = synced_input("Sample mass for the activity (g)", "act_m", 0.001, 1000.0, 1.0, 0.001, "%.3f", HELP_M)
        Z_a, A_a = parse_nuc(act_nuc)
        t_a = DECAY[act_nuc]["t"]
        N_a = act_m / A_a * NA
        A_bq = LN2 / t_a * N_a
        st.markdown(results_table(["Quantity", "Value"], [
            ("Nuclide and half-life", [f"{act_nuc}, T½ = {fmt_t(t_a)}"], False),
            ("Number of atoms N = m N_A / A", [f"{N_a:.4e}"], False),
            ("Activity A = ln2·N / T½ (Bq)", [f"{A_bq:.4e}"], True),
            ("Activity in curies (Ci)", [f"{A_bq / CI_BQ:.4e}"], True),
        ]), unsafe_allow_html=True)
        st.caption("Activity falls by half in each half-life, just like the number of atoms. A 1 g sample of radium-226 "
                   "has an activity close to 1 curie, which is why the curie was originally defined from radium.")

    with section("7. Half-life practice: predict, then check", "Supporting",
                 "Guess how many half-lives it takes for a sample to fall below 10 % of its atoms. Then press the button "
                 "to see the answer.", expanded=False):
        guess = st.number_input("Your guess: half-lives until below 10 %", min_value=0.0, max_value=20.0,
                                value=3.0, step=0.5, key="hl_guess")
        if st.button("Reveal the answer", key="hl_reveal"):
            n_exact = np.log2(10.0)
            st.success(f"The fraction left is (1/2)ⁿ. Below 10 % means (1/2)ⁿ < 0.1, so n > log₂(10) = {n_exact:.3f} "
                       f"half-lives. Your guess was {guess:g}.")
            if abs(guess - n_exact) <= 0.5:
                st.info("Close: you were within half a half-life.")
            else:
                st.info("Try again with a value near 3.3, and remember each half-life halves the sample.")
        else:
            st.caption("Press the button after you have made your guess.")

    with section("8. Radiocarbon dating (C-14)", "Supporting",
                 "Living things keep a steady amount of carbon-14. After death it decays with a half-life of 5730 years, "
                 "so the fraction left tells you how old the sample is: t = T½ · log₂(N₀/N).", expanded=False):
        T_C14 = DECAY["C-14"]["t"] / YEAR
        frac_left = st.slider("Fraction of carbon-14 left in the sample (%)", 1, 100, 50, 1,
                              key="c14_frac", help="100 % = a living sample. 50 % = one half-life, about 5730 years.") / 100.0
        age_y = T_C14 * np.log2(1.0 / frac_left)

        c14_t = np.linspace(0.0, 4.0 * T_C14, 400)
        c14_frac = 0.5 ** (c14_t / T_C14)

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
            ax.plot(c14_t, 100 * c14_frac, color=C_A, lw=2.6, label="Carbon-14 remaining")
            ax.plot([age_y], [100 * frac_left], "o", color=C_POS, ms=10, zorder=5,
                    label=f"This sample: {age_y:,.0f} years old")
            ax.axvline(age_y, color=C_POS, ls=":", lw=1.4)
            ax.axhline(100 * frac_left, color=C_POS, ls=":", lw=1.4)
            ax.axvline(T_C14, color=C_G, ls="--", lw=1.2, label="One half-life (5730 y)")
            ax.set_ylim(0, 105)
            style_ax(ax, "Age of the sample t (years)", "Carbon-14 remaining (%)",
                     "Carbon-14 decay and the age of a sample")
            style_legend(ax, loc="upper right", fontsize=9)
            fig.tight_layout()
            show(fig)

        st.markdown(results_table(["Quantity", "Value"], [
            ("Fraction of carbon-14 left", [f"{frac_left * 100:.1f} %"], False),
            ("Estimated age t = T½ · log₂(N₀/N) (years)", [f"{age_y:,.0f}"], True),
            ("Number of half-lives passed", [f"{np.log2(1.0 / frac_left):.3f}"], False),
        ]), unsafe_allow_html=True)
        st.caption("This assumes the sample started with the same carbon-14 fraction as living matter and has been "
                   "closed to exchange since. Real dating corrects for changes in atmospheric carbon-14.")

# ---------------------------- Proton-neutron tab --------------------
with tab_pn:
    with section("9. Proton–neutron chart of the nuclides", "Essential",
                 "Every nuclide in the table is a point at (N, Z): N neutrons on the horizontal axis and Z protons on "
                 "the vertical. Stable nuclides lie close to the valley, and unstable ones sit off it, decaying toward it. "
                 "The chosen chain is ringed. Use the filter to show only some decay modes.", expanded=True):
        modes_pick = st.multiselect("Show nuclides", ["stable", "α", "β⁻", "β⁺"],
                                    default=["stable", "α", "β⁻", "β⁺"], key="pn_modes")
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 8.0), dpi=120)
            draw_chart(ax, chain, modes_shown=modes_pick, title="Proton–neutron chart of the nuclides")
            fig.tight_layout()
            show(fig)
        st.caption(f"{len(NUC)} nuclides are stored. Dashed lines mark the magic numbers 2, 8, 20, 28, 50, 82 and 126. "
                   "The dotted line is N = Z, and the dash-dot curve is an approximate valley of stability.")

    with section("10. Browse all stored nuclides", "Supporting",
                 "A table of every nuclide with its neutron number, half-life, decay mode, daughter and atomic mass.",
                 expanded=False):
        rows_df = []
        for nm in NUC_SORTED:
            z, a = parse_nuc(nm)
            d = DECAY[nm]
            rows_df.append({
                "Nuclide": nm, "Z (protons)": z, "N (neutrons)": a - z, "A": a,
                "Half-life": fmt_t(d["t"]), "Decay": d["mode"] or "—", "Daughter": d["next"] or "—",
                "Atomic mass (u)": f"{MASS[nm]:.6f}" if nm in MASS else "—",
            })
        st.dataframe(pd.DataFrame(rows_df), hide_index=True, width="stretch")

# ---------------------------- Binding tab ---------------------------
with tab_bind:
    with section("11. Binding energy and the semi-empirical mass formula", "Essential",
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
            terms = semf_terms(int(b_A), int(b_Z))
            B_semf = terms["total"]
            st.markdown(results_table(["SEMF term", "Energy (MeV)", "Sign and meaning"], [
                ("Volume a_V A", [f"{terms['volume']:.2f}", "+, binding of each nucleon"], False),
                ("Surface −a_S A^(2/3)", [f"{terms['surface']:.2f}", "−, surface nucleons are less bound"], False),
                ("Coulomb −a_C Z(Z−1)/A^(1/3)", [f"{terms['coulomb']:.2f}", "−, proton repulsion"], False),
                ("Asymmetry −a_A (A−2Z)²/A", [f"{terms['asymmetry']:.2f}", "−, N ≠ Z costs energy"], False),
                ("Pairing δ", [f"{terms['pairing']:+.2f}", "+ even–even, − odd–odd, 0 odd A"], False),
                ("Total B (SEMF) (MeV)", [f"{B_semf:.2f}", f"B/A = {B_semf / b_A:.3f} MeV per nucleon"], True),
            ]), unsafe_allow_html=True)

            match = next((nm for nm in MASS if parse_nuc(nm) == (int(b_Z), int(b_A))), None)
            if match:
                M_m = MASS[match]
                B_exp = exp_binding(int(b_Z), int(b_A), M_m)
                st.markdown(results_table(["Measured (atomic mass)", "Value"], [
                    (f"Nucleus {match}: atomic mass (u)", [f"{M_m:.6f}"], False),
                    ("Binding energy from the mass defect (MeV)", [f"{B_exp:.3f}"], True),
                    ("Binding energy per nucleon (MeV)", [f"{B_exp / b_A:.4f}"], True),
                    ("SEMF deviation from measured (%)", [f"{100 * (B_semf - B_exp) / B_exp:+.2f}"], False),
                ]), unsafe_allow_html=True)
                st.caption("Mass defect: Δm = Z·m_H + N·m_n − M. Then B = Δm·c², with 1 u·c² = 931.494 MeV.")
            else:
                st.info("No atomic mass is stored for this (A, Z), so only the SEMF value is shown. Stored masses are in "
                        "the browse table in the Proton–neutron tab.")

    with section("12. Binding energy per nucleon against mass number", "Important",
                 "Binding energy per nucleon rises steeply for light nuclei, peaks near iron (A ≈ 56), and falls slowly "
                 "for heavy ones. Energy is released when light nuclei fuse and when heavy nuclei split.", expanded=False):
        A_grid = np.arange(4, 251)
        Bpa = np.array([semf_terms(int(a), int(round(a / (1.98 + 0.0155 * a ** (2 / 3)))))["total"] / a
                        for a in A_grid])
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.8), dpi=120)
            ax.plot(A_grid, Bpa, color=C_A, lw=2.6, label="SEMF along the valley of stability")
            for nm_p, M_p in MASS.items():
                Zp, Ap = parse_nuc(nm_p)
                if Ap >= 4:
                    ax.scatter([Ap], [exp_binding(Zp, Ap, M_p) / Ap], s=60, color=C_G, zorder=4)
            ax.scatter([], [], s=60, color=C_G, label="Measured (stored masses)")
            ax.axvline(56, color=C_HI, ls=":", lw=1.4, label="Iron-56 region")
            style_ax(ax, "Mass number A", "Binding energy per nucleon B/A (MeV)", "Binding energy per nucleon")
            style_legend(ax, loc="lower right", fontsize=9)
            fig.tight_layout()
            show(fig)
        st.caption("The curve is the SEMF on the valley of stability, with measured masses as green points. The SEMF is "
                   "less accurate for very light nuclei, where shell effects dominate.")

# ---------------------------- Fission & fusion tab ------------------
with tab_fuse:
    with section("13. Energy released in fission and fusion", "Essential",
                 "The energy released by a reaction is Q = (sum of reactant masses − sum of product masses) c². Compared "
                 "per kilogram of fuel, nuclear reactions release millions of times more energy than chemical burning.",
                 expanded=True):
        rows_f = []
        Q_vals = {}
        E_per_kg = {}
        for rname, rx in REACTIONS.items():
            m_in = sum(n * mass_of(nm) for nm, n in rx["reac"])
            m_out = sum(n * mass_of(nm) for nm, n in rx["prod"])
            Q = (m_in - m_out) * U_MEV
            reactions_per_kg = 1000.0 / rx["grams_per_reaction"] * NA
            E_kg = reactions_per_kg * Q * QE
            Q_vals[rname] = Q
            E_per_kg[rname] = E_kg
            rows_f.append((rname, [f"{Q:.3f}", f"{E_kg:.3e}", f"{E_kg / COAL_J_PER_KG:.3e}"], rx["kind"] == "fusion"))
        st.markdown(results_table(
            ["Reaction", "Q (MeV)", "Energy per kg of fuel (J)", "Ratio to coal (≈ 3 × 10⁷ J/kg)"], rows_f),
            unsafe_allow_html=True)

        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(10, 4.6), dpi=120)
            keys = list(REACTIONS)
            ax.bar(["Fusion D–T", "Fission U-235", "Coal (approx.)"],
                   [E_per_kg[keys[0]], E_per_kg[keys[1]], COAL_J_PER_KG], color=[C_G, C_A, C_B], alpha=0.85)
            ax.set_yscale("log")
            style_ax(ax, "", "Energy per kilogram (J, log scale)", "Energy per kilogram of fuel")
            ax.grid(True, axis="y", linestyle="--", linewidth=0.6, color=p["grid"])
            fig.tight_layout()
            show(fig)
        st.caption("D–T fusion releases about 17.6 MeV per reaction, and U-235 fission about 173 MeV in total. Both come "
                   "from the rise of binding energy per nucleon toward iron (section 12).")

    with section("14. Why fission and fusion release energy", "Important",
                 "Heavy nuclei split into medium-sized fragments that are more tightly bound per nucleon. Light nuclei fuse "
                 "into a more tightly bound nucleus.", expanded=False):
        st.markdown(
            "- **Fission:** U-235 (B/A ≈ 7.6 MeV) → two fragments (B/A ≈ 8.5 MeV), so about 0.9 MeV per nucleon is released.\n"
            "- **Fusion:** D (B/A ≈ 1.1 MeV) and T (B/A ≈ 2.8 MeV) → He-4 (B/A ≈ 7.1 MeV), a large rise per nucleon.\n"
            "- **Limit:** the rise stops at iron, so fusing iron, or splitting nuclei lighter than iron, absorbs energy."
        )

# ---------------------------- Checks tab ----------------------------
with tab_checks:
    with section("15. Conservation and accuracy checks", "Core",
                 "Independent checks of the decay law, the chain's conservation laws and decay rules, the data table, the "
                 "SEMF against measured binding energies, the reaction Q values, and the radius scaling.", expanded=True):
        rows_chk = []

        t_half_start = DECAY[start]["t"] / YEAR
        frac_half = chain_N(chain, N0, np.array([t_half_start]))[0, 0] / N0
        rows_chk.append(("Decay law: N(T½)/N₀ of the starting nuclide equals 1/2",
                         ["0.5", f"{frac_half:.9f}", check_mark(abs(frac_half - 0.5) < 1e-9)], True))

        if DECAY[chain[-1]]["t"] is None:
            tot = chain_N(chain, N0, t_grid).sum(axis=0) / N0
            err_cons = float(np.max(np.abs(tot - 1.0)))
            rows_chk.append(("Atoms conserved along the chain: sum of N_i / N₀ = 1 (max error)",
                             ["0", f"{err_cons:.2e}", check_mark(err_cons < 1e-9)], False))
        else:
            rows_chk.append(("Atoms conserved along the chain", ["—", "n/a (chain stops at an unstable nuclide)",
                                                                check_mark(True)], False))

        ok_steps = True
        for i in range(len(chain) - 1):
            mode = DECAY[chain[i]]["mode"]
            Zp, Ap = parse_nuc(chain[i])
            if daughter_ZA(Zp, Ap, mode) != parse_nuc(chain[i + 1]):
                ok_steps = False
        rows_chk.append(("Each step obeys the decay rule (α: A−4, Z−2; β⁻: Z+1; β⁺: Z−1)",
                         ["all steps", "all steps" if ok_steps else "mismatch", check_mark(ok_steps)], False))

        all_daughters_ok = all(DECAY[n]["next"] is None or DECAY[n]["next"] in NUC for n in NUC)
        rows_chk.append(("Every stored daughter is itself a stored nuclide",
                         ["all", "all" if all_daughters_ok else "missing", check_mark(all_daughters_ok)], False))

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

        for key_zA, label in [((26, 56), "Fe-56"), ((82, 208), "Pb-208")]:
            nm_k = next(nm for nm in MASS if parse_nuc(nm) == key_zA)
            M_k = MASS[nm_k]
            B_s = semf_terms(key_zA[1], key_zA[0])["total"]
            B_e = exp_binding(key_zA[0], key_zA[1], M_k)
            rel = abs(B_s - B_e) / B_e
            rows_chk.append((f"SEMF against measured binding energy, {label} (relative error < 2 %)",
                             [f"{B_e:.2f} MeV", f"{B_s:.2f} MeV", check_mark(rel < 0.02)], False))

        Q_f = Q_vals[list(REACTIONS)[0]]
        Q_s = Q_vals[list(REACTIONS)[1]]
        rows_chk.append(("Fusion D + T: Q is about 17.6 MeV",
                         ["17.59", f"{Q_f:.3f}", check_mark(17.5 < Q_f < 17.7)], False))
        rows_chk.append(("Fission U-235 + n: Q lies between 165 and 180 MeV",
                         ["≈ 173", f"{Q_s:.2f}", check_mark(165 < Q_s < 180)], False))

        r1 = R_0 * 56 ** (1 / 3)
        r2 = R_0 * 448 ** (1 / 3)
        rows_chk.append(("Radius scaling: R(8A)/R(A) = 2 for A = 56",
                         ["2.000000", f"{r2 / r1:.6f}", check_mark(abs(r2 / r1 - 2.0) < 1e-12)], False))

        st.markdown(results_table(["Check", "Expected", "Measured", "Verdict"], rows_chk), unsafe_allow_html=True)
        st.caption("The decay checks use the exact matrix solution of the chain. The SEMF check uses the coefficients in "
                   "the code, so light nuclei can differ by much more than 2 %.")

# ---------------------------- Equations tab -------------------------
with tab_eq:
    with section("Full equation list", "Optional", "Every equation used on this page, each shown once.", expanded=False):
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
        st.markdown("**9. Decay rules (mass and charge)**")
        st.latex(r"\alpha: (A, Z) \to (A-4, Z-2), \qquad \beta^-: (A, Z) \to (A, Z+1), \qquad \beta^+: (A, Z) \to (A, Z-1)")
        st.markdown("**10. Activity and curie**")
        st.latex(r"A = \lambda N = \frac{\ln 2}{T_{1/2}}N, \qquad 1\ \text{Ci} = 3.7\times10^{10}\ \text{Bq}")
        st.markdown("**11. Radiocarbon age**")
        st.latex(r"N = N_0\left(\tfrac{1}{2}\right)^{t/T_{1/2}}, \qquad t = T_{1/2}\,\log_2\frac{N_0}{N}")
        st.markdown("**12. Q value of a reaction and energy per kilogram**")
        st.latex(r"Q = \left(\sum m_{\text{reactants}} - \sum m_{\text{products}}\right)c^2, \qquad E_{\text{per kg}} = \frac{1000}{M_{\text{reaction}}}\,N_A\,Q")
        st.markdown("**13. Symbols and units**")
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
