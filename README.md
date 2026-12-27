# 〰️ PhysSim — Interactive Physics Simulations Lab

**Live App:** [physim3.streamlit.app](https://physim3.streamlit.app/)

An interactive, multi-page physics simulation workbench built with Python and Streamlit. Adjust physical parameters in real time, inspect dark- and light-mode plots, explore step-by-step equations, and verify numerical checks across 9 core physics modules.

---

## Simulations

| Module | Topic | Level | Highlights |
| :--- | :--- | :--- | :--- |
| **[Van der Waals Real Gas](https://physim3.streamlit.app/van_der_Waals_gas)** | Gases | Advanced | 8 gas presets, 22 interactive analyses, Maxwell equal-area constructions, $P$–$T$ phase diagrams, Carnot & Otto cycles, virial expansions, and Maxwell–Boltzmann speeds |
| **[Waves: String and Sound](https://physim3.streamlit.app/waves)** | Waves | Intermediate | 4 boundary conditions, 11 presets, standing modes, reflection & impedance, dispersion, beats, Doppler & Mach cones, and coupled gas mixtures |
| **[Nuclear Physics](https://physim3.streamlit.app/nuclear_physics)** | Nuclear | Intermediate | Exact Bateman decay chains, valley-of-stability proton–neutron chart, semi-empirical mass formula (SEMF) binding energy, fission & fusion energetics |
| **[Fourier Series](https://physim3.streamlit.app/fourier)** | Signals | Intermediate | Harmonic decomposition of periodic waveforms, convergence animation, and amplitude/phase spectra |
| **[Double-Slit Interference & Diffraction](https://physim3.streamlit.app/double_slit)** | Optics | Intermediate | Exact N-slit Fraunhofer interference with single-slit diffraction envelope, virtual RGB observation screen, ray-path geometry, phasor addition, missing-order detection, and wide-angle comparison |
| **[Collisions: 1D & 2D](https://physim3.streamlit.app/collisions)** | Mechanics | Intermediate | Multi-particle collisions (up to 6 bodies) with momentum, kinetic energy tracking, CSV export, and centre-of-mass frame views |
| **[Projectile Lab](https://physim3.streamlit.app/projectile)** | Mechanics | Beginner | Bouncing trajectories comparing ideal gravity, wind, and linear/quadratic air drag |
| **[Simple Pendulum](https://physim3.streamlit.app/pendulum)** | Mechanics | Beginner | Large-angle nonlinear oscillations, viscous damping, four-moment snapshots, and kinetic/potential energy exchange |
| **[Heat Through a Wall](https://physim3.streamlit.app/heat_through_wall)** | Heat | Beginner | Steady-state 1D heat conduction, thermal resistance networks, finite-difference verification, and spatial temperature profiles |

---

## Key Features

* **Structured Layout:** Every simulation organizes controls and outputs into `Input`, `Essential`, `Important`, `Supporting`, and `Optional` tiers.
* **Built-in Verification:** Dedicated equation tabs and runtime consistency checks verify conservation laws, analytical limits, and numerical accuracy.
* **Theme Support:** Full dark-mode and light-mode palettes across all custom plots and UI components.

---

## Running Locally

```bash
git clone [https://github.com/vhashwin1212/projectile-sim.git](https://github.com/vhashwin1212/projectile-sim.git)
cd projectile-sim
pip install -r requirements.txt
streamlit run Home.py
