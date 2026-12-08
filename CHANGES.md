# Changes — 4 Dec 2025 (on top of latest main `0e27f8c`)

Pulled the latest repo (`main`, HEAD `0e27f8c` "Add complex coefficients calculation
and update styles"), verified every page, and fixed the defects found. The pendulum
UI refactor you did with Claude is already in good shape — it now uses the same
section-card template as the Fourier and Van der Waals pages, and it passes all
tests as-is. This round only fixes what was still broken:

## 1. Home.py — dead card link (crash on click)
`"file": "pages/heat_wall.py"` → `"pages/heat_through_wall.py"`.
Clicking "Open Heat through a wall →" raised `FileNotFoundException` because the
old filename no longer exists.

## 2. Home.py — Van der Waals page was unreachable from the cards
`pages/van_der_Waals_gas.py` (1661 lines, fully working) had no card on the home
page, so it was only reachable via the small sidebar entry. Added a
"Van der Waals gas" card (icon 🧪, teal accent) and fixed the quick-fact stat
"5 simulation pages" → "6".

## 3. collisions.py — "↩ Reset" button crashed the page
Clicking **↩ Reset** raised
`StreamlitWidgetAlreadyInstantiatedError: st.session_state['col_n'] cannot be
modified after the widget with that key is instantiated` — the inline handler
wrote to the widget-backed keys `col_n`, `col_e`, `col_t_end`, `col_use_walls`
*after* those widgets were created in the same run.
Fix: moved the reset logic into a `reset_state()` function wired as
`on_click=reset_state` on the button. Click callbacks run before widgets are
instantiated, so the writes are legal — the same pattern the page already uses
for its preset selector.

## 4. Deprecated `use_container_width=True` removed (7 places)
Streamlit removes this option after 2025-12-31; version 1.68 already warns.
Replaced with `width="stretch"`:
- `Home.py` — card "Open …" buttons
- `pages/pendulum.py` — `show()` helper + "Apply plot settings" submit button
- `pages/fourier.py` — same two places
- `pages/collisions.py` — "🎲 Randomize" and "↩ Reset" buttons

## 5. Home.py — featured spotlight for the Van der Waals simulation
The deepest simulation on the site (29 sections vs 11 on the other pages) was
buried as the last equal card in the grid. It now has a full-width
"★ FEATURED SIMULATION" banner between the quick facts and the card grid:
teal-to-blue gradient matching its page accent, a short hook, six highlight
bullets (Maxwell construction, phase diagram, critical point, piston and
particle box, Joule–Thomson, Carnot/Otto cycles, 8 preset gases,
Redlich–Kwong / Peng–Robinson / measured-data comparison), and a centred
"Open Van der Waals gas →" button. Its duplicate small card was removed from
the grid, so the page stays 5 regular cards + 1 featured banner.

## 6. collisions.py — UI moved to the shared section-card template
The page shell was rebuilt in the same style as the pendulum, Fourier and
Van der Waals pages, with **zero changes to the physics**: `simulate()`,
`draw_scene()`, `make_geometry()`, presets, callbacks and the CSV export are
untouched. What changed:
- Same `PAGE_CSS` section-card styles, `LEVELS` badges, `section()`,
  `show()` and `off_msg()` helpers, and the same matplotlib `rcParams`
  font sizes as the other template pages.
- Page header now has the units line and the "How to use this page"
  colour-legend paragraph, as on pendulum.
- Inputs regrouped into Input sections: **Setup** (mode, ball count,
  preset, Randomize/Reset), **Ball inputs and collision settings**
  (the Simulate form, unchanged behaviour), and a new **Plot settings**
  form with four checkboxes (scene diagrams, results table, collision
  log, motion graphs) and an "Apply plot settings" button.
- Results regrouped into **Result status** (the four metrics) plus
  numbered analysis sections: **1. Start, inspect and end diagrams**,
  **2. Results table**, **3. Collision log and download**,
  **4. Motion graphs**, and a closing **Full equation list** — each a
  header card with a brief and its own expander, collapsible by default.
- Guard rails: toggling a plot off shows the standard "'…' is turned off
  in Plot settings" info; the motion-graphs section reads the inspect
  time from session state so it works even when the diagrams section is
  off.

## Verification

Headless `streamlit.testing.v1.AppTest` — 18 scenarios, all pass:
Home (default + all 6 card clicks) · projectile (default + Simulate) ·
collisions (default, 1D+COM, 2D+walls+COM+Randomize, Reset) ·
pendulum (default, extreme: 90°/b=1/L=0.1/t=5, slider-driven g=3, plot
settings toggled off + Apply) · fourier · heat (default + Simulate) ·
van der Waals (default + Apply plot settings).

Real-browser (Playwright + Chromium) check: Home, pendulum and collisions
render with **0** `[data-testid='stException']`; all 6 cards present;
opening a pendulum section and clicking **↩ Reset** on collisions both run
without exceptions.

## Files changed
- `Home.py`
- `pages/collisions.py`
- `pages/pendulum.py`
- `pages/fourier.py`

---

# Round 2 — same day: one UI everywhere, checks on every page, CI

## 7. Shared UI kit — `lib/ui.py` (all six pages now share one template)
The section-card CSS, `LEVELS` badges and the helper functions (`section`,
`results_table`, `style_ax`, `show`, `off_msg`, `fmt`, `synced_input`, `trap`,
`check_mark`) were copy-pasted in every page, with small drift between copies
(van der Waals still had the *old* section style with the brief inside the
expander). They now all live in **`lib/ui.py`**, and every page does
`from lib.ui import …` after a small `sys.path` bootstrap (so it also works
when Streamlit is launched from another directory). Pages keep only their own
physics, plot-drawing functions and page-specific colours.

This unified the **van der Waals** page to the modern section-card look
(29 header cards with coloured badges and briefs — verified in the browser),
and the **projectile** / **heat** pages below.

## 8. projectile.py — migrated to the section-card template
- Inputs are now **Launch conditions**, **Drag and wind** and **Plot settings**
  input sections. All six numeric inputs use `synced_input` (number box +
  slider that always agree), replacing the old one-shot form. Results update
  as you type (still cached, so no accidental recomputation).
- Results are **Result status**, **Summary cards** (the big-card layout kept),
  then numbered analysis sections: **1. Results table**, **2. Trajectories
  with wind**, **3. Trajectories without wind**, **4. Conservation and
  accuracy checks**, **5. Best launch angle (opt-in scan)**, plus Model
  assumptions and Full equation list as Optional sections.
- Toggling a plot off shows the standard "'…' is turned off in Plot settings"
  info; the angle scan stays opt-in.
- `quad_arc()` now also returns the time and velocity arrays of the trajectory
  (needed by the checks; the plotting call sites were updated).

## 9. heat_through_wall.py — migrated to the section-card template
Same treatment: **Wall** and **Face temperatures** input sections with
`synced_input` (material preset kept), a **Plot settings** form, then
**Result status**, **Summary**, and numbered sections: **1. Wall diagram**,
**2. Temperature profile**, **3. Results table**,
**4. Energy balance and numerical checks**, **Full equation list**.

## 10. collisions.py — settings use synced inputs + a real bookkeeping fix
- The restitution, end time and wall settings moved out of the Simulate form
  into their own **Collision settings** input section, all via `synced_input`
  (session keys `col_e_num/col_e_sl`, `col_t_end_num/col_t_end_sl`,
  `col_wall_half_num/col_wall_half_sl`, `col_e_wall_num/col_e_wall_sl`).
  Presets and Reset write both halves of each pair, so behaviour is unchanged.
- **Bug fix (physics):** in 1D, the collision normal was taken from the sign
  of the tiny position difference at contact. For the *default* setup the two
  balls meet exactly (the landing time solves to machine precision), the
  difference rounds to zero/negative, the normal flips, `vn <= 0` and the
  collision was **silently skipped — the balls passed through each other**
  ("Collisions: 0" on the default page). The normal now comes from the
  approach direction (`vel[i] > vel[j]`), which the candidate filter
  guarantees. Default run now reports 1 collision, e = 0.80 as set, and
  ΔP = 0 exactly.
- **Event-log bookkeeping completed:** wall hits previously logged
  `impulse = 0` and `energy_lost = 0` even when `e_wall < 1` (energy *was*
  lost there). They now record the real wall impulse `m·(−e_wall−1)·v_ax` and
  the real loss `½m·v_ax²·(1 − e_wall²)`, so the log's books close exactly.

## 11. New "Conservation / accuracy checks" sections on every page
Each simulation now shows an independent verification of its own numbers,
as a PASS/REVIEW table:
- **collisions** — momentum conservation without walls (|P_end − P_start| ≈ 0),
  event-log balance |ΔP − Σ impulses| and |ΔKE − Σ losses| (exact, also with
  walls), and an elastic-run energy check when e = 1.
- **projectile** — no-drag first flight vs the closed-form T₁/H₁/R₁; linear
  and quadratic drag flights against the work–energy theorem
  (E₀ − E_land = ∫ k|v−w|² dt and ∫ c|v−w|³ dt, integrated independently
  along the trajectory); a caption explains why momentum is *not* conserved
  here (gravity + ground).
- **pendulum** — energy drift for the undamped solver (< 0.5 %), the damping
  work–energy balance (E lost vs ∫ b v² dt), and the measured period vs the
  analytic series T₀(1 + θ₀²/16 + 11θ₀⁴/3072).
- **heat_through_wall** — Ohm's-law form (q·R = ΔT) vs the flux form
  (q = flux·A), plus an **independent finite-difference solver** (201 nodes,
  d²T/dx² = 0) that reproduces the analytic flux and the straight-line
  profile to machine precision.
- **fourier** — convergence check: the partial sum is rebuilt for several
  truncation orders and the mean/max error is tabulated, with the expected
  decay rate (≈ 1/N for waveforms with jumps, ≈ 1/N² for smooth ones).

## 12. Tests + CI
- `tests/regress_all.py` — the regression suite now lives **in the repo** and
  covers all 6 pages with 20 scenarios (projectile inputs changed + angle
  scan, collisions driven through the new synced inputs with a Simulate
  press, fourier N=20, heat with a material preset, …). It also **asserts
  physics**, not just "no exceptions": the default 1D run must register at
  least one collision, and an e = 1 run must lose 0.0 % energy.
- `.github/workflows/ci.yml` — GitHub Actions: on every push/PR, install
  `requirements.txt` and run `python tests/regress_all.py` on Python 3.11.

## Verification (round 2)

- `python tests/regress_all.py` — **20/20 PASS** (including the physics
  assertions).
- Real-browser (Playwright) sweep of **all six pages**: 0 exceptions
  everywhere; section cards counted: collisions 11, projectile 12, heat 10,
  vdW 29. Reset still clean; screenshots reviewed — projectile/heat/vdW
  match the pendulum template, checks tables render with PASS verdicts.

---

# Addendum — 5 Dec 2025 (review of your `lib/ui.py` dark/light theme refactor)

Reviewed the code you pushed after the last round (HEAD `1103c1a`): the new
`lib/ui.py` design system (dark/light palettes, `page_header`, `theme_toggle`,
`apply_css`, themed `style_ax`), `.streamlit/config.toml`, and the reworked
`Home.py`. The architecture is solid and all imports resolve. Two defects found
and fixed:

## 1. `NameError: p is not defined` — 3 pages crashed on open
`pages/pendulum.py`, `pages/fourier.py` and `pages/van_der_Waals_gas.py` used
`p["text"]` in their top-of-file colour-constant blocks **before** the
`p = get_palette()` line further down (the other three pages had it in the
right order). Fix: moved `p = get_palette()` above the first colour block in
each of the three files and removed the now-redundant second call. Verified:
full regression 20/20 PASS, browser check 0 exceptions on all 6 pages.

## 2. Light mode rendered widgets in dark colours
`.streamlit/config.toml` sets the Streamlit widget theme to dark globally, so
after toggling to light the number-input boxes stayed navy with invisible text,
expander headers stayed black, and sidebar links were barely legible. Fix:
extended the light-mode CSS overrides in `lib/ui.py` (`_build_css`) to restyle
widget surfaces — `stNumberInputContainer`/`stTextInputContainer`, baseweb
inputs, expander `summary` bars, sidebar text (`#334155` on `#F8FAFC`), active
sidebar item highlight, and regular buttons. Verified in a real browser:
dark → light → dark round-trip with 0 exceptions and correct palettes in both
directions. Note: the `data_editor` tables (collisions balls, vdW) still follow
the global dark theme — a cosmetic remnant in light mode, harmless.

## 3. Dark/light toggle did not switch on some pages (fixed same day)
Root cause: `Home.py`, `pendulum.py`, `fourier.py` and `van_der_Waals_gas.py`
read the palette near the top of the script, BEFORE the theme-toggle widget
rendered further down, so on the click-rerun the freshly selected mode was not
yet visible to those reads — the UI lagged one rerun behind (appearing stuck),
and each page kept its own toggle key so pages could also disagree.
Fix (central, in `lib/ui.py`): the toggle now uses one shared widget key
(`ps_theme_widget`) on every page, and `get_theme()` reads that widget's
session-state entry directly — Streamlit writes the clicked value into session
state before the script reruns, so every page observes the new mode instantly,
and the choice persists across page navigation. Verified in a real browser:
toggle on Home → all 6 pages load light with 0 exceptions → toggle back →
dark restored; regression suite still 20/20 PASS.

## 4. New light theme + Home fixes (second revision, same day)
### Light theme redesigned to the classic engineering look
`lib/ui.py` light palette rebuilt: pure white background, white cards with a
soft shadow (`0 1px 6px rgba(15,23,42,0.06)`), slate `#1E293B` headings,
`#2563EB` blue accents, and the signature dark-slate table header with white
text (`.res-table th`). Badges in light mode regained the saturated original
colours (gold Input, red Essential, orange Important, blue Core, green
Supporting, purple Advanced). Widget surfaces fully restyled in light mode:
white inputs/expander bars, white sidebar with blue active highlight, blue
primary buttons, white secondary buttons.
### Home page filter widget replaced
`st.segmented_control` paints its unselected pills with the global dark theme
colour, which cannot be fixed by CSS in light mode (selected state is not
CSS-distinguishable). Replaced with a horizontal `st.radio` filter and
`:has()`-scoped CSS so the selected option shows a blue dot in light mode and
the native look in dark mode.
### Home bugs fixed and lost content restored
- Removed deprecated `use_container_width=True` (last remaining occurrence).
- Featured simulation corrected back to **Van der Waals Gas** (blue
  "flagship" button) — it had drifted to Fourier.
- Restored content that had been dropped in the rework: the quick-facts stat
  row (6 simulation pages / 6 max balls / 3 drag models / 50 max harmonics),
  the "Choose a simulation" heading + caption, "Speed tips" and "Limits of the
  models" in the how-to expander, and the closing sidebar hint.
Verified: regression 20/20 PASS; real-browser pass over Home + all 6 pages in
light mode with 0 exceptions; dark mode re-checked visually and unchanged.
