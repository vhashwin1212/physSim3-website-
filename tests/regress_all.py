"""Regression: run Home + all 6 pages headless, drive key interactions, report exceptions.

Run from anywhere:  python tests/regress_all.py
Used by CI (.github/workflows/ci.yml) and for local checks.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

BASE = Path(__file__).resolve().parents[1]
FILTER = ("missing ScriptRunContext", "use_container_width", "width=",
          "removed after", "For \".use", "Please replace", "streamlit deprecation")


def clean(text):
    return text and [l for l in text.splitlines()
                     if not any(k.lower() in l.lower() for k in FILTER)]


def report(name, at, extra=""):
    excs = list(at.exception)
    if excs:
        print(f"FAIL {name}{extra}: {len(excs)} exception(s)")
        for e in excs:
            st_tr = e.stack_trace
            last = st_tr[-1] if isinstance(st_tr, list) and st_tr else str(st_tr)
            print("   ", e.value, "|", last)
        return False
    print(f"PASS {name}{extra}")
    return True


ok = True

# ---- Home ----
at = AppTest.from_file(str(BASE / "Home.py"), default_timeout=120)
at.run()
ok &= report("Home", at, f" ({len(at.button)} buttons)")
# click every card button (switch_page is mocked in tests, just ensure no crash)
for b in at.button:
    b.click()
at.run()
ok &= report("Home all-cards-click", at)

# ---- projectile ----
at = AppTest.from_file(str(BASE / "pages" / "projectile.py"), default_timeout=240)
at.run()
ok &= report("projectile default", at)
# change inputs through the synced number boxes
for n_i in at.number_input:
    if n_i.key == "p_v0_num":
        n_i.set_value(35.0)
    if n_i.key == "p_angle_num":
        n_i.set_value(65.0)
    if n_i.key == "p_e_num":
        n_i.set_value(0.9)
at.run()
ok &= report("projectile changed inputs (v0=35, 65deg, e=0.9)", at)
# angle scan on + apply plot settings
for c in at.checkbox:
    if c.key == "p_show_scan":
        c.check()
for f in at.form:
    for b in f.button:
        if "Apply" in b.label:
            b.click()
at.run()
ok &= report("projectile angle scan + apply", at)

# ---- collisions ----
at = AppTest.from_file(str(BASE / "pages" / "collisions.py"), default_timeout=240)
at.run()
ok &= report("collisions default", at)


def metric_value(at, label):
    for m in at.metric:
        if m.label == label:
            return m.value
    return None


def drive_collisions(mode, use_walls, com, preset, e_val=None):
    for r in at.radio:
        if r.key == "col_mode":
            r.set_value(mode)
    for c in at.checkbox:
        if c.key == "col_use_walls":
            c.check() if use_walls else c.uncheck()
        if c.key == "col_com_frame":
            c.check() if com else c.uncheck()
    if e_val is not None:
        for s in at.slider:
            if s.key == "col_e_sl":
                s.set_value(e_val)
        for f in at.form:
            for b in f.button:
                if "Simulate" in b.label:
                    b.click()
    for b in at.button:
        if preset and preset in b.label:
            b.click()
    at.run()
    if mode.startswith("1D") and not use_walls and preset in (None, "Reset"):
        n_col = metric_value(at, "Collisions")
        try:
            n_col_num = float(str(n_col).split()[0])
        except (ValueError, TypeError):
            n_col_num = -1
        if not n_col_num >= 1:
            print(f"FAIL collisions {mode}: expected at least 1 collision, got {n_col}")
            return False
    if e_val == 1.0 and not use_walls and mode.startswith("1D"):
        lost = metric_value(at, "Energy lost")
        if lost not in (None, "0.0 %"):
            print(f"FAIL collisions elastic run: expected 0.0 % energy lost, got {lost}")
            return False
    return report(f"collisions {mode} walls={use_walls} com={com} {preset or ''} "
                  f"{'' if e_val is None else 'e=' + str(e_val)}", at)


ok &= drive_collisions("1D (line)", False, False, None)
ok &= drive_collisions("1D (line)", False, True, None, e_val=1.0)
ok &= drive_collisions("2D (plane)", True, True, "Randomize")
ok &= drive_collisions("2D (plane)", False, False, "Reset")

# ---- pendulum ----
at = AppTest.from_file(str(BASE / "pages" / "pendulum.py"), default_timeout=240)
at.run()
ok &= report("pendulum default", at)
# extreme: max angle + max damping (overdamped, no crossings)
for k in at.number_input:
    if k.key == "pen_th_num":
        k.set_value(90.0)
    if k.key == "pen_b_num":
        k.set_value(1.0)
    if k.key == "pen_tend_num":
        k.set_value(5.0)
    if k.key == "pen_L_num":
        k.set_value(0.1)
at.run()
ok &= report("pendulum extreme (90deg, b=1, L=0.1, t=5)", at)
# sliders too
for s in at.slider:
    if s.key == "pen_g_sl":
        s.set_value(3.0)
    if s.key == "pen_th_sl":
        s.set_value(1.0)
    if s.key == "pen_b_sl":
        s.set_value(0.0)
at.run()
ok &= report("pendulum slider (g=3, th=1, b=0)", at)
# toggle plot settings off and apply
for c in at.checkbox:
    if c.key in ("pl_moments", "pl_energy"):
        c.uncheck()
for f in at.form:
    for b in f.button:
        if "Apply" in b.label:
            b.click()
at.run()
ok &= report("pendulum plot-settings off+apply", at)

# ---- fourier ----
at = AppTest.from_file(str(BASE / "pages" / "fourier.py"), default_timeout=240)
at.run()
ok &= report("fourier default", at)
for s in at.slider:
    if s.key == "f_N_sl":
        s.set_value(20.0)
at.run()
ok &= report("fourier N=20", at)

# ---- heat ----
at = AppTest.from_file(str(BASE / "pages" / "heat_through_wall.py"), default_timeout=240)
at.run()
ok &= report("heat default", at)
for sb in at.selectbox:
    if sb.key == "h_mat":
        sb.select("Aluminium (k ≈ 205)")
for s in at.slider:
    if s.key == "h_th_sl":
        s.set_value(100.0)
at.run()
ok &= report("heat aluminium + T_hot=100", at)

# ---- van der Waals ----
at = AppTest.from_file(str(BASE / "pages" / "van_der_Waals_gas.py"), default_timeout=300)
at.run()
ok &= report("vdW default", at)
for b in at.button:
    if "Apply" in b.label:
        b.click()
at.run()
ok &= report("vdW apply plot settings", at)

# ---- waves: new features and physics assertions ----
def _metric_num(at, label):
    for m in at.metric:
        if m.label == label:
            try:
                return float(str(m.value).split()[0].replace(",", ""))
            except ValueError:
                return None
    return None


def _preset(at, name):
    for sb in at.selectbox:
        if sb.key == "w_preset":
            sb.select(name)
    at.run()


at = AppTest.from_file(str(BASE / "pages" / "waves.py"), default_timeout=300)
at.run()
ok &= report("waves default (new layout)", at)

_preset(at, "Open–open air pipe, 220 Hz")
ok &= report("waves preset open-open", at)
f_oo = _metric_num(at, "Mode frequency f_n (Hz)")
if f_oo is None or abs(f_oo - 220.0) > 0.5:
    print(f"FAIL waves open-open: expected f_n = v/2L = 220 Hz, got {f_oo}")
    ok = False
else:
    print(f"PASS waves open-open physics: f_n = {f_oo:.2f} Hz (v/2L)")

_preset(at, "Air pipe 440 Hz, closed–open")
ok &= report("waves preset closed-open", at)
f_co = _metric_num(at, "Mode frequency f_n (Hz)")
if f_co is None or abs(f_co - 440.0) > 0.5:
    print(f"FAIL waves closed-open: expected f_n = v/4L = 440 Hz, got {f_co}")
    ok = False
else:
    print(f"PASS waves closed-open physics: f_n = {f_co:.2f} Hz (v/4L)")

_preset(at, "Free-end string (ring on pole)")
ok &= report("waves preset free end", at)
f_fr = _metric_num(at, "Mode frequency f_n (Hz)")
if f_fr is None or abs(f_fr - 55.19) > 0.1:
    print(f"FAIL waves free end: expected f_n = v/4L = 55.19 Hz, got {f_fr}")
    ok = False
else:
    print(f"PASS waves free-end physics: f_n = {f_fr:.2f} Hz (v/4L)")

_preset(at, "Stiff wire (dispersive)")
ok &= report("waves preset dispersive", at)

_preset(at, "Impedance step: heavy to light rope")
ok &= report("waves preset impedance step", at)

_preset(at, "Sound in water, 500 Hz (closed–closed)")
ok &= report("waves preset water", at)

for b in at.button:
    if b.key == "w_reset":
        b.click()
at.run()
ok &= report("waves reset to custom", at)

for n_i in at.number_input:
    if n_i.key == "w_x_num":
        n_i.set_value(4.0)
at.run()
ok &= report("waves probe beyond L", at)

for n_i in at.number_input:
    if n_i.key == "w_damp_num":
        n_i.set_value(0.0)
at.run()
ok &= report("waves damping off", at)

for c in at.checkbox:
    if c.key == "w_f2_on":
        c.check()
at.run()
ok &= report("waves beats on", at)

print("\nALL PASS" if ok else "\nSOME FAILED")
sys.exit(0 if ok else 1)
