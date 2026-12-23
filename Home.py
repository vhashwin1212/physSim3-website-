"""PhysSim — Physics Simulations Lab home page with Flagship & Featured hero pair and 2x3 visual catalog."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components
from lib.ui import apply_css, badge_html, get_palette, render_footer, theme_toggle

st.set_page_config(
    page_title="PhysSim — Physics Simulations Lab",
    page_icon="〰️",
    layout="wide",
)

MONOGRAM_SVG = (
    '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="36" height="36" rx="9" fill="#38BDF8" fill-opacity="0.14" stroke="#38BDF8" stroke-opacity="0.4" stroke-width="1.2"/>'
    '<path d="M6 18C9 10 12 10 15 18C18 26 21 26 24 18C26 12.5 28.5 12.5 30 18" stroke="#38BDF8" stroke-width="2.2" stroke-linecap="round"/>'
    '<circle cx="24" cy="18" r="2.2" fill="#F59E0B"/>'
    '</svg>'
)

FLAGSHIP = {
    "title": "Van der Waals Real Gas",
    "icon": "🧪",
    "topic": "Gases",
    "difficulty": "Advanced",
    "desc": (
        "Our flagship thermodynamics workbench: explore real-gas isotherms, Maxwell equal-area "
        "constructions, P–T phase diagrams, Carnot & Otto cycles, virial expansions, and 21 interactive analyses."
    ),
    "highlights": "8 Gas Presets · 21 Analyses · 3 Equations of State",
    "file": "pages/van_der_Waals_gas.py",
}

FEATURED = {
    "title": "Waves: String and Sound",
    "icon": "🌊",
    "topic": "Waves",
    "difficulty": "Intermediate",
    "desc": (
        "Transverse waves on a string and longitudinal sound waves: standing modes for four boundary "
        "conditions, reflection, impedance, dispersion, beats, damping and power transfer."
    ),
    "highlights": "4 Boundary Conditions · 11 Presets · Beats & Dispersion",
    "file": "pages/waves.py",
}


def card_thumbnail_svg(key: str, p: dict[str, str]) -> str:
    """Return a clean, theme-aware mini-plot SVG thumbnail for each simulation card."""
    bg = p["surface_alt"]
    bd = p["border"]
    pr = p["primary"]
    wm = p["accent_warm"]
    mu = p["muted"]
    tx = p["text"]
    wrap = (
        f'<svg viewBox="0 0 260 92" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:{bg};border:1px solid {bd};border-radius:8px;display:block;margin-bottom:0.65rem;">'
    )
    if key == "fourier":
        body = (
            f'<line x1="16" y1="46" x2="244" y2="46" stroke="{bd}" stroke-width="1"/>'
            f'<polyline points="20,46 20,20 95,20 95,72 170,72 170,20 240,20" fill="none" stroke="{mu}" stroke-width="1.3" stroke-dasharray="3 2"/>'
            f'<path d="M20,46 C26,14 34,26 57,20 C80,14 89,14 95,46 C101,78 109,66 132,72 C155,78 164,78 170,46 C176,14 184,26 207,20 C225,15 234,15 240,22" '
            f'fill="none" stroke="{pr}" stroke-width="2.2"/>'
        )
    elif key == "nuclear":
        body = (
            # Left: Nucleus cluster (protons + neutrons) inside dashed nuclear boundary
            f'<circle cx="52" cy="46" r="24" fill="none" stroke="{bd}" stroke-width="1.2" stroke-dasharray="3 2"/>'
            f'<circle cx="44" cy="40" r="5.5" fill="#D55E00" stroke="{tx}" stroke-width="0.7"/>'
            f'<circle cx="57" cy="37" r="5.5" fill="{mu}" stroke="{tx}" stroke-width="0.7"/>'
            f'<circle cx="60" cy="49" r="5.5" fill="#D55E00" stroke="{tx}" stroke-width="0.7"/>'
            f'<circle cx="47" cy="53" r="5.5" fill="{mu}" stroke="{tx}" stroke-width="0.7"/>'
            f'<circle cx="52" cy="45" r="5.5" fill="#D55E00" stroke="{tx}" stroke-width="0.7"/>'
            f'<circle cx="41" cy="48" r="4.8" fill="{mu}" stroke="{tx}" stroke-width="0.7"/>'
            # Emitted decay arrow + alpha/beta particle
            f'<line x1="72" y1="36" x2="106" y2="22" stroke="{wm}" stroke-width="2.0" stroke-dasharray="3 2"/>'
            f'<polygon points="109,21 100,20 103,27" fill="{wm}"/>'
            f'<circle cx="114" cy="19" r="4.2" fill="{pr}" stroke="{tx}" stroke-width="0.8"/>'
            # Right: Mini Bateman decay curves (parent falling, daughter rising & falling)
            f'<line x1="132" y1="74" x2="244" y2="74" stroke="{bd}" stroke-width="1.1"/>'
            f'<line x1="132" y1="18" x2="132" y2="74" stroke="{bd}" stroke-width="1.1"/>'
            f'<path d="M132,20 C156,24 186,52 242,71" fill="none" stroke="{pr}" stroke-width="2.2"/>'
            f'<path d="M132,74 C150,36 178,34 242,66" fill="none" stroke="{wm}" stroke-width="1.8"/>'
            f'<path d="M132,74 C168,72 200,52 242,26" fill="none" stroke="#009E73" stroke-width="1.7" stroke-dasharray="4 2"/>'
        )
    elif key == "collisions":
        body = (
            f'<line x1="16" y1="74" x2="244" y2="74" stroke="{bd}" stroke-width="1.2"/>'
            f'<line x1="65" y1="46" x2="112" y2="46" stroke="{pr}" stroke-width="2"/>'
            f'<polygon points="112,46 104,42 104,50" fill="{pr}"/>'
            f'<circle cx="65" cy="46" r="14" fill="{pr}" stroke="{tx}" stroke-width="1"/>'
            f'<line x1="195" y1="46" x2="152" y2="46" stroke="{wm}" stroke-width="2"/>'
            f'<polygon points="152,46 160,42 160,50" fill="{wm}"/>'
            f'<circle cx="195" cy="46" r="12" fill="{wm}" stroke="{tx}" stroke-width="1"/>'
            f'<text x="130" y="34" fill="#EF4444" font-size="12" font-weight="700" text-anchor="middle">×</text>'
        )
    elif key == "projectile":
        body = (
            f'<line x1="16" y1="76" x2="244" y2="76" stroke="{bd}" stroke-width="1.2"/>'
            f'<path d="M22,76 Q105,4 195,76 Q218,52 242,76" fill="none" stroke="#22C55E" stroke-width="1.4" stroke-dasharray="4 3"/>'
            f'<path d="M22,76 Q85,18 148,76 Q168,55 188,76" fill="none" stroke="{pr}" stroke-width="2.3"/>'
            f'<circle cx="188" cy="76" r="3.5" fill="{wm}"/>'
        )
    elif key == "pendulum":
        body = (
            f'<line x1="130" y1="12" x2="130" y2="82" stroke="{bd}" stroke-width="1.2" stroke-dasharray="3 3"/>'
            f'<line x1="130" y1="14" x2="182" y2="62" stroke="{tx}" stroke-width="2.0"/>'
            f'<circle cx="130" cy="14" r="3.2" fill="{mu}"/>'
            f'<path d="M130,36 A22,22 0 0,0 146,29" fill="none" stroke="#EF4444" stroke-width="1.6"/>'
            f'<circle cx="182" cy="62" r="9" fill="{pr}" stroke="{tx}" stroke-width="1"/>'
            f'<line x1="182" y1="62" x2="160" y2="76" stroke="#22C55E" stroke-width="2"/>'
        )
    elif key == "double_slit":
        body = (
            f'<rect x="70" y="12" width="6" height="22" fill="{tx}" opacity="0.8"/>'
            f'<rect x="70" y="40" width="6" height="12" fill="{tx}" opacity="0.8"/>'
            f'<rect x="70" y="58" width="6" height="22" fill="{tx}" opacity="0.8"/>'
            f'<path d="M76,37 L192,46 M76,55 L192,46" stroke="#10B981" stroke-width="1.3" opacity="0.7"/>'
            f'<path d="M76,37 L192,26 M76,55 L192,26" stroke="#38BDF8" stroke-width="1.1" opacity="0.6" stroke-dasharray="3 2"/>'
            f'<rect x="192" y="12" width="12" height="68" fill="#0f172a" stroke="{bd}" stroke-width="1"/>'
            f'<rect x="194" y="41" width="8" height="10" fill="#10B981" opacity="0.95"/>'
            f'<rect x="194" y="25" width="8" height="7" fill="#10B981" opacity="0.6"/>'
            f'<rect x="194" y="60" width="8" height="7" fill="#10B981" opacity="0.6"/>'
            f'<rect x="194" y="15" width="8" height="4" fill="#10B981" opacity="0.28"/>'
            f'<rect x="194" y="73" width="8" height="4" fill="#10B981" opacity="0.28"/>'
            f'<path d="M24,46 Q34,34 44,46 T64,46" fill="none" stroke="#10B981" stroke-width="2"/>'
        )
    else:  # heat
        body = (
            f'<defs><linearGradient id="wallg" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0%" stop-color="#DC2626" stop-opacity="0.85"/>'
            f'<stop offset="100%" stop-color="#2563EB" stop-opacity="0.85"/></linearGradient></defs>'
            f'<rect x="78" y="16" width="104" height="60" fill="url(#wallg)" stroke="{tx}" stroke-width="1.2" rx="3"/>'
            f'<line x1="36" y1="32" x2="224" y2="32" stroke="{tx}" stroke-width="1.8"/>'
            f'<line x1="36" y1="46" x2="224" y2="46" stroke="{tx}" stroke-width="1.8"/>'
            f'<line x1="36" y1="60" x2="224" y2="60" stroke="{tx}" stroke-width="1.8"/>'
            f'<polygon points="224,46 216,42 216,50" fill="{tx}"/>'
            f'<line x1="78" y1="22" x2="182" y2="70" stroke="{wm}" stroke-width="2" stroke-dasharray="3 2"/>'
        )
    return wrap + body + "</svg>"


SIMS = [
    {
        "key": "double_slit",
        "title": "Double-Slit Optics",
        "icon": "🌈",
        "topic": "Signals",
        "difficulty": "Intermediate",
        "desc": "Simulate N-slit Fraunhofer interference, single-slit envelopes, RGB virtual screens, and phasor sums.",
        "file": "pages/double_slit.py",
    },
    {
        "key": "fourier",
        "title": "Fourier Series",
        "icon": "〰️",
        "topic": "Signals",
        "difficulty": "Intermediate",
        "desc": "Decompose periodic signals into harmonics, animate convergence, and inspect amplitude and phase spectra.",
        "file": "pages/fourier.py",
    },
    {
        "key": "nuclear",
        "title": "Nuclear Physics",
        "icon": "☢️",
        "topic": "Nuclear",
        "difficulty": "Intermediate",
        "desc": "Explore exact Bateman decay chains, the proton–neutron chart, binding energy, and fission & fusion.",
        "file": "pages/nuclear_physics.py",
    },
    {
        "key": "collisions",
        "title": "Collisions: 1D & 2D",
        "icon": "⚛️",
        "topic": "Mechanics",
        "difficulty": "Intermediate",
        "desc": "Simulate up to six colliding particles with momentum, kinetic energy, CSV logs, and centre-of-mass views.",
        "file": "pages/collisions.py",
    },
    {
        "key": "projectile",
        "title": "Projectile Lab",
        "icon": "🎯",
        "topic": "Mechanics",
        "difficulty": "Beginner",
        "desc": "Compare bouncing trajectories under gravity, wind, and linear or quadratic air drag.",
        "file": "pages/projectile.py",
    },
    {
        "key": "pendulum",
        "title": "Simple Pendulum",
        "icon": "🕰️",
        "topic": "Mechanics",
        "difficulty": "Beginner",
        "desc": "Explore large-angle oscillations, viscous damping, four-moment snapshots, and energy exchange.",
        "file": "pages/pendulum.py",
    },
    {
        "key": "heat",
        "title": "Heat Through a Wall",
        "icon": "🔥",
        "topic": "Heat",
        "difficulty": "Beginner",
        "desc": "Compute steady-state conduction, thermal resistance, finite-difference checks, and temperature profiles.",
        "file": "pages/heat_through_wall.py",
    },
]

DIFFICULTY_LEVEL = {
    "Beginner": "Supporting",
    "Intermediate": "Important",
    "Advanced": "Advanced",
}

# ---------------------------------------------------------------------------
# Theme Toggle FIRST so CSS & palette reflect active mode immediately
# ---------------------------------------------------------------------------
top_l, top_r = st.columns([5, 1])
with top_r:
    theme_toggle(key="home_theme_toggle")

p = get_palette()
HOME_CSS = f"""
<style>
.ps-brand-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.3rem;
}}
.ps-brand-name {{
    font-size: 2.0rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: {p['text']};
    margin: 0;
}}
.ps-hero-sub {{
    font-size: 1.0rem;
    color: {p['muted']};
    max-width: 720px;
    line-height: 1.5;
    margin: 0 0 1.0rem 0;
}}
.ps-flagship-title {{
    font-size: 1.38rem;
    font-weight: 700;
    color: {p['text']};
    margin: 0.25rem 0 0.45rem 0;
    display: flex;
    align-items: center;
    gap: 10px;
}}
.ps-flagship-desc {{
    font-size: 0.96rem;
    color: {p['muted']};
    line-height: 1.55;
    margin: 0 0 0.75rem 0;
}}
.ps-flagship-meta {{
    font-size: 0.84rem;
    font-weight: 600;
    color: {p['primary']};
    margin-bottom: 0.85rem;
}}
.ps-section-label {{
    font-size: 1.15rem;
    font-weight: 700;
    color: {p['text']};
    margin: 1.25rem 0 0.25rem 0;
}}
.ps-card-title {{
    font-size: 1.06rem;
    font-weight: 600;
    color: {p['text']};
    margin: 0.1rem 0 0.35rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}}
.ps-card-desc {{
    font-size: 0.90rem;
    color: {p['muted']};
    line-height: 1.45;
    min-height: 2.75rem;
    margin: 0 0 0.75rem 0;
}}
.ps-card-tags {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 0.85rem;
}}
</style>
"""
apply_css(HOME_CSS)

# ---------------------------------------------------------------------------
# Liquid Glass navigation (isolated WebGL2 component; Streamlit remains native)
# ---------------------------------------------------------------------------
LIQUID_GLASS_NAV = """
<div id="ps-glass-stage" style="position:relative;width:100%;height:76px;overflow:hidden;border-radius:18px;">
  <canvas id="ps-glass-source" aria-hidden="true"
    style="position:absolute;inset:0;width:100%;height:100%;"></canvas>
  <nav id="ps-glass-nav" aria-label="PhysSim quick navigation"
    style="position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
           width:min(510px,94%);height:54px;display:flex;align-items:center;
           justify-content:space-around;padding:0 8px;box-sizing:border-box;">
    <button type="button" aria-current="page">⌂ Home</button>
    <button type="button">Van der Waals</button>
    <button type="button">Waves</button>
    <button type="button">Catalog</button>
  </nav>
</div>
<style>
  html,body{margin:0;background:transparent;overflow:hidden}
  #ps-glass-nav button{
    appearance:none;border:0;background:transparent;color:#e2e8f0;
    font:600 12px Inter,system-ui,sans-serif;white-space:nowrap;
    padding:10px 11px;border-radius:999px;cursor:pointer;
  }
  #ps-glass-nav button[aria-current="page"]{color:#fff}
  @media(max-width:480px){#ps-glass-nav button{font-size:10px;padding:9px 6px}}
</style>
<script src="https://cdn.jsdelivr.net/npm/liquid-glass-gl@1.0.0/dist/liquid-glass.umd.min.js"></script>
<script>
(function(){
  const canvas=document.getElementById('ps-glass-source');
  const ctx=canvas.getContext('2d');
  function paint(){
    const dpr=Math.min(window.devicePixelRatio||1,2);
    const w=canvas.clientWidth||600,h=canvas.clientHeight||76;
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
    ctx.setTransform(dpr,0,0,dpr,0,0);
    const g=ctx.createLinearGradient(0,0,w,h);
    g.addColorStop(0,'#0b1120');g.addColorStop(.48,'#12314a');g.addColorStop(1,'#172554');
    ctx.fillStyle=g;ctx.fillRect(0,0,w,h);
    const glow=ctx.createRadialGradient(w*.5,h*.5,4,w*.5,h*.5,w*.55);
    glow.addColorStop(0,'rgba(56,189,248,.28)');glow.addColorStop(1,'rgba(56,189,248,0)');
    ctx.fillStyle=glow;ctx.fillRect(0,0,w,h);
    for(let i=0;i<7;i++){
      ctx.beginPath();ctx.strokeStyle='rgba(148,210,240,.10)';ctx.lineWidth=1;
      ctx.arc(w*(.12+i*.13),h*.5,18+i*5,0,Math.PI*2);ctx.stroke();
    }
  }
  paint();window.addEventListener('resize',paint);
  const nav=document.getElementById('ps-glass-nav');
  function boot(){
    if(!window.createLiquidGlass)return;
    const routes=['/','/van_der_Waals_gas','/waves','/#catalog'];
    // Keep navigation independent of the library's gesture/selection callback.
    // The glass effect may manage pointer gestures internally, so attach a
    // capture-phase click handler to the actual buttons as a reliable fallback.
    nav.querySelectorAll('button').forEach((button,index)=>{
      button.addEventListener('click',()=>{
        const route=routes[index];
        if(route) window.top.location.assign(route);
      },true);
    });
    const glass=window.createLiquidGlass(nav,{
      source:canvas,transparent:true,syncRect:true,textLabels:true,
      hoverSlide:true,mode:'dark',accent:[.22,.74,.97]
    });
    nav.style.aspectRatio=glass.dimensions.width+'/'+glass.dimensions.height;
    document.fonts&&document.fonts.ready.then(()=>glass.refreshAtlas());
  }
  if(window.createLiquidGlass)boot();
  else window.addEventListener('load',boot,{once:true});
})();
</script>
"""

components.html(LIQUID_GLASS_NAV, height=84, scrolling=False)

with top_l:
    st.markdown(
        f'<div class="ps-brand-row">{MONOGRAM_SVG}<h1 class="ps-brand-name">PhysSim</h1></div>'
        '<p class="ps-hero-sub">Interactive physics simulations for thermodynamics, signals, mechanics, waves, nuclear physics, and heat transfer. '
        'Adjust parameters, inspect live plots, and verify the underlying equations.</p>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Hero Row: Flagship (Van der Waals) + Featured (Waves)
# ---------------------------------------------------------------------------
VDW_PREVIEW_SVG = (
    f'<svg viewBox="0 0 280 150" width="100%" xmlns="http://www.w3.org/2000/svg" '
    f'style="background:{p["surface_alt"]};border:1px solid {p["border"]};border-radius:10px;display:block;margin-top:0.85rem;">'
    f'<line x1="28" y1="126" x2="262" y2="126" stroke="{p["border"]}" stroke-width="1.2"/>'
    f'<line x1="28" y1="18" x2="28" y2="126" stroke="{p["border"]}" stroke-width="1.2"/>'
    f'<path d="M44,24 Q68,98 92,94 T144,102 T252,118" fill="none" stroke="{p["muted"]}" stroke-width="1.4" stroke-dasharray="4 3"/>'
    f'<path d="M40,28 C58,108 78,106 96,86 C112,68 128,74 148,92 C175,112 210,115 252,120" fill="none" stroke="{p["primary"]}" stroke-width="2.4"/>'
    f'<line x1="63" y1="90" x2="188" y2="90" stroke="{p["accent_warm"]}" stroke-width="2.0"/>'
    f'<circle cx="118" cy="70" r="4.2" fill="{p["accent_warm"]}"/>'
    f'<text x="126" y="66" fill="{p["text"]}" font-size="10" font-weight="600">Critical Pt</text>'
    f'<text x="192" y="88" fill="{p["accent_warm"]}" font-size="9.5" font-weight="600">Maxwell Pₛₐₜ</text>'
    '</svg>'
)

WAVES_PREVIEW_SVG = (
    f'<svg viewBox="0 0 280 105" width="100%" xmlns="http://www.w3.org/2000/svg" '
    f'style="background:{p["surface_alt"]};border:1px solid {p["border"]};border-radius:10px;display:block;margin-top:0.85rem;">'
    f'<line x1="16" y1="52" x2="264" y2="52" stroke="{p["border"]}" stroke-width="1.1" stroke-dasharray="3 3"/>'
    f'<path d="M18,52 Q48,12 78,52 T138,52 T198,52 T258,52" fill="none" stroke="{p["primary"]}" stroke-width="2.4"/>'
    f'<polygon points="262,52 254,48 254,56" fill="{p["accent_warm"]}"/>'
    '</svg>'
)

hero_l, hero_r = st.columns([1.65, 1.0], gap="medium")
with hero_l:
    with st.container(border=True):
        flag_badges = (
            badge_html("Flagship", "Essential")
            + " "
            + badge_html(FLAGSHIP["topic"], "Core")
            + " "
            + badge_html(FLAGSHIP["difficulty"], "Advanced")
        )
        st.markdown(
            f'<div style="margin-bottom:0.35rem;">{flag_badges}</div>'
            f'<div class="ps-flagship-title"><span>{FLAGSHIP["icon"]}</span><span>{FLAGSHIP["title"]}</span></div>'
            f'<p class="ps-flagship-desc">{FLAGSHIP["desc"]}</p>'
            f'<div class="ps-flagship-meta">{FLAGSHIP["highlights"]}</div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Van der Waals gas", key="open_flagship_vdw", type="primary"):
            st.switch_page(FLAGSHIP["file"])
        st.markdown(VDW_PREVIEW_SVG, unsafe_allow_html=True)

with hero_r:
    with st.container(border=True):
        feat_badges = (
            badge_html("Featured", "Essential")
            + " "
            + badge_html(FEATURED["topic"], "Core")
            + " "
            + badge_html(FEATURED["difficulty"], "Important")
        )
        st.markdown(
            f'<div style="margin-bottom:0.35rem;">{feat_badges}</div>'
            f'<div class="ps-flagship-title"><span>{FEATURED["icon"]}</span><span>{FEATURED["title"]}</span></div>'
            f'<p class="ps-flagship-desc">{FEATURED["desc"]}</p>'
            f'<div class="ps-flagship-meta">{FEATURED["highlights"]}</div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Waves", key="open_featured_waves", type="primary", use_container_width=True):
            st.switch_page(FEATURED["file"])
        st.markdown(WAVES_PREVIEW_SVG, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Simulation Catalog Grid (2 x 3 with mini-plot thumbnails)
# ---------------------------------------------------------------------------
st.markdown('<div id="catalog" class="ps-section-label">Simulation Catalog</div>', unsafe_allow_html=True)

topics = ["All", "Signals", "Nuclear", "Mechanics", "Heat"]
selected_topic = st.radio(
    "Filter by topic",
    options=topics,
    horizontal=True,
    label_visibility="collapsed",
    key="home_topic_filter",
)

if selected_topic == "All":
    filtered_sims = SIMS
else:
    filtered_sims = [s for s in SIMS if s["topic"] == selected_topic]

st.write("")

cols_per_row = 3
for row_start in range(0, len(filtered_sims), cols_per_row):
    row_sims = filtered_sims[row_start : row_start + cols_per_row]
    cols = st.columns(cols_per_row)
    for col, sim in zip(cols, row_sims):
        with col:
            with st.container(border=True):
                topic_badge = badge_html(sim["topic"], "Core")
                diff_badge = badge_html(
                    sim["difficulty"], DIFFICULTY_LEVEL.get(sim["difficulty"], "Input")
                )
                thumb = card_thumbnail_svg(sim["key"], p)
                st.markdown(
                    thumb
                    + f'<div class="ps-card-title"><span>{sim["icon"]}</span><span>{sim["title"]}</span></div>'
                    f'<p class="ps-card-desc">{sim["desc"]}</p>'
                    f'<div class="ps-card-tags">{topic_badge}{diff_badge}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Open simulation", key=f"open_{sim['file']}", use_container_width=True):
                    st.switch_page(sim["file"])

st.write("")

with st.expander("How to use PhysSim", expanded=False):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("**1. Set inputs**\n\nAdjust sliders or type exact numbers in the Input and Essential sections at the top of any page.")
    with g2:
        st.markdown("**2. Inspect plots & metrics**\n\nRead the primary visualization first, then check key metrics directly below.")
    with g3:
        st.markdown("**3. Explore tabs & equations**\n\nOpen detailed tables, checks, and step-by-step equations in tabs.")

render_footer()
