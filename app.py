"""AutoWorth AI - modern GUI for the Used-Car Price Prediction & Negotiation project.

Run:  streamlit run app.py
Needs final_model.pkl, error_margin.pkl, features.pkl next to this file
(saved by the "Save Final Model" cell of the notebook).
"""
import inspect
import math
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AutoWorth AI", page_icon="🚗", layout="wide")
BASE = Path(__file__).parent
STRETCH = ({"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters
           else {"use_container_width": True})


def H(s: str) -> str:
    """Flatten HTML so Markdown never treats indentation as a code block."""
    return " ".join(line.strip() for line in s.strip().splitlines())


# ═════════════════════════════ STYLE ═════════════════════════════
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Sora:wght@500;600;700;800&display=swap');
@property --i { syntax: '<integer>'; initial-value: 0; inherits: false; }
@property --f { syntax: '<integer>'; initial-value: 0; inherits: false; }

:root { --bg:#070b16; --glass:rgba(255,255,255,.045); --line:rgba(255,255,255,.09);
  --txt:#e8edf6; --mut:#8b97ad; --cy:#22d3ee; --vi:#8b5cf6; --pk:#ec4899; }

.stApp, .stApp [data-testid="stMarkdownContainer"], .stApp label, .stApp input,
.stApp button, .stApp [data-baseweb="select"] div, .stApp [data-baseweb="tab"] {
  font-family: 'DM Sans', system-ui, sans-serif; }
.disp { font-family: 'Sora', 'DM Sans', sans-serif; }
.stApp { background: var(--bg); color: var(--txt); }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1240px; padding: 1.2rem 2rem 3rem; position: relative; z-index: 2; }

/* animated aurora + grid */
.stApp::before, .stApp::after { content:""; position: fixed; z-index: 0; border-radius: 50%;
  filter: blur(120px); pointer-events: none; opacity: .38; }
.stApp::before { width: 620px; height: 620px; background: var(--cy); top: -240px; left: -160px;
  animation: drift1 20s ease-in-out infinite alternate; }
.stApp::after { width: 680px; height: 680px; background: var(--vi); right: -220px; top: 15%;
  animation: drift2 24s ease-in-out infinite alternate; }
[data-testid="stAppViewContainer"]::before { content:""; position: fixed; inset: 0; z-index: 1; pointer-events: none;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 52px 52px;
  -webkit-mask-image: radial-gradient(ellipse 80% 60% at 50% 0%, #000 30%, transparent 75%);
  mask-image: radial-gradient(ellipse 80% 60% at 50% 0%, #000 30%, transparent 75%); }
@keyframes drift1 { to { transform: translate(180px, 140px) scale(1.15); } }
@keyframes drift2 { to { transform: translate(-200px, 120px) scale(.9); } }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes shine { to { background-position: 200% center; } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(34,197,94,.55); } 50% { box-shadow: 0 0 0 7px rgba(34,197,94,0); } }
@keyframes sweep { from { transform: rotate(-90deg); } }
@keyframes grow { from { width: 0; } }
@keyframes cnt { from { --i: 0; --f: 0; } }
.rise { animation: rise .6s cubic-bezier(.2,.8,.2,1) both; animation-delay: var(--d, 0s); }

/* count-up numbers */
.cnt0, .cnt1, .cnt2 { animation: cnt .9s cubic-bezier(.2,.8,.2,1) both; counter-reset: ci var(--i) cf var(--f); }
.cnt0::after { content: counter(ci); }
.cnt1::after { content: counter(ci) "." counter(cf); }
.cnt2::after { content: counter(ci) "." counter(cf, decimal-leading-zero); }

/* nav + hero */
.nav { display:flex; justify-content: space-between; align-items:center; padding: 6px 0 26px; }
.brand { display:flex; align-items:center; gap: 12px; }
.logo { width: 42px; height: 42px; border-radius: 13px; display:grid; place-items:center;
  background: linear-gradient(135deg, var(--cy), var(--vi)); box-shadow: 0 8px 30px rgba(34,211,238,.35); }
.brand-name { font-family:'Sora',sans-serif; font-weight:700; font-size:1.25rem; letter-spacing:-.02em; }
.brand-name em { font-style: normal; margin-left: 6px; font-size:.7rem; padding: 3px 8px; border-radius: 99px;
  background: rgba(139,92,246,.2); color:#c4b5fd; border:1px solid rgba(139,92,246,.4); vertical-align: middle; }
.nav-pill { display:flex; align-items:center; gap:9px; padding: 8px 15px; border-radius: 99px; font-size:.82rem;
  color: var(--mut); background: var(--glass); border: 1px solid var(--line); }
.dot { width:8px; height:8px; border-radius:50%; background:#22c55e; animation: pulse 2s infinite; }
.eyebrow { color: var(--cy); font-weight:700; font-size:.78rem; letter-spacing:.22em; margin-bottom: 14px; }
.hero h1 { font-family:'Sora',sans-serif; font-weight:800; margin:0; line-height:1.08; letter-spacing:-.035em;
  font-size: clamp(2.3rem, 5.2vw, 3.9rem); max-width: 860px; }
.grad { background: linear-gradient(90deg, var(--cy), var(--vi), var(--pk), var(--cy)); background-size: 200% auto;
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; animation: shine 6s linear infinite; }
.hero p { color: var(--mut); font-size: 1.1rem; max-width: 620px; margin: 16px 0 26px; line-height: 1.6; }
.stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin-bottom: 28px; }
.stat { padding: 16px 18px; border-radius: 18px; background: var(--glass); border: 1px solid var(--line);
  backdrop-filter: blur(10px); transition: .25s; }
.stat:hover { transform: translateY(-4px); border-color: rgba(34,211,238,.5); box-shadow: 0 14px 40px rgba(34,211,238,.12); }
.stat b { display:block; font-family:'Sora',sans-serif; font-size: 1.9rem; font-weight:700; }
.stat small { color: var(--mut); font-size:.8rem; }

/* tabs as segmented pills */
[data-baseweb="tab-list"] { gap: 6px; background: var(--glass); padding: 6px; border-radius: 16px;
  width: fit-content; border: 1px solid var(--line); margin-bottom: 14px; }
[data-baseweb="tab"] { border-radius: 11px; padding: 9px 20px; height: auto; color: var(--mut); font-weight: 600; transition:.2s; }
[data-baseweb="tab"]:hover { color: #fff; }
[data-baseweb="tab"][aria-selected="true"] { color:#fff; background: linear-gradient(135deg, rgba(34,211,238,.28), rgba(139,92,246,.30)); }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }

/* form card + widgets */
.st-key-formcard { background: var(--glass); border: 1px solid var(--line) !important; border-radius: 24px !important;
  padding: 10px 14px 8px; backdrop-filter: blur(16px); }
[data-testid="stWidgetLabel"] p { color: var(--mut); font-size:.74rem; font-weight:700; letter-spacing:.09em; text-transform: uppercase; }
[data-baseweb="select"] > div, [data-baseweb="input"] { background: rgba(255,255,255,.055) !important;
  border: 1px solid var(--line) !important; border-radius: 13px !important; transition: .2s; }
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within {
  border-color: var(--cy) !important; box-shadow: 0 0 0 3px rgba(34,211,238,.18); }
[data-baseweb="input"] > div { background: transparent !important; }
[data-testid="stSlider"] [role="slider"] { background:#fff !important; border: 3px solid var(--cy) !important;
  box-shadow: 0 0 16px rgba(34,211,238,.8); }
[data-testid="stSliderThumbValue"] { color: var(--cy) !important; font-weight: 700; }
.stButton > button { width: 100%; border-radius: 13px; padding: 9px 6px; font-weight: 600; font-size:.85rem;
  color: var(--txt); background: var(--glass); border: 1px solid var(--line); transition: .22s; }
.stButton > button:hover { border-color: var(--cy); color:#fff; transform: translateY(-2px);
  box-shadow: 0 10px 28px rgba(34,211,238,.18); }
.sec { font-family:'Sora',sans-serif; font-weight:600; font-size: 1rem; margin: 4px 0 12px; display:flex; align-items:center; gap:10px; }
.sec::before { content:""; width:4px; height:18px; border-radius:4px; background: linear-gradient(var(--cy), var(--vi)); }

/* result */
.grid3 { display:grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 14px; }
.kpi { padding: 16px 18px; border-radius: 20px; background: var(--glass); border: 1px solid var(--line); transition:.25s; }
.kpi:hover { transform: translateY(-3px); border-color: rgba(255,255,255,.22); }
.kpi small { color: var(--mut); font-size:.72rem; font-weight:700; letter-spacing:.09em; text-transform: uppercase; }
.kpi b { display:block; font-family:'Sora',sans-serif; font-size: 1.85rem; font-weight:700; margin: 4px 0 2px; }
.kpi i { font-style: normal; color:#66738c; font-size:.8rem; }
.verdict { position: relative; display:flex; flex-wrap: wrap; align-items:center; gap: 10px 26px; padding: 18px 26px;
  border-radius: 26px; margin-bottom: 14px; border: 1px solid color-mix(in srgb, var(--c) 45%, transparent);
  background: radial-gradient(500px 220px at 20% 0%, color-mix(in srgb, var(--c) 22%, transparent), transparent 70%), var(--glass);
  box-shadow: 0 20px 60px color-mix(in srgb, var(--c) 14%, transparent); }
.verdict svg { width: 100%; max-width: 330px; flex: 1 1 260px; }
.v-txt { flex: 1 1 200px; }
.badge { display:inline-flex; align-items:center; gap:8px; padding: 7px 15px; border-radius: 99px; font-weight:700; font-size:.9rem;
  color: var(--c); background: color-mix(in srgb, var(--c) 16%, transparent); border: 1px solid color-mix(in srgb, var(--c) 45%, transparent); }
.v-txt h3 { font-family:'Sora',sans-serif; font-size: 2.6rem; font-weight:800; margin: 12px 0 4px; color: var(--c); letter-spacing:-.03em; }
.v-txt p { color: var(--mut); margin: 0; line-height:1.5; }
.needle { transform-origin: 150px 150px; animation: sweep 1.1s cubic-bezier(.2,.9,.25,1) both; }
.card { padding: 20px 22px; border-radius: 22px; background: var(--glass); border: 1px solid var(--line); margin-bottom: 14px; }
.track { position: relative; height: 12px; border-radius: 99px; background: rgba(255,255,255,.08); margin: 40px 8px 46px; }
.band { position:absolute; top:0; height:100%; border-radius:99px; background: linear-gradient(90deg, var(--cy), var(--vi)); animation: grow 1s both; }
.pin { position:absolute; top:-6px; width:24px; height:24px; border-radius:50%; transform: translateX(-50%); border: 4px solid var(--bg); }
.pin-l { position:absolute; transform: translateX(-50%); font-size:.76rem; white-space:nowrap; color:#cbd5e1; font-weight:600; }
.steps { display:grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.step { padding: 14px; border-radius: 16px; background: rgba(255,255,255,.04); border: 1px solid var(--line); }
.step small { color: var(--mut); font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform: uppercase; }
.step b { display:block; font-family:'Sora',sans-serif; font-size:1.3rem; margin-top: 4px; }
.advice { margin-top: 14px; padding: 12px 16px; border-radius: 14px; color: var(--c); font-weight: 600;
  background: color-mix(in srgb, var(--c) 12%, transparent); border: 1px dashed color-mix(in srgb, var(--c) 50%, transparent); }

/* leaderboard + about */
.lb { display:grid; grid-template-columns: 34px 1.5fr 3fr 70px 90px; align-items:center; gap: 14px; padding: 13px 8px;
  border-bottom: 1px solid var(--line); }
.lb:last-child { border-bottom: 0; }
.lb .rk { width:28px; height:28px; border-radius:9px; display:grid; place-items:center; font-weight:700; font-size:.8rem; background: rgba(255,255,255,.06); }
.lb.win .rk { background: linear-gradient(135deg, var(--cy), var(--vi)); }
.lb .bar { height: 10px; border-radius: 99px; background: rgba(255,255,255,.07); overflow: hidden; }
.lb .bar i { display:block; height:100%; border-radius:99px; background: #475569; animation: grow 1.1s cubic-bezier(.2,.8,.2,1) both; }
.lb.win .bar i { background: linear-gradient(90deg, var(--cy), var(--vi)); }
.lb .v { font-weight:700; text-align:right; } .lb .m { color: var(--mut); font-size:.85rem; text-align:right; }
.tag { margin-left: 8px; font-size:.66rem; padding: 2px 8px; border-radius: 99px; color:#06141a; background: var(--cy); font-weight:800; }
.how { display:grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 14px; margin-bottom: 14px; }
.how .card { margin: 0; transition:.25s; } .how .card:hover { transform: translateY(-4px); border-color: rgba(34,211,238,.45); }
.how .n { width:36px; height:36px; border-radius: 11px; display:grid; place-items:center; font-family:'Sora',sans-serif; font-weight:700;
  background: linear-gradient(135deg, var(--cy), var(--vi)); margin-bottom: 12px; }
.how b { font-family:'Sora',sans-serif; } .how p { color: var(--mut); margin: 6px 0 0; line-height: 1.55; font-size:.93rem; }
.empty { text-align:center; color: var(--mut); padding: 40px 0 10px; font-size:.82rem; }
@media (max-width: 760px) { .grid3, .steps { grid-template-columns: 1fr; } .lb { grid-template-columns: 30px 1fr 60px; } .lb .bar, .lb .m { display:none; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ═════════════════════════ Notebook logic (same rules) ═════════════════════════
def classify_price(asking, predicted):
    diff = (asking - predicted) / predicted * 100
    return "Overpriced" if diff > 10 else "Underpriced" if diff < -10 else "Fair Price"


def negotiate_price(asking, predicted):
    label = classify_price(asking, predicted)
    return {
        "diff": asking - predicted,
        "pct": (asking - predicted) / predicted * 100,
        "label": label,
        "min_offer": min(asking, predicted * 0.95),
        "max_offer": min(asking, predicted),
        "advice": {"Overpriced": "Negotiate for a lower price.",
                   "Underpriced": "Good price, but check the car condition.",
                   "Fair Price": "Reasonable price with room for negotiation."}[label],
    }


VERDICTS = {
    "Overpriced":  ("#fb7185", "🔴", "The seller is asking more than the market value. Push back with data."),
    "Fair Price":  ("#38bdf8", "✅", "The asking price is in line with the market value."),
    "Underpriced": ("#34d399", "💎", "Below market value. A great deal, but verify the car's condition."),
}

# ═════════════════════════════ Model ═════════════════════════════
@st.cache_resource(show_spinner="Loading model…")
def load_assets():
    model = joblib.load(BASE / "final_model.pkl")
    margin = float(joblib.load(BASE / "error_margin.pkl"))
    features = joblib.load(BASE / "features.pkl")
    enc = model.named_steps["encoder"]
    cols = enc.transformers_[0][2]
    cats = {c: list(v) for c, v in zip(cols, enc.transformers_[0][1].categories_)}
    return model, margin, features, cats


try:
    model, margin, features, cats = load_assets()
except FileNotFoundError as e:
    st.error(f"Missing file: **{Path(str(e.filename)).name}**. Put final_model.pkl, error_margin.pkl "
             "and features.pkl next to app.py (they are saved by the notebook).")
    st.stop()


def brand_of(n):
    return "Land Rover" if n.startswith("Land Rover") else n.split()[0]


names = sorted(cats["Name"])
brands = sorted({brand_of(n) for n in names})
locations = sorted(cats["Location"])


def cnt(value, dec=0):
    total = round(value * 10 ** dec)
    i, f = divmod(total, 10 ** dec) if dec else (total, 0)
    return f'<span class="cnt{dec}" style="--i:{i};--f:{f}"></span>'


# ═════════════════════════════ Presets ═════════════════════════════
def pick_name(brand, kw):
    pool = [n for n in names if brand_of(n) == brand]
    hit = [n for n in pool if kw.lower() in n.lower()]
    return (hit or pool or [None])[0]


PRESETS = [
    ("🚗 City hatchback", "Maruti", "Swift", dict(year=2014, km=55000, fuel="Petrol", trans="Manual", owner="First", engine=1200, power=85, seats=5, ask=4.0)),
    ("🚙 Family SUV", "Hyundai", "Creta", dict(year=2016, km=60000, fuel="Diesel", trans="Manual", owner="First", engine=1600, power=125, seats=5, ask=11.0)),
    ("🏎️ Luxury sedan", "Audi", "A4", dict(year=2014, km=60000, fuel="Diesel", trans="Automatic", owner="First", engine=1970, power=140, seats=5, ask=15.0)),
]


def apply_preset(idx):
    _, brand, kw, v = PRESETS[idx]
    name = pick_name(brand, kw)
    if not name:
        return
    s = st.session_state
    s["brand"] = brand
    s[f"name_{brand}"] = name
    for key, opts in (("fuel", cats["Fuel_Type"]), ("trans", cats["Transmission"]), ("owner", cats["Owner_Type"])):
        val = v[key]
        if val in opts:
            s[key] = val
    s.update(year=v["year"], km=v["km"], engine=v["engine"], power=v["power"], seats=v["seats"], ask=v["ask"])


# ═════════════════════════════ HERO ═════════════════════════════
LOGO = ('<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#fff" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M5 16l1.5-5a2 2 0 0 1 1.9-1.4h7.2a2 2 0 0 1 1.9 1.4L19 16"/>'
        '<rect x="3" y="16" width="18" height="4" rx="1.5"/><circle cx="7.5" cy="18" r=".6"/><circle cx="16.5" cy="18" r=".6"/></svg>')

st.markdown(H(f"""
<div class="nav rise"><div class="brand"><div class="logo">{LOGO}</div>
<div class="brand-name">AutoWorth<em>AI</em></div></div>
<div class="nav-pill"><i class="dot"></i> Model online · XGBoost</div></div>
<div class="hero">
<div class="eyebrow rise" style="--d:.05s">USED-CAR PRICE INTELLIGENCE</div>
<h1 class="rise" style="--d:.12s">Know what a used car is <span class="grad">really worth</span>.</h1>
<p class="rise" style="--d:.2s">Predict the fair market price, see if the seller's ask is fair, and get a data-backed offer range before you negotiate.</p>
<div class="stats rise" style="--d:.28s">
<div class="stat"><b>{cnt(90.6, 1)}%</b><small>R² score (test)</small></div>
<div class="stat"><b>{cnt(1.39, 2)}</b><small>Mean error · Lakh</small></div>
<div class="stat"><b>{cnt(7)}</b><small>Models compared</small></div>
<div class="stat"><b>{cnt(5874)}</b><small>Cars in training data</small></div>
</div></div>"""), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["💰  Price Check", "📊  Model Insights", "ℹ️  How it works"])

# ═════════════════════════════ TAB 1 ═════════════════════════════
with tab1:
    left, right = st.columns([1, 1.25], gap="large")

    with left:
        with st.container(border=True, key="formcard"):
            st.markdown('<div class="sec">Quick start</div>', unsafe_allow_html=True)
            pc = st.columns(len(PRESETS))
            for i, (label, brand_p, kw, _) in enumerate(PRESETS):
                pc[i].button(label, key=f"preset{i}", on_click=apply_preset, args=(i,),
                             disabled=pick_name(brand_p, kw) is None)

            st.markdown('<div class="sec" style="margin-top:18px">Car details</div>', unsafe_allow_html=True)
            brand = st.selectbox("Brand", brands, key="brand",
                                 index=brands.index("Hyundai") if "Hyundai" in brands else 0)
            name = st.selectbox("Model / variant", [n for n in names if brand_of(n) == brand], key=f"name_{brand}")
            c1, c2 = st.columns(2)
            location = c1.selectbox("City", locations, key="loc")
            year = c2.slider("Year", 1998, 2019, 2015, key="year")
            c1, c2 = st.columns(2)
            fuel = c1.selectbox("Fuel", cats["Fuel_Type"], key="fuel")
            trans = c2.selectbox("Transmission", cats["Transmission"], key="trans")
            c1, c2 = st.columns(2)
            owner = c1.selectbox("Owner", cats["Owner_Type"], key="owner")
            seats = c2.selectbox("Seats", [2, 4, 5, 6, 7, 8, 9, 10], index=2, key="seats")
            km = st.number_input("Kilometers driven", 500, 500_000, 50_000, step=1_000, key="km")
            c1, c2 = st.columns(2)
            engine = c1.slider("Engine (CC)", 600, 5000, 1200, step=50, key="engine")
            power = c2.slider("Power (bhp)", 35, 560, 90, step=5, key="power")

            st.markdown('<div class="sec" style="margin-top:14px">Seller\'s asking price</div>', unsafe_allow_html=True)
            asking = st.number_input("Asking price (Lakh)", 0.5, 300.0, 5.0, step=0.25, key="ask")

    car = pd.DataFrame([{
        "Name": name, "Location": location, "Year": year, "Kilometers_Driven": km,
        "Fuel_Type": fuel, "Transmission": trans, "Owner_Type": owner,
        "Engine": engine, "Power": float(power), "Seats": float(seats),
    }])[features]
    pred = max(float(model.predict(car)[0]), 0.3)
    lower, upper = max(0.0, pred - margin), pred + margin
    n = negotiate_price(asking, pred)
    color, icon, vtext = VERDICTS[n["label"]]

    # --- custom SVG gauge: needle = asking price on a 0 … 2× predicted scale
    def pt(theta, r=120):
        a = math.radians(theta)
        return 150 - r * math.cos(a), 150 - r * math.sin(a)

    def arc(a0, a1, r=120):
        (x0, y0), (x1, y1) = pt(a0, r), pt(a1, r)
        return f"M{x0:.1f} {y0:.1f} A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}"

    theta = min(max(asking / (2 * pred), 0), 1) * 180
    zones = [("Underpriced", 0, 81, "#34d399"), ("Fair Price", 81, 99, "#38bdf8"), ("Overpriced", 99, 180, "#fb7185")]
    zone_svg = "".join(
        f'<path d="{arc(a0, a1)}" stroke="{c}" stroke-width="18" fill="none" opacity="{1 if lbl == n["label"] else .22}"/>'
        for lbl, a0, a1, c in zones)
    tx0, ty0 = pt(90, 100)
    tx1, ty1 = pt(90, 140)
    gauge = f"""
    <svg viewBox="0 0 300 222" xmlns="http://www.w3.org/2000/svg">
    <path d="{arc(0, 180)}" stroke="rgba(255,255,255,.06)" stroke-width="26" fill="none"/>
    {zone_svg}
    <line x1="{tx0:.1f}" y1="{ty0:.1f}" x2="{tx1:.1f}" y2="{ty1:.1f}" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
    <text x="150" y="16" text-anchor="middle" fill="#8b97ad" font-size="11" font-family="DM Sans">Predicted {pred:.2f} L</text>
    <g class="needle" style="transform:rotate({theta - 90:.1f}deg)">
      <line x1="150" y1="150" x2="150" y2="58" stroke="#fff" stroke-width="3.5" stroke-linecap="round"/>
      <circle cx="150" cy="150" r="10" fill="{color}"/><circle cx="150" cy="150" r="4" fill="#070b16"/></g>
    <text x="30" y="172" text-anchor="middle" fill="#66738c" font-size="11" font-family="DM Sans">0</text>
    <text x="270" y="172" text-anchor="middle" fill="#66738c" font-size="11" font-family="DM Sans">{2 * pred:.1f}</text>
    <text x="150" y="200" text-anchor="middle" fill="#fff" font-size="30" font-weight="800" font-family="Sora">{asking:.2f} L</text>
    <text x="150" y="217" text-anchor="middle" fill="#8b97ad" font-size="10.5" letter-spacing="1.5" font-family="DM Sans">ASKING PRICE</text>
    </svg>"""

    top = max(upper, asking) * 1.15
    p = lambda v: min(max(v / top * 100, 0), 100)

    with right:
        st.markdown(H(f"""
        <div class="grid3 rise">
        <div class="kpi"><small>Predicted price</small><b style="color:var(--cy)">{cnt(pred, 2)} L</b><i>≈ ₹{pred * 1e5:,.0f}</i></div>
        <div class="kpi"><small>Fair range · 90%</small><b style="color:#a78bfa">{lower:.1f}–{upper:.1f}</b><i>Lakh · ±{margin:.2f}</i></div>
        <div class="kpi"><small>Gap vs asking</small><b style="color:{color}">{n['pct']:+.1f}%</b><i>{n['diff']:+.2f} Lakh</i></div>
        </div>
        <div class="verdict rise" style="--c:{color};--d:.08s">{gauge}
        <div class="v-txt"><span class="badge">{icon} Verdict</span><h3>{n['label']}</h3><p>{vtext}</p></div></div>
        <div class="card rise" style="--d:.14s"><div class="sec">Where the ask sits in the fair range</div>
        <div class="track"><div class="band" style="left:{p(lower)}%;width:{p(upper) - p(lower)}%"></div>
        <div class="pin" style="left:{p(pred)}%;background:#fff"></div>
        <div class="pin-l" style="left:{p(pred)}%;top:-32px">Predicted {pred:.2f}</div>
        <div class="pin" style="left:{p(asking)}%;background:{color}"></div>
        <div class="pin-l" style="left:{p(asking)}%;top:28px;color:{color}">Asking {asking:.2f}</div></div></div>
        <div class="card rise" style="--d:.2s;--c:{color}"><div class="sec">Negotiation plan</div>
        <div class="steps">
        <div class="step"><small>1 · Open at</small><b>{n['min_offer']:.2f} L</b></div>
        <div class="step"><small>2 · Aim for</small><b>{n['max_offer']:.2f} L</b></div>
        <div class="step"><small>3 · Walk away above</small><b>{min(asking, upper):.2f} L</b></div></div>
        <div class="advice">💡 {n['advice']}</div></div>"""), unsafe_allow_html=True)

# ═════════════════════════════ TAB 2 ═════════════════════════════
with tab2:
    perf = pd.DataFrame([  # numbers copied from the notebook outputs
        ("XGBoost", 99.10, 90.60, 90.44, 1.37, 1.392),
        ("Extra Trees", 100.00, 88.96, 89.32, 3.09, 1.489),
        ("CatBoost", 95.10, 87.95, 88.41, 3.12, 1.852),
        ("Gradient Boosting", 94.90, 87.38, 88.34, 2.31, 1.949),
        ("Random Forest", 98.45, 87.32, 88.50, 3.02, 1.580),
        ("Decision Tree", 100.00, 77.78, 81.32, 1.84, 2.035),
        ("Linear Regression", 68.49, 67.05, 63.08, 8.45, 3.954),
    ], columns=["Model", "Train", "Test", "CV", "CVstd", "MAE"])

    rows = "".join(
        f'<div class="lb {"win" if r.Model == "XGBoost" else ""}"><div class="rk">{i + 1}</div>'
        f'<div><b>{r.Model}</b>{"<span class=tag>CHAMPION</span>" if r.Model == "XGBoost" else ""}</div>'
        f'<div class="bar"><i style="width:{r.Test}%"></i></div><div class="v">{r.Test:.1f}%</div>'
        f'<div class="m">MAE {r.MAE:.2f}</div></div>' for i, r in enumerate(perf.itertuples()))
    st.markdown(H(f'<div class="card rise"><div class="sec">Leaderboard · test R²</div>{rows}</div>'), unsafe_allow_html=True)

    layout = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=380,
                  font=dict(family="DM Sans", color="#cbd5e1"), margin=dict(l=0, r=10, t=10, b=0),
                  xaxis=dict(gridcolor="rgba(255,255,255,.06)"), yaxis=dict(gridcolor="rgba(255,255,255,.06)"))
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="sec">Train vs test R² — overfitting check</div>', unsafe_allow_html=True)
        f1 = go.Figure()
        f1.add_bar(x=perf.Model, y=perf.Train, name="Train", marker_color="#475569")
        f1.add_bar(x=perf.Model, y=perf.Test, name="Test", marker_color="#22d3ee")
        f1.update_layout(**layout, barmode="group", legend=dict(orientation="h", y=1.1))
        f1.update_yaxes(range=[50, 102])
        st.plotly_chart(f1, **STRETCH, config={"displayModeBar": False})
    with b:
        st.markdown('<div class="sec">5-fold cross-validation R² (mean ± std)</div>', unsafe_allow_html=True)
        s = perf.sort_values("CV")
        f2 = go.Figure(go.Bar(x=s.CV, y=s.Model, orientation="h",
                              error_x=dict(type="data", array=s.CVstd, color="#a78bfa"),
                              marker_color=["#8b5cf6" if m == "XGBoost" else "#475569" for m in s.Model]))
        f2.update_layout(**layout)
        f2.update_xaxes(range=[50, 100])
        st.plotly_chart(f2, **STRETCH, config={"displayModeBar": False})
    st.caption("XGBoost was selected: highest test R², lowest error, and the most stable cross-validation (std 1.37%).")

# ═════════════════════════════ TAB 3 ═════════════════════════════
with tab3:
    steps = [
        ("Clean", "Drop sparse columns, convert Engine (CC) and Power (bhp) to numbers, remove missing rows."),
        ("Encode", "One-hot encode name, city, fuel type, transmission and owner type."),
        ("Predict", "An XGBoost regressor estimates the fair market price in Lakh."),
        ("Classify", "Ask more than 10% above the prediction is Overpriced, more than 10% below is Underpriced."),
        ("Negotiate", "Suggests an offer range between 95% and 100% of the predicted price, capped at the ask."),
        ("Quantify doubt", "The 90th-percentile cross-validated error forms the ± fair-price band."),
    ]
    cards = "".join(f'<div class="card rise" style="--d:{i * .06:.2f}s"><div class="n">{i + 1}</div><b>{t}</b><p>{d}</p></div>'
                    for i, (t, d) in enumerate(steps))
    st.markdown(H(f'<div class="how">{cards}</div>'), unsafe_allow_html=True)
    st.markdown(H("""<div class="card"><div class="sec">Good to know</div>
    <p style="color:var(--mut);margin:0;line-height:1.6">Prices are in <b style="color:#fff">Indian Lakh</b> (1 Lakh = ₹100,000) and the model learned from
    listings between 1998 and 2019. It cannot see accident history, tyre or engine condition, so treat the result as a reference point,
    not a replacement for a physical inspection.</p></div>
    <div class="empty">AutoWorth AI · built with XGBoost &amp; Streamlit</div>"""), unsafe_allow_html=True)
