import json
import math
import time
from datetime import datetime
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.joblib"
SCHEMA_PATH = BASE_DIR / "outputs" / "input_schema.json"

st.set_page_config(
    page_title="RiskGuard · Customer Risk Assessment",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def H(html: str) -> str:
    """Flatten HTML so Markdown never mistakes indented lines for a code block."""
    return " ".join(line.strip() for line in html.strip().splitlines())


# ----------------------------------------------------------------------------
# Illustrations (inline SVG)
# ----------------------------------------------------------------------------
HERO_SVG = """
<svg viewBox="0 0 240 200" xmlns="http://www.w3.org/2000/svg" class="art">
  <g class="float">
    <path d="M120 14 L196 42 V104 C196 150 160 178 120 190 C80 178 44 150 44 104 V42 Z"
          fill="#fff" stroke="#0F2A2E" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="68" y1="70" x2="172" y2="70" stroke="#D6E0DE" stroke-width="1.5"/>
    <line x1="68" y1="100" x2="172" y2="100" stroke="#D6E0DE" stroke-width="1.5"/>
    <line x1="68" y1="130" x2="172" y2="130" stroke="#D6E0DE" stroke-width="1.5"/>
    <polyline class="draw" points="72,138 96,118 118,126 140,92 168,70" fill="none"
              stroke="#0E9F6E" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle class="end-dot" cx="168" cy="70" r="7" fill="#E8452C"/>
  </g>
  <rect x="8" y="150" width="26" height="26" rx="6" fill="#F2A81D" opacity=".9" class="tilt"/>
  <circle cx="218" cy="150" r="9" fill="#0E9F6E" opacity=".25"/>
</svg>
"""

EMPTY_SVG = """
<svg viewBox="0 0 160 120" xmlns="http://www.w3.org/2000/svg" class="art small">
  <rect x="20" y="22" width="120" height="78" rx="10" fill="#fff" stroke="#D6E0DE" stroke-width="2"/>
  <rect x="34" y="38" width="46" height="8" rx="4" fill="#D6E0DE"/>
  <rect x="34" y="56" width="92" height="8" rx="4" fill="#E6EEEC"/>
  <rect x="34" y="72" width="70" height="8" rx="4" fill="#E6EEEC"/>
  <circle class="end-dot" cx="124" cy="42" r="6" fill="#0E9F6E"/>
</svg>
"""

# ----------------------------------------------------------------------------
# Styling: light, report-style look
# ----------------------------------------------------------------------------
STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Manrope:wght@400;600;700;800&display=swap');

@property --num { syntax: '<integer>'; inherits: false; initial-value: 0; }

:root {
    --bg: #EDF1F0; --card: #FFFFFF; --ink: #0F2A2E; --muted: #5E7378; --line: #D6E0DE;
    --emerald: #0E9F6E; --vermilion: #E8452C; --amber: #F2A81D;
}

html, body, .stApp { font-family: 'Manrope', sans-serif; color: var(--ink); }
.stApp { background-color: var(--bg); background-image: radial-gradient(#D3DDDB 1px, transparent 1px); background-size: 22px 22px; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { padding-top: 1.4rem; max-width: 1120px; }

h1, h2, h3, h4, h5 { font-family: 'DM Serif Display', serif !important; font-weight: 400 !important; color: var(--ink) !important; letter-spacing: -0.01em; }
.stMarkdown p, .stMarkdown li { color: var(--ink); }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: var(--ink) !important; font-weight: 700; font-size: .9rem; }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] svg { color: var(--muted); }

/* Top bar */
.topbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 26px; }
.brand { display: flex; align-items: center; gap: 10px; font-family: 'DM Serif Display', serif; font-size: 1.5rem; color: var(--ink); }
.status { display: inline-flex; align-items: center; gap: 8px; background: var(--card); border: 1px solid var(--line); border-radius: 999px; padding: 6px 14px; font-size: .84rem; font-weight: 700; color: var(--ink); }
.status i { width: 8px; height: 8px; border-radius: 50%; background: var(--emerald); animation: livepulse 1.8s infinite; }

/* Headline */
.headline { display: flex; align-items: center; justify-content: space-between; gap: 24px; margin-bottom: 26px; }
.headline .h { font-family: 'DM Serif Display', serif; font-size: 3rem; line-height: 1.08; color: var(--ink); max-width: 640px; }
.headline .lead { margin-top: 14px; color: var(--muted); font-size: 1.08rem; line-height: 1.55; max-width: 560px; }
.headline .art-wrap { width: 230px; flex-shrink: 0; }
svg.art { width: 100%; height: auto; overflow: visible; display: block; }
svg.art.small { max-width: 160px; margin: 0 auto; }

/* Containers and cards */
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--card); border-radius: 16px !important; border-color: var(--line) !important; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 22px 24px; margin-bottom: 16px; animation: fadein .35s ease both; }
.card.center { text-align: center; }
.sec { font-family: 'DM Serif Display', serif; font-size: 1.35rem; color: var(--ink); margin: 2px 0 2px 0; }
.sub { color: var(--muted); font-size: .92rem; margin-bottom: 12px; }
.empty { text-align: center; padding: 30px 24px; }
.empty .sub { max-width: 360px; margin: 6px auto 0 auto; }

/* Inputs */
div[data-baseweb="input"], div[data-baseweb="base-input"] { background: #F7FAF9 !important; border-radius: 10px !important; }
div[data-baseweb="input"] { border: 1px solid var(--line) !important; }
div[data-baseweb="input"]:focus-within { border-color: var(--emerald) !important; box-shadow: 0 0 0 3px rgba(14,159,110,.2); }
input, textarea { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
button[data-testid="stNumberInputStepDown"], button[data-testid="stNumberInputStepUp"] { background: transparent !important; color: var(--muted) !important; }
div[data-baseweb="select"] > div { background: #F7FAF9 !important; border: 1px solid var(--line) !important; border-radius: 10px !important; color: var(--ink) !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] div { color: var(--ink); }
[data-baseweb="popover"] ul { background: #fff !important; }
[data-baseweb="popover"] li { color: var(--ink) !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--emerald) !important; box-shadow: 0 0 0 4px rgba(14,159,110,.2); }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--muted) !important; }
[data-testid="stFileUploader"] section { background: #fff; border: 1.5px dashed var(--line); border-radius: 14px; }
[data-testid="stExpander"] details { background: var(--card); border: 1px solid var(--line) !important; border-radius: 14px; }
[data-testid="stExpander"] summary p { color: var(--ink) !important; font-weight: 700; }
[data-testid="stRadio"] label p { color: var(--ink) !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: #fff; color: var(--ink); border: 1px solid var(--line);
    border-radius: 10px; font-weight: 700; transition: all .16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--ink); color: var(--ink); }
button[data-testid="stBaseButton-primary"], button[kind="primary"] {
    background: var(--ink) !important; color: #fff !important; border: none !important;
    padding: .75rem 1.2rem; font-size: 1.02rem; letter-spacing: .01em;
}
button[data-testid="stBaseButton-primary"] p, button[kind="primary"] p { color: #fff !important; }
button[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover { background: var(--emerald) !important; transform: translateY(-1px); }

/* Tabs as a pill switch (attribute selectors work across Streamlit versions) */
[role="tablist"] { background: var(--card) !important; border: 1px solid var(--line) !important; border-radius: 999px !important; padding: 4px !important; gap: 2px !important; width: fit-content !important; margin-bottom: 14px !important; box-shadow: none !important; }
[role="tab"] { border-radius: 999px !important; padding: 8px 20px !important; height: auto !important; background: transparent !important; }
[role="tab"], [role="tab"] * { color: var(--muted) !important; }
[role="tab"] p { font-weight: 700 !important; }
[role="tab"][aria-selected="true"] { background: var(--ink) !important; }
[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] * { color: #fff !important; }
[role="tab"] > div:not([data-testid]), [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

/* Force light colors on native widgets, whatever theme Streamlit is using */
.stApp { color-scheme: light; }
[data-testid="stHeader"] *, [data-testid="stToolbar"] * { color: var(--ink) !important; }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { color: var(--muted) !important; stroke: var(--muted) !important; }
.st-key-profile_card { border: 1px solid var(--line) !important; border-radius: 16px !important; background: var(--card) !important; }
[data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInput"] [role="group"] {
    background: #F7FAF9 !important; border: 1px solid var(--line) !important; border-radius: 10px !important; box-shadow: none !important; }
[data-testid="stSelectbox"] [role="group"]:focus-within, [data-testid="stNumberInput"] [role="group"]:focus-within { border-color: var(--emerald) !important; box-shadow: 0 0 0 3px rgba(14,159,110,.2) !important; }
[data-testid="stSelectbox"] input, [data-testid="stNumberInput"] input { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; background: transparent !important; }
[data-testid="stSelectbox"] svg, [data-testid="stNumberInput"] svg { color: var(--muted) !important; fill: var(--muted) !important; }
[data-testid="stSelectbox"] button, [data-testid="stNumberInput"] button { background: transparent !important; color: var(--muted) !important; }
[role="listbox"], [role="listbox"] ul { background: #fff !important; border: 1px solid var(--line) !important; border-radius: 10px !important; }
[role="option"], [role="option"] * { background: #fff; color: var(--ink) !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: #EDF1F0 !important; }
[data-testid="stSlider"] [role="group"] { filter: hue-rotate(165deg); }
[data-testid="stSliderThumbValue"] *, [data-testid="stSliderTickBar"] * { color: var(--muted) !important; }
[data-testid="stExpander"] summary *, [data-testid="stRadio"] * { color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploader"] section { background: #fff !important; border: 1.5px dashed var(--line) !important; border-radius: 14px !important; }
[data-testid="stFileUploaderDropzone"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button { background: #fff !important; border: 1px solid var(--line) !important; }
[data-testid="stFileUploaderDropzone"] button * { color: var(--ink) !important; }
[data-testid="stAlert"] { background: #fff !important; border: 1px solid var(--line) !important; border-radius: 12px !important; }
[data-testid="stAlert"] * { color: var(--ink) !important; }
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondary"] * { color: var(--ink) !important; }
[data-testid="stBaseButton-secondary"] { background: #fff !important; border: 1px solid var(--line) !important; }
[data-testid="stBaseButton-primary"] * { color: #fff !important; }

/* Stamp + ring */
.stamp { display: inline-block; font-weight: 800; font-size: 1.5rem; letter-spacing: .14em; padding: 8px 20px; border: 4px solid; border-radius: 8px; transform: rotate(-6deg); margin: 6px 0 18px 0; }
.stamp.high { color: var(--vermilion); border-color: var(--vermilion); }
.stamp.low { color: var(--emerald); border-color: var(--emerald); }
.ring { position: relative; width: 190px; height: 190px; margin: 0 auto; }
.ring svg { width: 100%; height: 100%; display: block; }
.ring-num { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.pct { font-family: 'DM Serif Display', serif; font-size: 2.6rem; line-height: 1; color: var(--ink); counter-reset: num var(--num); }
.pct::before { content: counter(num) "%"; }
.ring-cap { color: var(--muted); font-size: .8rem; margin-top: 4px; }
.arc { stroke-dasharray: 100 100; }
.arc.high { stroke: var(--vermilion); }
.arc.watch { stroke: var(--amber); }
.arc.low { stroke: var(--emerald); }
.verdict-note { color: var(--muted); font-size: .94rem; margin-top: 14px; line-height: 1.5; }

/* Diverging drivers */
.dv-head { display: grid; grid-template-columns: 1fr 1.5fr 64px; gap: 10px; font-size: .76rem; color: var(--muted); margin-bottom: 4px; }
.dv-head .mid { display: flex; justify-content: space-between; }
.dv { display: grid; grid-template-columns: 1fr 1.5fr 64px; gap: 10px; align-items: center; padding: 9px 0; border-top: 1px solid var(--line); font-size: .92rem; font-weight: 600; }
.dv .track { position: relative; height: 12px; }
.dv .track::before { content: ""; position: absolute; left: 50%; top: -5px; bottom: -5px; width: 2px; background: var(--line); }
.dv .track i { position: absolute; top: 0; height: 100%; border-radius: 6px; animation: growx .9s cubic-bezier(.2,.8,.2,1) both; }
.dv .track i.up { left: 50%; background: var(--vermilion); transform-origin: left; border-radius: 0 6px 6px 0; }
.dv .track i.down { right: 50%; background: var(--emerald); transform-origin: right; border-radius: 6px 0 0 6px; }
.dv .val { text-align: right; font-weight: 800; font-size: .85rem; }
.dv .val.up { color: var(--vermilion); }
.dv .val.down { color: var(--emerald); }

/* Risk zones */
.zones { position: relative; display: flex; height: 34px; border-radius: 10px; overflow: visible; margin: 22px 0 8px 0; }
.zones .z { display: flex; align-items: center; justify-content: center; font-size: .76rem; font-weight: 800; color: #fff; }
.zones .z.low { background: var(--emerald); border-radius: 10px 0 0 10px; }
.zones .z.watch { background: var(--amber); color: #3A2A00; }
.zones .z.high { background: var(--vermilion); border-radius: 0 10px 10px 0; }
.zones .mark { position: absolute; top: -9px; width: 4px; height: 52px; background: var(--ink); border-radius: 3px; transform: translateX(-50%); box-shadow: 0 0 0 3px rgba(255,255,255,.9); }
.zone-foot { display: flex; justify-content: space-between; font-size: .78rem; color: var(--muted); }
.tiles { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 16px; }
.tile { background: #F7FAF9; border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; }
.tile .k { color: var(--muted); font-size: .8rem; font-weight: 700; }
.tile .v { font-family: 'DM Serif Display', serif; font-size: 1.7rem; color: var(--ink); line-height: 1.2; }
.tile.hi .v { color: var(--vermilion); }
.tile.lo .v { color: var(--emerald); }
.note { margin-top: 12px; padding: 10px 14px; border-radius: 10px; background: #FFF4DB; color: #5C4200; font-size: .88rem; font-weight: 600; }

/* Scoring animation */
.prog { height: 8px; border-radius: 6px; background: #E3EAE8; overflow: hidden; margin: 12px 0 16px 0; }
.prog i { display: block; height: 100%; width: 100%; background: var(--emerald); transform-origin: left; animation: fillbar 1.3s cubic-bezier(.4,0,.2,1) both; }
.steps { list-style: none; padding: 0; margin: 0; }
.steps li { display: flex; gap: 10px; align-items: center; padding: 5px 0; color: var(--muted); font-weight: 600; opacity: .35; animation: stepin .4s ease forwards; animation-delay: var(--d); }
.steps li::before { content: "✓"; width: 22px; height: 22px; border-radius: 50%; background: var(--emerald); color: #fff; display: inline-flex; align-items: center; justify-content: center; font-size: .8rem; }

/* HTML tables */
.tablewrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; background: var(--card); margin-bottom: 12px; }
table.rt { border-collapse: collapse; width: 100%; font-size: .88rem; }
table.rt th { text-align: left; padding: 10px 14px; background: #F2F6F5; color: var(--muted); font-weight: 800; font-size: .78rem; white-space: nowrap; border-bottom: 1px solid var(--line); }
table.rt td { padding: 9px 14px; border-bottom: 1px solid #EBF0EF; color: var(--ink); white-space: nowrap; }
table.rt tr:last-child td { border-bottom: none; }
.chip { display: inline-block; padding: 2px 10px; border-radius: 999px; font-weight: 800; font-size: .78rem; }
.chip.high { background: #FDE4DF; color: #A82A15; }
.chip.low { background: #D9F4E8; color: #0A6B4A; }
.pbar { display: flex; align-items: center; gap: 8px; min-width: 130px; }
.pbar span { flex: 1; height: 8px; border-radius: 5px; background: #E3EAE8; overflow: hidden; }
.pbar span i { display: block; height: 100%; border-radius: 5px; }
.pbar b { font-size: .8rem; min-width: 38px; text-align: right; }

/* Animations */
.float { animation: float 4.5s ease-in-out infinite; }
.draw { stroke-dasharray: 140; animation: draw 5s ease-in-out infinite; }
.end-dot { animation: dotpulse 5s ease-in-out infinite; transform-origin: center; transform-box: fill-box; }
.tilt { animation: tilt 6s ease-in-out infinite; transform-origin: center; transform-box: fill-box; }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
@keyframes draw { 0% { stroke-dashoffset: 140; } 55%,90% { stroke-dashoffset: 0; } 100% { stroke-dashoffset: 140; } }
@keyframes dotpulse { 0%,45% { opacity: 0; transform: scale(.4); } 60% { opacity: 1; transform: scale(1.25); } 75%,90% { opacity: 1; transform: scale(1); } 100% { opacity: 0; } }
@keyframes tilt { 0%,100% { transform: rotate(-8deg); } 50% { transform: rotate(10deg); } }
@keyframes livepulse { 0% { box-shadow: 0 0 0 0 rgba(14,159,110,.55); } 100% { box-shadow: 0 0 0 10px rgba(14,159,110,0); } }
@keyframes fadein { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes growx { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes fillbar { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes stepin { to { opacity: 1; color: var(--ink); } }

@media (max-width: 760px) {
    .headline { flex-direction: column; align-items: flex-start; }
    .headline .h { font-size: 2.2rem; }
    .headline .art-wrap { display: none; }
    .dv, .dv-head { grid-template-columns: 1fr 1.2fr 56px; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
"""

# Two copies (A/B) of each result animation; alternating them makes the browser
# replay the animation on every new prediction.
DYNAMIC_CSS = ""
for s in "AB":
    DYNAMIC_CSS += f"""
@keyframes slam{s} {{ 0% {{ transform: scale(2.6) rotate(-16deg); opacity: 0; }} 55% {{ transform: scale(.94) rotate(-5deg); opacity: 1; }} 100% {{ transform: scale(1) rotate(-6deg); opacity: 1; }} }}
@keyframes arc{s} {{ from {{ stroke-dashoffset: 100; }} to {{ stroke-dashoffset: var(--off); }} }}
@keyframes count{s} {{ from {{ --num: 0; }} to {{ --num: var(--to-num); }} }}
@keyframes mark{s} {{ from {{ left: 0%; }} to {{ left: var(--to); }} }}
.stamp.p{s} {{ animation: slam{s} .6s cubic-bezier(.2,.9,.3,1.2) both; }}
.arc.p{s} {{ animation: arc{s} 1.4s cubic-bezier(.2,.8,.2,1) .15s both; }}
.pct.p{s} {{ animation: count{s} 1.4s cubic-bezier(.2,.8,.2,1) .15s both; }}
.mark.p{s} {{ animation: mark{s} 1.2s cubic-bezier(.2,.8,.2,1) both; }}
"""

st.markdown(f"<style>{STATIC_CSS}{DYNAMIC_CSS}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Load model + schema
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_schema():
    with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    schema = load_schema()
except Exception as error:
    st.error(f"Could not load the model or schema: {error}")
    st.caption(f"Expected files: `{MODEL_PATH}` and `{SCHEMA_PATH}`")
    st.stop()

FEATURES = list(schema.keys())


def pretty(name):
    return name.replace("_", " ").title()


def build_specs(schema_dict):
    """Turn the raw schema into safe, ready-to-use widget settings."""
    specs = {}
    for feature, cfg in schema_dict.items():
        if cfg.get("type") == "numeric":
            default = float(cfg.get("default", 0))
            lo = float(cfg.get("min", default))
            hi = float(cfg.get("max", default))
            if hi <= lo:
                lo, hi = default - 1, default + 1
            default = min(max(default, lo), hi)
            span = hi - lo
            whole = all(float(x).is_integer() for x in (lo, hi, default))
            if whole and span >= 5:
                step = 1.0
            else:
                step = 10 ** math.floor(math.log10(span / 100)) if span > 0 else 0.1
            specs[feature] = {"kind": "numeric", "lo": lo, "hi": hi, "default": default, "step": step}
        else:
            choices = list(cfg.get("choices", []))
            default = cfg.get("default", choices[0] if choices else "Unknown")
            if not choices:
                choices = [default]
            if default not in choices:
                choices.insert(0, default)
            specs[feature] = {"kind": "category", "choices": choices, "default": default}
    return specs


SPECS = build_specs(schema)
NUMERIC = [f for f in FEATURES if SPECS[f]["kind"] == "numeric"]
CATEGORICAL = [f for f in FEATURES if SPECS[f]["kind"] == "category"]
DEFAULT_ROW = {f: SPECS[f]["default"] for f in FEATURES}


def high_risk_probability(df):
    """High-risk probability for every row of df, as a list (or None)."""
    try:
        proba = model.predict_proba(df)
        classes = list(getattr(model, "classes_", [0, 1]))
        idx = classes.index(1) if 1 in classes else len(classes) - 1
        return [float(p) for p in proba[:, idx]]
    except Exception:
        pass
    try:
        score = model.decision_function(df)
        return [1 / (1 + math.exp(-float(z))) for z in score]
    except Exception:
        return None


def risk_drivers(row, base_prob, top=5):
    """Which inputs push the risk up or down compared with a typical customer."""
    rows, names = [], []
    for f in FEATURES:
        if row[f] != DEFAULT_ROW[f]:
            alt = dict(row)
            alt[f] = DEFAULT_ROW[f]
            rows.append(alt)
            names.append(f)
    if not rows:
        return []
    probs = high_risk_probability(pd.DataFrame(rows, columns=FEATURES))
    if probs is None:
        return []
    out = [(n, base_prob - p) for n, p in zip(names, probs)]
    out = [(n, d) for n, d in out if abs(d) >= 0.005]
    out.sort(key=lambda x: abs(x[1]), reverse=True)
    return out[:top]


def zone_of(p, thr):
    if p >= thr:
        return "high"
    if p >= 0.6 * thr:
        return "watch"
    return "low"


def html_table(df, thr, prob_col=None, chip_col=None, limit=100):
    shown = df.head(limit)
    head = "".join(f"<th>{escape(str(c))}</th>" for c in shown.columns)
    body = ""
    for _, r in shown.iterrows():
        tds = ""
        for c in shown.columns:
            v = r[c]
            if c == prob_col:
                p = float(v)
                z = {"high": "var(--vermilion)", "watch": "var(--amber)", "low": "var(--emerald)"}[zone_of(p, thr)]
                tds += (f'<td><div class="pbar"><span><i style="width:{p * 100:.0f}%;background:{z}"></i></span>'
                        f'<b>{p:.0%}</b></div></td>')
            elif c == chip_col:
                cls = "high" if str(v).lower().startswith("high") else "low"
                tds += f'<td><span class="chip {cls}">{escape(str(v))}</span></td>'
            elif isinstance(v, float):
                tds += f"<td>{v:.4g}</td>"
            else:
                tds += f"<td>{escape(str(v))}</td>"
        body += f"<tr>{tds}</tr>"
    html = f'<div class="tablewrap"><table class="rt"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    if len(df) > limit:
        html += f'<div class="sub">Showing the first {limit} of {len(df)} rows. Download the CSV for all rows.</div>'
    return H(html)


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
def key_of(feature):
    return f"in_{feature}"


for f in FEATURES:
    st.session_state.setdefault(key_of(f), SPECS[f]["default"])
st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("run_count", 0)


def use_typical():
    for f in FEATURES:
        st.session_state[key_of(f)] = SPECS[f]["default"]
    st.session_state["result"] = None


# ----------------------------------------------------------------------------
# Top bar + headline
# ----------------------------------------------------------------------------
st.markdown(
    H(f"""
    <div class="topbar">
      <div class="brand">
        <svg viewBox="0 0 40 40" width="34" height="34" xmlns="http://www.w3.org/2000/svg">
          <path d="M20 4 L34 10 V21 C34 29 27 35 20 37 C13 35 6 29 6 21 V10 Z" fill="#0F2A2E"/>
          <path d="M12 23 L17 18 L21 21 L28 13" fill="none" stroke="#0E9F6E" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        RiskGuard
      </div>
      <div class="status"><i></i> Model ready · {len(FEATURES)} inputs</div>
    </div>
    <div class="headline">
      <div>
        <div class="h">Know a customer's risk before you decide.</div>
        <div class="lead">Enter the customer's details to see the chance of High Risk,
        where it falls on the risk scale, and which inputs move it most.</div>
      </div>
      <div class="art-wrap">{HERO_SVG}</div>
    </div>
    """),
    unsafe_allow_html=True,
)

with st.expander("⚙️ Settings"):
    s1, s2, s3 = st.columns([2, 1.4, 1])
    threshold = s1.slider(
        "High-risk threshold", 0.05, 0.95, 0.50, 0.05,
        help="A customer is marked High Risk when the probability reaches this value. "
             "Lower it to catch more risky customers (more false alarms). Raise it to be stricter.",
    )
    input_style = s2.radio("Numeric inputs", ["Sliders", "Number boxes"], horizontal=True)
    s3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    s3.button("↺ Typical values", on_click=use_typical, use_container_width=True,
              help="Reset every field to the default value from the input schema.")

tab_assess, tab_bulk, tab_history, tab_guide = st.tabs(["Assess", "Bulk upload", "History", "Guide"])


# ----------------------------------------------------------------------------
# Assess tab
# ----------------------------------------------------------------------------
def render_inputs(features):
    cols = st.columns(3)
    for i, f in enumerate(features):
        spec = SPECS[f]
        col = cols[i % 3]
        if spec["kind"] == "numeric":
            hint = f"Allowed range: {spec['lo']:g} to {spec['hi']:g}"
            if input_style == "Sliders":
                col.slider(pretty(f), min_value=spec["lo"], max_value=spec["hi"],
                           step=spec["step"], key=key_of(f), format="%g", help=hint)
            else:
                col.number_input(pretty(f), min_value=spec["lo"], max_value=spec["hi"],
                                 step=spec["step"], key=key_of(f), format="%g", help=hint)
        else:
            col.selectbox(pretty(f), options=spec["choices"], key=key_of(f))


def ring_html(prob, thr, phase, zone):
    pct = round(prob * 100)
    off = 100 - pct
    theta = -math.pi / 2 + 2 * math.pi * thr
    x1, y1 = 70 + 46 * math.cos(theta), 70 + 46 * math.sin(theta)
    x2, y2 = 70 + 66 * math.cos(theta), 70 + 66 * math.sin(theta)
    return H(f"""
    <div class="ring">
      <svg viewBox="0 0 140 140" xmlns="http://www.w3.org/2000/svg">
        <circle cx="70" cy="70" r="54" fill="none" stroke="#E3EAE8" stroke-width="14" pathLength="100"/>
        <circle class="arc {zone} p{phase}" cx="70" cy="70" r="54" fill="none" stroke-width="14" stroke-linecap="round"
                pathLength="100" transform="rotate(-90 70 70)" style="stroke-dashoffset:{off}; --off:{off};"/>
        <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#0F2A2E" stroke-width="3" stroke-linecap="round"/>
      </svg>
      <div class="ring-num"><div class="pct p{phase}" style="--num:{pct}; --to-num:{pct};"></div>
      <div class="ring-cap">chance of high risk</div></div>
    </div>
    """)


with tab_assess:
    try:
        profile_box = st.container(border=True, key="profile_card")
    except TypeError:
        profile_box = st.container(border=True)
    with profile_box:
        st.markdown('<div class="sec">Customer profile</div><div class="sub">Set the details below. Hover the ? icon on any field to see its allowed range.</div>', unsafe_allow_html=True)
        if NUMERIC:
            render_inputs(NUMERIC)
        if CATEGORICAL:
            render_inputs(CATEGORICAL)
        predict = st.button("Assess risk", type="primary", use_container_width=True)

    values = {f: st.session_state[key_of(f)] for f in FEATURES}
    result_area = st.container()

    if predict:
        scan_slot = result_area.empty()
        scan_slot.markdown(
            H(f"""
            <div class="card">
              <div class="sec">Scoring this profile</div>
              <div class="prog"><i></i></div>
              <ul class="steps">
                <li style="--d:.1s">Reading {len(FEATURES)} inputs</li>
                <li style="--d:.5s">Applying the model</li>
                <li style="--d:.9s">Finding what moves the result</li>
              </ul>
            </div>
            """),
            unsafe_allow_html=True,
        )
        time.sleep(1.4)
        try:
            probs = high_risk_probability(pd.DataFrame([values], columns=FEATURES))
            if probs is None:
                raise ValueError("This model does not provide probabilities.")
            prob = probs[0]
            drivers = risk_drivers(values, prob)
            scan_slot.empty()
            st.session_state["run_count"] += 1
            st.session_state["result"] = {
                "prob": prob, "thr": threshold, "values": values,
                "drivers": drivers, "n": st.session_state["run_count"],
            }
            st.session_state["history"].append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Verdict": "High risk" if prob >= threshold else "Low risk",
                "High risk probability": round(prob, 4),
                "Threshold": threshold,
                **values,
            })
        except Exception as error:
            scan_slot.empty()
            st.session_state["result"] = None
            st.error(f"Prediction failed: {error}")

    with result_area:
        res = st.session_state["result"]
        if res is None:
            st.markdown(
                H(f"""
                <div class="card empty">
                  {EMPTY_SVG}
                  <div class="sec" style="margin-top:10px;">No assessment yet</div>
                  <div class="sub">Fill in the profile above and press Assess risk.
                  Your report will appear here.</div>
                </div>
                """),
                unsafe_allow_html=True,
            )
        else:
            prob, thr = res["prob"], res["thr"]
            phase = "AB"[res["n"] % 2]
            zone = zone_of(prob, thr)
            is_high = prob >= thr
            pct = round(prob * 100)

            ca, cb, cc = st.columns([1, 1.15, 1], gap="medium")

            with ca:
                label = "HIGH RISK" if is_high else "LOW RISK"
                cls = "high" if is_high else "low"
                note = ("Review this customer closely before taking any decision."
                        if is_high else "The model sees no strong risk signal for this profile.")
                st.markdown(
                    H(f"""
                    <div class="card center">
                      <div class="stamp {cls} p{phase}">{label}</div>
                      {ring_html(prob, thr, phase, zone)}
                      <div class="verdict-note">{note}</div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

            with cb:
                if res["drivers"]:
                    biggest = max(abs(d) for _, d in res["drivers"])
                    rows = ""
                    for name, delta in res["drivers"]:
                        direction = "up" if delta > 0 else "down"
                        width = max(4, round(abs(delta) / biggest * 50))
                        rows += (
                            f'<div class="dv"><span>{escape(pretty(name))}</span>'
                            f'<div class="track"><i class="{direction}" style="width:{width}%"></i></div>'
                            f'<span class="val {direction}">{delta * 100:+.1f} pts</span></div>'
                        )
                    body = (
                        '<div class="dv-head"><span></span><div class="mid"><span>lowers risk</span>'
                        f'<span>raises risk</span></div><span></span></div>{rows}'
                    )
                else:
                    body = '<div class="sub">All inputs match the typical values, so no single input stands out.</div>'
                st.markdown(
                    H(f"""
                    <div class="card">
                      <div class="sec">What moves this result</div>
                      <div class="sub">Change in risk compared with a typical customer.</div>
                      {body}
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

            with cc:
                lw = round(0.6 * thr * 100)
                ww = round(0.4 * thr * 100)
                hw = 100 - lw - ww
                at = max(1, min(99, pct))
                border = ""
                if abs(prob - thr) <= 0.08:
                    border = '<div class="note">Borderline: the probability is very close to the threshold.</div>'
                st.markdown(
                    H(f"""
                    <div class="card">
                      <div class="sec">Where it falls</div>
                      <div class="sub">Threshold is {thr:.0%}. Above it a customer is marked High Risk.</div>
                      <div class="zones">
                        <span class="z low" style="width:{lw}%">{"Low" if lw >= 14 else ""}</span>
                        <span class="z watch" style="width:{ww}%">{"Watch" if ww >= 14 else ""}</span>
                        <span class="z high" style="width:{hw}%">{"High" if hw >= 14 else ""}</span>
                        <i class="mark p{phase}" style="left:{at}%; --to:{at}%;"></i>
                      </div>
                      <div class="zone-foot"><span>0%</span><span>100%</span></div>
                      <div class="tiles">
                        <div class="tile hi"><div class="k">High risk</div><div class="v">{prob:.1%}</div></div>
                        <div class="tile lo"><div class="k">Low risk</div><div class="v">{1 - prob:.1%}</div></div>
                      </div>
                      {border}
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

            st.caption(
                "This is a model estimate, not a guarantee. Validate the model and threshold "
                "before using it for real credit or financial decisions."
            )

# ----------------------------------------------------------------------------
# Bulk upload tab
# ----------------------------------------------------------------------------
with tab_bulk:
    st.markdown('<div class="sec">Assess many customers at once</div><div class="sub">Upload a CSV with one row per customer. Extra columns are kept in the download.</div>', unsafe_allow_html=True)

    template = pd.DataFrame([DEFAULT_ROW], columns=FEATURES)
    st.download_button(
        "Download CSV template", template.to_csv(index=False).encode("utf-8"),
        file_name="risk_template.csv", mime="text/csv",
    )
    st.caption("Required columns: " + ", ".join(FEATURES))

    upload = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
        except Exception as error:
            st.error(f"Could not read this file: {error}")
            raw = None

        if raw is not None:
            missing = [f for f in FEATURES if f not in raw.columns]
            if missing:
                st.error("These required columns are missing: " + ", ".join(missing))
            else:
                data = raw.copy()
                for f in NUMERIC:
                    data[f] = pd.to_numeric(data[f], errors="coerce")
                bad = data[FEATURES].isna().any(axis=1)
                if bad.any():
                    st.warning(f"{int(bad.sum())} row(s) have empty or invalid values and were skipped.")
                good = data[~bad]
                if good.empty:
                    st.error("No valid rows to score.")
                else:
                    probs = high_risk_probability(good[FEATURES])
                    if probs is None:
                        st.error("This model does not provide probabilities.")
                    else:
                        out = good.copy()
                        out["high_risk_probability"] = [round(p, 4) for p in probs]
                        out["prediction"] = ["High risk" if p >= threshold else "Low risk" for p in probs]
                        n_high = int((out["prediction"] == "High risk").sum())
                        st.markdown(
                            H(f"""
                            <div class="tiles" style="grid-template-columns:repeat(3,1fr);margin-bottom:14px;">
                              <div class="tile"><div class="k">Customers scored</div><div class="v">{len(out)}</div></div>
                              <div class="tile hi"><div class="k">High risk</div><div class="v">{n_high}</div></div>
                              <div class="tile lo"><div class="k">Low risk</div><div class="v">{len(out) - n_high}</div></div>
                            </div>
                            """),
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            html_table(out, threshold, prob_col="high_risk_probability", chip_col="prediction"),
                            unsafe_allow_html=True,
                        )
                        st.download_button(
                            "Download results (CSV)", out.to_csv(index=False).encode("utf-8"),
                            file_name="risk_predictions.csv", mime="text/csv", type="primary",
                        )

# ----------------------------------------------------------------------------
# History tab
# ----------------------------------------------------------------------------
with tab_history:
    hist = st.session_state["history"]
    if not hist:
        st.markdown(
            H(f'<div class="card empty">{EMPTY_SVG}<div class="sec" style="margin-top:10px;">No assessments yet</div>'
              '<div class="sub">Every assessment you run is saved here for this session.</div></div>'),
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame(hist)
        n_high = int((df["Verdict"] == "High risk").sum())
        st.markdown(
            H(f"""
            <div class="tiles" style="grid-template-columns:repeat(3,1fr);margin-bottom:14px;">
              <div class="tile"><div class="k">Assessments</div><div class="v">{len(df)}</div></div>
              <div class="tile hi"><div class="k">High risk</div><div class="v">{n_high}</div></div>
              <div class="tile lo"><div class="k">Low risk</div><div class="v">{len(df) - n_high}</div></div>
            </div>
            """),
            unsafe_allow_html=True,
        )
        st.markdown(
            html_table(df.iloc[::-1], threshold, prob_col="High risk probability", chip_col="Verdict"),
            unsafe_allow_html=True,
        )
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download history (CSV)", df.to_csv(index=False).encode("utf-8"),
            file_name="riskguard_history.csv", mime="text/csv", use_container_width=True,
        )
        if d2.button("Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()

# ----------------------------------------------------------------------------
# Guide tab
# ----------------------------------------------------------------------------
with tab_guide:
    st.markdown("#### How to use RiskGuard")
    st.markdown(
        """
1. Set the customer details with sliders and dropdowns.
2. Press **Assess risk** to get the verdict, the probability ring and the report.
3. Use **Bulk upload** to score a whole CSV file at once.
4. Open **Settings** to make the alert stricter or more relaxed with the threshold.
        """
    )
    st.markdown("#### Reading the report")
    st.markdown(
        """
- **Stamp and ring**: the verdict, and the model's probability that the customer is High Risk. The dark tick on the ring is your threshold.
- **What moves this result**: each bar shows how the probability would change if that input had its typical value. Bars to the right raise the risk, bars to the left lower it.
- **Where it falls**: the scale is split into Low, Watch and High zones around your threshold. The dark marker shows this customer.
- **Borderline**: the probability is within a few points of the threshold, so treat the verdict with care.
        """
    )
    st.caption("This tool gives a model estimate, not a guarantee. Do not use it alone for real credit or financial decisions.")
