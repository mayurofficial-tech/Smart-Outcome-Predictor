import json
import math
from datetime import datetime
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
SCHEMA_PATH = BASE_DIR / "outputs" / "input_schema.json"

# The models in this project were saved with these library versions.
# They must match in requirements.txt, or loading the models can fail.
TRAINED_WITH = {"scikit-learn": "1.9.1", "xgboost": "3.2.0"}

st.set_page_config(
    page_title="Smart Outcome Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def H(html: str) -> str:
    """Flatten HTML so Markdown never mistakes indented lines for a code block."""
    return " ".join(line.strip() for line in html.strip().splitlines())


# ----------------------------------------------------------------------------
# Illustrations
# ----------------------------------------------------------------------------
HERO_SVG = """
<svg viewBox="0 0 240 190" xmlns="http://www.w3.org/2000/svg" class="art">
  <polygon class="twinkle" points="30,40 34,52 46,56 34,60 30,72 26,60 14,56 26,52" fill="#FFC93C" stroke="#1E1B4B" stroke-width="2.5" stroke-linejoin="round"/>
  <polygon class="twinkle t2" points="214,30 217,38 225,41 217,44 214,52 211,44 203,41 211,38" fill="#FF6B6B" stroke="#1E1B4B" stroke-width="2" stroke-linejoin="round"/>
  <g class="float">
    <path d="M66 98 V138 C66 152 92 164 120 164 C148 164 174 152 174 138 V98 L120 122 Z" fill="#FFC93C" stroke="#1E1B4B" stroke-width="4" stroke-linejoin="round"/>
    <polygon points="120,36 214,76 120,116 26,76" fill="#6D4AFF" stroke="#1E1B4B" stroke-width="4" stroke-linejoin="round"/>
    <g class="tassel">
      <line x1="196" y1="80" x2="196" y2="126" stroke="#1E1B4B" stroke-width="4" stroke-linecap="round"/>
      <circle cx="196" cy="134" r="8" fill="#FF6B6B" stroke="#1E1B4B" stroke-width="3.5"/>
    </g>
  </g>
</svg>
"""

EMPTY_SVG = HERO_SVG.replace('class="art"', 'class="art small"')

# ----------------------------------------------------------------------------
# Styling: bold outlines, hard shadows, violet + sun yellow
# ----------------------------------------------------------------------------
STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=Figtree:wght@400;600;700;800&display=swap');

@property --num { syntax: '<integer>'; inherits: false; initial-value: 0; }

:root {
    --bg: #F4F1FF; --card: #FFFFFF; --ink: #1E1B4B; --muted: #62608A; --line: #DDD8F5;
    --violet: #6D4AFF; --sun: #FFC93C; --coral: #FF6B6B; --mint: #2BC48A;
}

html, body, .stApp { font-family: 'Figtree', sans-serif; color: var(--ink); }
.stApp { background:
    radial-gradient(620px 320px at 8% -4%, #E4DBFF 0%, transparent 70%),
    radial-gradient(520px 320px at 100% 0%, #FFEFC2 0%, transparent 70%),
    var(--bg); }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { padding-top: 1.4rem; max-width: 1180px; }

h1, h2, h3, h4, h5 { font-family: 'Bricolage Grotesque', sans-serif !important; font-weight: 700 !important; color: var(--ink) !important; letter-spacing: -0.01em; }
.stMarkdown p, .stMarkdown li { color: var(--ink); }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: var(--ink) !important; font-weight: 700; font-size: .9rem; }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }

/* Top bar + headline */
.topbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; }
.brand { display: flex; align-items: center; gap: 10px; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.35rem; color: var(--ink); }
.status { display: inline-flex; align-items: center; gap: 8px; background: var(--sun); border: 2px solid var(--ink); border-radius: 999px; padding: 5px 14px; font-size: .84rem; font-weight: 800; color: var(--ink); box-shadow: 3px 3px 0 var(--ink); }
.status i { width: 8px; height: 8px; border-radius: 50%; background: var(--ink); animation: blink 1.6s infinite; }
.headline { display: flex; align-items: center; justify-content: space-between; gap: 24px; margin-bottom: 22px; }
.headline .h { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 2.9rem; line-height: 1.06; color: var(--ink); max-width: 700px; }
.headline .h mark { background: var(--sun); color: var(--ink); padding: 0 .18em; border-radius: 10px; }
.headline .lead { margin-top: 12px; color: var(--muted); font-size: 1.06rem; line-height: 1.55; max-width: 600px; font-weight: 600; }
.headline .art-wrap { width: 210px; flex-shrink: 0; }
svg.art { width: 100%; height: auto; overflow: visible; display: block; }
svg.art.small { max-width: 150px; margin: 0 auto; }

/* Cards */
.card { background: var(--card); border: 2px solid var(--ink); border-radius: 20px; box-shadow: 5px 5px 0 var(--ink); padding: 18px 22px; margin-bottom: 22px; animation: fadein .35s ease both; }
.card.center { text-align: center; }
.card .ttl { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.1rem; color: var(--ink); display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.tag { font-family: 'Figtree', sans-serif; font-size: .74rem; font-weight: 800; padding: 3px 10px; border-radius: 999px; border: 2px solid var(--ink); }
.tag.mint { background: #BFF0DC; } .tag.sun { background: #FFE9A6; } .tag.coral { background: #FFC9C9; } .tag.violet { background: #D9CFFF; }
.sec { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.3rem; color: var(--ink); margin-bottom: 2px; }
.sub { color: var(--muted); font-size: .92rem; font-weight: 600; margin-bottom: 12px; }
.empty { text-align: center; padding: 30px 24px; }
.empty .sub { max-width: 360px; margin: 6px auto 0 auto; }
.st-key-inputs_card, [data-testid="stVerticalBlockBorderWrapper"] { border: 2px solid var(--ink) !important; border-radius: 20px !important; background: var(--card) !important; box-shadow: 5px 5px 0 var(--ink); }
[data-testid="stColumn"]:has(.live-panel) { position: sticky; top: 14px; align-self: flex-start; }

/* Inputs */
input, textarea { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
[data-testid="stTextInput"] input { background: #F7F5FF !important; border-radius: 10px !important; }
[data-testid="stTextInput"] div[data-baseweb="input"], [data-testid="stTextInput"] div[data-baseweb="base-input"] { background: #F7F5FF !important; border-radius: 10px !important; border: 2px solid var(--line) !important; }
[data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInput"] [role="group"] {
    background: #F7F5FF !important; border: 2px solid var(--line) !important; border-radius: 12px !important; box-shadow: none !important; }
[data-testid="stSelectbox"] [role="group"]:focus-within, [data-testid="stNumberInput"] [role="group"]:focus-within { border-color: var(--violet) !important; }
[data-testid="stSelectbox"] input, [data-testid="stNumberInput"] input { background: transparent !important; }
[data-testid="stSelectbox"] svg, [data-testid="stNumberInput"] svg { color: var(--muted) !important; fill: var(--muted) !important; }
[data-testid="stSelectbox"] button, [data-testid="stNumberInput"] button { background: transparent !important; color: var(--muted) !important; }
[role="listbox"], [role="listbox"] ul { background: #fff !important; border: 2px solid var(--ink) !important; border-radius: 12px !important; }
[role="option"], [role="option"] * { background: #fff; color: var(--ink) !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: #F0ECFF !important; }
[data-testid="stSlider"] [role="group"] { filter: hue-rotate(262deg); }
[data-testid="stSliderThumbValue"] *, [data-testid="stSliderTickBar"] * { color: var(--muted) !important; }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { color: var(--muted) !important; stroke: var(--muted) !important; }
[data-testid="stHeader"] *, [data-testid="stToolbar"] * { color: var(--ink) !important; }
[data-testid="stExpander"] details { background: #fff; border: 2px solid var(--ink) !important; border-radius: 14px; }
[data-testid="stExpander"] summary *, [data-testid="stRadio"] *, [data-testid="stToggle"] * { color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"] { background: #fff !important; border: 2px dashed var(--ink) !important; border-radius: 14px !important; }
[data-testid="stAlert"] { background: #fff !important; border: 2px solid var(--ink) !important; border-radius: 12px !important; }
[data-testid="stAlert"] * { color: var(--ink) !important; }
.stApp { color-scheme: light; }

/* Buttons */
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondary"] * { color: var(--ink) !important; }
[data-testid="stBaseButton-secondary"] { background: #fff !important; border: 2px solid var(--ink) !important; border-radius: 12px !important; box-shadow: 3px 3px 0 var(--ink); font-weight: 800 !important; transition: transform .12s ease, box-shadow .12s ease; }
[data-testid="stBaseButton-secondary"]:hover { transform: translate(-1px,-1px); box-shadow: 5px 5px 0 var(--ink); background: #FFF6D6 !important; }
[data-testid="stBaseButton-primary"] { background: var(--violet) !important; border: 2px solid var(--ink) !important; border-radius: 12px !important; box-shadow: 4px 4px 0 var(--ink); font-weight: 800 !important; transition: transform .12s ease, box-shadow .12s ease; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] * { color: #fff !important; }
[data-testid="stBaseButton-primary"]:hover { transform: translate(-1px,-1px); box-shadow: 6px 6px 0 var(--ink); }
.stDownloadButton button { background: #fff !important; border: 2px solid var(--ink) !important; border-radius: 12px !important; box-shadow: 3px 3px 0 var(--ink); font-weight: 800 !important; }
.stDownloadButton button, .stDownloadButton button * { color: var(--ink) !important; }

/* Tabs */
[role="tablist"] { gap: 8px !important; border: none !important; margin-bottom: 14px !important; background: transparent !important; box-shadow: none !important; }
[role="tab"] { border: 2px solid transparent !important; border-radius: 999px !important; padding: 7px 18px !important; height: auto !important; background: transparent !important; }
[role="tab"], [role="tab"] * { color: var(--muted) !important; }
[role="tab"] p { font-weight: 800 !important; }
[role="tab"][aria-selected="true"] { background: var(--sun) !important; border-color: var(--ink) !important; box-shadow: 3px 3px 0 var(--ink); }
[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] * { color: var(--ink) !important; }
[role="tab"] > div:not([data-testid]), [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }

/* Ring + score */
.ring { position: relative; width: 168px; height: 168px; margin: 10px auto 8px auto; }
.ring svg { width: 100%; height: 100%; display: block; }
.ring-num { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.cnt { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; color: var(--ink); counter-reset: num var(--num); line-height: 1; }
.cnt::before { content: counter(num); }
.cnt.pc::before { content: counter(num) "%"; }
.ring .cnt { font-size: 2.4rem; }
.ring-cap { color: var(--muted); font-size: .78rem; font-weight: 700; margin-top: 4px; }
.arc { stroke-dasharray: 100 100; }
.arc.mint { stroke: var(--mint); } .arc.sun { stroke: var(--sun); } .arc.coral { stroke: var(--coral); }
.verdict-line { color: var(--muted); font-weight: 700; font-size: .92rem; }

.scoreline { display: flex; align-items: flex-end; gap: 14px; margin: 8px 0 12px 0; }
.scoreline .cnt { font-size: 3.6rem; }
.scoreline .dec { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.7rem; color: var(--ink); margin-left: -8px; padding-bottom: 4px; }
.scoreline .of { color: var(--muted); font-weight: 800; padding-bottom: 6px; }
.grade { margin-left: auto; width: 62px; height: 62px; border: 2px solid var(--ink); border-radius: 16px; display: flex; align-items: center; justify-content: center; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.7rem; box-shadow: 3px 3px 0 var(--ink); transform: rotate(4deg); }
.grade.mint { background: #BFF0DC; } .grade.sun { background: #FFE9A6; } .grade.coral { background: #FFC9C9; }
.bar { height: 16px; border: 2px solid var(--ink); border-radius: 999px; background: #F0ECFF; overflow: hidden; }
.bar i { display: block; height: 100%; background: var(--violet); border-radius: 999px; transform-origin: left; }
.bar-foot { display: flex; justify-content: space-between; color: var(--muted); font-size: .76rem; font-weight: 700; margin-top: 6px; }

/* Levers */
.lever { display: flex; align-items: center; gap: 12px; padding: 10px 0; border-top: 2px dashed var(--line); }
.lever:first-of-type { border-top: none; }
.lever .n { width: 28px; height: 28px; flex-shrink: 0; border-radius: 50%; background: var(--sun); border: 2px solid var(--ink); display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .85rem; }
.lever .t { flex: 1; font-weight: 700; font-size: .92rem; line-height: 1.3; color: var(--ink); }
.lever .t small { display: block; color: var(--muted); font-weight: 600; }
.lever .g { text-align: right; font-weight: 800; font-size: .85rem; color: #0B7A52; white-space: nowrap; }

/* Tables */
.tablewrap { overflow-x: auto; border: 2px solid var(--ink); border-radius: 16px; background: var(--card); box-shadow: 5px 5px 0 var(--ink); margin: 4px 0 20px 0; }
table.rt { border-collapse: collapse; width: 100%; font-size: .88rem; }
table.rt th { text-align: left; padding: 10px 14px; background: #F0ECFF; color: var(--ink); font-weight: 800; font-size: .78rem; white-space: nowrap; border-bottom: 2px solid var(--ink); }
table.rt td { padding: 9px 14px; border-bottom: 1px solid var(--line); color: var(--ink); white-space: nowrap; }
table.rt tr:last-child td { border-bottom: none; }
.pbar { display: flex; align-items: center; gap: 8px; min-width: 120px; }
.pbar span { flex: 1; height: 9px; border: 1.5px solid var(--ink); border-radius: 5px; background: #F0ECFF; overflow: hidden; }
.pbar span i { display: block; height: 100%; background: var(--violet); }
.pbar b { font-size: .8rem; min-width: 38px; text-align: right; }

/* Animations */
.float { animation: float 4.5s ease-in-out infinite; }
.tassel { transform-origin: 196px 80px; animation: sway 2.6s ease-in-out infinite; }
.twinkle { transform-origin: center; transform-box: fill-box; animation: twinkle 2.4s ease-in-out infinite; }
.twinkle.t2 { animation-delay: 1.1s; }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-7px); } }
@keyframes sway { 0%,100% { transform: rotate(-9deg); } 50% { transform: rotate(9deg); } }
@keyframes twinkle { 0%,100% { transform: scale(.7) rotate(0); opacity: .6; } 50% { transform: scale(1.15) rotate(20deg); opacity: 1; } }
@keyframes blink { 0%,100% { opacity: .3; } 50% { opacity: 1; } }
@keyframes fadein { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

@media (max-width: 860px) {
    .headline { flex-direction: column; align-items: flex-start; }
    .headline .h { font-size: 2.1rem; }
    .headline .art-wrap { display: none; }
    [data-testid="stColumn"]:has(.live-panel) { position: static; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
"""

# A/B copies so the animations replay each time the prediction changes.
DYNAMIC_CSS = ""
for s in "AB":
    DYNAMIC_CSS += f"""
@keyframes arc{s} {{ from {{ stroke-dashoffset: 100; }} to {{ stroke-dashoffset: var(--off); }} }}
@keyframes count{s} {{ from {{ --num: 0; }} to {{ --num: var(--to-num); }} }}
@keyframes bar{s} {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes bump{s} {{ 0% {{ transform: rotate(-14deg) scale(.6); }} 60% {{ transform: rotate(8deg) scale(1.12); }} 100% {{ transform: rotate(4deg) scale(1); }} }}
.arc.p{s} {{ animation: arc{s} 1.2s cubic-bezier(.2,.8,.2,1) both; }}
.cnt.p{s} {{ animation: count{s} 1.2s cubic-bezier(.2,.8,.2,1) both; }}
.bar i.p{s} {{ animation: bar{s} 1.2s cubic-bezier(.2,.8,.2,1) both; }}
.grade.p{s} {{ animation: bump{s} .6s cubic-bezier(.2,.9,.3,1.3) both; }}
"""

st.markdown(f"<style>{STATIC_CSS}{DYNAMIC_CSS}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Load schema + models
# ----------------------------------------------------------------------------
def find_model(keyword):
    """Find the .pkl/.joblib file whose name contains the keyword (spelling-tolerant)."""
    files = sorted(list(MODEL_DIR.glob("*.pkl")) + list(MODEL_DIR.glob("*.joblib")))
    for f in files:
        if keyword in f.name.lower():
            return f
    return None


@st.cache_data
def load_schema(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def versions_note():
    import sklearn
    try:
        import xgboost
        xgb_v = xgboost.__version__
    except Exception:
        xgb_v = "not installed"
    return (f"Installed here: scikit-learn {sklearn.__version__}, xgboost {xgb_v}. "
            f"The models were saved with scikit-learn {TRAINED_WITH['scikit-learn']} "
            f"and xgboost {TRAINED_WITH['xgboost']}.")


try:
    schema = load_schema(str(SCHEMA_PATH))
    clf_path, reg_path = find_model("classif"), find_model("regress")
    if clf_path is None or reg_path is None:
        raise FileNotFoundError(
            f"Could not find the classifier and regressor files inside `{MODEL_DIR}`. "
            "Their names should contain 'classif' and 'regress'.")
    classifier = load_model(str(clf_path))
    regressor = load_model(str(reg_path))
except Exception as error:
    st.error(f"Could not load the models or schema: {error}")
    try:
        st.info(versions_note() + " Pin these exact versions in requirements.txt, then reboot the app.")
    except Exception:
        pass
    st.stop()

FEATURES = list(schema.keys())

LABELS = {
    "country_region": "Region", "device_type": "Device", "education_background": "Education",
    "course_level": "Course level", "course_category": "Course category",
    "week_of_year": "Week of year", "couse_durection_day": "Course duration (days)",
    "course_duration_days": "Course duration (days)", "time_spent_hours": "Time spent (hours)",
    "videos_watched": "Videos watched", "quiz_attempts": "Quiz attempts",
    "assignments_submitted": "Assignments submitted", "forum_posts": "Forum posts",
    "avg_quiz_score": "Average quiz score", "attendance_rate": "Attendance rate",
}
GROUPS = [
    ("Student", ["age", "country_region", "device_type", "education_background"]),
    ("Course", ["course_level", "course_category", "week_of_year", "couse_durection_day", "course_duration_days"]),
    ("Activity", ["sessions", "time_spent_hours", "videos_watched", "forum_posts"]),
    ("Performance", ["quiz_attempts", "assignments_submitted", "avg_quiz_score", "attendance_rate"]),
]
CONTROLLABLE = ["sessions", "time_spent_hours", "videos_watched", "quiz_attempts",
                "assignments_submitted", "forum_posts", "avg_quiz_score", "attendance_rate"]


def pretty(name):
    return LABELS.get(name, name.replace("_", " ").title())


def build_specs(schema_dict):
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
                step = 10.0 ** math.floor(math.log10(span / 100)) if span > 0 else 0.1
            specs[feature] = {"kind": "numeric", "lo": lo, "hi": hi, "default": default, "step": step}
        else:
            choices = [str(c) for c in cfg.get("choices", [])]
            default = str(cfg.get("default", choices[0] if choices else "Unknown"))
            if not choices:
                choices = [default]
            if default not in choices:
                choices.insert(0, default)
            specs[feature] = {"kind": "category", "choices": choices, "default": default}
    return specs


SPECS = build_specs(schema)
DEFAULT_ROW = {f: SPECS[f]["default"] for f in FEATURES}

# Put every feature in a group; anything unknown goes to "Other".
placed = set()
TAB_GROUPS = []
for title, names in GROUPS:
    present = [n for n in names if n in SPECS]
    placed.update(present)
    if present:
        TAB_GROUPS.append((title, present))
leftover = [f for f in FEATURES if f not in placed]
if leftover:
    TAB_GROUPS.append(("Other", leftover))
CONTROLLABLE = [f for f in CONTROLLABLE if f in SPECS and SPECS[f]["kind"] == "numeric"]

POS_INDEX = list(classifier.classes_).index(1) if 1 in list(classifier.classes_) else len(classifier.classes_) - 1


def predict_batch(df):
    probs = classifier.predict_proba(df)[:, POS_INDEX]
    scores = np.clip(regressor.predict(df), 0, 100)
    return [float(p) for p in probs], [float(s) for s in scores]


def levers(row, base_prob, base_score, top=3):
    """Simulate raising one habit by a quarter of its range and report the gain."""
    rows, meta = [], []
    for f in CONTROLLABLE:
        spec = SPECS[f]
        span = spec["hi"] - spec["lo"]
        cur = float(row[f])
        cand = min(spec["hi"], cur + 0.25 * span)
        if spec["step"] == 1.0:
            cand = round(cand)
        else:
            cand = round(cand, 2)
        if cand - cur < 0.02 * span:
            continue
        alt = dict(row)
        alt[f] = cand
        rows.append(alt)
        meta.append((f, cur, cand))
    if not rows:
        return []
    probs, scores = predict_batch(pd.DataFrame(rows, columns=FEATURES))
    out = []
    for (f, cur, cand), p, sc in zip(meta, probs, scores):
        out.append((f, cand, sc - base_score, p - base_prob))
    out = [o for o in out if o[2] > 0.3 or o[3] > 0.01]
    out.sort(key=lambda o: o[2] + o[3] * 30, reverse=True)
    return out[:top]


def grade_of(score):
    if score >= 90:
        return "A+", "mint"
    if score >= 80:
        return "A", "mint"
    if score >= 70:
        return "B", "mint"
    if score >= 60:
        return "C", "sun"
    if score >= 50:
        return "D", "sun"
    return "F", "coral"


def band_of(prob):
    if prob >= 0.7:
        return "mint", "Likely to complete"
    if prob >= 0.4:
        return "sun", "Uncertain"
    return "coral", "At risk"


def html_table(df, prob_col=None, limit=100):
    shown = df.head(limit)
    head = "".join(f"<th>{escape(str(c))}</th>" for c in shown.columns)
    body = ""
    for _, r in shown.iterrows():
        tds = ""
        for c in shown.columns:
            v = r[c]
            if c == prob_col:
                p = float(v)
                tds += (f'<td><div class="pbar"><span><i style="width:{p * 100:.0f}%"></i></span>'
                        f'<b>{p:.0%}</b></div></td>')
            elif isinstance(v, float):
                tds += f"<td>{v:.4g}</td>"
            else:
                tds += f"<td>{escape(str(v))}</td>"
        body += f"<tr>{tds}</tr>"
    return H(f'<div class="tablewrap"><table class="rt"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
def key_of(feature):
    return f"in_{feature}"


for f in FEATURES:
    st.session_state.setdefault(key_of(f), SPECS[f]["default"])
st.session_state.setdefault("scenarios", [])
st.session_state.setdefault("anim_count", 0)
st.session_state.setdefault("last_sig", None)


def use_typical():
    for f in FEATURES:
        st.session_state[key_of(f)] = SPECS[f]["default"]


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    H(f"""
    <div class="topbar">
      <div class="brand">
        <svg viewBox="0 0 40 40" width="34" height="34" xmlns="http://www.w3.org/2000/svg">
          <rect x="2" y="2" width="36" height="36" rx="10" fill="#6D4AFF" stroke="#1E1B4B" stroke-width="3"/>
          <polygon points="20,10 33,16 20,22 7,16" fill="#FFC93C" stroke="#1E1B4B" stroke-width="2.5" stroke-linejoin="round"/>
          <path d="M13 20 V26 C13 28 16 30 20 30 C24 30 27 28 27 26 V20" fill="none" stroke="#fff" stroke-width="2.5" stroke-linecap="round"/>
        </svg>
        Smart Outcome Predictor
      </div>
      <div class="status"><i></i> Live · {len(FEATURES)} inputs</div>
    </div>
    <div class="headline">
      <div>
        <div class="h">Will this student <mark>finish</mark> the course, and how well?</div>
        <div class="lead">Change any detail and the prediction updates instantly. See the chance of
        completion, the expected final score, and which habits would help most.</div>
      </div>
      <div class="art-wrap">{HERO_SVG}</div>
    </div>
    """),
    unsafe_allow_html=True,
)

tab_predict, tab_scen, tab_guide = st.tabs(["Predict", "Saved scenarios", "Guide"])


# ----------------------------------------------------------------------------
# Predict tab (live)
# ----------------------------------------------------------------------------
def render_group(features, use_boxes):
    cols = st.columns(2)
    for i, f in enumerate(features):
        spec = SPECS[f]
        col = cols[i % 2]
        if spec["kind"] == "numeric":
            hint = f"Allowed range: {spec['lo']:g} to {spec['hi']:g}"
            if use_boxes:
                col.number_input(pretty(f), min_value=spec["lo"], max_value=spec["hi"],
                                 step=float(spec["step"]), key=key_of(f), format="%g", help=hint)
            else:
                col.slider(pretty(f), min_value=spec["lo"], max_value=spec["hi"],
                           step=float(spec["step"]), key=key_of(f), format="%g", help=hint)
        else:
            col.selectbox(pretty(f), options=spec["choices"], key=key_of(f))


def ring_html(prob, phase, zone):
    pct = round(prob * 100)
    off = 100 - pct
    theta = -math.pi / 2 + math.pi  # 50% model cut-off sits at the bottom
    x1, y1 = 70 + 46 * math.cos(theta), 70 + 46 * math.sin(theta)
    x2, y2 = 70 + 66 * math.cos(theta), 70 + 66 * math.sin(theta)
    return H(f"""
    <div class="ring">
      <svg viewBox="0 0 140 140" xmlns="http://www.w3.org/2000/svg">
        <circle cx="70" cy="70" r="54" fill="none" stroke="#F0ECFF" stroke-width="14" pathLength="100"/>
        <circle cx="70" cy="70" r="54" fill="none" stroke="#1E1B4B" stroke-width="18" pathLength="100" opacity="0.08"/>
        <circle class="arc {zone} p{phase}" cx="70" cy="70" r="54" fill="none" stroke-width="14" stroke-linecap="round"
                pathLength="100" transform="rotate(-90 70 70)" style="stroke-dashoffset:{off}; --off:{off};"/>
        <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#1E1B4B" stroke-width="3" stroke-linecap="round"/>
      </svg>
      <div class="ring-num"><div class="cnt pc p{phase}" style="--num:{pct}; --to-num:{pct};"></div>
      <div class="ring-cap">will complete</div></div>
    </div>
    """)


with tab_predict:
    left, right = st.columns([1.5, 1], gap="large")

    with left:
        try:
            box = st.container(border=True, key="inputs_card")
        except TypeError:
            box = st.container(border=True)
        with box:
            st.markdown('<div class="sec">Student and course details</div><div class="sub">Pick a section, then move the sliders. The result on the right updates live.</div>', unsafe_allow_html=True)
            use_boxes = st.toggle("Use number boxes instead of sliders", value=False)
            group_tabs = st.tabs([t for t, _ in TAB_GROUPS])
            for gt, (_, feats) in zip(group_tabs, TAB_GROUPS):
                with gt:
                    render_group(feats, use_boxes)
            st.button("↺ Reset to typical values", on_click=use_typical)

    values = {f: st.session_state[key_of(f)] for f in FEATURES}

    with right:
        st.markdown('<div class="live-panel"></div>', unsafe_allow_html=True)
        try:
            input_df = pd.DataFrame([values], columns=FEATURES)
            probs, scores = predict_batch(input_df)
            prob, score = probs[0], scores[0]
            verdict_done = int(classifier.predict(input_df)[0]) == 1
            tips = levers(values, prob, score)
            ok = True
        except Exception as error:
            ok = False
            st.error("Prediction failed. Check that the schema columns match the features used when the models were saved.")
            st.caption(str(error))

        if ok:
            sig = (round(prob, 3), round(score, 1))
            if sig != st.session_state["last_sig"]:
                st.session_state["last_sig"] = sig
                st.session_state["anim_count"] += 1
            phase = "AB"[st.session_state["anim_count"] % 2]

            zone, band = band_of(prob)
            st.markdown(
                H(f"""
                <div class="card center">
                  <div class="ttl"><span>Course completion</span><span class="tag {zone}">{band}</span></div>
                  {ring_html(prob, phase, zone)}
                  <div class="verdict-line">Model verdict: {"Course completed" if verdict_done else "Course not completed"}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            letter, gz = grade_of(score)
            whole, dec = int(score), f"{score - int(score):.1f}"[1:]
            st.markdown(
                H(f"""
                <div class="card">
                  <div class="ttl"><span>Predicted final score</span></div>
                  <div class="scoreline">
                    <span class="cnt p{phase}" style="--num:{whole}; --to-num:{whole};"></span>
                    <span class="dec">{dec}</span><span class="of">/ 100</span>
                    <span class="grade {gz} p{phase}">{letter}</span>
                  </div>
                  <div class="bar"><i class="p{phase}" style="width:{score:.1f}%"></i></div>
                  <div class="bar-foot"><span>0</span><span>50</span><span>100</span></div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            if tips:
                items = ""
                for i, (f, cand, d_score, d_prob) in enumerate(tips, 1):
                    gain = f"+{d_score:.1f} score" if d_score > 0.05 else ""
                    gain2 = f"+{d_prob * 100:.0f}% completion" if d_prob > 0.005 else ""
                    sep = "<br>" if gain and gain2 else ""
                    items += (
                        f'<div class="lever"><span class="n">{i}</span>'
                        f'<span class="t">{escape(pretty(f))} to {cand:g}<small>from {float(values[f]):g}</small></span>'
                        f'<span class="g">{gain}{sep}{gain2}</span></div>'
                    )
                body = items
            else:
                body = '<div class="sub" style="margin:8px 0 0 0;">Strong profile: no single habit adds much more.</div>'
            st.markdown(
                H(f'<div class="card"><div class="ttl"><span>Biggest levers</span><span class="tag violet">what if</span></div>'
                  f'<div class="sub" style="margin:2px 0 4px 0;">Raising one habit by a quarter of its range:</div>{body}</div>'),
                unsafe_allow_html=True,
            )

            name = st.text_input("Scenario name", placeholder="e.g. Current habits", label_visibility="collapsed")
            if st.button("＋ Save this scenario", type="primary", use_container_width=True):
                st.session_state["scenarios"].append({
                    "Name": name.strip() or f"Scenario {len(st.session_state['scenarios']) + 1}",
                    "Completion probability": round(prob, 4),
                    "Final score": round(score, 1),
                    "Grade": letter,
                    "Saved": datetime.now().strftime("%H:%M:%S"),
                    **values,
                })
                st.toast("Scenario saved", icon="✅")

            st.caption("Model estimates, not guarantees. Use them as decision support alongside educator judgment.")

# ----------------------------------------------------------------------------
# Saved scenarios tab
# ----------------------------------------------------------------------------
with tab_scen:
    scen = st.session_state["scenarios"]
    if not scen:
        st.markdown(
            H(f'<div class="card empty">{EMPTY_SVG}<div class="sec" style="margin-top:10px;">No saved scenarios yet</div>'
              '<div class="sub">Set up a student, press Save this scenario, change a habit and save again. '
              'Then compare the results side by side here.</div></div>'),
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame(scen)
        st.markdown('<div class="sec">Compare scenarios</div><div class="sub">Each row is a saved what-if.</div>', unsafe_allow_html=True)
        st.markdown(html_table(df, prob_col="Completion probability"), unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download scenarios (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="scenarios.csv", mime="text/csv", use_container_width=True)
        if c2.button("Clear scenarios", use_container_width=True):
            st.session_state["scenarios"] = []
            st.rerun()

# ----------------------------------------------------------------------------
# Guide tab
# ----------------------------------------------------------------------------
with tab_guide:
    st.markdown("#### How to use this tool")
    st.markdown(
        """
1. Open each section (Student, Course, Activity, Performance) and set the details.
2. Watch the result panel on the right. It updates as you change any value.
3. Check **Biggest levers** to see which habit would help most.
4. Press **Save this scenario** to keep a version, change something, save again, and compare them in **Saved scenarios**.
        """
    )
    st.markdown("#### Reading the result")
    st.markdown(
        """
- **Course completion**: the model's chance that the student completes the course. The dark tick on the ring marks the 50% cut-off the model uses for its verdict.
- **Predicted final score**: the regression model's estimate out of 100, with a simple letter grade.
- **Biggest levers**: each line shows what would change if that one habit rose by a quarter of its range, with everything else unchanged.
        """
    )
    st.caption("These are model estimates, not guarantees. Use them as decision support alongside educator judgment.")
