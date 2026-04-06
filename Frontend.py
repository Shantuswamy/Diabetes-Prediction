import streamlit as st
import numpy as np
import time
import json
import requests
from datetime import datetime
import warnings
from sklearn.exceptions import InconsistentVersionWarning
warnings.simplefilter("error", InconsistentVersionWarning)
# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GlycoSense · Diabetes AI",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Inject global CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0.6; }

html, body, [data-testid="stAppViewContainer"] {
    background: #050A0F !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #E8EDF2 !important;
}

[data-testid="stAppViewContainer"] > .main { padding: 0 !important; }
[data-testid="stHeader"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ── Hide streamlit branding ── */
footer { display: none !important; }
#MainMenu { display: none !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #050A0F; }
::-webkit-scrollbar-thumb { background: #00D4AA; border-radius: 2px; }

/* ── Inputs ── */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stPasswordInput"] input {
    background: rgba(0,212,170,0.04) !important;
    border: 1px solid rgba(0,212,170,0.2) !important;
    border-radius: 8px !important;
    color: #E8EDF2 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
    transition: border-color 0.2s ease !important;
}
[data-testid="stNumberInput"] input:focus,
[data-testid="stTextInput"] input:focus,
[data-testid="stPasswordInput"] input:focus {
    border-color: #00D4AA !important;
    box-shadow: 0 0 0 3px rgba(0,212,170,0.1) !important;
}

/* ── Labels ── */
[data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label,
[data-testid="stPasswordInput"] label {
    color: #8A9BB0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}

/* ── Buttons ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #00D4AA 0%, #00A886 100%) !important;
    color: #050A0F !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 2rem !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
    width: 100% !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(0,212,170,0.3) !important;
}

/* ── Metric ── */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
[data-testid="stMetricLabel"] { color: #8A9BB0 !important; font-size: 11px !important; text-transform: uppercase !important; letter-spacing: 0.08em !important; }
[data-testid="stMetricValue"] { color: #E8EDF2 !important; font-family: 'Syne', sans-serif !important; font-size: 1.8rem !important; }

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.06) !important; }

/* ── Progress bar ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #00D4AA, #00A886) !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0 !important;
    border-bottom: 1px solid rgba(255,255,255,0.08) !important;
    background: transparent !important;
}
[data-testid="stTabs"] button[role="tab"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #8A9BB0 !important;
    background: transparent !important;
    border: none !important;
    padding: 0.75rem 1.5rem !important;
    letter-spacing: 0.06em !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #00D4AA !important;
    border-bottom: 2px solid #00D4AA !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
    background: rgba(255,255,255,0.02) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #080E14 !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Session state init ─────────────────────────────────────────────────────────
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = {}
if "page" not in st.session_state:
    st.session_state.page = "predict"


#model 
import pickle
try:
    with open("model\Diabetes_model.pkl", "rb") as f:
        model = pickle.load(f)
except InconsistentVersionWarning as w:
    print(w.original_sklearn_version)

def predict_diabetes(pregnancies, glucose, blood_pressure, bmi, dpf, age):
    features = np.array([[pregnancies, glucose, blood_pressure, bmi, dpf, age]])
    proba = model.predict_proba(features)[0]
    label = int(proba[1] >= 0.5)
    return label, float(proba[label]), float(proba[1])

# ── Diet plan generator ────────────────────────────────────────────────────────
def get_diet_plan(label, bmi, glucose):
    if label == 1:
        plan = {
            "title": "Diabetic Management Diet",
            "calories": "1600–1800 kcal/day",
            "meals": {
                "Breakfast": ["Steel-cut oats with cinnamon & walnuts", "2 boiled eggs", "Green tea (unsweetened)"],
                "Mid-Morning": ["1 small apple", "10 almonds"],
                "Lunch": ["Brown rice (½ cup) + Dal + Sabzi", "Raita (low-fat curd)", "Salad with lemon dressing"],
                "Evening Snack": ["Roasted chana", "Buttermilk (no salt)"],
                "Dinner": ["2 multigrain rotis + sabzi", "Grilled fish or tofu", "Vegetable soup"],
            },
            "avoid": ["White rice, maida, sugar", "Fried foods & packaged snacks", "Fruit juices & sweetened beverages", "Full-fat dairy"],
            "tips": ["Eat every 3–4 hrs to stabilise glucose", "Walk 30 min after meals", "Track carbs (< 45g/meal)", "Hydrate: 2.5 L water/day"],
        }
    else:
        plan = {
            "title": "Preventive Wellness Diet",
            "calories": "1800–2200 kcal/day",
            "meals": {
                "Breakfast": ["Vegetable poha or upma", "Fresh fruit (banana / papaya)", "Milk or chai"],
                "Mid-Morning": ["Sprouts chaat", "Coconut water"],
                "Lunch": ["Rice + dal + sabzi + curd", "Papad & pickle (occasional)", "Fresh salad"],
                "Evening Snack": ["Makhana or peanuts", "Green tea"],
                "Dinner": ["2 rotis + sabzi", "Egg curry or paneer", "Warm turmeric milk"],
            },
            "avoid": ["Excessive sugar & refined carbs", "Trans-fats & deep-fried foods", "Late-night heavy meals"],
            "tips": ["Stay active — 150 min/week", "Annual HbA1c check", "Keep BMI < 25", "Prioritise sleep 7–8 hrs"],
        }
    return plan


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: LOGIN
# ══════════════════════════════════════════════════════════════════════════════
def login_page():
    # Full-page centered layout
    

    _, col, _ = st.columns([1, 1.2, 1])

    with col:
        

        username = st.text_input("Username", placeholder="Enter your username")
        password = st.text_input("Password", type="password", placeholder="Enter your password")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        if st.button("Sign In →", key="login_btn"):
            if username and password:
                with st.spinner("Authenticating…"):
                    time.sleep(0.8)
                st.session_state.authenticated = True
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Please enter both username and password.")

        st.markdown("""
        <p style="text-align:center; color:#8A9BB0; font-size:11px; margin-top:1.5rem;">
            Demo: any username + password works · v2.1.0
        </p>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED TOPBAR
# ══════════════════════════════════════════════════════════════════════════════
def topbar():
    c1, c2, c3 = st.columns([1, 3, 1])
    with c1:
        st.markdown("""
                    <div
        <div style="display:flex; align-items:center; gap:8px; padding:0.2rem 0 0.5rem 0.5rem;">
            <span style="font-size:1.4rem;">🩸</span>
            <span style="font-family:'Syne',sans-serif; font-size:0.9rem; font-weight:800;
                         background:linear-gradient(135deg,#00D4AA,#00A886);
                         -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                GlycoSense
            </span>
        </div>
        </div
        """, unsafe_allow_html=True)

    with c2:
        nav_cols = st.columns(3)
        pages = [("🔬 Predict", "predict"), ("📋 Diagnostics", "diagnostics"), ("🥗 Diet Plan", "diet")]
        for i, (label, key) in enumerate(pages):
            with nav_cols[i]:
                active_style = "border-bottom:1px solid #00D4AA; color:#00D4AA;" if st.session_state.page == key else "color:#8A9BB0;"
                if st.button(label, key=f"nav_{key}"):
                    st.session_state.page = key
                    st.rerun()
    with c3:
        st.markdown(f"""
                    
        <span style="display:float;">
            <span style="color:#C00707; font-size:10px; display:float;">👤 {st.session_state.username}</span>
        </span>
        
        """, unsafe_allow_html=True)
        if st.button("Logout", key="logout_btn"):
            st.session_state.authenticated = False
            st.rerun()
    st.markdown("<hr style='margin:0; border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
def prediction_page():
    st.markdown("""
    <div style="padding: 1rem 1rem 0.5rem;">
        <h1 style="font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; color:#E8EDF2;">
            Risk Assessment
        </h1>
        <p style="color:#8A9BB0; font-size:14px; margin-top:0.3rem;">
            Enter clinical parameters to compute diabetes risk with AI confidence scoring.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    with st.container():
        left, right = st.columns([1.4, 1], gap="large")

        with left:
            st.markdown("""
            <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.07);
                        border-radius:16px; padding:1.5rem 1.5rem 0.5rem; margin: 0 0 0 2rem;">
                <p style="font-family:'Syne',sans-serif; font-size:11px; font-weight:700;
                           letter-spacing:0.12em; text-transform:uppercase; color:#00D4AA;
                           margin-bottom:1.2rem;">Clinical Inputs</p>
            </div>
            """, unsafe_allow_html=True)

            with st.container():
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("<div style='padding: 0 0 0 0rem'>", unsafe_allow_html=True)
                    pregnancies = st.number_input("Pregnancies", min_value=0, step=1, value=0)
                    glucose = st.number_input("Glucose Level (mg/dL)", min_value=1, step=1, value=100)
                    blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=1, step=1, value=70)
                    st.markdown("</div>", unsafe_allow_html=True)
                with col2:
                    bmi = st.number_input("BMI (kg/m²)", min_value=0.0, format="%.1f", value=25.0)
                    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f", value=0.472)
                    age = st.number_input("Age (years)", min_value=11, step=1, value=30)

            st.markdown("<div style='height:1rem; padding:0 0 0 2rem'></div>", unsafe_allow_html=True)

            with st.columns([1, 2, 1])[1]:
                predict_clicked = st.button("⚡  Run Prediction", key="predict_btn")

        with right:
            st.markdown("""
            <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.07);
                        border-radius:16px; padding:1.5rem; min-height:380px;">
                <p style="font-family:'Syne',sans-serif; font-size:11px; font-weight:700;
                           letter-spacing:0.12em; text-transform:uppercase; color:#00D4AA;
                           margin-bottom:1.2rem;">Prediction Output</p>
            """, unsafe_allow_html=True)

            if predict_clicked:
                with st.spinner("Analysing…"):
                    time.sleep(0.6)
                label, confidence, prob = predict_diabetes(pregnancies, glucose, blood_pressure, bmi, dpf, age)
                st.session_state.prediction_result = {
                    "label": label, "confidence": confidence, "prob": prob,
                    "inputs": {"pregnancies": pregnancies, "glucose": glucose,
                               "blood_pressure": blood_pressure, "bmi": bmi,
                               "dpf": dpf, "age": age},
                    "timestamp": datetime.now().strftime("%d %b %Y, %H:%M"),
                }

            res = st.session_state.prediction_result
            if res:
                label = res["label"]
                conf = res["confidence"]
                prob = res["prob"]

                color = "#FF4D6D" if label == 1 else "#00D4AA"
                verdict = "DIABETIC RISK DETECTED" if label == 1 else "LOW RISK — HEALTHY RANGE"
                icon = "⚠️" if label == 1 else "✅"

                st.markdown(f"""
                <div style="text-align:center; padding:1rem 0 1.5rem;">
                    <div style="font-size:3rem; margin-bottom:0.5rem;">{icon}</div>
                    <div style="font-family:'Syne',sans-serif; font-size:1.1rem; font-weight:800;
                                color:{color}; letter-spacing:0.05em; margin-bottom:1rem;">
                        {verdict}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Confidence gauge
                st.markdown(f"""
                <div style="margin-bottom:1rem;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                        <span style="color:#8A9BB0; font-size:12px; text-transform:uppercase; letter-spacing:0.08em;">
                            Model Confidence
                        </span>
                        <span style="color:{color}; font-family:'Syne',sans-serif; font-weight:700; font-size:15px;">
                            {conf*100:.1f}%
                        </span>
                    </div>
                    <div style="background:rgba(255,255,255,0.07); border-radius:50px; height:8px; overflow:hidden;">
                        <div style="width:{conf*100:.1f}%; height:100%;
                                    background:linear-gradient(90deg, {color}88, {color});
                                    border-radius:50px; transition:width 0.6s ease;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Probability bar chart (simple HTML)
                st.markdown(f"""
                <div style="display:flex; gap:8px; margin-top:1.2rem;">
                    <div style="flex:1; background:rgba(0,212,170,0.08); border:1px solid rgba(0,212,170,0.2);
                                border-radius:10px; padding:0.8rem; text-align:center;">
                        <div style="color:#00D4AA; font-family:'Syne',sans-serif; font-weight:700; font-size:1.3rem;">
                            {(1-prob)*100:.1f}%
                        </div>
                        <div style="color:#8A9BB0; font-size:11px; margin-top:3px;">No Diabetes</div>
                    </div>
                    <div style="flex:1; background:rgba(255,77,109,0.08); border:1px solid rgba(255,77,109,0.2);
                                border-radius:10px; padding:0.8rem; text-align:center;">
                        <div style="color:#FF4D6D; font-family:'Syne',sans-serif; font-weight:700; font-size:1.3rem;">
                            {prob*100:.1f}%
                        </div>
                        <div style="color:#8A9BB0; font-size:11px; margin-top:3px;">Diabetes Risk</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <p style="color:#8A9BB0; font-size:11px; text-align:right; margin-top:1rem;">
                    Analysed {res["timestamp"]}
                </p>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="text-align:center; padding:3rem 0; color:#8A9BB0;">
                    <div style="font-size:3rem; margin-bottom:1rem; opacity:0.3;">🔬</div>
                    <p style="font-size:13px;">Enter parameters and run the prediction</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

    # ── Feature reference cards ──
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="padding: 0 2rem;">
        <p style="font-family:'Syne',sans-serif; font-size:11px; font-weight:700;
                   letter-spacing:0.12em; text-transform:uppercase; color:#8A9BB0; margin-bottom:1rem;">
            Clinical Reference Ranges
        </p>
    </div>
    """, unsafe_allow_html=True)

    refs = [
        ("Glucose", "70–99 mg/dL", "Fasting normal"),
        ("Blood Pressure", "< 120 mmHg", "Systolic normal"),
        ("BMI", "18.5–24.9", "Healthy range"),
        ("DPF", "0.0–2.5", "Genetic risk score"),
    ]
    cols = st.columns(4)
    for i, (name, val, note) in enumerate(refs):
        with cols[i]:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.06);
                        border-radius:10px; padding:1rem; margin: 0 0.5rem 0 {('2rem' if i==0 else '0')};">
                <div style="color:#00D4AA; font-family:'Syne',sans-serif; font-weight:700; font-size:0.9rem;">
                    {name}
                </div>
                <div style="color:#E8EDF2; font-size:0.85rem; margin-top:4px;">{val}</div>
                <div style="color:#8A9BB0; font-size:11px; margin-top:2px;">{note}</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════════════
def diagnostics_page():
    st.markdown("""
    <div style="padding: 2rem 2rem 0.5rem;">
        <h1 style="font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; color:#E8EDF2;">
            Diagnostic Details
        </h1>
        <p style="color:#8A9BB0; font-size:14px;">
            Clinical breakdown of your biomarkers with health insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

    res = st.session_state.prediction_result

    if not res:
        st.markdown("""
        <div style="text-align:center; padding:5rem 0; color:#8A9BB0;">
            <div style="font-size:3rem; margin-bottom:1rem; opacity:0.3;">📋</div>
            <p>Run a prediction first to see diagnostics.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    inp = res["inputs"]

    # ── Summary banner ──
    label = res["label"]
    color = "#FF4D6D" if label == 1 else "#00D4AA"
    risk_text = "High Risk" if label == 1 else "Low Risk"

    st.markdown(f"""
    <div style="margin:0 2rem 1.5rem; padding:1.5rem; border-radius:14px;
                border-left:4px solid {color};
                background:rgba(255,255,255,0.02);">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div style="font-family:'Syne',sans-serif; font-weight:800; font-size:1.2rem; color:{color};">
                    {risk_text} · {res['confidence']*100:.1f}% Confidence
                </div>
                <div style="color:#8A9BB0; font-size:13px; margin-top:4px;">
                    Last analysed: {res['timestamp']}
                </div>
            </div>
            <div style="font-size:2.5rem;">{'⚠️' if label == 1 else '✅'}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Biomarker grid ──
    markers = [
        {"name": "Glucose", "value": inp["glucose"], "unit": "mg/dL", "normal": (70, 99), "icon": "🍬"},
        {"name": "Blood Pressure", "value": inp["blood_pressure"], "unit": "mmHg", "normal": (60, 80), "icon": "💓"},
        {"name": "BMI", "value": inp["bmi"], "unit": "kg/m²", "normal": (18.5, 24.9), "icon": "⚖️"},
        {"name": "Pregnancies", "value": inp["pregnancies"], "unit": "count", "normal": (0, 5), "icon": "🤱"},
        {"name": "Age", "value": inp["age"], "unit": "years", "normal": (20, 45), "icon": "🎂"},
        {"name": "DPF", "value": inp["dpf"], "unit": "score", "normal": (0.0, 0.8), "icon": "🧬"},
    ]

    st.markdown("<div style='padding:0 2rem;'>", unsafe_allow_html=True)
    cols = st.columns(3)
    for i, m in enumerate(markers):
        v = m["value"]
        lo, hi = m["normal"]
        if v < lo:
            status, s_color, s_label = "below", "#FFAA44", "Below Normal"
        elif v > hi:
            status, s_color, s_label = "above", "#FF4D6D", "Above Normal"
        else:
            status, s_color, s_label = "normal", "#00D4AA", "Normal Range"

        # Normalise for bar (0–100%)
        range_span = hi - lo
        pct = max(0, min(100, ((v - lo) / range_span * 60 + 20) if range_span else 50))

        with cols[i % 3]:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.07);
                        border-radius:14px; padding:1.2rem; margin-bottom:1rem;">
                <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                    <div>
                        <div style="font-size:1.4rem;">{m['icon']}</div>
                        <div style="font-family:'Syne',sans-serif; font-weight:700; font-size:0.95rem;
                                    color:#E8EDF2; margin-top:0.5rem;">{m['name']}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-family:'Syne',sans-serif; font-weight:800; font-size:1.4rem; color:{s_color};">
                            {v}
                        </div>
                        <div style="color:#8A9BB0; font-size:11px;">{m['unit']}</div>
                    </div>
                </div>
                <div style="margin-top:0.8rem;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                        <span style="color:{s_color}; font-size:11px; font-weight:600;">{s_label}</span>
                        <span style="color:#8A9BB0; font-size:11px;">Normal: {lo}–{hi}</span>
                    </div>
                    <div style="background:rgba(255,255,255,0.07); border-radius:50px; height:5px; overflow:hidden;">
                        <div style="width:{pct:.0f}%; height:100%;
                                    background:linear-gradient(90deg, {s_color}66, {s_color});
                                    border-radius:50px;"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Interpretation section ──
    st.markdown("""
    <div style="padding:0 2rem; margin-top:0.5rem;">
        <p style="font-family:'Syne',sans-serif; font-size:11px; font-weight:700;
                   letter-spacing:0.12em; text-transform:uppercase; color:#8A9BB0; margin-bottom:1rem;">
            AI Clinical Interpretation
        </p>
    </div>
    """, unsafe_allow_html=True)

    insights = []
    if inp["glucose"] > 140:
        insights.append(("🍬", "Elevated glucose", f"Your fasting glucose of {inp['glucose']} mg/dL is significantly above normal. Consider HbA1c testing.", "#FF4D6D"))
    elif inp["glucose"] > 100:
        insights.append(("🍬", "Pre-diabetic range glucose", f"Glucose at {inp['glucose']} mg/dL suggests pre-diabetes. Dietary modification advised.", "#FFAA44"))
    if inp["bmi"] > 30:
        insights.append(("⚖️", "Obesity detected", f"BMI of {inp['bmi']:.1f} kg/m² falls in the obese category. Weight management is critical.", "#FF4D6D"))
    elif inp["bmi"] > 25:
        insights.append(("⚖️", "Overweight range", f"BMI of {inp['bmi']:.1f} is slightly elevated. A 5–10% weight reduction can significantly lower risk.", "#FFAA44"))
    if inp["dpf"] > 0.8:
        insights.append(("🧬", "High genetic risk factor", f"DPF of {inp['dpf']:.3f} indicates strong hereditary diabetes susceptibility.", "#FF4D6D"))
    if inp["age"] > 45:
        insights.append(("🎂", "Age-related risk", f"Age {inp['age']} places you in a higher-risk demographic for Type 2 diabetes.", "#FFAA44"))
    if not insights:
        insights.append(("✅", "Parameters within acceptable range", "Your biomarkers are largely within normal limits. Continue preventive health practices.", "#00D4AA"))

    with st.container():
        st.markdown("<div style='padding:0 2rem;'>", unsafe_allow_html=True)
        for icon, title, desc, col in insights:
            st.markdown(f"""
            <div style="display:flex; gap:1rem; padding:1rem; margin-bottom:0.8rem;
                        background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.07);
                        border-radius:12px; border-left:3px solid {col};">
                <div style="font-size:1.4rem;">{icon}</div>
                <div>
                    <div style="color:{col}; font-family:'Syne',sans-serif; font-weight:700; font-size:0.9rem;">
                        {title}
                    </div>
                    <div style="color:#C5CDD8; font-size:13px; margin-top:3px;">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── PDF Download ──
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='padding:0 2rem;'>", unsafe_allow_html=True)
    _,  dl_col, _ = st.columns([2, 1, 2])
    with dl_col:
        if st.button("📥  Download PDF Report", key="dl_pdf"):
            pdf_content = generate_pdf_report(res, insights)
            st.download_button(
                label="⬇ Save Report",
                data=pdf_content,
                file_name=f"GlycoSense_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                key="save_report",
            )
    st.markdown("</div>", unsafe_allow_html=True)


def generate_pdf_report(res, insights):
    """Generate a plain-text report (replace with fpdf2 for real PDF)."""
    inp = res["inputs"]
    lines = [
        "═" * 60,
        "        GlycoSense · Diabetes AI — Clinical Report",
        "═" * 60,
        f"  Generated : {res['timestamp']}",
        f"  Patient   : {st.session_state.username}",
        "",
        "── PREDICTION RESULT ─────────────────────────────────",
        f"  Outcome    : {'DIABETIC RISK DETECTED' if res['label'] == 1 else 'LOW RISK — HEALTHY RANGE'}",
        f"  Confidence : {res['confidence']*100:.1f}%",
        f"  Risk Prob  : {res['prob']*100:.1f}%",
        "",
        "── BIOMARKER VALUES ──────────────────────────────────",
        f"  Pregnancies        : {inp['pregnancies']}",
        f"  Glucose            : {inp['glucose']} mg/dL",
        f"  Blood Pressure     : {inp['blood_pressure']} mmHg",
        f"  BMI                : {inp['bmi']:.1f} kg/m²",
        f"  Diabetes Pedigree  : {inp['dpf']:.3f}",
        f"  Age                : {inp['age']} years",
        "",
        "── CLINICAL INSIGHTS ─────────────────────────────────",
    ]
    for _, title, desc, _ in insights:
        lines += [f"  • {title}", f"    {desc}", ""]
    lines += [
        "── DISCLAIMER ────────────────────────────────────────",
        "  This report is generated by an AI model and does NOT",
        "  replace professional medical advice. Consult a",
        "  qualified physician for clinical decisions.",
        "═" * 60,
    ]
    return "\n".join(lines).encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: DIET PLAN
# ══════════════════════════════════════════════════════════════════════════════
def diet_page():
    st.markdown("""
    <div style="padding: 2rem 2rem 0.5rem;">
        <h1 style="font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; color:#E8EDF2;">
            Personalised Diet Plan
        </h1>
        <p style="color:#8A9BB0; font-size:14px;">
            AI-generated meal plan tailored to your prediction outcome and metabolic profile.
        </p>
    </div>
    """, unsafe_allow_html=True)

    res = st.session_state.prediction_result

    if not res:
        st.markdown("""
        <div style="text-align:center; padding:5rem 0; color:#8A9BB0;">
            <div style="font-size:3rem; margin-bottom:1rem; opacity:0.3;">🥗</div>
            <p>Run a prediction first to get your personalised diet plan.</p>
        </div>
        """, unsafe_allow_html=True)
        return

    plan = get_diet_plan(res["label"], res["inputs"]["bmi"], res["inputs"]["glucose"])
    label = res["label"]
    color = "#FF4D6D" if label == 1 else "#00D4AA"

    # Title bar
    st.markdown(f"""
    <div style="margin:0 2rem 1.5rem; padding:1.2rem 1.5rem; border-radius:14px;
                background:linear-gradient(135deg, {color}15, transparent);
                border:1px solid {color}33;">
        <div style="font-family:'Syne',sans-serif; font-weight:800; font-size:1.1rem; color:{color};">
            🥗 {plan['title']}
        </div>
        <div style="color:#8A9BB0; font-size:13px; margin-top:3px;">
            Target: {plan['calories']} · Personalised for your metabolic profile
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Meal schedule
    meal_icons = {"Breakfast": "🌅", "Mid-Morning": "☀️", "Lunch": "🍛", "Evening Snack": "🌤️", "Dinner": "🌙"}
    st.markdown("<div style='padding:0 2rem;'>", unsafe_allow_html=True)
    st.markdown("""
    <p style="font-family:'Syne',sans-serif; font-size:11px; font-weight:700;
               letter-spacing:0.12em; text-transform:uppercase; color:#8A9BB0; margin-bottom:1rem;">
        Daily Meal Schedule
    </p>
    """, unsafe_allow_html=True)

    cols = st.columns(5)
    for i, (meal, items) in enumerate(plan["meals"].items()):
        with cols[i]:
            icon = meal_icons.get(meal, "🍽️")
            items_html = "".join([f"<li style='margin-bottom:4px;'>{it}</li>" for it in items])
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.07);
                        border-radius:14px; padding:1.2rem; height:100%;">
                <div style="font-size:1.6rem; margin-bottom:0.5rem;">{icon}</div>
                <div style="font-family:'Syne',sans-serif; font-weight:700; font-size:0.85rem;
                            color:#00D4AA; margin-bottom:0.8rem;">{meal}</div>
                <ul style="color:#C5CDD8; font-size:12px; padding-left:1.2rem; list-style:disc;">
                    {items_html}
                </ul>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # Avoid & Tips
    left, right = st.columns(2)
    with left:
        st.markdown("<div style='padding:0 0 0 2rem;'>", unsafe_allow_html=True)
        avoid_html = "".join([f"<li style='margin-bottom:6px; color:#FF4D6D;'>❌ {a}</li>" for a in plan["avoid"]])
        st.markdown(f"""
        <div style="background:rgba(255,77,109,0.05); border:1px solid rgba(255,77,109,0.2);
                    border-radius:14px; padding:1.5rem;">
            <div style="font-family:'Syne',sans-serif; font-weight:700; font-size:0.95rem;
                        color:#FF4D6D; margin-bottom:1rem;">🚫 Foods to Avoid</div>
            <ul style="padding-left:0; list-style:none; font-size:13px;">
                {avoid_html}
            </ul>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div style='padding:0 2rem 0 0;'>", unsafe_allow_html=True)
        tips_html = "".join([f"<li style='margin-bottom:6px; color:#00D4AA;'>💡 {t}</li>" for t in plan["tips"]])
        st.markdown(f"""
        <div style="background:rgba(0,212,170,0.05); border:1px solid rgba(0,212,170,0.2);
                    border-radius:14px; padding:1.5rem;">
            <div style="font-family:'Syne',sans-serif; font-weight:700; font-size:0.95rem;
                        color:#00D4AA; margin-bottom:1rem;">✅ Lifestyle Tips</div>
            <ul style="padding-left:0; list-style:none; font-size:13px;">
                {tips_html}
            </ul>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Download diet plan as PDF
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    _, dl_col, _ = st.columns([2, 1, 2])
    with dl_col:
        diet_report = generate_diet_report(plan, res)
        st.download_button(
            label="📥  Download Diet Plan",
            data=diet_report,
            file_name=f"GlycoSense_Diet_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain",
            key="dl_diet",
        )


def generate_diet_report(plan, res):
    lines = [
        "═" * 60,
        "        GlycoSense · Personalised Diet Plan",
        "═" * 60,
        f"  Generated : {res['timestamp']}",
        f"  Plan Type : {plan['title']}",
        f"  Target    : {plan['calories']}",
        "",
    ]
    for meal, items in plan["meals"].items():
        lines.append(f"── {meal.upper()} ──")
        for item in items:
            lines.append(f"   • {item}")
        lines.append("")
    lines += ["── FOODS TO AVOID ──"]
    for a in plan["avoid"]:
        lines.append(f"   ✗ {a}")
    lines += ["", "── LIFESTYLE TIPS ──"]
    for t in plan["tips"]:
        lines.append(f"   ✓ {t}")
    lines += ["", "═" * 60, "  Consult a dietitian for personalised clinical guidance.", "═" * 60]
    return "\n".join(lines).encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTER
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.authenticated:
    login_page()
else:
    topbar()
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    if st.session_state.page == "predict":
        prediction_page()
    elif st.session_state.page == "diagnostics":
        diagnostics_page()
    elif st.session_state.page == "diet":
        diet_page()