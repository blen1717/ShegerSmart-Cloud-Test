from pathlib import Path
from datetime import date, time

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="ShegerSmart | AI Transit", page_icon="🚌",
                   layout="wide", initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "transportation_rf_100_trees.pkl"
LOCATIONS_PATH = BASE_DIR / "data" / "location_mapping.csv"
ROUTES_PATH = BASE_DIR / "data" / "route_mileage.csv"


# ===== DESIGN =====

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700;800&family=Manrope:wght@400;500;600;700&family=Noto+Sans+Ethiopic:wght@600;800&display=swap');

:root {
    --green:#0B7A43; --deep:#07361F; --gold:#F5B700; --red:#C8312B;
    --paper:#F3F6F1; --ink:#12281D; --muted:#5B6E62; --line:#DCE5DB;
    /* woven border inspired by Ethiopian tibeb */
    --tibeb:
        linear-gradient(45deg, transparent 35%, #07361F 35% 65%, transparent 65%) 0 0/14px 14px,
        linear-gradient(-45deg, transparent 35%, #07361F 35% 65%, transparent 65%) 0 0/14px 14px,
        linear-gradient(90deg, #0B7A43 33%, #F5B700 33% 66%, #C8312B 66%) 0 0/84px 100%;
}

.stApp { background:var(--paper); color:var(--ink); font-family:'Manrope','Noto Sans Ethiopic',sans-serif; }
.stApp h1,.stApp h2,.stApp h3,.section-heading { font-family:'Sora','Noto Sans Ethiopic',sans-serif; color:var(--deep); }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1100px; padding-top:3.5rem; }

/* sidebar */
[data-testid="stSidebar"] { background:var(--deep); border-right:6px solid var(--gold); }
[data-testid="stSidebar"] :is(h1,h2,h3,p,label,span) { color:#fff !important; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:8px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    width:100%; padding:10px 12px; border-radius:10px; background:rgba(255,255,255,.07);
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(255,255,255,.16); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:var(--gold); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:var(--deep) !important; font-weight:700; }

/* hero */
.hero {
    position:relative; overflow:hidden; border-radius:22px; padding:40px 40px 108px; margin-bottom:28px;
    background:radial-gradient(circle at 88% 10%, rgba(245,183,0,.35), transparent 38%),
               linear-gradient(135deg,#07361F,#0B7A43);
    box-shadow:0 18px 36px -18px rgba(7,54,31,.6);
}
.hero::after { content:""; position:absolute; left:0; right:0; bottom:0; height:14px; background:var(--tibeb); }
.hero .amharic { font:800 22px 'Noto Sans Ethiopic',sans-serif; color:var(--gold); }
.hero h1 { color:#fff !important; font-size:clamp(28px,4vw,44px); line-height:1.2; max-width:720px; padding:8px 0; }
.hero p { color:#E3F0E6; max-width:600px; line-height:1.7; margin:0; }

/* road and moving bus */
.road { position:absolute; left:0; right:0; bottom:14px; height:34px; background:#1D2B24; }
.road::before { content:""; position:absolute; left:0; right:0; top:16px; height:3px;
    background:repeating-linear-gradient(90deg,var(--gold) 0 24px,transparent 24px 44px); }
.bus { position:absolute; bottom:24px; font-size:42px; line-height:1; animation:drive 14s linear infinite; }
.bus span { display:inline-block; transform:scaleX(-1); }
@keyframes drive { from { left:-60px; } to { left:100%; } }
@media (prefers-reduced-motion:reduce) { .bus { animation:none; left:75%; } }

/* headings */
.section-heading { font-size:22px; font-weight:800; margin:24px 0 16px; display:flex; flex-direction:column; gap:10px; }
.section-heading::after { content:""; width:84px; height:8px; background:var(--tibeb); }

/* inputs */
.stApp [data-testid="stWidgetLabel"] p { font-weight:700; }
.stApp div[data-baseweb="select"] > div,
.stApp div[data-baseweb="input"] {
    background:#fff; border:2px solid var(--line); border-radius:12px; min-height:50px;
}
.stApp div[data-baseweb="select"] > div:focus-within,
.stApp div[data-baseweb="input"]:focus-within { border-color:var(--green); box-shadow:0 0 0 4px rgba(11,122,67,.15); }

/* buttons */
div.stButton > button {
    min-height:54px; border-radius:14px; border:2px solid var(--green); background:#fff; color:var(--green);
    box-shadow:0 5px 0 var(--deep); transition:transform .15s, box-shadow .15s;
}
div.stButton > button p { font-weight:700; font-size:16px; }
[data-testid="stColumn"]:first-child div.stButton > button { background:var(--gold); border-color:var(--gold); color:var(--deep); }
div.stButton > button:hover { transform:translateY(-2px); box-shadow:0 7px 0 var(--deep); border-color:var(--deep); color:var(--deep); }
div.stButton > button:active { transform:translateY(4px); box-shadow:0 1px 0 var(--deep); }
div.stButton > button:focus-visible { outline:3px solid var(--red); outline-offset:3px; }

/* metrics, styled like destination boards */
[data-testid="stMetric"] { background:var(--deep); border-radius:14px; padding:18px 20px; border-bottom:6px solid var(--gold); }
[data-testid="stMetric"] [data-testid="stMetricLabel"] * { color:#BFD8C6; }
[data-testid="stMetric"] [data-testid="stMetricValue"] { color:var(--gold); font-family:'Sora',sans-serif; font-size:28px; }
[data-testid="stMetricValue"] * { white-space:normal; }

/* tables, chart, alerts */
[data-testid="stDataFrame"], [data-testid="stVegaLiteChart"] {
    background:#fff; border:1px solid var(--line); border-radius:14px; padding:8px; }
[data-testid="stAlert"] { border-left:6px solid var(--green); border-radius:12px; }
hr { border-color:var(--line); }

/* footer */
.footer { text-align:center; color:var(--muted); line-height:1.9; }
.footer::before { content:""; display:block; height:12px; background:var(--tibeb); margin-bottom:18px; }
.footer b { color:var(--green); font-family:'Sora',sans-serif; }
.footer em { color:var(--red); font-style:normal; font-weight:700; }

@media (max-width:768px) { .hero { padding:24px 22px 96px; } }
</style>
""", unsafe_allow_html=True)


# ===== LOAD MODEL AND DATA =====

@st.cache_resource
def load_model():
    print("STEP 1: Starting model loading", flush=True)
    model = joblib.load(MODEL_PATH)
    print("STEP 2: Model loaded successfully", flush=True)
    return model


@st.cache_data
def load_data():
    locations = pd.read_csv(LOCATIONS_PATH)
    route_mileage = pd.read_csv(ROUTES_PATH)
    return locations, route_mileage


try:
    rf_model = load_model()
    locations, route_mileage = load_data()
except Exception as error:
    st.error("The application could not load its model or data.")
    st.exception(error)
    st.stop()

EXPECTED_FEATURES = [
    "DayofWeek", "Beginning_Time_Minutes", "Mileage",
    "Initial latitude", "Initial longitude",
    "Final latitude", "Final longitude"
]

if list(rf_model.feature_names_in_) != EXPECTED_FEATURES:
    st.error("The model input features do not match the application.")
    st.stop()


# ===== PREDICTION =====

def predict_travel_time(start_location, destination, travel_date, departure_time):
    start = locations[locations["Location"] == start_location].iloc[0]
    end = locations[locations["Location"] == destination].iloc[0]

    route = route_mileage[
        (route_mileage["Start"] == start_location)
        & (route_mileage["Destination"] == destination)
    ]

    if not route.empty:
        mileage = float(route.iloc[0]["Mileage"])
    else:
        reverse_route = route_mileage[
            (route_mileage["Start"] == destination)
            & (route_mileage["Destination"] == start_location)
        ]
        if not reverse_route.empty:
            mileage = float(reverse_route.iloc[0]["Mileage"])
        else:
            mileage = float(route_mileage["Mileage"].median())

    input_data = pd.DataFrame([{
        "DayofWeek": pd.Timestamp(travel_date).dayofweek,
        "Beginning_Time_Minutes": departure_time.hour * 60 + departure_time.minute,
        "Mileage": mileage,
        "Initial latitude": float(start["Latitude"]),
        "Initial longitude": float(start["Longitude"]),
        "Final latitude": float(end["Latitude"]),
        "Final longitude": float(end["Longitude"])
    }])

    return float(rf_model.predict(input_data)[0]) * 60


def recommend_departure_time(start_location, destination, travel_date):
    results = []
    for timestamp in pd.date_range("06:00", "18:00", freq="15min"):
        predicted = predict_travel_time(
            start_location, destination, travel_date, timestamp.time())
        results.append({
            "Departure Time": timestamp.strftime("%H:%M"),
            "Predicted Travel Time": predicted
        })

    return pd.DataFrame(results).sort_values(
        "Predicted Travel Time").reset_index(drop=True)


def heading(text):
    st.markdown(f'<div class="section-heading">{text}</div>', unsafe_allow_html=True)


# ===== SIDEBAR =====

with st.sidebar:
    st.markdown("# 🚌 ShegerSmart")
    st.caption("AI-powered public transportation")
    st.divider()
    page = st.radio("NAVIGATION",
                    ["Journey Planner", "Model Insights", "About ShegerSmart"])
    st.divider()
    st.markdown("### 🧠 AI ENGINE")
    st.markdown(
        '<div style="background:#0B7A43; border-left:5px solid #F5B700; '
        'border-radius:10px; padding:12px; font-weight:700;">'
        '✓ Random Forest model loaded</div>',
        unsafe_allow_html=True)
    st.caption("100 Decision Trees")
    st.caption("7 Input Features")
    st.divider()
    st.caption("Developed as an AI transportation project.")


# ===== HEADER =====

st.markdown("""
    <div class="hero">
        <div class="amharic">ሸገር</div>
        <h1>ShegerSmart: smarter bus journeys for Addis Ababa 🇪🇹</h1>
        <p>See how long your trip is likely to take and find
        a better time to leave.</p>
        <div class="road"></div>
        <div class="bus" aria-hidden="true"><span>🚌</span></div>
    </div>
""", unsafe_allow_html=True)


# ===== PAGE 1: JOURNEY PLANNER =====

if page == "Journey Planner":
    heading("🗺️ Plan Your Journey")
    location_names = sorted(locations["Location"].dropna().unique().tolist())

    col1, col2 = st.columns(2)
    with col1:
        start_location = st.selectbox("Starting location", location_names)
    with col2:
        destination = st.selectbox("Destination", location_names,
                                   index=1 if len(location_names) > 1 else 0)

    col3, col4 = st.columns(2)
    with col3:
        travel_date = st.date_input("Travel date", value=date.today())
    with col4:
        departure_time = st.time_input("Departure time", value=time(8, 0))

    st.write("")
    predict_col, recommend_col = st.columns(2)
    with predict_col:
        predict_button = st.button("🔮 Predict Travel Time", use_container_width=True)
    with recommend_col:
        recommend_button = st.button("➜ Top 5 Departure Times", use_container_width=True)

    if start_location == destination:
        if predict_button or recommend_button:
            st.warning("Please select two different locations.")
    else:
        if predict_button:
            try:
                predicted = predict_travel_time(
                    start_location, destination, travel_date, departure_time)
                st.session_state["prediction"] = {
                    "start": start_location,
                    "destination": destination,
                    "date": travel_date,
                    "time": departure_time.strftime("%H:%M"),
                    "minutes": predicted
                }
            except Exception as error:
                st.error(f"Prediction failed: {error}")

        if recommend_button:
            with st.spinner("Analyzing departure times..."):
                try:
                    results = recommend_departure_time(
                        start_location, destination, travel_date)
                    st.session_state["recommendations"] = {
                        "start": start_location,
                        "destination": destination,
                        "date": travel_date,
                        "results": results
                    }
                except Exception as error:
                    st.error(f"Recommendation failed: {error}")

    prediction = st.session_state.get("prediction")

    if prediction and (
        prediction["start"] == start_location
        and prediction["destination"] == destination
        and prediction["date"] == travel_date
        and prediction["time"] == departure_time.strftime("%H:%M")
    ):
        st.divider()
        heading("🔮 Your AI Prediction")
        r1, r2, r3 = st.columns(3)
        r1.metric("From", prediction["start"])
        r2.metric("To", prediction["destination"])
        r3.metric("Estimated journey", f'{prediction["minutes"]:.1f} min')
        st.info(
            f'For departure at {prediction["time"]}, '
            f'the estimated journey duration is '
            f'{prediction["minutes"]:.1f} minutes.')

    recommendation = st.session_state.get("recommendations")

    if recommendation and (
        recommendation["start"] == start_location
        and recommendation["destination"] == destination
        and recommendation["date"] == travel_date
    ):
        results = recommendation["results"]
        st.divider()
        heading("⭐ Smart Departure Recommendations")

        best = results.iloc[0]
        c1, c2 = st.columns(2)
        c1.metric("Best departure time", best["Departure Time"])
        c2.metric("Estimated journey", f'{best["Predicted Travel Time"]:.1f} min')

        top5 = results.head(5).copy()
        top5.insert(0, "Rank", range(1, len(top5) + 1))
        top5["Predicted Travel Time"] = top5["Predicted Travel Time"].round(2)

        st.markdown("### 🏆 Top 5 departure times")
        st.dataframe(top5, use_container_width=True, hide_index=True)

        st.markdown("### 📊 Departure-time comparison")
        chart_data = results.sort_values("Departure Time").set_index("Departure Time")
        st.line_chart(chart_data, y="Predicted Travel Time", use_container_width=True)

        st.caption("The chart compares predicted journey duration "
                   "across departure times from 06:00 to 18:00.")
        st.info("Recommendations are based on predicted journey "
                "duration from historical transportation data. "
                "They do not account for live traffic or bus availability.")


# ===== PAGE 2: MODEL INSIGHTS =====

elif page == "Model Insights":
    heading("🧠 Behind the AI Model")
    st.write("ShegerSmart uses a trained Random Forest Regression "
             "model to estimate public transportation journey duration.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", "Random Forest")
    c2.metric("Decision Trees", "100")
    c3.metric("Input Features", "7")
    st.divider()

    st.markdown("### 📥 Model input features")
    feature_descriptions = pd.DataFrame({
        "Feature": EXPECTED_FEATURES,
        "Description": [
            "Day of the week",
            "Departure time converted into minutes",
            "Estimated route distance",
            "Starting latitude",
            "Starting longitude",
            "Destination latitude",
            "Destination longitude"
        ]
    })
    st.dataframe(feature_descriptions, use_container_width=True, hide_index=True)

    st.markdown("### ⚙️ How the prediction works")
    st.markdown("""
    1. The passenger selects a starting location and destination.
    2. The application retrieves location coordinates.
    3. Route mileage is obtained from the route dataset.
    4. The date is converted into a day-of-week value.
    5. Departure time is converted into minutes.
    6. The seven features are passed to the trained Random Forest.
    7. The model predicts journey duration in hours.
    8. The application converts the prediction into minutes.
    """)
    st.divider()

    st.markdown("### 📈 Model performance")
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", "94.03%")
    m2.metric("MAE", "2.94 min")
    m3.metric("RMSE", "6.75 min")
    st.caption(
        "These are the same-test-split evaluation results for the "
        "100-tree Random Forest model. They are historical evaluation "
        "metrics, not live measurements. MAE represents average "
        "absolute prediction error, while RMSE gives greater weight "
        "to larger errors.")


# ===== PAGE 3: ABOUT =====

elif page == "About ShegerSmart":
    heading("🇪🇹 About ShegerSmart")
    st.write("""
    ShegerSmart is an AI-based public transportation project
    designed to estimate travel time and help passengers identify
    potentially better departure times in Addis Ababa.

    The system uses historical bus GPS data and machine-learning
    techniques to learn patterns in journey duration.
    """)

    st.markdown("### 🛠️ Project technology")
    for name, description in [
        ("Python", "Main programming language"),
        ("Pandas", "Data processing"),
        ("Scikit-learn", "Machine learning"),
        ("Random Forest", "Travel-time prediction"),
        ("Streamlit", "Interactive application"),
        ("Joblib", "Saved model loading")
    ]:
        st.markdown(f"**{name}** — {description}")

    st.divider()
    st.markdown("### ⚠️ Current limitations")
    st.info("""
    This prototype uses historical transportation data.

    It does not currently connect to live GPS tracking,
    real-time traffic, weather information, or live bus schedules.

    Predictions are estimates and should not be interpreted
    as guaranteed arrival times.
    """)


# ===== FOOTER =====

st.divider()
st.markdown("""
    <div class="footer">
        <b>🚌 ShegerSmart</b><br>
        AI-based public transportation<br>
        Built with Python, Scikit-learn and Streamlit<br>
        <em>Travel smarter. Arrive better.</em>
    </div>
""", unsafe_allow_html=True)
