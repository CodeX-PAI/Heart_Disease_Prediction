# Heart Disease Prediction Dashboard
# Run with:  py -m streamlit run app.py

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data_prep import load_train_data
from train_pipeline import tune_model

# ======================================================================
#  Team and course name
# ======================================================================
COURSE = "Programming for AI"
TEAM = {
    "members": ["Inshra", "Maira Khan", "Sheema Awais"],
    "color": "#1B998B",
}

ORIGINAL_ROWS = 303
# ======================================================================

INK, CRIMSON, TEAL, AMBER, BLUE = "#14213D", "#D62839", "#1B998B", "#F2A541", "#3A86FF"

st.set_page_config(page_title="Heart Disease Prediction", page_icon="🫀", layout="wide")


def md(html: str):
    """Send HTML to Streamlit on one line so Markdown never breaks it."""
    st.markdown(
        " ".join(line.strip() for line in html.splitlines()), unsafe_allow_html=True
    )


# ---------- Styling ----------
md("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');
.block-container { padding-top: 1.5rem; max-width: 1200px; }
h1, h2, h3 { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; letter-spacing: -0.01em; }
button[data-baseweb="tab"] { font-size: 1.02rem; font-weight: 600; padding: 0.7rem 1.1rem; }
.hero { background: #14213D; border-radius: 20px; padding: 2rem 2.2rem 1.2rem; color: #fff; margin-bottom: 1.2rem; overflow: hidden; }
.hero h1 { font-family: 'DM Serif Display', Georgia, serif; font-size: 2.6rem; font-weight: 400; line-height: 1.1; margin: 0 0 .5rem; color: #fff; padding: 0; }
.hero p { color: #C9D3E6; font-size: 1.05rem; margin: 0; max-width: 46rem; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
.hero .tag { display: inline-block; background: rgba(255,255,255,.12); color: #fff; border-radius: 999px; padding: .25rem .8rem; font-size: .82rem; margin: 0 .4rem .9rem 0; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
.ecg { width: 100%; height: 70px; margin-top: 1rem; }
.ecg path { fill: none; stroke: #FF5A6B; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 1400; stroke-dashoffset: 1400; animation: draw 2.6s ease-out forwards; }
@keyframes draw { to { stroke-dashoffset: 0; } }
@media (prefers-reduced-motion: reduce) { .ecg path { animation: none; stroke-dashoffset: 0; } }
.card { background: #fff; color: #14213D; border-radius: 14px; padding: 1rem 1.2rem; border-top: 5px solid var(--c, #14213D); box-shadow: 0 2px 10px rgba(20,33,61,.10); height: 100%; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
.card .label { color: #5B6B88; font-size: .88rem; font-weight: 600; }
.card .value { font-size: 2rem; font-weight: 700; color: var(--c, #14213D); line-height: 1.2; }
.card .note { color: #5B6B88; font-size: .82rem; margin-top: .2rem; }
.cm { display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }
.cm div { border-radius: 14px; padding: 1rem; color: #fff; text-align: center; }
.cm .n { font-size: 2.2rem; font-weight: 700; line-height: 1.1; }
.cm .t { font-size: .88rem; opacity: .95; }
.result { border-radius: 16px; padding: 1.4rem 1.6rem; color: #fff; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; margin-top: .6rem; }
.result h2 { color: #fff; margin: 0 0 .3rem; padding: 0; font-size: 1.7rem; }
.result p { margin: 0; font-size: 1rem; }
.track { background: rgba(255,255,255,.28); border-radius: 999px; height: 16px; margin-top: 1rem; overflow: hidden; }
.fill { background: #fff; height: 100%; border-radius: 999px; }
.foot { text-align: center; color: #7A879E; font-size: .85rem; margin-top: 2rem; }
</style>
""")

# ---------- Plain-language names ----------
FEATURE_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG result",
    "thalach": "Max heart rate",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression",
    "slope": "ST slope",
    "ca": "Major vessels coloured",
    "thal": "Thalassemia test",
}
SEX = {1: "Male", 0: "Female"}
CP = {
    1: "Typical angina",
    2: "Atypical angina",
    3: "Non-anginal pain",
    4: "No symptoms",
}
YES_NO = {0: "No", 1: "Yes"}
ECG = {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}
SLOPE = {1: "Upsloping", 2: "Flat", 3: "Downsloping"}
THAL = {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}


def stat(label, value, color, note=""):
    return (
        f'<div class="card" style="--c:{color}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="note">{note}</div></div>'
    )


# ---------- Load model and data (Cloud-safe) ----------
@st.cache_data
def get_data():
    return load_train_data()


@st.cache_resource
def get_model():
    # Try loading saved model first (works locally)
    try:
        return joblib.load("heart_model.joblib"), "loaded"
    except Exception:
        # Fallback for Streamlit Cloud: retrain in the Cloud environment
        X_tr, X_te, y_tr, y_te = get_data()
        grid = tune_model(X_tr, y_tr)
        best = grid.best_estimator_
        try:
            joblib.dump(best, "heart_model.joblib")
        except Exception:
            pass
        return best, "retrained on Cloud"


X_train, X_test, y_train, y_test = get_data()
model, model_source = get_model()

X_all = pd.concat([X_train, X_test])
y_all = pd.concat([y_train, y_test])
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About US")
    st.write("**Team CodeX**")
    for name in TEAM["members"]:
        st.write(name)
    st.divider()
    st.write("**Data:** Cleveland Heart Disease")
    st.write("**Model:** Random Forest in a scikit-learn Pipeline")
    st.caption(f"Model source: {model_source}")
    st.caption("For learning only. Not medical advice.")

# ---------- Hero ----------
md(f"""
<div class="hero">
<span class="tag">{COURSE}</span><span class="tag">Group project</span>
<h1>Heart Disease Prediction</h1>
<p>An end-to-end machine learning pipeline that learns from clinical measurements
to predict heart disease. Explore the data, check the results, and try it yourself.</p>
<svg class="ecg" viewBox="0 0 1200 70" preserveAspectRatio="none" aria-hidden="true">
<path d="M0,38 L150,38 L175,38 L195,8 L215,66 L235,22 L255,38 L420,38 L445,38 L465,8 L485,66 L505,22 L525,38 L690,38 L715,38 L735,8 L755,66 L775,22 L795,38 L960,38 L985,38 L1005,8 L1025,66 L1045,22 L1065,38 L1200,38"/>
</svg>
</div>
""")

tab_data, tab_model, tab_predict = st.tabs(
    ["Explore the data", "Model results", "Try a prediction"]
)

# ---------- Tab 1: Data ----------
with tab_data:
    st.subheader("Healthy and sick patients")
    n_healthy, n_sick = int((y_all == 0).sum()), int((y_all == 1).sum())
    left, right = st.columns([1, 2])
    with left:
        st.markdown(stat("No disease", n_healthy, TEAL), unsafe_allow_html=True)
        st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)
        st.markdown(
            stat(
                "Disease",
                n_sick,
                CRIMSON,
                "The groups are close in size, "
                "so we report F1-score next to accuracy.",
            ),
            unsafe_allow_html=True,
        )
    with right:
        st.bar_chart(
            pd.DataFrame(
                {"Patients": [n_healthy, n_sick]}, index=["No disease", "Disease"]
            ),
            color=BLUE,
        )

    st.divider()
    st.subheader("Compare a measurement")
    feature = st.selectbox(
        "Choose a measurement",
        ["age", "chol", "trestbps", "thalach", "oldpeak"],
        format_func=lambda c: FEATURE_NAMES[c],
    )
    bins = np.histogram_bin_edges(X_all[feature], bins=10)
    fmt = "{:.1f}" if feature == "oldpeak" else "{:.0f}"
    labels = [
        f"{fmt.format(bins[i])}-{fmt.format(bins[i + 1])}" for i in range(len(bins) - 1)
    ]
    hist = pd.DataFrame(
        {
            "No disease": np.histogram(X_all.loc[y_all == 0, feature], bins=bins)[0],
            "Disease": np.histogram(X_all.loc[y_all == 1, feature], bins=bins)[0],
        },
        index=labels,
    )
    st.bar_chart(hist, color=[TEAL, CRIMSON])
    st.caption("Each bar shows how many patients fall in that range.")

    st.divider()
    st.subheader("Chest pain type and disease")
    rate = (y_all.groupby(X_all["cp"]).mean() * 100).round(1)
    rate.index = [CP.get(int(i), i) for i in rate.index]
    st.bar_chart(pd.DataFrame({"Patients with disease (%)": rate}), color=CRIMSON)

    st.divider()
    st.subheader("Average values: healthy vs sick")
    avg = X_all.groupby(y_all.map({0: "No disease", 1: "Disease"})).mean().T.round(1)
    avg.index = [FEATURE_NAMES[c] for c in avg.index]
    st.dataframe(avg)

# ---------- Tab 2: Model results ----------
with tab_model:
    st.subheader("How well does the model do on the test set?")
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        stat("Accuracy", f"{acc:.1%}", TEAL, "All predictions that were right"),
        unsafe_allow_html=True,
    )
    m2.markdown(
        stat("F1-score", f"{f1:.1%}", CRIMSON, "Balance of precision and recall"),
        unsafe_allow_html=True,
    )
    m3.markdown(
        stat(
            "Precision",
            f"{precision_score(y_test, y_pred):.1%}",
            BLUE,
            "When it says disease, how often it is right",
        ),
        unsafe_allow_html=True,
    )
    m4.markdown(
        stat(
            "Recall",
            f"{recall_score(y_test, y_pred):.1%}",
            AMBER,
            "Sick patients the model finds",
        ),
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Right and wrong predictions")
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    c_left, c_right = st.columns([1, 1])
    with c_left:
        md(f"""
        <div class="cm">
        <div style="background:{TEAL}"><div class="n">{tn}</div><div class="t">Healthy, predicted healthy</div></div>
        <div style="background:{AMBER}"><div class="n">{fp}</div><div class="t">Healthy, predicted sick</div></div>
        <div style="background:{CRIMSON}"><div class="n">{fn}</div><div class="t">Sick, predicted healthy</div></div>
        <div style="background:{TEAL}"><div class="n">{tp}</div><div class="t">Sick, predicted sick</div></div>
        </div>
        """)
    with c_right:
        st.write(
            f"**{tn + tp} of {len(y_test)}** test patients were predicted correctly."
        )
        st.write(
            f"The model missed **{fn}** sick patient(s). In medicine, missing a sick patient "
            "is the costliest mistake, which is why recall matters."
        )

    st.divider()
    st.subheader("Best settings found by GridSearchCV")
    try:
        rf = model.named_steps["rf"]
        depth = "No limit" if rf.max_depth is None else rf.max_depth
        b1, b2 = st.columns(2)
        b1.markdown(
            stat("Number of trees", rf.n_estimators, BLUE, "n_estimators"),
            unsafe_allow_html=True,
        )
        b2.markdown(
            stat("Maximum depth", depth, AMBER, "max_depth"), unsafe_allow_html=True
        )

        st.subheader("Which measurements matter most?")
        imp = pd.Series(rf.feature_importances_, index=X_test.columns).sort_values(
            ascending=False
        )
        imp.index = [FEATURE_NAMES[c] for c in imp.index]
        st.bar_chart(imp, color=TEAL, horizontal=True)
    except (KeyError, AttributeError):
        st.info(
            "Settings and importances are shown when the pipeline step is named 'rf'."
        )

# ---------- Tab 3: Prediction ----------
with tab_predict:
    st.subheader("Enter a patient's measurements")
    st.caption("Change the values, then press Predict at the bottom.")

    with st.form("predict_form"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("**Patient**")
            age = st.slider("Age (years)", 29, 77, 55)
            sex = st.radio("Sex", list(SEX), format_func=SEX.get, horizontal=True)
            cp = st.selectbox("Chest pain type", list(CP), format_func=CP.get, index=3)
        with b:
            st.markdown("**Blood tests and vitals**")
            trestbps = st.slider("Resting blood pressure (mm Hg)", 94, 200, 130)
            chol = st.slider("Cholesterol (mg/dl)", 126, 564, 240)
            fbs = st.radio(
                "Fasting blood sugar above 120?",
                list(YES_NO),
                format_func=YES_NO.get,
                horizontal=True,
            )
            thalach = st.slider("Highest heart rate reached (bpm)", 71, 202, 150)
        with c:
            st.markdown("**Heart tests**")
            restecg = st.selectbox("Resting ECG", list(ECG), format_func=ECG.get)
            exang = st.radio(
                "Chest pain during exercise?",
                list(YES_NO),
                format_func=YES_NO.get,
                horizontal=True,
            )
            oldpeak = st.slider("ST depression (oldpeak)", 0.0, 6.2, 1.0, step=0.1)
            slope = st.selectbox(
                "ST slope", list(SLOPE), format_func=SLOPE.get, index=1
            )
            ca = st.selectbox("Major vessels coloured (0 to 3)", [0, 1, 2, 3])
            thal = st.selectbox("Thalassemia test", list(THAL), format_func=THAL.get)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        sample = pd.DataFrame(
            [
                {
                    "age": age,
                    "sex": sex,
                    "cp": cp,
                    "trestbps": trestbps,
                    "chol": chol,
                    "fbs": fbs,
                    "restecg": restecg,
                    "thalach": thalach,
                    "exang": exang,
                    "oldpeak": oldpeak,
                    "slope": slope,
                    "ca": ca,
                    "thal": thal,
                }
            ]
        )[list(X_test.columns)]
        pred = int(model.predict(sample)[0])
        prob = float(model.predict_proba(sample)[0][1])

        if pred == 1:
            color, title = CRIMSON, "Heart disease predicted"
        else:
            color, title = TEAL, "No heart disease predicted"
        md(f"""
        <div class="result" style="background:{color}">
        <h2>{title}</h2>
        <p>Probability of heart disease: <b>{prob:.0%}</b></p>
        <div class="track"><div class="fill" style="width:{prob * 100:.0f}%"></div></div>
        </div>
        """)
        st.caption(
            "This is a classroom model trained on a small dataset. It is not a medical diagnosis."
        )

md(
    f'<div class="foot">{COURSE} · Heart Disease Prediction Pipeline · Built with Python and Streamlit</div>'
)
