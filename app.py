
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# ==========================================
# STEP 1: PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Stroke Prediction System",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "logistic_regression_tuned.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold.json"

EXPLAINABILITY_IMAGE = BASE_DIR / "screenshots" / "feature_explainability.png"
EXPLAINABILITY_CSV = BASE_DIR / "models" / "feature_explainability.csv"

STROKE_GRAPH = BASE_DIR / "screenshots" / "stroke_distribution_detail.png"
AGE_GRAPH = BASE_DIR / "screenshots" / "age_distribution.png"
GENDER_GRAPH = BASE_DIR / "screenshots" / "gender_distribution.png"
GLUCOSE_GRAPH = BASE_DIR / "screenshots" / "glucose_distribution.png"


# ==========================================
# STEP 2: LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        threshold_data = json.load(file)

    return model, threshold_data["threshold"]


# ==========================================
# STEP 3: CUSTOM FRONTEND DESIGN
# ==========================================

st.markdown("""
<style>

/* Overall application background */
.stApp {
    background-color: #f5f8fc !important;
    color: #1e293b !important;
}

/* REMOVE DARK STREAMLIT HEADER BACKGROUND */
header[data-testid="stHeader"] {
    background-color: #f5f8fc !important;
    box-shadow: none !important;
}

/* Streamlit toolbar */
div[data-testid="stToolbar"] {
    background-color: #f5f8fc !important;
}

/* Application header */
.stAppHeader {
    background-color: #f5f8fc !important;
}

/* Toolbar background */
.stAppToolbar {
    background-color: #f5f8fc !important;
}

/* Top decoration */
div[data-testid="stDecoration"] {
    background: #f5f8fc !important;
}

/* Main content background */
[data-testid="stAppViewContainer"] {
    background-color: #f5f8fc !important;
}

/* Main headings */
h1, h2, h3 {
    color: #123456 !important;
}

/* Normal text */
p {
    color: #334155;
}

/* Dataset metric cards */
div[data-testid="stMetric"] {
    background-color: #ffffff !important;
    padding: 22px !important;
    border-radius: 14px !important;
    border: 1px solid #dbe4ee !important;
    box-shadow: 0 3px 10px rgba(0,0,0,0.05);
}

/* Metric labels */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #475569 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}

/* Metric numbers */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #123456 !important;
    font-size: 36px !important;
    font-weight: 700 !important;
}

/* Buttons */
.stButton button {
    background-color: #176b87 !important;
    color: #ffffff !important;
    border-radius: 8px;
    width: 100%;
    height: 45px;
    font-weight: bold;
    border: none;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #eaf1f8 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #123456 !important;
}

/* Patient form */
div[data-testid="stForm"] {
    background-color: #ffffff !important;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dbe4ee;
}

/* Input labels */
div[data-testid="stWidgetLabel"] p {
    color: #334155 !important;
    font-weight: 500;
}

/* Dividers */
hr {
    border-color: #dbe4ee !important;
}


/* =====================================================
   ACCESSIBILITY FIX: FORCE HIGH-CONTRAST TEXT EVERYWHERE
   ===================================================== */

/* Main page and general text */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    color: #1f2937 !important;
}

.stApp p,
.stApp li,
.stApp label,
.stApp span,
.stApp div[data-testid="stMarkdownContainer"] {
    color: inherit;
}

/* Headings */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6 {
    color: #123456 !important;
}

/* Streamlit success, warning, info and error messages */
div[data-testid="stAlert"] {
    border-radius: 10px !important;
    border: 1px solid #cbd5e1 !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div,
div[data-testid="stAlert"] li {
    color: #172033 !important;
    opacity: 1 !important;
}

/* Explicit backgrounds for message types */
div[data-testid="stAlert"]:has(svg[ data-testid="stSuccessIcon" ]) {
    background-color: #e8f5ee !important;
}
div[data-testid="stAlert"]:has(svg[data-testid="stWarningIcon"]) {
    background-color: #fff7e6 !important;
}
div[data-testid="stAlert"]:has(svg[data-testid="stInfoIcon"]) {
    background-color: #eaf2ff !important;
}
div[data-testid="stAlert"]:has(svg[data-testid="stErrorIcon"]) {
    background-color: #fdecec !important;
}

/* Fallback: keep all alert text dark and readable */
div[data-testid="stAlert"] * {
    color: #172033 !important;
    opacity: 1 !important;
}

/* Input labels, selected values and placeholders */
div[data-testid="stWidgetLabel"] *,
.stSelectbox label,
.stNumberInput label,
.stTextInput label,
.stRadio label,
.stCheckbox label {
    color: #263445 !important;
}

.stSelectbox [data-baseweb="select"] *,
.stNumberInput input,
.stTextInput input,
textarea,
input {
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
}

input::placeholder,
textarea::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
    opacity: 1 !important;
}

/* Sidebar text */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #263445 !important;
}

/* Captions and helper text */
.stCaption,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #526174 !important;
}

/* Dataframe/table text */
[data-testid="stDataFrame"],
[data-testid="stDataFrame"] * {
    color: #172033 !important;
}

/* Metric text */
div[data-testid="stMetric"] *,
div[data-testid="stMetricLabel"] *,
div[data-testid="stMetricValue"] * {
    color: #123456 !important;
}

/* Buttons retain white text */
.stButton button,
.stButton button *,
button[kind="primary"],
button[kind="primary"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Ensure markdown bold and inline text remain readable */
.stMarkdown, .stMarkdown p, .stMarkdown li,
.stMarkdown strong, .stMarkdown em {
    color: #263445 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# STEP 4: HEADER
# ==========================================

st.title("🧠 Stroke Prediction System")

st.markdown("### Machine Learning Based Stroke Prediction")

st.write(
    "An educational machine learning application "
    "that analyses selected patient characteristics "
    "using a trained Logistic Regression model."
)

st.divider()


# ==========================================
# STEP 5: SIDEBAR
# ==========================================

st.sidebar.title("About Project")

st.sidebar.info("""
Stroke Prediction System

Machine Learning Algorithms:
- Logistic Regression
- Random Forest

Selected model:
- Tuned Logistic Regression

Dataset:
- Healthcare Stroke Dataset

Framework:
- Python
- Scikit-learn
- Streamlit
""")

st.sidebar.warning(
    "Educational prototype only. "
    "Not a medical diagnostic tool."
)


# ==========================================
# STEP 6: DATASET OVERVIEW
# ==========================================

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", "5,110")
col2.metric("Stroke Cases", "249")
col3.metric("Stroke Percentage", "4.87%")

st.divider()


# ==========================================
# STEP 7: DATA ANALYSIS & VISUALIZATION
# ==========================================

st.header("📊 Data Analysis & Visualization")

st.write(
    "The following graphs provide a visual understanding "
    "of stroke distribution and selected dataset features."
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Stroke Distribution")

    if STROKE_GRAPH.exists():
        st.image(str(STROKE_GRAPH), width="stretch")
    else:
        st.warning("Stroke distribution graph not found.")

with col2:

    st.subheader("Age Distribution")

    if AGE_GRAPH.exists():
        st.image(str(AGE_GRAPH), width="stretch")
    else:
        st.warning("Age distribution graph not found.")

col3, col4 = st.columns(2)

with col3:

    st.subheader("Gender Distribution")

    if GENDER_GRAPH.exists():
        st.image(str(GENDER_GRAPH), width="stretch")
    else:
        st.warning("Gender distribution graph not found.")

with col4:

    st.subheader("Average Glucose Level Distribution")

    if GLUCOSE_GRAPH.exists():
        st.image(str(GLUCOSE_GRAPH), width="stretch")
    else:
        st.warning("Glucose distribution graph not found.")

st.caption(
    "These visualizations describe patterns in the dataset. "
    "They do not establish that any feature causes stroke."
)

st.divider()


# ==========================================
# STEP 8: LOAD TRAINED MODEL
# ==========================================

try:

    model, threshold = load_model()

except Exception as error:

    st.error(
        "Unable to load the trained model. "
        "Please run model_tuning.py first."
    )

    st.exception(error)
    st.stop()


# ==========================================
# STEP 9: PATIENT INFORMATION FORM
# ==========================================

st.subheader("Patient Information")

st.write(
    "Enter the following information to generate "
    "a model prediction."
)

with st.form("patient_form"):

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        age = st.number_input(
            "Age (years)",
            min_value=0.08,
            max_value=100.0,
            value=45.0,
            step=1.0
        )

        hypertension = st.selectbox(
            "Hypertension",
            ["No", "Yes"]
        )

        heart_disease = st.selectbox(
            "Heart Disease",
            ["No", "Yes"]
        )

        ever_married = st.selectbox(
            "Ever Married",
            ["No", "Yes"]
        )

    with col2:

        work_type = st.selectbox(
            "Work Type",
            [
                "Private",
                "Self-employed",
                "children",
                "Govt_job",
                "Never_worked"
            ]
        )

        residence_type = st.selectbox(
            "Residence Type",
            ["Urban", "Rural"]
        )

        avg_glucose_level = st.number_input(
            "Average Glucose Level",
            min_value=0.0,
            max_value=500.0,
            value=100.0,
            step=1.0
        )

        bmi = st.number_input(
            "BMI",
            min_value=5.0,
            max_value=100.0,
            value=25.0,
            step=0.5
        )

        smoking_status = st.selectbox(
            "Smoking Status",
            [
                "never smoked",
                "formerly smoked",
                "smokes",
                "Unknown"
            ]
        )

    submitted = st.form_submit_button("Predict Stroke")


# ==========================================
# STEP 10: PREDICTION
# ==========================================

if submitted:

    input_data = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": 1 if hypertension == "Yes" else 0,
        "heart_disease": 1 if heart_disease == "Yes" else 0,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status
    }])

    probabilities = model.predict_proba(input_data)[0]

    model_score = probabilities[1]

    prediction = int(model_score >= threshold)

    st.divider()

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Model Score",
        f"{model_score * 100:.2f}%"
    )

    col2.metric(
        "Selected Threshold",
        f"{threshold * 100:.2f}%"
    )

    if prediction == 1:

        st.warning(
            "The model flags this input for further review."
        )

    else:

        st.success(
            "The model does not flag this input "
            "at the selected threshold."
        )

    st.progress(float(model_score))

    st.caption(
        "This score is the model's estimated positive-class "
        "probability. It is not a calibrated clinical risk "
        "or a medical diagnosis."
    )

    st.info(
        "This educational model cannot confirm or rule out "
        "a stroke. Do not use its result to make medical "
        "decisions or delay medical care."
    )


# ==========================================
# STEP 11: MODEL EXPLAINABILITY
# ==========================================

st.divider()

st.header("🔍 Model Explainability")

st.write(
    "This section explains which input features have "
    "the largest positive or negative coefficients "
    "in the trained Logistic Regression model."
)

if EXPLAINABILITY_IMAGE.exists():

    st.subheader("Top 15 Feature Coefficients")

    st.image(
        str(EXPLAINABILITY_IMAGE),
        caption="Logistic Regression Model - Top 15 Features",
        width="stretch"
    )

    st.markdown("""
    **How to understand this graph:**

    - Positive coefficients extend towards the right.
    - Negative coefficients extend towards the left.
    - Larger absolute coefficients indicate a stronger
      contribution to the model's linear prediction,
      given the preprocessing and feature encoding.
    - These coefficients do not prove causation or
      represent clinical risk factors.
    """)

else:

    st.warning(
        "Explainability graph not found. "
        "Please check screenshots/feature_explainability.png."
    )


# ==========================================
# STEP 12: FEATURE COEFFICIENT TABLE
# ==========================================

st.subheader("Feature Coefficient Details")

if EXPLAINABILITY_CSV.exists():

    feature_data = pd.read_csv(EXPLAINABILITY_CSV)

    st.dataframe(
        feature_data,
        width="stretch"
    )

else:

    st.info(
        "Feature coefficient CSV is not available yet. "
        "Check models/feature_explainability.csv."
    )


# ==========================================
# STEP 13: FOOTER
# ==========================================

st.divider()

st.caption(
    "Stroke Prediction System | Machine Learning Mini Project"
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn and Streamlit."
)
