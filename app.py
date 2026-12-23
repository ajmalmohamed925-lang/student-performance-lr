import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Page Configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Academic Performance Prediction")
st.write("Predict final student exam scores (`G3`) using **Multiple Linear Regression**.")

# 2. Load and Prepare Dataset
@st.cache_data
def load_data():
    try:
        # UCI dataset uses semicolons as separators
        df = pd.read_csv("student-mat.csv", sep=";")
    except FileNotFoundError:
        # Fallback synthetic dataset so the app runs even without the CSV
        np.random.seed(42)
        n = 300
        df = pd.DataFrame({
            "studytime": np.random.randint(1, 5, n),
            "failures": np.random.choice([0, 1, 2, 3], n, p=[0.7, 0.2, 0.07, 0.03]),
            "absences": np.random.randint(0, 30, n),
            "G1": np.random.randint(4, 20, n),
        })
        df["G2"] = np.clip(df["G1"] + np.random.randint(-2, 3, n), 0, 20)
        df["G3"] = np.clip(
            (0.15 * df["G1"] + 0.85 * df["G2"] + 0.3 * df["studytime"] - 0.8 * df["failures"] - 0.05 * df["absences"]).round(),
            0, 20
        )
    return df

df = load_data()

# Select key features and target
features = ["studytime", "failures", "absences", "G1", "G2"]
target = "G3"

X = df[features]
y = df[target]

# 3. Train-Test Split (80% Train, 20% Test) & Model Training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# 4. Sidebar: User Input Form
st.sidebar.header("📋 Enter Student Details")

studytime = st.sidebar.selectbox(
    "Weekly Study Time",
    options=[1, 2, 3, 4],
    format_func=lambda x: {
        1: "1 (< 2 hours)",
        2: "2 (2 to 5 hours)",
        3: "3 (5 to 10 hours)",
        4: "4 (> 10 hours)"
    }[x],
    index=1
)

failures = st.sidebar.slider("Past Class Failures", min_value=0, max_value=4, value=0)
absences = st.sidebar.slider("Total School Absences", min_value=0, max_value=75, value=4)
g1 = st.sidebar.slider("First Period Grade (G1: 0–20)", min_value=0, max_value=20, value=12)
g2 = st.sidebar.slider("Second Period Grade (G2: 0–20)", min_value=0, max_value=20, value=13)

# 5. Make Prediction
input_data = pd.DataFrame({
    "studytime": [studytime],
    "failures": [failures],
    "absences": [absences],
    "G1": [g1],
    "G2": [g2]
})

predicted_g3 = model.predict(input_data)[0]
predicted_g3 = np.clip(predicted_g3, 0, 20)  # Keep score within 0 to 20 bounds

# 6. Display Results Dashboard
st.divider()
col1, col2 = st.columns(2)

with col1:
    st.metric(label="Predicted Final Grade (G3)", value=f"{predicted_g3:.2f} / 20")

with col2:
    if predicted_g3 < 10:
        st.error("⚠️ Status: High Support Needed")
    else:
        st.success("✅ Status: On Track")

# 7. Model Insights & Transparency
st.divider()
st.subheader("📊 Linear Regression Model Performance")
m_col1, m_col2 = st.columns(2)
m_col1.metric("Mean Absolute Error (MAE)", f"{mae:.2f} points")
m_col2.metric("R² Score (Accuracy Fit)", f"{r2:.2%}")

with st.expander("🔍 View Feature Weights (Model Coefficients)"):
    coef_df = pd.DataFrame({
        "Feature": features,
        "Weight (Coefficient)": model.coef_.round(3)
    })
    st.dataframe(coef_df, use_container_width=True, hide_index=True)
    st.caption(f"Intercept (Base Score): {model.intercept_:.3f}")
