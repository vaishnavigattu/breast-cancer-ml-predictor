import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from breast_cancer_prediction import train_model, predict, add_engineered_features

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🧬")

st.title("🧬 Breast Cancer Prediction System")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return train_model()

model, scaler, selector, all_feature_names = load_model()

# ---------------- LOAD RAW DATA ----------------
data = load_breast_cancer()
df_raw = pd.DataFrame(data.data, columns=data.feature_names)
df_raw['target'] = data.target

raw_feature_names = list(data.feature_names)  # 30 original features only

# ---------------- SESSION STATE ----------------
# IMPORTANT: Write values directly into widget keys (f"input_{feature}")
# This is the only way Streamlit number_input visually reflects updated values.
if "initialized" not in st.session_state:
    for feature in raw_feature_names:
        st.session_state[f"input_{feature}"] = float(df_raw[feature].mean())
    st.session_state.initialized = True

def load_sample(row):
    """Write sample values directly into widget session_state keys."""
    for feature in raw_feature_names:
        st.session_state[f"input_{feature}"] = float(row[feature])

# ---------------- SAMPLE LOAD BUTTONS ----------------
col1, col2 = st.columns(2)

with col1:
    if st.button("⚡ Load Malignant Sample"):
        malignant_row = df_raw[df_raw['target'] == 0].iloc[0]
        load_sample(malignant_row)

with col2:
    if st.button("✅ Load Benign Sample"):
        benign_row = df_raw[df_raw['target'] == 1].iloc[0]
        load_sample(benign_row)

# ---------------- INPUT UI ----------------
st.subheader("Enter Feature Values")
st.caption("Adjust the values below. Engineered features are computed automatically.")

features_per_col = 10
cols = st.columns(3)

for i, feature in enumerate(raw_feature_names):
    col = cols[i // features_per_col]
    with col:
        st.number_input(
            label=feature,
            min_value=float(df_raw[feature].min()),
            max_value=float(df_raw[feature].max()),
            format="%.4f",
            key=f"input_{feature}"  # Streamlit reads/writes value via this key
        )

# ---------------- PREDICT BUTTON ----------------
st.divider()
if st.button("🔍 Predict", type="primary", use_container_width=True):
    # Read current values directly from widget keys
    input_dict = {f: st.session_state[f"input_{f}"] for f in raw_feature_names}

    result, prob = predict(model, scaler, selector, all_feature_names, input_dict)

    st.subheader("Prediction Result")
    if result == 1:
        st.success(f"✅ **Benign** — {prob[1]*100:.2f}% confidence")
        st.progress(prob[1])
    else:
        st.error(f"⚠️ **Malignant** — {prob[0]*100:.2f}% confidence")
        st.progress(prob[0])

    with st.expander("Probability breakdown"):
        st.write(f"- Malignant (0): **{prob[0]*100:.2f}%**")
        st.write(f"- Benign    (1): **{prob[1]*100:.2f}%**")