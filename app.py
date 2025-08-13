import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🛳️", layout="wide")

DATA_PATH = Path("data/titanic.csv")
MODEL_PATH = Path("model.pkl")
META_PATH = Path("metadata.json")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

@st.cache_resource
def load_model():
    model = pickle.loads(MODEL_PATH.read_bytes())
    meta = json.loads(META_PATH.read_text())
    return model, meta

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Overview", "🔍 Data Exploration", "📊 Visualisations", "🤖 Predict", "📈 Performance"])

st.title("🛳️ Titanic Survival Prediction — End-to-End ML App")
st.write("Predict passenger survival using a model trained on the Kaggle Titanic dataset. Explore data, visualize patterns, and try real-time predictions.")

model, meta = load_model()
df = load_data()

if page == "🏠 Overview":
    st.subheader("Project Description")
    st.markdown(
        """
        **Goal:** Build and deploy a classification model to predict passenger survival.\
        **Stack:** scikit-learn, Streamlit, Plotly, GitHub, Streamlit Cloud.\
        **Dataset:** Kaggle Titanic (cleaned subset).
        """
    )
    st.code("""your-project/\n├── app.py\n├── requirements.txt\n├── model.pkl\n├── metadata.json\n├── data/\n│   └── titanic.csv\n├── notebooks/\n│   └── model_training.ipynb\n├── train_model.py\n└── README.md""")

elif page == "🔍 Data Exploration":
    st.subheader("Dataset Overview")
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Rows", len(df))
    with c2: st.metric("Columns", len(df.columns))
    with c3: st.metric("Target", meta.get("target", "Survived"))

    st.write("**Data Types**")
    st.write(df.dtypes)

    st.write("**Sample Data**")
    st.dataframe(df.head(20))

    st.write("**Interactive Filter**")
    col = st.selectbox("Select column to filter", options=df.columns)
    if pd.api.types.is_numeric_dtype(df[col]):
        min_v, max_v = float(df[col].min()), float(df[col].max())
        sel = st.slider("Range", min_value=min_v, max_value=max_v, value=(min_v, max_v))
        st.dataframe(df[(df[col] >= sel[0]) & (df[col] <= sel[1])].head(100))
    else:
        vals = st.multiselect("Values", options=sorted(df[col].dropna().unique().tolist()))
        if vals:
            st.dataframe(df[df[col].isin(vals)].head(100))

elif page == "📊 Visualisations":
    st.subheader("Charts")
    col1, col2 = st.columns(2)

    with col1:
        st.write("Survival by Sex")
        fig = px.histogram(df, x="Sex", color="Survived", barmode="group")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.write("Age Distribution by Survival")
        fig = px.histogram(df, x="Age", color="Survived", nbins=40, marginal="box")
        st.plotly_chart(fig, use_container_width=True)

    st.write("Fare vs Age by Class")
    fig = px.scatter(df, x="Age", y="Fare", color="Pclass", hover_data=["Sex", "Embarked"], trendline="ols")
    st.plotly_chart(fig, use_container_width=True)

elif page == "🤖 Predict":
    st.subheader("Enter Passenger Details")

    # Widgets (match the training features)
    c1, c2, c3 = st.columns(3)

    with c1:
        pclass = st.selectbox("Pclass", options=[1, 2, 3], index=2)
        sex = st.selectbox("Sex", options=["male", "female"], index=0)
        embarked = st.selectbox("Embarked", options=["S", "C", "Q"], index=0)
    with c2:
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=29.0, step=1.0)
        sibsp = st.number_input("Siblings/Spouses (SibSp)", min_value=0, max_value=8, value=0, step=1)
    with c3:
        parch = st.number_input("Parents/Children (Parch)", min_value=0, max_value=6, value=0, step=1)
        fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.2, step=0.1)

    input_df = pd.DataFrame({
        "Pclass": [pclass],
        "Sex": [sex],
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Fare": [fare],
        "Embarked": [embarked]
    })

    if st.button("Predict Survival"):
        pred = model.predict(input_df)[0]
        proba = None
        try:
            proba = model.predict_proba(input_df)[0, 1]
        except Exception:
            pass

        label = meta.get("class_names", ["No", "Yes"])[int(pred)] if str(pred).isdigit() else pred
        st.success(f"Prediction: {label}")
        if proba is not None:
            st.info(f"Confidence (P(Survived=1)): {proba:.3f}")

elif page == "📈 Performance":
    st.subheader("Model Metrics & Comparison")
    comparison = meta.get("model_comparison", {})
    if comparison:
        st.write(pd.DataFrame(comparison).T.sort_values("accuracy", ascending=False))
    else:
        st.warning("No comparison found in metadata.json.")

    # Optional: recompute a confusion matrix on full data with current model (quick check)
    try:
        y = df[meta.get("target", "Survived")].astype(int)
        X = df.drop(meta.get("target", "Survived"), axis=1)
        y_pred = model.predict(X)
        cm = ConfusionMatrixDisplay.from_predictions(y, y_pred)
        st.pyplot(cm.figure_)
    except Exception as e:
        st.warning(f"Could not display confusion matrix: {e}")