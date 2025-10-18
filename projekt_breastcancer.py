"""
projekt_breastcancer.py
Run with:
    streamlit run projekt_breastcancer.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import shap
import streamlit as st
import joblib
import warnings
warnings.filterwarnings("ignore")

# ---------- Load and prepare data ----------
@st.cache_data
def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    return X, y, data.target_names

X, y, target_names = load_data()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------- Train model ----------
@st.cache_resource
def train_model():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=42, n_jobs=-1))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, target_names=target_names)
    joblib.dump(pipe, "final_model.joblib")
    return pipe, cm, acc, roc, report, y_pred, y_proba

model, cm, acc, roc, report, y_pred, y_proba = train_model()

# ---------- SHAP Explainability ----------
@st.cache_resource
def shap_summary(_model, X_sample):
    clf = _model.named_steps['clf']
    scaler = _model.named_steps['scaler']
    X_scaled = scaler.transform(X_sample)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_scaled)

    if isinstance(shap_values, list):
        shap_array = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        shap_array = shap_values

    shap_array = np.array(shap_array)
    if shap_array.shape[1] != X_scaled.shape[1]:
        shap_array = shap_array.reshape(X_scaled.shape[0], X_scaled.shape[1])

    return explainer, shap_array, X_scaled

X_shap_sample = X_test.sample(100, random_state=42)
explainer, shap_values, X_scaled = shap_summary(model, X_shap_sample)

# ---------- STREAMLIT APP ----------
st.set_page_config(page_title="Breast Cancer Diagnostic", layout="wide")

st.title("🧠 Breast Cancer Diagnostic — Interactive ML App")
st.markdown("""
This app demonstrates a complete **machine learning pipeline** for diagnosing breast cancer
based on microscopic features of cell nuclei.  
""")

tabs = st.tabs([
    "📈 Model Results",
    "📊 Visualizations",
    "🩺 Make a Prediction",
    "🔍 SHAP Explanations"
])

# ---------- TAB 1: Model Results ----------
with tabs[0]:
    st.subheader("Model performance on test data")
    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{acc:.3f}")
    col2.metric("ROC-AUC", f"{roc:.3f}")

    st.write("**Classification Report:**")
    st.text(report)

    st.write(" 📊 Confusion Matrix")
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names, ax=ax)
    plt.xlabel("Predicted")
    plt.ylabel("True Value")
    st.pyplot(fig)

# ---------- TAB 2: Visualizations ----------
with tabs[1]:
    st.subheader("📊 Advanced Visualizations")

    st.write(" 🔵 ROC Curve")
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    fig_roc, ax_roc = plt.subplots()
    ax_roc.plot(fpr, tpr, label=f"ROC curve (AUC = {roc:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    st.pyplot(fig_roc)

    st.write(" 📈 Distribution of Predicted Probabilities")
    fig_prob, ax_prob = plt.subplots()
    sns.histplot(y_proba[y_test == 0], color="red", label="Malignant", kde=True, ax=ax_prob)
    sns.histplot(y_proba[y_test == 1], color="green", label="Benign", kde=True, ax=ax_prob)
    plt.xlabel("Predicted probability (benign)")
    plt.ylabel("Count")
    plt.legend()
    st.pyplot(fig_prob)

    st.write(" 🔎 Feature Importances (RandomForest)")
    importances = model.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importances
    }).sort_values("Importance", ascending=False).head(10)

    fig_imp, ax_imp = plt.subplots()
    sns.barplot(y="Feature", x="Importance", data=imp_df, palette="viridis", ax=ax_imp)
    plt.title("Top 10 Most Important Features")
    st.pyplot(fig_imp)

# ---------- TAB 3: Make a Prediction ----------
with tabs[2]:
    st.header("🩺 Make a Prediction")
    st.markdown("Adjust the values below and click Predict to see the model’s diagnosis and SHAP explanation.")

    col1, col2 = st.columns(2)
    inputs = {}
    with col1:
        for feat in X.columns[:15]:
            inputs[feat] = st.number_input(feat, value=float(X[feat].mean()))
    with col2:
        for feat in X.columns[15:]:
            inputs[feat] = st.number_input(feat, value=float(X[feat].mean()))

    if st.button("🔮 Predict"):
        df_in = pd.DataFrame([inputs])[X.columns]
        pred = model.predict(df_in)[0]
        proba = model.predict_proba(df_in)[0, 1]
        label_map = {0: 'malignant (cancer)', 1: 'benign (non-cancer)'}
        color = "🟥" if pred == 0 else "🟩"
        st.success(f"Result: {color} {label_map[pred]}")
        st.info(f"Predicted probability (benign): {proba:.3f}")

        # --- SHAP Local Explanation (final version) ---
        scaler = model.named_steps["scaler"]
        clf = model.named_steps["clf"]
        X_scaled_single = scaler.transform(df_in)
        explainer = shap.TreeExplainer(clf)
        shap_values_single = explainer.shap_values(X_scaled_single)

        if isinstance(shap_values_single, list):
            shap_array_single = shap_values_single[1] if len(shap_values_single) > 1 else shap_values_single[0]
        else:
            shap_array_single = shap_values_single

        if isinstance(explainer.expected_value, (list, np.ndarray)):
            expected_val = explainer.expected_value[1] if len(explainer.expected_value) > 1 else explainer.expected_value[0]
        else:
            expected_val = explainer.expected_value

        shap_values_row = shap_array_single[0] if shap_array_single.ndim > 1 else shap_array_single
        shap_vals_flat = np.ravel(shap_values_row)[:len(X.columns)]

        shap_values_df = pd.DataFrame({
            "Feature": X.columns,
            "SHAP Value": shap_vals_flat
        }).sort_values("SHAP Value", key=abs, ascending=False).head(10)

        st.subheader("Top 10 features influencing this prediction")
        st.dataframe(shap_values_df)

        # Bar chart
        fig_bar, ax_bar = plt.subplots(figsize=(8, 4))
        sns.barplot(y="Feature", x="SHAP Value", data=shap_values_df, palette="coolwarm", ax=ax_bar)
        plt.title("Feature impact on prediction")
        st.pyplot(fig_bar)

        # ✅ Fixed Waterfall Plot
        st.subheader("Feature contribution (waterfall plot)")
        single_explanation = shap.Explanation(
            values=shap_vals_flat,
            base_values=expected_val,
            data=X_scaled_single[0],
            feature_names=X.columns
        )
        shap.waterfall_plot(single_explanation, show=False)
        st.pyplot(bbox_inches="tight")

# ---------- TAB 4: Global SHAP ----------
with tabs[3]:
    st.header("🔍 Global SHAP Explanations")
    st.markdown("""
    Below you can see how each feature globally influences the model’s decisions.  
    Red = increases likelihood of malignant, Blue = increases likelihood of benign.
    """)

    shap_values_global = shap_values
    X_scaled_global = X_scaled
    min_cols = min(shap_values_global.shape[1], X_scaled_global.shape[1])

    if shap_values_global.shape[1] != X_scaled_global.shape[1]:
        shap_values_global = shap_values_global[:, :min_cols]
        X_scaled_global = X_scaled_global[:, :min_cols]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_global, X_scaled_global, feature_names=X.columns[:min_cols], show=False)
    fig = plt.gcf()
    st.pyplot(fig, clear_figure=True)

st.markdown("---")
st.caption("© 2025 Julio — AI/ML Project for Kunskapskontroller AI Course")
