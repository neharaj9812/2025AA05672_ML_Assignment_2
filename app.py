import json
import joblib
import pandas as pd
import streamlit as st
import numpy
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report


st.set_page_config(page_title="Bank Marketing Classification", layout="wide")

root = Path(__file__).resolve().parent
saved_model_dir = root / "model" 
metrics_file_path = root / "model" / "metrics.json"

feature_file_path = saved_model_dir / "features.json"
model_scaler_path = saved_model_dir / "scaler.pkl"
test_file_path = root/"data"/"test.csv"

model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "KNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.pkl"
}

scaled_models = {"Logistic Regression", "KNN", "Naive Bayes"}

target_column = "y"  # optional in uploaded test CSV (0/1)

st.title("Bank Marketing Subscription Prediction (Binary Classification)")
st.write("Upload a CSV (test data). Select a model and view predictions + evaluation metrics.")

# Load training-time evaluation metrics (precomputed)
if metrics_file_path.exists():
    with open(metrics_file_path, "r") as f:
        saved_metrics = json.load(f)
else:
    saved_metrics = {}

# Load expected features
with open(feature_file_path, "r") as f:
    expected_features = json.load(f)

#Download Test.csv
st.subheader("Download Sample Test File")

if test_file_path.exists():
    with open(test_file_path,"rb") as f:
        st.download_button( label="Download sample test.csv", data=f, file_name="test.csv",mime="text/csv")
else:
    st.warning("Sample test.csv not found in data folder")

# Upload CSV
st.subheader("Upload test CSV")
uploaded_file = st.file_uploader("Upload csv for prediction", type=["csv"])

#Choose the model
st.subheader("Choose Model")
model_choice = st.selectbox("Select classfication model from drop-down", list(model_files.keys()))

# Show saved evaluation metrics for chosen model
st.subheader("Model Evaluation Metrics (from training test split)")
internal_key_map = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "KNN": "knn",
    "Naive Bayes": "naive_bayes",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost"
}
selected_key = internal_key_map[model_choice]

if selected_key in saved_metrics:
    m = saved_metrics[selected_key]
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{m['accuracy']:.4f}")
    c2.metric("AUC", f"{m['auc']:.4f}" if m["auc"] is not None else "N/A")
    c3.metric("MCC", f"{m['mcc']:.4f}")

    c4, c5, c6 = st.columns(3)
    c4.metric("Precision", f"{m['precision']:.4f}")
    c5.metric("Recall", f"{m['recall']:.4f}")
    c6.metric("F1", f"{m['f1']:.4f}")
else:
    st.warning("No saved metrics found for this model. Make sure model/metrics.json exists.")

st.divider()

if uploaded_file is None:
    st.info("Upload a CSV file to start predictions.")
    st.stop()

# Read uploaded CSV
test_df = pd.read_csv(uploaded_file)

st.subheader("Uploaded Data Preview")
st.dataframe(test_df.head())

# If target exists, separate it (optional)
y_true = None
if target_column in test_df.columns:
    y_true = test_df[target_column]
    X_raw = test_df.drop(columns=[target_column])
else:
    X_raw = test_df.copy()

# One-hot encoding must match training-time dummy columns
cat_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()
X_encoded = pd.get_dummies(X_raw, columns=cat_cols)

# Align with expected feature columns
X_encoded = X_encoded.reindex(columns=expected_features, fill_value=0)

# Load model
model_path = saved_model_dir / model_files[model_choice]
model = joblib.load(model_path)

# Scale if needed
if model_choice in scaled_models:
    scaler = joblib.load(model_scaler_path)
    X_final = scaler.transform(X_encoded)
else:
    X_final = X_encoded.values

# Predict
y_pred = model.predict(X_final)

# Predict probabilities (if supported)
y_prob = None
if hasattr(model, "predict_proba"):
    try:
        y_prob = model.predict_proba(X_final)[:, 1]
    except Exception:
        y_prob = None

st.subheader("Predictions")
pred_df = pd.DataFrame({"prediction": y_pred})
if y_prob is not None:
    pred_df["probability_yes"] = y_prob

st.dataframe(pred_df.head(20))

# If y_true exists, show confusion matrix and classification report
if y_true is not None:
    st.subheader("Confusion Matrix (Uploaded Test Data)")
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=["Actual: No (0)", "Actual: Yes(1)"], columns=["Predicted: No (0)", "Predicted: Yes (1)"])
    st.dataframe(cm_df)

    st.subheader("Classification Report (Uploaded Test Data)")
    report = classification_report(y_true, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df = report_df.round(4)

    st.dataframe(report_df)
else:
    st.info("Target column 'y' not found in uploaded CSV, so confusion matrix/report cannot be computed.")
    st.write("Prediction counts:")
    st.write(pd.Series(y_pred).value_counts())