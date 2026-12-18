import tensorflow as tf
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

ARTIFACTS_DIR = Path("artifacts")

# Load artifacts ONCE at startup (not inside predict_churn) for fast repeated inference
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(str(ARTIFACTS_DIR / "model.keras"))
    preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
    metadata = json.loads((ARTIFACTS_DIR / "metadata.json").read_text())
    return model, preprocessor, metadata
model, preprocessor, metadata = load_artifacts()
REQUIRED_COLUMNS = metadata["required_columns"]
THRESHOLD = metadata["threshold"]

def predictChurn(inputData , threshold=THRESHOLD ):
      """ predict churn probability and label """          
      if isinstance(inputData , dict):
            df = pd.DataFrame([inputData])
      elif isinstance( inputData , list ):
            df = pd.DataFrame(inputData)
      elif isinstance(inputData , pd.DataFrame ):
            df = inputData.copy()
      else:
            raise TypeError("records must be a dict, list of dicts, or pandas DataFrame.")
      if df.empty:
            raise ValueError("Input contains no rows.")     
      
      # Fail fast if required fields are missing or contain nulls
      missing_cols = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
      if missing_cols:
          raise ValueError(f"Missing required columns: {missing_cols}")
      null_cols = df[REQUIRED_COLUMNS].columns[df[REQUIRED_COLUMNS].isna().any()].tolist()
      if null_cols:
          raise ValueError(f"Null values found in required columns: {null_cols}")
      # ColumnTransformer handles column order, scaling, and unknown categories safely
      x_processed = preprocessor.transform(df[REQUIRED_COLUMNS])
      probs = model.predict(x_processed, batch_size=512, verbose=0).ravel()
      preds = (probs >= threshold).astype(int)
      result = df.copy()
      result["churn_probability"] = np.round(probs, 4)
      result["churn_prediction"] = preds
      result["risk_label"] = np.where(preds == 1, "Likely to Churn", "Not Likely to Churn")
      return result

# streamlit app
st.title("Customer Churn Prediction")

geo_options = preprocessor.named_transformers_["geo"].categories_[0].tolist()
gender_options = preprocessor.named_transformers_["gen"].categories_[0].tolist()


# User input
geography = st.selectbox("Geography", geo_options)
gender = st.selectbox("Gender", gender_options)
age = st.slider('Age', 18, 92)
balance = balance = st.number_input("Balance", min_value=0.0, value=0.0, step=500.0)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650, step=1)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0, step=500.0)
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
is_active_member = st.selectbox("Is Active Member", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

# input data 

inputData = {
      "Geography": geography,
      "CreditScore": credit_score,
      "Gender": gender,
      "Age": age,
      "Tenure": tenure,
      "Balance": balance,
      "NumOfProducts": num_of_products,
      "HasCrCard": has_cr_card,
      "IsActiveMember": is_active_member,
      "EstimatedSalary": estimated_salary,
}

result = predictChurn(inputData)
prob = float(result["churn_probability"].iloc[0])
pred = int(result["churn_prediction"].iloc[0])
label = result["risk_label"].iloc[0]
st.metric("Churn Probability", f"{prob:.2%}")
if pred == 1:
    st.error(f"Prediction: {label} (Threshold: {THRESHOLD:.2f})")
else:
    st.success(f"Prediction: {label} (Threshold: {THRESHOLD:.2f})")






