# Customer Churn Prediction (Deep Learning + Streamlit)

An end-to-end deep learning pipeline and interactive **Streamlit** web application for predicting bank customer churn (`Exited`), built with **TensorFlow / Keras**, **scikit-learn**, and **Streamlit**.

Rather than a basic notebook demo, this project follows production ML practices: zero-leakage stratified splitting, a unified preprocessing pipeline, classical ML benchmarking, validation-only threshold tuning, probability calibration checks, permutation feature importance, and cached artifact serving.

---

## Key Highlights

- **Zero-Leakage Data Splitting:** Stratified **70% Train / 15% Validation / 15% Test** split on imbalanced data (`~20.37%` churn rate) prior to fitting any encoder or scaler.
- **Unified Preprocessing (`ColumnTransformer`):** Single `preprocessor.joblib` pipeline combining `StandardScaler` (numeric features), `OrdinalEncoder` (`Gender`, with unknown fallback), `OneHotEncoder` (`Geography`, `handle_unknown="ignore"`), and passthrough binary flags (`HasCrCard`, `IsActiveMember`).
- **Regularized ANN Architecture:** Multi-Layer Perceptron with `BatchNormalization`, `Dropout(0.20)`, `Adam(lr=0.001)`, `ReduceLROnPlateau`, `EarlyStopping(restore_best_weights=True)`, and `TensorBoard` logging.
- **Classical Baseline Comparison:** Benchmarked against `LogisticRegression` and `RandomForestClassifier` on the exact same validation split.
- **Imbalance-Aware Evaluation & Calibration:** Evaluated on an untouched test set using **ROC-AUC**, **PR-AUC**, **Brier Score**, Confusion Matrix, and Calibration Curves, with F1 / F2 decision thresholds tuned strictly on the validation set.
- **Model Explainability:** Permutation feature importance verified that predictions are driven by meaningful business features (`NumOfProducts`, `Age`, `Balance`, `Geography`).
- **Interactive Streamlit App:** Cached artifact loading (`@st.cache_resource`), dynamic dropdown options read directly from fitted encoders, schema/null validation, and real-time risk classification.

---

## Model Architecture

```text
Input (12 features)
  └─▶ Dense(64) ─▶ BatchNormalization ─▶ ReLU ─▶ Dropout(0.20)
        └─▶ Dense(32) ─▶ BatchNormalization ─▶ ReLU ─▶ Dropout(0.20)
              └─▶ Dense(1, activation="sigmoid")
```
*Total parameters: 3,329 (3,137 trainable, 192 non-trainable)*

---

## Test Set Performance (1,500 Untouched Samples)

| Metric | Score |
| :--- | :---: |
| **ROC-AUC** | `0.8708` |
| **PR-AUC** | `0.7319` |
| **Brier Score** | `0.0976` |
| **Accuracy (@ 0.50)** | `87%` |

### Threshold Comparison (Tuned on Validation Set)

| Decision Threshold | Churn Precision | Churn Recall | Churn F1 | Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **Default (`0.50`)** | `0.77` | `0.51` | `0.62` | High precision, fewer false alarms |
| **Max F1 (`0.30`)** | `0.59` | `0.67` | `0.63` | Balanced precision & recall |
| **Max F2 (`0.16` — active in app)** | `0.43` | `0.82` | `0.56` | Catching maximum churners (recall-focused) |

### Top Churn Drivers (Permutation Importance on Test Set)
1. `NumOfProducts`
2. `Age`
3. `Balance`
4. `Geography_Germany`
5. `Gender`

---

## Project Structure

```text
├── Churn_Modelling.csv                 # Dataset (10,000 customer records)
├── ChurnPredictionExperiment2.ipynb    # Training, baselines, tuning, evaluation & explainability
├── Prediction_v2.ipynb                 # Standalone batch & single-row inference notebook
├── app.py                              # Streamlit web application
├── artifacts/
│   ├── model.keras                     # Trained Keras 3 ANN model
│   ├── preprocessor.joblib             # Unified scikit-learn ColumnTransformer
│   └── metadata.json                   # Tuned threshold, required schema, metrics & versions
├── logs/                               # TensorBoard training logs
└── requirements.txt                    # Python dependencies
```

---

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App
```bash
streamlit run app.py
```

### 3. View Training Logs (Optional)
```bash
tensorboard --logdir logs/fit
```

---

## Tech Stack
- **Deep Learning:** TensorFlow / Keras
- **Preprocessing & Evaluation:** scikit-learn, NumPy, pandas, joblib
- **Visualization:** Matplotlib, TensorBoard
- **Web Interface:** Streamlit