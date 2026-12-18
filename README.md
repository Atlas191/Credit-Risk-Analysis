# Credit Ledger — Explainable Credit Risk Assessment

An end-to-end machine learning web application that evaluates consumer loan applications and predicts default probability in real time. It combines a **calibrated XGBoost classification pipeline**, **live per-applicant TreeSHAP feature explanations**, a **FastAPI** inference service, and a custom underwriting-desk web UI deployed on **Render**.

**Live Demo:** [credit-risk-analysis-wb8h.onrender.com](https://credit-risk-analysis-wb8h.onrender.com)  
**Interactive API Docs:** `/docs` (Swagger UI) · `/health` · `/openapi.json`

<!-- Uncomment the line below once you add your screenshot to docs/preview.png -->
<!-- ![Credit Ledger UI Preview](docs/preview.png) -->

---

## Key Highlights

- **Leakage-Free Scikit-Learn Pipeline:** End-to-end `ColumnTransformer` + `Pipeline` bundling median/constant imputation and one-hot encoding directly with the classifier so training and production inference share identical preprocessing.
- **Imbalanced Classification & Tuning:** Handled a ~3.63:1 class imbalance (`scale_pos_weight`) and tuned XGBoost across 750 fits (`RandomizedSearchCV`, 150 candidates × 5-fold `StratifiedKFold`) optimizing Precision-Recall AUC (`average_precision`).
- **Probability Calibration:** Wrapped the tuned pipeline in `CalibratedClassifierCV` (Platt scaling / `sigmoid`, 5-fold CV) so predicted risk scores reflect true empirical default probabilities rather than uncalibrated margin outputs.
- **Live Explainability (TreeSHAP):** `POST /predict` computes exact TreeSHAP feature contributions (`pred_contribs=True`) averaged across all 5 calibrated CV folds, grouped back to the 11 original inputs, and displayed as diverging risk-driver bars in the UI (plus global `summary_plot` and `waterfall` plots in `Credit_Risk.ipynb`).
- **Production-Ready Serving:** FastAPI async `lifespan` model loading, `GET /health` readiness endpoint, bounded Pydantic v2 request validation, animated risk gauge + threshold indicator UI, and reproducible Render Blueprint deployment (`render.yaml`).

---

## System Architecture

```text
┌─────────────────────────────┐         POST /predict (JSON)         ┌───────────────────────────────────┐
│   Underwriting Web UI       │ ───────────────────────────────────► │   FastAPI Application (main.py)   │
│   static/index.html         │                                      │   - Lifespan startup model load   │
│   static/style.css          │ ◄─────────────────────────────────── │   - Bounded Pydantic validation   │
│   static/script.js          │   { default_probability, threshold,  │   - GET /health & StaticFiles /   │
└─────────────────────────────┘     Result, contributions[] }        └─────────────────┬─────────────────┘
                                                                                       │
                                                                                       ▼
                                                                     ┌───────────────────────────────────┐
                                                                     │   Persisted Inference Artifacts   │
                                                                     │   - credit_risk_model.pkl         │
                                                                     │     (CalibratedClassifierCV ->    │
                                                                     │      ColumnTransformer + XGBoost) │
                                                                     │   - best_threshold.pkl (~0.695)   │
                                                                     └───────────────────────────────────┘
```

---

## Machine Learning Pipeline & Modeling (`Credit_Risk.ipynb`)

### 1. Dataset & Data Validation
- **Source dataset:** `credit_risk_dataset.csv` — **32,581 records**, **11 input features**, and binary target `loan_status` (`0` = repaid: 25,473; `1` = default: 7,108).
- **Cleaning & Validation:**
  - Removed exact duplicates (`32,581` → `32,416` rows).
  - Filtered impossible/corrupted entries (`18 <= person_age <= 100`, `person_emp_length <= person_age`, `person_emp_length <= 60`, `loan_amnt > 0`).
  - Stratified 80/20 train-test split (`random_state=42`), producing **6,305 test records**.

### 2. Feature Schema
| Category | Features | Preprocessing |
| :--- | :--- | :--- |
| **Numerical (7)** | `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length` | `SimpleImputer(strategy="median")` *(+ `StandardScaler` for Logistic Regression baseline)* |
| **Categorical (4)** | `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file` | `SimpleImputer(strategy="constant", fill_value="Missing")` → `OneHotEncoder(handle_unknown="ignore")` |

### 3. Model Comparison & Validation Results
Evaluated with **5-Fold Stratified Cross-Validation** and on the held-out test set (`6,305` samples):

| Model | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision (Default) | Test Recall (Default) | Test F1 (Default) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`class_weight="balanced"`) | 0.8705 | 0.82 | 0.56 | 0.79 | 0.65 |
| **XGBoost** (Untuned CV) | 0.9394 | — | — | — | — |
| **XGBoost (Tuned via `RandomizedSearchCV`)** | **PR-AUC: 0.90** | **0.92** | **0.81** | **0.81** | **0.81** |

- **Best Tuned XGBoost Hyperparameters:** `n_estimators=366`, `max_depth=5`, `learning_rate≈0.1317`, `subsample≈0.8453`, `colsample_bytree≈0.9374`, `min_child_weight=7`, `gamma≈2.3914`, `scale_pos_weight≈3.63`.
- **Error Analysis (Test Set):** 258 False Positives and 256 False Negatives out of 6,305 test applications.
- **Calibration & Serialization:** Tuned pipeline calibrated via `CalibratedClassifierCV(method="sigmoid", cv=5)` and exported with `joblib` to `credit_risk_model.pkl` alongside `best_threshold.pkl` (`0.6952`).

---

## Tech Stack

- **ML & Data:** Python 3.12, `xgboost==3.4.1`, `scikit-learn==1.6.1`, `pandas==2.2.2`, `joblib==1.4.2`, `shap` (notebook)
- **Backend API:** `fastapi==0.115.0`, `uvicorn[standard]==0.30.6`, `pydantic==2.9.2`
- **Frontend:** Vanilla HTML5, CSS3, ES6+ JavaScript, inline SVG risk gauge, custom `.svg` / `.png` / `.ico` favicons
- **Tooling & Deployment:** `uv` (local environment), Render (`render.yaml` Blueprint, `.python-version`)

---

## Project Structure

```text
Credit-Risk/
├── main.py                    # FastAPI app, /health, /predict + TreeSHAP contributions & static mount
├── credit_risk_model.pkl      # Serialized CalibratedClassifierCV (ColumnTransformer + XGBoost)
├── best_threshold.pkl         # Persisted classification decision threshold (~0.6952)
├── Credit_Risk.ipynb          # EDA, cleaning, CV, RandomizedSearchCV, calibration & SHAP notebook
├── credit_risk_dataset.csv    # Training/evaluation dataset (32,581 rows)
├── requirements.txt           # Pinned production dependencies
├── render.yaml                # Render Blueprint deployment configuration
├── .python-version            # Python 3.12 version pin for Render & uv
├── runtime.txt                # Python runtime specification
└── static/
    ├── index.html             # Underwriting form, verdict gauge UI & favicon/meta tags
    ├── style.css              # Dark editorial theme tokens & responsive layout
    ├── script.js              # Ratio auto-calculation, /health check, /predict fetch & driver bars
    ├── favicon.svg            # Vector brand icon
    ├── favicon.ico            # Multi-size browser favicon (16/32/48px)
    ├── favicon-48x48.png      # Search-engine / high-DPI icon
    ├── favicon-96x96.png      # High-DPI icon
    └── apple-touch-icon.png   # iOS home-screen icon (180x180)
```

---

## Running Locally

### Prerequisites
- Python **3.12** (recommended via [`uv`](https://docs.astral.sh/uv/))
- **macOS users only:** XGBoost requires the OpenMP runtime:
  ```zsh
  brew install libomp
  ```

### Setup & Start
```zsh
# 1. Clone the repository
git clone https://github.com/Atlas191/Credit-Risk-Analysis.git
cd Credit-Risk-Analysis

# 2. Create a Python 3.12 virtual environment and install dependencies
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# 3. Start the FastAPI server
uvicorn main:app --reload
```
Open `http://127.0.0.1:8000` for the web interface or `http://127.0.0.1:8000/docs` for Swagger API docs.

---

## API Usage (`GET /health` & `POST /predict`)

```bash
# Check service and model readiness
curl https://credit-risk-analysis-wb8h.onrender.com/health
```

```bash
curl -X POST https://credit-risk-analysis-wb8h.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 30,
    "person_income": 600000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 100000,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.17,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6
  }'
```

**Sample Response:**
```json
{
  "default_probability": 0.023485257040054722,
  "default_prediction": 0,
  "threshold": 0.6951976431239382,
  "Result": "Low Risk",
  "contributions": [
    {
      "feature": "person_income",
      "label": "Annual income",
      "value": 600000.0,
      "impact": -2.1272,
      "direction": "decreases_risk"
    },
    {
      "feature": "loan_percent_income",
      "label": "Loan as % of income",
      "value": 0.17,
      "impact": -0.9317,
      "direction": "decreases_risk"
    }
  ]
}
```

---

## Deployment (Render)

Configured for zero-touch deployment via `render.yaml` and `.python-version` (`3.12`):
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Auto-Deploy:** Enabled on pushes to `main`

> **Note:** On Render's Free tier, inactive services spin down after 15 minutes and take ~30–50s to cold-start on the first request.
