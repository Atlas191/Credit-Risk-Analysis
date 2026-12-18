from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ml_model = {}

FEATURE_LABELS = {
    "person_age": "Age",
    "person_income": "Annual income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Employment length",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan as % of income",
    "cb_person_default_on_file": "Prior default on file",
    "cb_person_cred_hist_length": "Credit history",
}


def compute_feature_contributions(
    calibrated_model, input_df: pd.DataFrame, payload: dict, top_k: int = 6
) -> list[dict]:
    """Compute mean TreeSHAP log-odds contributions across calibrated CV folds,
    grouped back to the 11 original input features."""
    classifiers = getattr(calibrated_model, "calibrated_classifiers_", None)
    if not classifiers:
        return []

    grouped_totals: dict[str, float] = {feat: 0.0 for feat in FEATURE_LABELS}

    for cc in classifiers:
        pipe = cc.estimator
        preprocessor = pipe.named_steps["preprocessor"]
        classifier = pipe.named_steps["classifier"]

        transformed = preprocessor.transform(input_df)
        feature_names = preprocessor.get_feature_names_out()
        dmatrix = xgb.DMatrix(transformed)
        contribs = classifier.get_booster().predict(dmatrix, pred_contribs=True)[0][:-1]

        for col_name, val in zip(feature_names, contribs):
            # Map ColumnTransformer output name ('num__col' or 'cat__col_VAL') back to original feature
            raw = col_name.split("__", 1)[1] if "__" in col_name else col_name
            matched_feat = next(
                (feat for feat in FEATURE_LABELS if raw == feat or raw.startswith(f"{feat}_")),
                None,
            )
            if matched_feat is not None:
                grouped_totals[matched_feat] += float(val)

    n_folds = len(classifiers)
    results = []
    for feat, total in grouped_totals.items():
        avg_impact = total / n_folds
        results.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "value": payload[feat],
                "impact": round(avg_impact, 4),
                "direction": "increases_risk" if avg_impact >= 0 else "decreases_risk",
            }
        )

    results.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return results[:top_k]


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model["model"] = joblib.load("credit_risk_model.pkl")
    ml_model["threshold"] = float(joblib.load("best_threshold.pkl"))
    yield
    ml_model.clear()


app = FastAPI(
    title="Credit Ledger — Loan Risk Assessment API",
    lifespan=lifespan,
)


class LoanApplication(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Applicant age in years (18–100)")
    person_income: float = Field(..., gt=0, description="Annual income (> 0)")
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    person_emp_length: float = Field(..., ge=0, le=60, description="Employment length in years (0–60)")
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount (> 0)")
    loan_int_rate: float = Field(..., ge=0, le=40, description="Interest rate percentage (0–40)")
    loan_percent_income: float = Field(..., ge=0, le=1, description="Loan amount as ratio of income (0–1)")
    cb_person_default_on_file: Literal["N", "Y"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60, description="Credit history length in years (0–60)")


@app.get("/health")
def health():
    ready = "model" in ml_model and "threshold" in ml_model
    return {
        "status": "ok" if ready else "degraded",
        "model_loaded": ready,
        "threshold": ml_model.get("threshold"),
        "model_type": type(ml_model["model"]).__name__ if ready else None,
    }


@app.post("/predict")
def predict(data: LoanApplication):
    if "model" not in ml_model or "threshold" not in ml_model:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    payload = data.model_dump()
    input_df = pd.DataFrame([payload])

    probability = float(ml_model["model"].predict_proba(input_df)[:, 1][0])
    threshold = float(ml_model["threshold"])
    prediction = int(probability >= threshold)
    contributions = compute_feature_contributions(ml_model["model"], input_df, payload, top_k=6)

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk",
        "contributions": contributions,
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")
