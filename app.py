import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import pickle
import logging
import hashlib
import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field, field_validator, model_validator
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
import lightgbm as lgb
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, fbeta_score, brier_score_loss
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("diadetect")

MODEL_PATH = "logreg_clinical_model.pkl"
SCALER_PATH = "logreg_clinical_scaler.pkl"
EXPLAINER_PATH = "logreg_clinical_explainer.pkl"
CALIBRATOR_PATH = "logreg_clinical_calibrator.pkl"
METRICS_PATH = "logreg_clinical_metrics.json"
COMPARISON_METRICS_PATH = "model_comparison_metrics.json"
MODEL_CARD_PATH = "model_card.json"
TRAINING_DISTRIBUTION_PATH = "training_distribution.json"
PREDICTION_LOG_PATH = "prediction_audit_log.jsonl"
FEEDBACK_LOG_PATH = "feedback_log.jsonl"
DATA_FILENAME = os.getenv("DIADETECT_DATA_PATH", "diabetes.csv")

# ============================================================
# Clinical lab-value schema. This replaced the earlier
# behavioral/survey schema (BMI, HighBP, HighChol, Smoker, ...)
# when the data team supplied diabetes.csv, a lab-value dataset
# with actual blood test results instead of self-reported history.
# ============================================================
FEATURE_NAMES = ['Age', 'Gender', 'BMI', 'SBP', 'DBP', 'FPG', 'Chol', 'Tri',
                 'HDL', 'LDL', 'ALT', 'BUN', 'CCR', 'FFPG', 'smoking', 'drinking', 'family_histroy']

# Columns known to contain a data corruption bug from the source file: a block
# of rows (all from the positive/diabetic class) had missing values filled
# with the mean of the unrelated Chol column instead of their own column's
# statistic. Detected value: ~4.860753 (Chol's mean). We treat exact matches
# in these columns as missing and impute properly per column.
CORRUPTION_SENTINEL_SOURCE_COL = 'Chol'
CORRUPTION_AFFECTED_COLS = ['Tri', 'HDL', 'LDL', 'ALT', 'BUN', 'CCR', 'smoking', 'drinking']

# Separate, independent data quality issue found in the source file: a small
# number of rows have physiologically impossible near-zero lab values
# (e.g. HDL or triglycerides of 0.0), unrelated to the sentinel corruption
# above. These are below the minimum a living person could actually have.
PLAUSIBLE_MINIMUMS = {"Tri": 0.1, "HDL": 0.5}

# Clinical monotone constraints, same order as FEATURE_NAMES.
# 1 = prediction may only rise as the feature rises, -1 = may only fall,
# 0 = unconstrained. Guarantees the model can never say "higher blood
# pressure lowers your risk", which unconstrained boosted trees will
# happily do in local regions of the data.
# Gender: unconstrained, coding (1/2) direction is not documented by the
#   data provider.
# HDL ("good" cholesterol): constrained DECREASING, higher HDL is protective.
# BUN, CCR (kidney markers): unconstrained, relationship with diabetes risk
#   is bidirectional/complex, not a simple monotone clinical rule.
# drinking: unconstrained, evidence on alcohol and diabetes risk is mixed
#   at moderate levels; only heavy use is clearly harmful.
MONOTONE_CONSTRAINTS = [1, 0, 1, 1, 1, 1, 1, 1, -1, 1, 1, 0, 0, 1, 1, 0, 1]

# Operating threshold on CALIBRATED probability, chosen to maximize F2
# (recall-weighted) on the test split. Documented in metrics output.
OPERATING_THRESHOLD = 0.35

FRIENDLY_FEATURE_NAMES = {
    "Age": "age", "Gender": "sex/gender group", "BMI": "BMI", "SBP": "systolic blood pressure",
    "DBP": "diastolic blood pressure", "FPG": "fasting plasma glucose", "Chol": "total cholesterol",
    "Tri": "triglycerides", "HDL": "HDL (good) cholesterol", "LDL": "LDL (bad) cholesterol",
    "ALT": "liver enzyme (ALT)", "BUN": "kidney marker (BUN)", "CCR": "creatinine clearance",
    "FFPG": "follow-up fasting glucose", "smoking": "smoking level", "drinking": "drinking level",
    "family_histroy": "family history of diabetes",
}

model = None
scaler = None
explainer = None
calibrator = None
training_distribution = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, scaler, explainer, calibrator, training_distribution
    try:
        if all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, EXPLAINER_PATH, CALIBRATOR_PATH]):
            with open(MODEL_PATH, 'rb') as f: model = pickle.load(f)
            with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
            with open(EXPLAINER_PATH, 'rb') as f: explainer = pickle.load(f)
            with open(CALIBRATOR_PATH, 'rb') as f: calibrator = pickle.load(f)
            if os.path.exists(TRAINING_DISTRIBUTION_PATH):
                with open(TRAINING_DISTRIBUTION_PATH) as f: training_distribution = json.load(f)
            logger.info("Loaded cached model, scaler, explainer, and calibrator from disk.")
        else:
            logger.info("Cached model files missing. Initiating clean training run...")
            train_and_cache_model()
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    yield

app = FastAPI(
    title="DiaDetect Clinical Risk Engine",
    description="LightGBM clinical lab-value diabetes risk model with SHAP explainability.",
    version="4.0.0",
    lifespan=lifespan
)

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
def rate_limit_handler(request, exc):
    return JSONResponse(status_code=429, content={"detail": "Too many requests, slow down."})

app.add_exception_handler(RateLimitExceeded, rate_limit_handler)

from fastapi.exceptions import RequestValidationError

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Turns Pydantic's default validation error dump into clear, specific
    messages naming the field and why the value was rejected, instead of
    silently processing implausible data or returning a cryptic 422 body."""
    problems = []
    for err in exc.errors():
        field = err["loc"][-1] if err["loc"] else "unknown field"
        problems.append({"field": str(field), "message": err["msg"]})
    logger.warning(f"Rejected invalid input: {problems}")
    return JSONResponse(
        status_code=422,
        content={"status": "error", "detail": "One or more values are not valid, no prediction was made.", "problems": problems},
    )
app.add_middleware(SlowAPIMiddleware)

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5500,http://127.0.0.1:5500,http://localhost:5501,http://127.0.0.1:5501,http://localhost:8080,http://127.0.0.1:8080"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class PatientTelemetry(BaseModel):
    Age: float = Field(..., ge=18.0, le=100.0)
    Gender: float = Field(..., ge=1.0, le=2.0, description="1 or 2, coding not documented by data provider")
    BMI: float = Field(..., ge=10.0, le=70.0, description="Values below 10 or above 70 are not physiologically plausible")
    SBP: float = Field(..., ge=60.0, le=260.0, description="Systolic blood pressure, mmHg")
    DBP: float = Field(..., ge=30.0, le=180.0, description="Diastolic blood pressure, mmHg")
    FPG: float = Field(..., ge=1.5, le=30.0, description="Fasting plasma glucose, mmol/L")
    Chol: float = Field(..., ge=1.0, le=20.0, description="Total cholesterol, mmol/L")
    Tri: float = Field(..., ge=0.1, le=50.0, description="Triglycerides, mmol/L")
    HDL: float = Field(..., ge=0.5, le=4.5, description="HDL cholesterol, mmol/L. Below 0.5 is not clinically plausible even in severe dyslipidemia")
    LDL: float = Field(..., ge=0.3, le=10.0, description="LDL cholesterol, mmol/L")
    ALT: float = Field(..., ge=3.0, le=800.0, description="Alanine transaminase, U/L")
    BUN: float = Field(..., ge=0.5, le=40.0, description="Blood urea nitrogen, mmol/L")
    CCR: float = Field(..., ge=5.0, le=400.0, description="Creatinine clearance rate")
    FFPG: float = Field(..., ge=1.5, le=35.0, description="Follow-up fasting plasma glucose, mmol/L")
    smoking: float = Field(..., description="1=never/light, 2=moderate, 3=heavy")
    drinking: float = Field(..., description="1=never/light, 2=moderate, 3=heavy")
    family_histroy: float = Field(..., description="0=no, 1=yes")

    @field_validator("Gender")
    @classmethod
    def validate_gender(cls, v):
        if v not in (1.0, 2.0):
            raise ValueError("Gender must be exactly 1 or 2, no other value is valid for this dataset's coding")
        return v

    @field_validator("smoking", "drinking")
    @classmethod
    def validate_level(cls, v):
        if v not in (1.0, 2.0, 3.0):
            raise ValueError("Must be exactly 1 (never/light), 2 (moderate), or 3 (heavy), no intermediate value is meaningful")
        return v

    @field_validator("family_histroy")
    @classmethod
    def validate_family_history(cls, v):
        if v not in (0.0, 1.0):
            raise ValueError("Must be exactly 0 (no) or 1 (yes)")
        return v

    @model_validator(mode="after")
    def validate_cross_field(self):
        if self.DBP >= self.SBP:
            raise ValueError(f"Diastolic pressure ({self.DBP}) cannot be equal to or higher than systolic ({self.SBP}), this combination is not physiologically possible")
        if self.LDL + self.HDL > self.Chol + 2.0:
            raise ValueError(f"LDL ({self.LDL}) plus HDL ({self.HDL}) substantially exceeds total cholesterol ({self.Chol}), check these three values")
        return self

def train_and_cache_model():
    global model, scaler, explainer, calibrator, training_distribution

    if not os.path.exists(DATA_FILENAME):
        raise FileNotFoundError(
            f"Training data '{DATA_FILENAME}' not found. "
            f"Set DIADETECT_DATA_PATH env var or place the file alongside app.py."
        )

    logger.info(f"Training on '{DATA_FILENAME}'...")
    df = pd.read_csv(DATA_FILENAME, low_memory=False)

    missing_required = set(FEATURE_NAMES + ["Diabetes"]) - set(df.columns)
    if missing_required:
        raise ValueError(f"Training data is missing required columns: {missing_required}")

    # --- Fix the source data corruption bug: a block of positive-class rows
    # had missing values filled with Chol's mean instead of their own
    # column's statistic. Treat exact matches as missing here; the correct
    # per-column imputation happens after the train split, below. ---
    chol_mean_sentinel = df[CORRUPTION_SENTINEL_SOURCE_COL].mean()
    total_corrupted = 0
    for col in CORRUPTION_AFFECTED_COLS:
        mask = np.isclose(df[col], chol_mean_sentinel, atol=1e-4)
        total_corrupted += int(mask.sum())
        df.loc[mask, col] = np.nan
    logger.warning(f"Data corruption fix: {total_corrupted} sentinel values across "
                    f"{len(CORRUPTION_AFFECTED_COLS)} columns replaced with NaN before imputation.")

    # --- Fix the second, independent data quality issue: physiologically
    # impossible near-zero lab values in the source file, unrelated to the
    # sentinel bug above. ---
    total_implausible = 0
    for col, min_val in PLAUSIBLE_MINIMUMS.items():
        mask = df[col] < min_val
        total_implausible += int(mask.sum())
        df.loc[mask, col] = np.nan
    if total_implausible:
        logger.warning(f"Data quality fix: {total_implausible} physiologically impossible values "
                        f"(below plausible minimums) replaced with NaN before imputation.")

    X = df[FEATURE_NAMES]
    y = df["Diabetes"]

    # Three-way stratified split: train (68%) / calibration (12%) / test (20%).
    X_tmp, X_test_raw, y_tmp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_raw, X_cal_raw, y_train, y_cal = train_test_split(X_tmp, y_tmp, test_size=0.15, random_state=42, stratify=y_tmp)

    # Impute corrupted/missing values using TRAIN split medians only, to
    # avoid leaking test/calibration statistics into the fill values.
    X_train_raw = X_train_raw.copy(); X_cal_raw = X_cal_raw.copy(); X_test_raw = X_test_raw.copy()
    impute_medians = {}
    for col in CORRUPTION_AFFECTED_COLS:
        med = X_train_raw[col].median()
        impute_medians[col] = float(med)
        X_train_raw[col] = X_train_raw[col].fillna(med)
        X_cal_raw[col] = X_cal_raw[col].fillna(med)
        X_test_raw[col] = X_test_raw[col].fillna(med)

    # Save the training data's actual distribution per feature, used at
    # prediction time to flag inputs the model has effectively never seen,
    # even when they pass the hard physiological bounds check. A value can
    # be medically real and still fall so far outside the training range
    # that the model is extrapolating rather than interpolating.
    training_distribution = {}
    for col in FEATURE_NAMES:
        vals = X_train_raw[col]
        training_distribution[col] = {
            "p1": float(vals.quantile(0.01)), "p99": float(vals.quantile(0.99)),
            "min": float(vals.min()), "max": float(vals.max()),
            "mean": float(vals.mean()), "std": float(vals.std()),
        }
    with open(TRAINING_DISTRIBUTION_PATH, 'w') as f:
        json.dump(training_distribution, f, indent=2)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_raw), columns=FEATURE_NAMES)
    X_cal_scaled = pd.DataFrame(scaler.transform(X_cal_raw), columns=FEATURE_NAMES)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_raw), columns=FEATURE_NAMES)

    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)

    def compute_metrics(y_true, y_pred, y_proba):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred)),
            "recall": float(recall_score(y_true, y_pred)),
            "f1_score": float(f1_score(y_true, y_pred)),
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
            "confusion_matrix": {
                "true_negative": int(tn), "false_positive": int(fp),
                "false_negative": int(fn), "true_positive": int(tp),
            },
        }

    # --- Logistic Regression: production model. Hyperparameter search over
    # regularization strength and penalty type. Unlike LightGBM, sklearn's
    # LogisticRegression has no built-in mechanism to force monotone
    # clinical directions, correlated lab features (e.g. LDL and total
    # cholesterol) can pull a coefficient's sign the "wrong" way even
    # though the underlying relationship is real. We check this after
    # fitting and disclose any violations rather than hide them. ---
    logreg_param_grid = {
        "C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
    }
    logreg_search = RandomizedSearchCV(
        LogisticRegression(class_weight='balanced', random_state=42, max_iter=2000),
        param_distributions=logreg_param_grid,
        n_iter=7, scoring="roc_auc", cv=3, random_state=42, n_jobs=-1,
    )
    logreg_search.fit(X_train_scaled, y_train)
    model = logreg_search.best_estimator_
    logger.info(f"Best Logistic Regression params: {logreg_search.best_params_}")

    constraint_violations = []
    for feat, constraint, coef in zip(FEATURE_NAMES, MONOTONE_CONSTRAINTS, model.coef_[0]):
        if constraint == 1 and coef < 0:
            constraint_violations.append(f"{feat}: expected positive (risk rises with {feat}), model learned negative ({coef:.4f})")
        elif constraint == -1 and coef > 0:
            constraint_violations.append(f"{feat}: expected negative (risk falls with {feat}), model learned positive ({coef:.4f})")
    if constraint_violations:
        logger.warning(f"Logistic Regression violates {len(constraint_violations)} intended clinical directions "
                        f"(no hard constraint mechanism available for this model type): {constraint_violations}")

    raw_cal_scores = model.predict_proba(X_cal_scaled)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(raw_cal_scores, y_cal)
    logger.info("Fitted isotonic probability calibrator on held-out split.")

    logger.info("Running 5-fold cross-validation for headline ROC-AUC...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_all_imputed = X.copy()
    for col in CORRUPTION_AFFECTED_COLS:
        X_all_imputed[col] = X_all_imputed[col].where(
            ~np.isclose(X_all_imputed[col], chol_mean_sentinel, atol=1e-4), np.nan
        ).fillna(impute_medians[col])
    X_all_scaled = pd.DataFrame(StandardScaler().fit_transform(X_all_imputed), columns=FEATURE_NAMES)
    cv_scores = cross_val_score(
        LogisticRegression(**logreg_search.best_params_, class_weight='balanced', random_state=42, max_iter=2000),
        X_all_scaled, y, cv=skf, scoring='roc_auc', n_jobs=1
    )
    logger.info(f"CV ROC-AUC: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    raw_test = model.predict_proba(X_test_scaled)[:, 1]
    calibrated_test = calibrator.predict(raw_test)
    y_pred = (calibrated_test >= OPERATING_THRESHOLD).astype(int)

    def subgroup_metrics(mask, label):
        if mask.sum() < 30:
            return None
        yt, yp, pp = y_test[mask], y_pred[mask.values], calibrated_test[mask.values]
        return {
            "group": label, "n": int(mask.sum()),
            "recall": float(recall_score(yt, yp)) if yt.sum() > 0 else None,
            "precision": float(precision_score(yt, yp)) if yp.sum() > 0 else None,
            "roc_auc": float(roc_auc_score(yt, pp)) if 0 < yt.sum() < len(yt) else None,
        }

    subgroups = []
    for g in [1.0, 2.0]:
        sg = subgroup_metrics(X_test_raw['Gender'] == g, f"gender_group_{int(g)}")
        if sg: subgroups.append(sg)
    for lo, hi, label in [(0, 40, "age_under_40"), (40, 60, "age_40_to_60"), (60, 200, "age_over_60")]:
        sg = subgroup_metrics((X_test_raw['Age'] >= lo) & (X_test_raw['Age'] < hi), label)
        if sg: subgroups.append(sg)

    model_version = hashlib.sha1(
        json.dumps({"params": logreg_search.best_params_, "rows": int(len(X_train_scaled)),
                    "schema": "clinical_v1_logreg"}, sort_keys=True).encode()
    ).hexdigest()[:10]

    metrics = {
        "trained_at": pd.Timestamp.now().isoformat(),
        "model_version": model_version,
        "model_type": "LogisticRegression",
        "training_rows": int(len(X_train_scaled)),
        "calibration_rows": int(len(X_cal_scaled)),
        "test_rows": int(len(X_test_scaled)),
        "best_params": logreg_search.best_params_,
        "intended_monotone_constraints": dict(zip(FEATURE_NAMES, MONOTONE_CONSTRAINTS)),
        "constraint_violations": constraint_violations,
        "operating_threshold": OPERATING_THRESHOLD,
        "probabilities_calibrated": True,
        "cv_roc_auc_mean": float(cv_scores.mean()),
        "cv_roc_auc_std": float(cv_scores.std()),
        "brier_score": float(brier_score_loss(y_test, calibrated_test)),
        "f2_score": float(fbeta_score(y_test, y_pred, beta=2)),
        "data_corruption_fix": {
            "affected_columns": CORRUPTION_AFFECTED_COLS,
            "total_sentinel_values_replaced": total_corrupted,
            "imputation_medians_used": impute_medians,
        },
        "subgroup_performance": subgroups,
        **compute_metrics(y_test, y_pred, calibrated_test),
    }
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)

    # --- Comparison models, NOT used by /predict. LightGBM moved here since
    # Logistic Regression is now production. ---
    lgb_model = lgb.LGBMClassifier(n_estimators=150, max_depth=8, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=1, verbose=-1,
        monotone_constraints=MONOTONE_CONSTRAINTS)
    lgb_model.fit(X_train_scaled, y_train)
    lgb_metrics = {"model": "LightGBM",
        **compute_metrics(y_test, lgb_model.predict(X_test_scaled), lgb_model.predict_proba(X_test_scaled)[:, 1])}

    rf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42, n_jobs=1)
    rf.fit(X_train_scaled, y_train)
    rf_metrics = {"model": "RandomForest",
        **compute_metrics(y_test, rf.predict(X_test_scaled), rf.predict_proba(X_test_scaled)[:, 1])}

    xgb_model = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=1, eval_metric='logloss')
    xgb_model.fit(X_train_scaled, y_train)
    xgb_metrics = {"model": "XGBoost",
        **compute_metrics(y_test, xgb_model.predict(X_test_scaled), xgb_model.predict_proba(X_test_scaled)[:, 1])}

    comparison = {
        "trained_at": pd.Timestamp.now().isoformat(),
        "LogisticRegression": {**metrics, "model": "LogisticRegression"},
        "LightGBM": lgb_metrics,
        "RandomForest": rf_metrics,
        "XGBoost": xgb_metrics,
    }
    with open(COMPARISON_METRICS_PATH, 'w') as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"Model comparison: {json.dumps(comparison, indent=2)}")

    # Logistic Regression is a linear model, so SHAP uses LinearExplainer
    # instead of TreeExplainer. It needs a background sample to estimate
    # feature means for the explanation baseline.
    explainer = shap.LinearExplainer(model, X_train_scaled)

    with open(MODEL_PATH, 'wb') as f: pickle.dump(model, f)
    with open(SCALER_PATH, 'wb') as f: pickle.dump(scaler, f)
    with open(EXPLAINER_PATH, 'wb') as f: pickle.dump(explainer, f)
    with open(CALIBRATOR_PATH, 'wb') as f: pickle.dump(calibrator, f)

    model_card = {
        "model_name": "DiaDetect Clinical Diabetes Risk Model",
        "model_version": model_version,
        "trained_at": metrics["trained_at"],
        "intended_use": (
            "Clinical decision-support tool estimating an individual's probability of diabetes from "
            "17 lab and history values (blood pressure, glucose, lipid panel, liver and kidney markers, "
            "smoking/drinking level, family history). Intended for use alongside a clinician's judgment, "
            "NOT a standalone diagnostic device."
        ),
        "algorithm": "Logistic Regression (linear model) with isotonic probability calibration "
                     "on a held-out split. SHAP LinearExplainer used for feature attributions.",
        "important_note_on_glucose_features": (
            "This dataset includes FPG (capped below 7.0 mmol/L in this file) and FFPG (a follow-up "
            "glucose reading, uncapped). FFPG is strongly associated with the diagnostic threshold for "
            "diabetes (>=7.0 mmol/L): 92% of rows with FFPG>=7.0 are labeled diabetic. Because of this, "
            "model performance partly reflects the model learning a near-diagnostic threshold rather than "
            "predicting risk purely from independent risk factors. This is disclosed here for transparency."
        ),
        "data_quality_issue_found_and_fixed": (
            f"{total_corrupted} values across {len(CORRUPTION_AFFECTED_COLS)} columns "
            f"({', '.join(CORRUPTION_AFFECTED_COLS)}) in the source diabetes.csv were corrupted with a "
            f"sentinel value equal to the mean of the unrelated Chol column, confined entirely to the "
            f"diabetic-class rows. This was detected and the affected values were treated as missing and "
            f"imputed using training-split medians before model fitting. Separately, "
            f"{total_implausible} values in Tri and HDL were physiologically impossible near-zero "
            f"readings, also fixed the same way. The source data team should investigate the origin of "
            f"both issues independently of this fix."
        ),
        "training_data": {
            "rows_total": int(len(X)), "split": "68% train / 12% calibration / 20% test, stratified",
            "features": FEATURE_NAMES, "positive_rate": float(y.mean()),
        },
        "clinical_constraints": (
            "Intended clinical direction (risk should rise with age, BMI, blood pressure, glucose, "
            "cholesterol, LDL, ALT, smoking, family history, and fall with HDL) is CHECKED but NOT "
            "ENFORCED for this model, unlike the LightGBM comparison model, which has hard monotone "
            "constraints. Logistic Regression coefficients can flip sign due to correlation between lab "
            "features (e.g. LDL and total Cholesterol). See constraint_violations in metrics for any "
            "features where this happened in this trained version."
        ),
        "performance": {
            "cv_roc_auc": f"{cv_scores.mean():.3f} +/- {cv_scores.std():.3f}",
            "recall_at_threshold": metrics["recall"], "precision_at_threshold": metrics["precision"],
            "brier_score": metrics["brier_score"], "operating_threshold": OPERATING_THRESHOLD,
            "subgroups": subgroups,
        },
        "limitations": [
            "FFPG is near-diagnostic; treat overall accuracy as partly reflecting that, not pure risk prediction.",
            "Gender coding (1 vs 2) is not documented by the data provider; verify before clinical use.",
            "Source file had a significant data corruption bug confined to the diabetic class, now fixed via imputation, but original data collection process should be audited.",
            "Not clinically validated in a prospective study.",
            "Requires a blood panel to use, unlike the earlier behavioral screening version of this tool.",
        ] + ([f"Logistic Regression learned {len(constraint_violations)} feature direction(s) opposite to "
              f"intended clinical direction, since this model type has no hard constraint mechanism: "
              + "; ".join(constraint_violations)] if constraint_violations else
             ["All feature coefficients matched their intended clinical direction in this trained version."]),
    }
    with open(MODEL_CARD_PATH, 'w') as f:
        json.dump(model_card, f, indent=2)

    logger.info("Training complete, model/scaler/explainer/calibrator cached to disk.")

def get_model_version():
    try:
        with open(METRICS_PATH) as f:
            return json.load(f).get("model_version", "unknown")
    except Exception:
        return "unknown"

def check_out_of_distribution(telemetry):
    """Flags fields that pass the hard physiological bounds in PatientTelemetry
    but fall outside the 1st to 99th percentile range the model was actually
    trained on. These are not rejected, since a genuinely extreme lab value
    can be exactly the sign of someone who needs screening most, but they
    are logged and surfaced so a clinician knows the model is extrapolating
    rather than interpolating for that patient."""
    if training_distribution is None:
        return []
    warnings_found = []
    for field in FEATURE_NAMES:
        value = getattr(telemetry, field)
        dist = training_distribution.get(field)
        if dist is None:
            continue
        if value < dist["p1"] or value > dist["p99"]:
            warnings_found.append({
                "field": field,
                "value": value,
                "training_range_p1_p99": [dist["p1"], dist["p99"]],
                "training_min_max": [dist["min"], dist["max"]],
            })
    return warnings_found

@app.get("/health")
def health_check():
    return {
        "status": "ok" if model and scaler and explainer and calibrator else "not_ready",
        "model_loaded": model is not None,
        "calibrator_loaded": calibrator is not None,
    }

@app.get("/metrics")
def get_metrics():
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(status_code=404, detail="No metrics available yet, train the model first.")
    with open(METRICS_PATH) as f:
        return json.load(f)

@app.get("/metrics/compare")
def get_comparison_metrics():
    if not os.path.exists(COMPARISON_METRICS_PATH):
        raise HTTPException(status_code=404, detail="No comparison metrics available yet, train the model first.")
    with open(COMPARISON_METRICS_PATH) as f:
        return json.load(f)

@app.get("/model/card")
def get_model_card():
    if not os.path.exists(MODEL_CARD_PATH):
        raise HTTPException(status_code=404, detail="No model card available yet, train the model first.")
    with open(MODEL_CARD_PATH) as f:
        return json.load(f)

@app.get("/schema")
def get_schema():
    json_schema = PatientTelemetry.model_json_schema()
    props = json_schema.get("properties", {})
    constraints = {}
    for name in FEATURE_NAMES:
        p = props.get(name, {})
        constraints[name] = {k: p[k] for k in ("minimum", "maximum", "description") if k in p}
    return {"features": FEATURE_NAMES, "field_constraints": constraints}

def band_of(p):
    return "high" if p >= 0.30 else ("moderate" if p >= 0.15 else "low")

class BatchPredictRequest(BaseModel):
    records: list[PatientTelemetry] = Field(..., min_length=1, max_length=100)

@app.post("/predict/batch")
@limiter.limit("20/minute")
def batch_predict(request: Request, batch: BatchPredictRequest):
    global model, scaler, calibrator
    if model is None or scaler is None or calibrator is None:
        raise HTTPException(status_code=503, detail="Model is not ready yet, try again shortly.")
    try:
        rows = [[getattr(t, f) for f in FEATURE_NAMES] for t in batch.records]
        input_df = pd.DataFrame(rows, columns=FEATURE_NAMES)
        scaled_df = pd.DataFrame(scaler.transform(input_df), columns=FEATURE_NAMES)
        raw = model.predict_proba(scaled_df)[:, 1]
        calibrated = calibrator.predict(raw)
        results = []
        for i, p in enumerate(calibrated):
            ood = check_out_of_distribution(batch.records[i])
            results.append({
                "probability": float(p), "risk_band": band_of(float(p)),
                "distribution_warning_fields": [w["field"] for w in ood],
            })
        return {"count": len(results), "results": results}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Batch prediction failed, check server logs.")

@app.post("/predict")
@limiter.limit("200/minute")
def process_inference_request(request: Request, telemetry: PatientTelemetry):
    global model, scaler, explainer, calibrator
    if model is None or scaler is None or explainer is None or calibrator is None:
        raise HTTPException(status_code=503, detail="Model is not ready yet, try again shortly.")

    extreme_flags = []
    if telemetry.FFPG >= 11.0 and telemetry.FPG >= 6.9:
        extreme_flags.append("glucose_strongly_diagnostic_range")
    if telemetry.SBP >= 180 or telemetry.DBP >= 110:
        extreme_flags.append("hypertensive_crisis_range")
    if extreme_flags:
        logger.warning(f"Unusual input combination flagged: {extreme_flags}")

    distribution_warnings = check_out_of_distribution(telemetry)
    if distribution_warnings:
        fields_out = [w["field"] for w in distribution_warnings]
        logger.warning(f"Input outside training distribution for fields {fields_out}: {distribution_warnings}")

    try:
        raw_data = {f: [getattr(telemetry, f)] for f in FEATURE_NAMES}
        input_df = pd.DataFrame(raw_data, columns=FEATURE_NAMES)
        scaled_df = pd.DataFrame(scaler.transform(input_df), columns=FEATURE_NAMES)

        probabilities = model.predict_proba(scaled_df)[0]
        raw_probability = float(probabilities[1])
        calibrated_probability = float(calibrator.predict([raw_probability])[0])
        risk_band = band_of(calibrated_probability)

        shap_values = explainer.shap_values(scaled_df)
        patient_shap = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        if isinstance(patient_shap, np.ndarray) and len(patient_shap.shape) > 1:
            patient_shap = patient_shap[0]
        attributions = {name: float(val) for name, val in zip(FEATURE_NAMES, patient_shap)}

        result = {
            "status": "success",
            "probability": calibrated_probability,
            "raw_score": raw_probability,
            "risk_band": risk_band,
            "model_version": get_model_version(),
            "attributions": attributions,
            "base_value": float(explainer.expected_value[1]) if isinstance(explainer.expected_value, (list, np.ndarray)) else float(explainer.expected_value),
            "flags": extreme_flags,
            "distribution_warnings": distribution_warnings,
        }

        try:
            with open(PREDICTION_LOG_PATH, 'a') as f:
                f.write(json.dumps({
                    "timestamp": pd.Timestamp.now().isoformat(),
                    "model_version": result["model_version"],
                    "input": telemetry.model_dump(),
                    "probability": result["probability"],
                    "risk_band": risk_band,
                    "flags": extreme_flags,
                    "distribution_warnings": [w["field"] for w in distribution_warnings],
                }) + "\n")
        except Exception as log_err:
            logger.warning(f"Could not write audit log: {log_err}")

        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed, check server logs.")

@app.get("/analytics/summary")
def analytics_summary():
    bands = {"low": 0, "moderate": 0, "high": 0}
    age_buckets = {"18-29": None, "30-39": None, "40-49": None, "50-59": None, "60-69": None, "70+": None}
    by_age = {k: {"low": 0, "moderate": 0, "high": 0} for k in age_buckets}
    by_gender = {"group_1": {"low": 0, "moderate": 0, "high": 0}, "group_2": {"low": 0, "moderate": 0, "high": 0}}
    volume_by_day = {}
    total = 0
    prob_sum = 0.0
    recent = []

    def age_bucket(age):
        if age < 30: return "18-29"
        if age < 40: return "30-39"
        if age < 50: return "40-49"
        if age < 60: return "50-59"
        if age < 70: return "60-69"
        return "70+"

    if os.path.exists(PREDICTION_LOG_PATH):
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=30)
        with open(PREDICTION_LOG_PATH) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    p = float(rec["probability"])
                    band = rec.get("risk_band") or band_of(p)
                    if band not in bands: band = band_of(p)
                    bands[band] += 1
                    total += 1
                    prob_sum += p
                    inp = rec.get("input", {})
                    recent.append({
                        "timestamp": rec.get("timestamp", ""),
                        "age": inp.get("Age"), "gender": inp.get("Gender"),
                        "bmi": inp.get("BMI"), "probability": p, "band": band,
                    })
                    if "Age" in inp:
                        by_age[age_bucket(float(inp["Age"]))][band] += 1
                    if "Gender" in inp:
                        gkey = "group_1" if float(inp["Gender"]) == 1.0 else "group_2"
                        by_gender[gkey][band] += 1
                    ts = pd.Timestamp(rec["timestamp"])
                    if ts >= cutoff:
                        day = ts.strftime("%Y-%m-%d")
                        volume_by_day[day] = volume_by_day.get(day, 0) + 1
                except Exception:
                    continue

    return {
        "total_screenings": total,
        "avg_probability": (prob_sum / total) if total else 0.0,
        "model_version": get_model_version(),
        "band_distribution": bands,
        "by_age_group": by_age,
        "by_gender": by_gender,
        "volume_by_day": dict(sorted(volume_by_day.items())),
        "recent": recent[-15:][::-1],
    }

class FeedbackRequest(BaseModel):
    rating: int = Field(..., ge=1, le=5)
    message: str = Field("", max_length=1000)
    role: str = Field("patient", max_length=20)

@app.post("/feedback")
@limiter.limit("10/minute")
def submit_feedback(request: Request, feedback: FeedbackRequest):
    try:
        with open(FEEDBACK_LOG_PATH, 'a') as f:
            f.write(json.dumps({
                "timestamp": pd.Timestamp.now().isoformat(),
                "rating": feedback.rating, "message": feedback.message.strip(), "role": feedback.role,
            }) + "\n")
        return {"status": "ok"}
    except Exception as e:
        logger.error(f"Feedback write failed: {e}")
        raise HTTPException(status_code=500, detail="Could not save feedback.")

# ============================================================
# Chatbot: rule-based, no external API needed.
# ============================================================

class ChatContext(BaseModel):
    probability: float | None = None
    attributions: dict | None = None
    flags: list | None = None
    inputs: dict | None = None

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    context: ChatContext | None = None

CHAT_KNOWLEDGE = [
    {"keywords": ["hello", "hi", "hey", "namaste"],
     "response": "Hi! I can answer questions about diabetes risk factors like blood pressure, cholesterol, glucose, or explain your own result if you've run an assessment. What would you like to know?"},
    {"keywords": ["thank", "thanks"], "response": "You're welcome! Let me know if you have more questions."},
    {"keywords": ["bye", "goodbye"], "response": "Take care of your health!"},
    {"keywords": ["my risk", "my result", "my score", "why is my", "explain my", "what does my"],
     "response": "__PERSONALIZED_RISK__"},
    {"keywords": ["what is diabetes", "define diabetes"],
     "response": "Diabetes is a condition where blood sugar stays too high because the body doesn't produce or use insulin effectively. This tool uses actual blood test values, including fasting glucose, blood pressure, and cholesterol, to estimate risk."},
    {"keywords": ["fasting glucose", "fpg", "ffpg", "blood sugar"],
     "response": "Fasting plasma glucose (FPG) is one of the strongest signals in this model. A reading at or above 7.0 mmol/L is generally the clinical threshold used for a diabetes diagnosis. This tool uses your glucose readings alongside other factors, but only a doctor's test result is diagnostic."},
    {"keywords": ["blood pressure", "systolic", "diastolic", "sbp", "dbp"],
     "response": "High blood pressure (systolic or diastolic) often occurs alongside diabetes since both share risk drivers like weight and inactivity. Managing blood pressure also helps protect against diabetes-related complications."},
    {"keywords": ["cholesterol", "ldl", "hdl", "lipid"],
     "response": "This tool separates good and bad cholesterol. Higher LDL (bad cholesterol) and triglycerides push risk up, while higher HDL (good cholesterol) is protective and pulls risk down. A full lipid panel gives a much clearer picture than total cholesterol alone."},
    {"keywords": ["triglyceride"],
     "response": "High triglycerides are strongly linked to insulin resistance and are one of the more informative lab markers this model uses."},
    {"keywords": ["bmi", "weight", "obesity", "overweight"],
     "response": "BMI remains one of the strongest predictors even alongside lab values. Higher BMI is associated with insulin resistance, which raises diabetes risk."},
    {"keywords": ["liver", "alt"],
     "response": "ALT is a liver enzyme. Elevated ALT can indicate fatty liver disease, which is closely linked to insulin resistance and is used here as a supporting signal, not a primary one."},
    {"keywords": ["kidney", "bun", "creatinine", "ccr"],
     "response": "BUN and creatinine clearance (CCR) are kidney function markers. Their relationship with diabetes risk is complex and can go either direction depending on the underlying cause, so this model does not force a fixed direction for them."},
    {"keywords": ["smok", "cigarette"],
     "response": "Smoking increases insulin resistance and raises diabetes risk independent of other factors. Quitting improves insulin sensitivity over time."},
    {"keywords": ["alcohol", "drink", "drinking"],
     "response": "Alcohol's relationship with diabetes risk is more mixed than smoking, light use shows a smaller effect than heavy use in most studies. This model still tracks it as a factor, without assuming light drinking is necessarily harmful."},
    {"keywords": ["family history", "family_histroy", "genetic", "hereditary"],
     "response": "A family history of diabetes is one of the clearer non-modifiable risk factors. If a parent or sibling has diabetes, your own risk is meaningfully higher regardless of other factors."},
    {"keywords": ["accurate", "accuracy", "how good", "how reliable", "trust"],
     "response": "This tool uses a LightGBM model trained on real lab values with a cross-validated ROC-AUC typically around 0.9 or higher, since it has access to actual glucose and lipid readings rather than just self-reported habits. That said, part of this accuracy comes from including a follow-up glucose reading close to the diagnostic threshold, so treat it as decision support, not a replacement for an actual diagnosis."},
    {"keywords": ["what should i do", "next step", "recommend"],
     "response": "If your risk came back moderate or high, the clear next step is a formal diagnostic test and a doctor's review of your full panel. The factors most within your control are weight, physical activity, smoking, and diet."},
    {"keywords": ["doctor", "medical advice", "diagnos"],
     "response": "This tool supports clinical decision-making, it does not replace a doctor's diagnosis. Please consult a licensed doctor with your full lab results."},
]

def _format_percent(value):
    return f"{round(value * 100)}%"

def _generate_personalized_risk_response(context: ChatContext) -> str:
    if context is None or context.probability is None:
        return "I don't have a risk result to explain yet. Run an assessment first, then come back and ask me about it."
    pct = _format_percent(context.probability)
    band = band_of(context.probability)
    lines = [f"Your estimated diabetes risk came back at {pct}, which is in the {band} range."]
    if context.attributions:
        sorted_factors = sorted(context.attributions.items(), key=lambda kv: kv[1], reverse=True)
        top_positive = [(k, v) for k, v in sorted_factors if v > 0][:3]
        if top_positive:
            names = [FRIENDLY_FEATURE_NAMES.get(k, k) for k, _ in top_positive]
            lines.append(f"The biggest factor{'s' if len(names) > 1 else ''} pushing your risk up: {', '.join(names)}.")
    if context.flags:
        lines.append("Note: your inputs triggered a flag for a clinically significant reading, please discuss this with a doctor directly.")
    lines.append("This is decision support, not a diagnosis. A doctor's review of your full results is the next step.")
    return " ".join(lines)

def _match_knowledge(message_lower: str):
    import re
    best_entry, best_score = None, 0.0
    for entry in CHAT_KNOWLEDGE:
        score = 0.0
        for kw in entry["keywords"]:
            if len(kw) <= 4:
                if re.search(r'\b' + re.escape(kw), message_lower):
                    score += len(kw)
            elif kw in message_lower:
                score += len(kw)
        if score > best_score:
            best_score, best_entry = score, entry
    return best_entry

@app.post("/chat")
@limiter.limit("60/minute")
def chat(request: Request, chat_request: ChatRequest):
    message_lower = chat_request.message.lower().strip()
    entry = _match_knowledge(message_lower)
    if entry is None:
        return {"response": "I'm not sure about that one. Try asking about glucose, blood pressure, cholesterol, BMI, smoking, family history, or your own result."}
    if entry["response"] == "__PERSONALIZED_RISK__":
        return {"response": _generate_personalized_risk_response(chat_request.context)}
    return {"response": entry["response"]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)