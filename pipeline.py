#!/usr/bin/env python3
"""
Publication-Quality XGBoost Pipeline for Cluster Workload Failure Prediction
============================================================================
Predicts binary `failed` from Borg cluster trace data.
Designed for reproducibility and conference-level rigor.

Sections:
  1. Data Cleaning & Parsing
  2. Feature Engineering
  3. Imputation, Outlier Handling & Multicollinearity Pruning
  4. Final Validation & Export
  5. XGBoost Hyperparameter Optimisation (Optuna)
  6. Baseline Comparisons
  7. Evaluation, Visualisation & SHAP Explainability
  8. Robustness: CV, Temporal Validation, Ablation
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os, ast, json, logging, textwrap, time as _time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
    classification_report,
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
import xgboost as xgb
import shap
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Configuration ──────────────────────────────────────────────────────────
SEED            = 42
N_FOLDS         = 5
OPTUNA_TRIALS   = 50
CORR_THRESHOLD  = 0.90       # drop one of any pair above this
OUTLIER_CAP_PCT = 99         # winsorisation percentile
MISS_INDICATOR  = 0.05       # create indicator if >5 % missing
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "borg_traces_data.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)
np.random.seed(SEED)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 — DATA LOADING, CLEANING & PARSING                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def _safe_parse_dict(val, key):
    """Extract a numeric field from a dict-like string."""
    if pd.isna(val):
        return np.nan
    try:
        d = ast.literal_eval(str(val))
        v = d.get(key)
        return float(v) if v is not None else np.nan
    except Exception:
        return np.nan


def _parse_array(val):
    """Parse numpy-repr or list-like string → float array or None."""
    if pd.isna(val):
        return None
    s = str(val).replace("\n", " ").strip()
    try:
        arr = np.fromstring(s.strip("[]"), sep=" ")
        if arr.size > 0:
            return arr
    except Exception:
        pass
    try:
        arr = np.array(ast.literal_eval(s), dtype=float)
        if arr.size > 0:
            return arr
    except Exception:
        pass
    return None


def _cpu_dist_stats(arr):
    """Statistical summaries for a CPU distribution vector."""
    nans = {
        "cpu_dist_mean": np.nan, "cpu_dist_std": np.nan,
        "cpu_dist_min": np.nan, "cpu_dist_max": np.nan,
        "cpu_dist_skew": np.nan, "cpu_dist_kurtosis": np.nan,
        "cpu_dist_p95": np.nan, "cpu_dist_tail_mean": np.nan,
    }
    if arr is None or len(arr) == 0:
        return nans
    n = len(arr)
    is_constant = np.std(arr) < 1e-10   # guard: skew/kurtosis undefined for zero-variance arrays
    return {
        "cpu_dist_mean":     np.mean(arr),
        "cpu_dist_std":      np.std(arr, ddof=0),
        "cpu_dist_min":      np.min(arr),
        "cpu_dist_max":      np.max(arr),
        "cpu_dist_skew":     0.0 if (n <= 2 or is_constant) else float(sp_stats.skew(arr, nan_policy="omit")),
        "cpu_dist_kurtosis": 0.0 if (n <= 3 or is_constant) else float(sp_stats.kurtosis(arr, nan_policy="omit")),
        "cpu_dist_p95":      np.percentile(arr, 95),
        "cpu_dist_tail_mean": float(np.mean(arr[arr >= np.percentile(arr, 90)])) if n >= 5 else float(np.mean(arr)),
    }


def _tail_dist_stats(arr):
    """Summaries for the tail CPU distribution vector."""
    if arr is None or len(arr) == 0:
        return {"tail_cpu_mean": np.nan, "tail_cpu_std": np.nan}
    return {"tail_cpu_mean": np.mean(arr), "tail_cpu_std": np.std(arr, ddof=0)}


def load_and_clean(path: str) -> tuple[pd.DataFrame, dict]:
    """Load CSV, remove leakage/ID columns, parse structured fields.

    Returns
    -------
    df : cleaned DataFrame (still contains target column `failed`)
    meta : dict with summary statistics before cleaning
    """
    log.info("Loading %s", path)
    df = pd.read_csv(path)
    meta_before = {
        "rows_raw": len(df),
        "cols_raw": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "missing_before": df.isnull().sum().to_dict(),
        "class_dist_raw": df["failed"].value_counts().to_dict(),
    }

    # 1a. Remove exact duplicates
    df.drop_duplicates(inplace=True)
    log.info("After dedup: %d rows", len(df))

    # 1b. Standardise column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # 1c. Drop leakage columns --------------------------------------------------
    #   event, instance_events_type, collections_events_type each perfectly
    #   partition failed (1-to-1 mapping).  Keeping any of them would be
    #   target leakage.
    leakage_cols = ["event", "instance_events_type", "collections_events_type"]
    df.drop(columns=[c for c in leakage_cols if c in df.columns], inplace=True)
    log.info("Dropped leakage columns: %s", leakage_cols)

    # 1d. Drop non-predictive identifiers / free-text
    id_cols = [
        "unnamed:_0", "unnamed: 0",
        "collection_id", "alloc_collection_id", "instance_index", "machine_id",
        "constraint", "user", "collection_name", "collection_logical_name",
        "start_after_collection_ids", "random_sample_usage", "collection_name",
    ]
    df.drop(columns=[c for c in id_cols if c in df.columns], inplace=True)
    log.info("Dropped identifier columns (%d remaining cols)", df.shape[1])

    # 1e. Parse JSON-like dict columns -------------------------------------------
    log.info("Parsing resource_request / usage dicts …")
    df["requested_cpus"]   = df["resource_request"].apply(lambda v: _safe_parse_dict(v, "cpus"))
    df["requested_memory"] = df["resource_request"].apply(lambda v: _safe_parse_dict(v, "memory"))
    df["avg_cpu"]          = df["average_usage"].apply(lambda v: _safe_parse_dict(v, "cpus"))
    df["avg_memory"]       = df["average_usage"].apply(lambda v: _safe_parse_dict(v, "memory"))
    df["max_cpu"]          = df["maximum_usage"].apply(lambda v: _safe_parse_dict(v, "cpus"))
    df["max_memory"]       = df["maximum_usage"].apply(lambda v: _safe_parse_dict(v, "memory"))
    df.drop(columns=["resource_request", "average_usage", "maximum_usage"], inplace=True)

    # 1f. Parse CPU distribution arrays ------------------------------------------
    log.info("Parsing CPU distribution arrays …")
    cpu_parsed  = df["cpu_usage_distribution"].apply(_parse_array)
    tail_parsed = df["tail_cpu_usage_distribution"].apply(_parse_array)

    cpu_stats_df  = cpu_parsed.apply(_cpu_dist_stats).apply(pd.Series)
    tail_stats_df = tail_parsed.apply(_tail_dist_stats).apply(pd.Series)
    df = pd.concat([df, cpu_stats_df, tail_stats_df], axis=1)
    df.drop(columns=["cpu_usage_distribution", "tail_cpu_usage_distribution"], inplace=True)

    # 1g. Ensure numeric dtype for everything that should be numeric
    for c in df.select_dtypes(include="object").columns:
        if c == "failed":
            continue
        try:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        except Exception:
            pass

    # Drop any remaining non-numeric columns (e.g. leftover strings)
    remaining_obj = df.select_dtypes(include="object").columns.tolist()
    if remaining_obj:
        log.info("Dropping residual non-numeric columns: %s", remaining_obj)
        df.drop(columns=remaining_obj, inplace=True)

    log.info("After parsing: %s", df.shape)
    return df, meta_before


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 — FEATURE ENGINEERING                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived, interaction, efficiency, stability and log features."""
    log.info("Engineering features …")
    eps = 1e-12

    # ── Time-based features ──────────────────────────────────────────────
    if {"start_time", "end_time"}.issubset(df.columns):
        df["task_duration"] = (df["end_time"] - df["start_time"]).clip(lower=0)
        df["log_task_duration"] = np.log1p(df["task_duration"])
        # Duration bucket (quantile-based)
        q = df["task_duration"].quantile([0.33, 0.66])
        df["duration_bucket"] = np.where(
            df["task_duration"] <= q.iloc[0], 0,
            np.where(df["task_duration"] <= q.iloc[1], 1, 2),
        )

    # ── Resource pressure ────────────────────────────────────────────────
    df["cpu_utilization_ratio"]    = df["avg_cpu"] / (df["requested_cpus"] + eps)
    df["memory_utilization_ratio"] = df["avg_memory"] / (df["requested_memory"] + eps)
    df["max_cpu_spike"]            = df["max_cpu"] - df["avg_cpu"]
    df["max_memory_spike"]         = df["max_memory"] - df["avg_memory"]

    # ── Performance interactions ─────────────────────────────────────────
    df["cpu_memory_interaction"] = df["avg_cpu"] * df["avg_memory"]
    df["priority_scaled_usage"]  = df["priority"] * df["avg_cpu"]
    df["scheduling_pressure"]    = df["scheduling_class"] * df["cpu_utilization_ratio"]

    # ── Efficiency metrics ───────────────────────────────────────────────
    if "assigned_memory" in df.columns:
        df["memory_efficiency"] = df["avg_memory"] / (df["assigned_memory"] + eps)
    if {"page_cache_memory", "assigned_memory"}.issubset(df.columns):
        df["cache_ratio"] = df["page_cache_memory"] / (df["assigned_memory"] + eps)

    # ── Stability metrics ────────────────────────────────────────────────
    df["cpu_volatility"] = df["cpu_dist_std"] / (df["cpu_dist_mean"] + eps)
    df["spike_ratio"]    = df["max_cpu"] / (df["avg_cpu"] + eps)

    # ── Log1p for skewed features ────────────────────────────────────────
    skew_candidates = [
        "requested_cpus", "requested_memory",
        "avg_cpu", "avg_memory", "max_cpu", "max_memory",
        "cycles_per_instruction", "memory_accesses_per_instruction",
        "assigned_memory", "page_cache_memory",
        "cpu_memory_interaction", "priority_scaled_usage",
        "max_cpu_spike", "max_memory_spike",
    ]
    for c in skew_candidates:
        if c not in df.columns:
            continue
        col = df[c].dropna()
        if len(col) > 100 and abs(sp_stats.skew(col, nan_policy="omit")) > 1:
            df[f"log_{c}"] = np.log1p(df[c].clip(lower=0))

    log.info("Feature matrix after engineering: %s", df.shape)
    return df


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — IMPUTATION, OUTLIER HANDLING & MULTICOLLINEARITY          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def impute_and_prune(df: pd.DataFrame, target: str = "failed"):
    """Impute, winsorise, add missingness indicators, prune collinear features.

    Returns
    -------
    X   : pd.DataFrame  (numeric, no NaN, no inf)
    y   : np.ndarray
    meta_after : dict
    """
    y = df[target].values
    X = df.drop(columns=[target])

    # ── Drop >40 % missing (unless performance counters — they're ~30 %) ─
    miss_pct = X.isnull().mean()
    high_miss = miss_pct[miss_pct > 0.40].index.tolist()
    if high_miss:
        log.info("Dropping columns with >40%% missing: %s", high_miss)
        X.drop(columns=high_miss, inplace=True)

    # ── Missingness indicators (>5 % missing) ────────────────────────────
    for c in X.columns:
        if X[c].isnull().mean() > MISS_INDICATOR:
            X[f"{c}_missing"] = X[c].isnull().astype(np.int8)

    # ── Replace inf ──────────────────────────────────────────────────────
    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # ── Median imputation ────────────────────────────────────────────────
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

    # ── Winsorisation (cap at 99th pct) ──────────────────────────────────
    log.info("Winsorising outliers at %dth percentile …", OUTLIER_CAP_PCT)
    for c in X.columns:
        if X[c].nunique() <= 10:          # skip low-cardinality / binary
            continue
        cap = np.percentile(X[c], OUTLIER_CAP_PCT)
        floor = np.percentile(X[c], 100 - OUTLIER_CAP_PCT)
        X[c] = X[c].clip(lower=floor, upper=cap)

    # ── Multicollinearity pruning (|r| > threshold → drop one) ──────────
    log.info("Correlation pruning (threshold=%.2f) …", CORR_THRESHOLD)
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = set()
    for col in upper.columns:
        if col in to_drop:
            continue
        correlated = upper.index[upper[col] > CORR_THRESHOLD].tolist()
        for cc in correlated:
            if cc not in to_drop:
                to_drop.add(cc)
    to_drop = sorted(to_drop)
    log.info("Dropping %d collinear features: %s", len(to_drop), to_drop[:15])
    X.drop(columns=to_drop, inplace=True)

    # ── Final sanity ─────────────────────────────────────────────────────
    assert X.isnull().sum().sum() == 0, "NaN remaining after imputation"
    assert np.isinf(X.values).sum() == 0, "Inf remaining"
    assert X.select_dtypes(include="object").shape[1] == 0, "Non-numeric cols remaining"

    meta_after = {
        "rows_final": len(X),
        "cols_final": X.shape[1],
        "features": X.columns.tolist(),
        "class_dist_final": {0: int((y == 0).sum()), 1: int((y == 1).sum())},
    }
    log.info("Final feature matrix: %s  (no NaN, no inf, all numeric ✓)", X.shape)
    return X, y, meta_after


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 — SUMMARY REPORT (before / after)                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def write_data_report(meta_before: dict, meta_after: dict, path: str):
    """Write a human-readable summary of data transformations."""
    lines = [
        "=" * 80,
        "DATA CLEANING & FEATURE ENGINEERING REPORT",
        "=" * 80,
        "",
        f"Rows (raw):   {meta_before['rows_raw']:>10,}",
        f"Cols (raw):   {meta_before['cols_raw']:>10,}",
        f"Duplicates:   {meta_before['duplicates']:>10,}",
        "",
        f"Rows (final): {meta_after['rows_final']:>10,}",
        f"Cols (final): {meta_after['cols_final']:>10,}",
        "",
        "Class distribution (raw) :",
        f"  Not-failed (0): {meta_before['class_dist_raw'].get(0, 'N/A'):>10,}",
        f"  Failed     (1): {meta_before['class_dist_raw'].get(1, 'N/A'):>10,}",
        "",
        "Class distribution (final) :",
        f"  Not-failed (0): {meta_after['class_dist_final'][0]:>10,}",
        f"  Failed     (1): {meta_after['class_dist_final'][1]:>10,}",
        f"  Imbalance ratio: {meta_after['class_dist_final'][0] / meta_after['class_dist_final'][1]:.2f} : 1",
        "",
        "Transformations applied:",
        "  • Removed exact duplicate rows",
        "  • Dropped target-leakage columns (event, instance_events_type, collections_events_type)",
        "  • Dropped non-predictive identifiers (IDs, hashed names, constraints)",
        "  • Parsed resource_request / average_usage / maximum_usage dicts → 6 numeric cols",
        "  • Parsed cpu_usage_distribution → 8 statistical summaries",
        "  • Parsed tail_cpu_usage_distribution → 2 summaries",
        "  • Created time-based features: task_duration, log_task_duration, duration_bucket",
        "  • Created resource pressure: cpu/memory utilisation ratio, spike features",
        "  • Created interaction features: cpu×memory, priority×cpu, scheduling pressure",
        "  • Created efficiency metrics: memory_efficiency, cache_ratio",
        "  • Created stability metrics: cpu_volatility, spike_ratio",
        "  • Applied log1p to skewed features (|skew| > 1)",
        "  • Missingness indicators for columns with >5% missing",
        "  • Median imputation for all remaining NaNs",
        "  • Winsorised outliers at 1st / 99th percentile",
        "  • Removed one of each pair with |r| > 0.90 (multicollinearity)",
        "",
        f"Final features ({meta_after['cols_final']}):",
        *[f"  {i+1:>3d}. {f}" for i, f in enumerate(meta_after["features"])],
        "",
        "Feature matrix is fully numeric, contains no NaN/Inf, and is ready",
        "for XGBoost training without further scaling.",
        "=" * 80,
    ]
    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    log.info("Data report written -> %s", path)
    print(text)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 5 — HYPERPARAMETER OPTIMISATION (Optuna / Bayesian)           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def _optuna_objective(trial, X_train, y_train, spw):
    params = dict(
        objective="binary:logistic", eval_metric="auc",
        tree_method="hist", scale_pos_weight=spw,
        random_state=SEED, n_jobs=-1,
        max_depth        = trial.suggest_int("max_depth", 3, 10),
        learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        n_estimators     = trial.suggest_int("n_estimators", 100, 1200, step=50),
        min_child_weight = trial.suggest_int("min_child_weight", 1, 20),
        subsample        = trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.4, 1.0),
        gamma            = trial.suggest_float("gamma", 0.0, 5.0),
        reg_alpha        = trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        reg_lambda       = trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    )
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    aucs = []
    for tr_idx, va_idx in skf.split(X_train, y_train):
        m = xgb.XGBClassifier(**params)
        m.fit(X_train.iloc[tr_idx], y_train[tr_idx],
              eval_set=[(X_train.iloc[va_idx], y_train[va_idx])], verbose=False)
        prob = m.predict_proba(X_train.iloc[va_idx])[:, 1]
        aucs.append(roc_auc_score(y_train[va_idx], prob))
    return float(np.mean(aucs))


def tune_xgb(X_train, y_train, spw):
    log.info("Optuna search (%d trials) …", OPTUNA_TRIALS)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: _optuna_objective(t, X_train, y_train, spw),
                   n_trials=OPTUNA_TRIALS, show_progress_bar=True)
    log.info("Best CV AUC = %.5f", study.best_value)
    log.info("Best params: %s", study.best_params)
    return study.best_params, study


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 6 — METRICS HELPER                                            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def compute_metrics(y_true, y_pred, y_prob):
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_true, y_prob),
        "PR-AUC":    average_precision_score(y_true, y_prob),
        "Brier":     brier_score_loss(y_true, y_prob),
    }


def train_final_xgb(X_train, y_train, X_test, y_test, best_params, spw):
    params = dict(objective="binary:logistic", eval_metric="auc",
                  tree_method="hist", scale_pos_weight=spw,
                  random_state=SEED, n_jobs=-1, **best_params)
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    return model, compute_metrics(y_test, y_pred, y_prob), y_prob, y_pred


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 7 — BASELINE MODELS                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def train_baselines(X_train, y_train, X_test, y_test):
    results = {}
    baselines = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                                  random_state=SEED, n_jobs=-1),
        "RandomForest":       RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                      random_state=SEED, n_jobs=-1),
        "MLP":                MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                                            early_stopping=True, random_state=SEED),
    }
    for name, clf in baselines.items():
        log.info("Training baseline: %s …", name)
        clf.fit(X_train, y_train)
        prob = clf.predict_proba(X_test)[:, 1]
        pred = clf.predict(X_test)
        results[name] = compute_metrics(y_test, pred, prob)
    return results


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 8 — VISUALISATION & SHAP                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    log.info("Saved %s", path)

def plot_roc(y_true, y_prob, path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y_true, y_prob):.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC Curve"); ax.legend()
    _save(fig, path)

def plot_pr(y_true, y_prob, path):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, lw=2, label=f"AP = {average_precision_score(y_true, y_prob):.4f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve"); ax.legend()
    _save(fig, path)

def plot_confusion(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not Failed", "Failed"], yticklabels=["Not Failed", "Failed"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion Matrix")
    _save(fig, path)

def plot_calibration(y_true, y_prob, path):
    frac, mean_p = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_p, frac, "o-", label="XGBoost"); ax.plot([0,1],[0,1],"k--")
    ax.set(xlabel="Mean predicted prob", ylabel="Fraction positives", title="Calibration"); ax.legend()
    _save(fig, path)

def shap_analysis(model, X_test, y_test, y_prob, out_dir):
    """Global summary, dependence plots, local waterfall, feature ranking."""
    log.info("Computing SHAP values …")
    explainer  = shap.TreeExplainer(model)
    X_sample   = X_test.iloc[:5000]
    shap_vals  = explainer.shap_values(X_sample)

    # Global summary
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_vals, X_sample, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "shap_summary.png"), dpi=200, bbox_inches="tight"); plt.close()

    # Dependence plots (top 4)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top4 = np.argsort(mean_abs)[-4:][::-1]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, fi in enumerate(top4):
        shap.dependence_plot(fi, shap_vals, X_sample, ax=axes[idx//2][idx%2], show=False)
    fig.suptitle("SHAP Dependence — Top 4 Features", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, os.path.join(out_dir, "shap_dependence.png"))

    # Local explanations (3 high-confidence failures)
    fail_idx = np.where(y_test == 1)[0]
    if len(fail_idx) > 0:
        top3 = fail_idx[np.argsort(y_prob[fail_idx])[-3:]]
        for rank, idx in enumerate(top3):
            sv = explainer.shap_values(X_test.iloc[[idx]])
            plt.figure(figsize=(10, 5))
            shap.waterfall_plot(
                shap.Explanation(values=sv[0], base_values=explainer.expected_value,
                                 data=X_test.iloc[idx].values,
                                 feature_names=X_test.columns.tolist()),
                show=False, max_display=12,
            )
            plt.title(f"Local Explanation — rank {rank+1} (prob={y_prob[idx]:.3f})")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"shap_local_{rank}.png"), dpi=200, bbox_inches="tight")
            plt.close()

    # Feature importance ranking
    ranking = sorted(zip(X_sample.columns, mean_abs), key=lambda x: -x[1])
    df_rank = pd.DataFrame(ranking, columns=["Feature", "Mean_|SHAP|"])
    df_rank.to_csv(os.path.join(out_dir, "feature_importance_ranking.csv"), index=False)
    log.info("Top 10 features by SHAP:\n%s", df_rank.head(10).to_string(index=False))
    return shap_vals, df_rank


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 9 — ROBUSTNESS: CV, TEMPORAL, ABLATION                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def stratified_cv(X, y, params, spw):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    all_m = []
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        m = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc",
                               tree_method="hist", scale_pos_weight=spw,
                               random_state=SEED, n_jobs=-1, **params)
        m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
        prob = m.predict_proba(X.iloc[va])[:, 1]
        pred = (prob >= 0.5).astype(int)
        met  = compute_metrics(y[va], pred, prob)
        met["fold"] = fold
        all_m.append(met)
        log.info("  Fold %d — AUC=%.4f  F1=%.4f", fold, met["ROC-AUC"], met["F1"])
    df_cv = pd.DataFrame(all_m)
    return df_cv.drop(columns=["fold"]).agg(["mean", "std"]).T.rename(columns={0: "mean", 1: "std"})


def temporal_validation(X, y, time_vals, params, spw):
    med = np.median(time_vals)
    tr_mask = time_vals <= med
    log.info("Temporal split: train=%d  test=%d", tr_mask.sum(), (~tr_mask).sum())
    m = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc",
                           tree_method="hist", scale_pos_weight=spw,
                           random_state=SEED, n_jobs=-1, **params)
    m.fit(X[tr_mask], y[tr_mask], eval_set=[(X[~tr_mask], y[~tr_mask])], verbose=False)
    prob = m.predict_proba(X[~tr_mask])[:, 1]
    return compute_metrics(y[~tr_mask], (prob >= 0.5).astype(int), prob)


def ablation_study(X_train, y_train, X_test, y_test, params, spw):
    engineered = [
        "cpu_utilization_ratio", "memory_utilization_ratio",
        "max_cpu_spike", "max_memory_spike",
        "cpu_memory_interaction", "priority_scaled_usage", "scheduling_pressure",
        "task_duration", "log_task_duration", "duration_bucket",
        "memory_efficiency", "cache_ratio", "cpu_volatility", "spike_ratio",
        "cpu_dist_mean", "cpu_dist_std", "cpu_dist_min", "cpu_dist_max",
        "cpu_dist_skew", "cpu_dist_kurtosis", "cpu_dist_p95", "cpu_dist_tail_mean",
    ]
    drop = [c for c in engineered if c in X_train.columns]
    # Also drop any log_ features derived from these
    drop += [c for c in X_train.columns if c.startswith("log_")]
    drop = list(set(drop) & set(X_train.columns))
    Xtr = X_train.drop(columns=drop); Xte = X_test.drop(columns=drop)
    m = xgb.XGBClassifier(objective="binary:logistic", eval_metric="auc",
                           tree_method="hist", scale_pos_weight=spw,
                           random_state=SEED, n_jobs=-1, **params)
    m.fit(Xtr, y_train, eval_set=[(Xte, y_test)], verbose=False)
    prob = m.predict_proba(Xte)[:, 1]
    return compute_metrics(y_test, (prob >= 0.5).astype(int), prob)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 10 — MAIN DRIVER                                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    t0 = _time.time()

    # ── 1  Load & clean ──────────────────────────────────────────────────
    df, meta_before = load_and_clean(DATA_PATH)

    # Save time column for temporal validation before it may get dropped
    time_values = df["time"].values.copy() if "time" in df.columns else None

    # ── 2  Feature engineering ───────────────────────────────────────────
    df = engineer_features(df)

    # ── 3  Impute, winsorise, prune collinear ────────────────────────────
    X, y, meta_after = impute_and_prune(df)

    # ── 4  Data report ───────────────────────────────────────────────────
    write_data_report(meta_before, meta_after,
                      os.path.join(OUTPUT_DIR, "data_report.txt"))

    # ── 5  Imbalance handling ────────────────────────────────────────────
    n_neg, n_pos = int((y == 0).sum()), int((y == 1).sum())
    spw = n_neg / n_pos
    log.info("scale_pos_weight = %.2f  (neg=%d, pos=%d)", spw, n_neg, n_pos)

    # ── 6  Train / test split ────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    log.info("Train=%d  Test=%d", len(X_train), len(X_test))

    # ── 7  Hyper-parameter tuning ────────────────────────────────────────
    best_params, study = tune_xgb(X_train, y_train, spw)

    # ── 8  Final XGBoost ─────────────────────────────────────────────────
    model, xgb_metrics, y_prob, y_pred = train_final_xgb(
        X_train, y_train, X_test, y_test, best_params, spw)
    log.info("XGBoost test: %s", {k: round(v, 4) for k, v in xgb_metrics.items()})

    # ── 9  Baselines ─────────────────────────────────────────────────────
    bl = train_baselines(X_train, y_train, X_test, y_test)

    # ── 10 Performance table ─────────────────────────────────────────────
    all_res = {"XGBoost (Tuned)": xgb_metrics, **bl}
    df_perf = pd.DataFrame(all_res).T.round(4)
    df_perf.to_csv(os.path.join(OUTPUT_DIR, "performance_comparison.csv"))
    log.info("\n%s", df_perf.to_string())

    # ── 11 Plots ─────────────────────────────────────────────────────────
    plot_roc(y_test, y_prob, os.path.join(OUTPUT_DIR, "roc_curve.png"))
    plot_pr(y_test, y_prob, os.path.join(OUTPUT_DIR, "pr_curve.png"))
    plot_confusion(y_test, y_pred, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    plot_calibration(y_test, y_prob, os.path.join(OUTPUT_DIR, "calibration_curve.png"))

    # ── 12 SHAP ──────────────────────────────────────────────────────────
    shap_vals, df_rank = shap_analysis(model, X_test, y_test, y_prob, OUTPUT_DIR)

    # ── 13 Stratified CV ─────────────────────────────────────────────────
    log.info("Stratified %d-fold CV …", N_FOLDS)
    cv_summary = stratified_cv(X, y, best_params, spw)
    cv_summary.to_csv(os.path.join(OUTPUT_DIR, "cv_summary.csv"))
    log.info("CV:\n%s", cv_summary.to_string())

    # ── 14 Temporal validation ───────────────────────────────────────────
    if time_values is not None:
        log.info("Temporal validation …")
        tv = temporal_validation(X, y, time_values, best_params, spw)
        log.info("Temporal: %s", {k: round(v, 4) for k, v in tv.items()})
        pd.DataFrame([tv]).to_csv(os.path.join(OUTPUT_DIR, "temporal_validation.csv"), index=False)
    else:
        tv = {}

    # ── 15 Ablation study ────────────────────────────────────────────────
    log.info("Ablation study …")
    abl = ablation_study(X_train, y_train, X_test, y_test, best_params, spw)
    abl_df = pd.DataFrame({"Full Model": xgb_metrics, "No Engineered Features": abl}).T.round(4)
    abl_df.to_csv(os.path.join(OUTPUT_DIR, "ablation_study.csv"))
    log.info("Ablation:\n%s", abl_df.to_string())

    # ── 16 Save model ────────────────────────────────────────────────────
    model.save_model(os.path.join(OUTPUT_DIR, "xgboost_model.json"))

    # ── 17 Research summary ──────────────────────────────────────────────
    elapsed = _time.time() - t0
    summary = textwrap.dedent(f"""\
    {'='*80}
    RESEARCH RESULTS SUMMARY
    {'='*80}

    Dataset: Borg cluster traces — {len(X):,} instances, {X.shape[1]} features
    Class imbalance ratio: {spw:.2f}:1 (handled via scale_pos_weight)
    Optimisation: Bayesian (Optuna TPE, {OPTUNA_TRIALS} trials)

    ── Test-Set Performance ──
      ROC-AUC  : {xgb_metrics['ROC-AUC']:.4f}
      PR-AUC   : {xgb_metrics['PR-AUC']:.4f}
      F1       : {xgb_metrics['F1']:.4f}
      Precision: {xgb_metrics['Precision']:.4f}
      Recall   : {xgb_metrics['Recall']:.4f}
      Brier    : {xgb_metrics['Brier']:.4f}

    ── Cross-Validation ({N_FOLDS}-fold stratified) ──
      AUC : {cv_summary.loc['ROC-AUC','mean']:.4f} ± {cv_summary.loc['ROC-AUC','std']:.4f}
      F1  : {cv_summary.loc['F1','mean']:.4f} ± {cv_summary.loc['F1','std']:.4f}

    ── Ablation (engineered features removed) ──
      ΔAUC = {xgb_metrics['ROC-AUC'] - abl['ROC-AUC']:+.4f}
      ΔF1  = {xgb_metrics['F1'] - abl['F1']:+.4f}

    ── Baseline Comparison ──
      Logistic Regression AUC : {bl['LogisticRegression']['ROC-AUC']:.4f}
      Random Forest AUC       : {bl['RandomForest']['ROC-AUC']:.4f}
      MLP AUC                 : {bl['MLP']['ROC-AUC']:.4f}

    ── Top-5 SHAP Features ──
    {df_rank.head(5).to_string(index=False)}

    Best hyperparameters:
    {json.dumps(best_params, indent=4)}

    Total runtime: {elapsed/60:.1f} min
    Artefacts saved to: {OUTPUT_DIR}
    {'='*80}
    """)
    print(summary)
    with open(os.path.join(OUTPUT_DIR, "research_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    log.info("Done.")


if __name__ == "__main__":
    main()
