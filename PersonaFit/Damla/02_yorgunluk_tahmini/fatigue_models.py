"""PersonaFit shared features and estimators, PMData scale v2.

Raw fatigue: 1 most tired, 5 most fresh. High fatigue: <=2.
Personal history assumes earlier daily reports are available at prediction time;
this is not a questionnaire-free or prospective timestamp validation.
Running this module only enriches the development dataset; it does not fit models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
    HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesClassifier,
    GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, r2_score, balanced_accuracy_score, matthews_corrcoef,
    roc_auc_score, average_precision_score, confusion_matrix, precision_score, recall_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

HIGH_FATIGUE_THRESHOLD = 2.0
LOW_FATIGUE_THRESHOLD = 4.0
# Fixed descriptive regression cutoff, distinct from the actual label rule.
REGRESSION_ALERT_THRESHOLD = 2.5
SEED = 42
SEALED_TEST = {"p05", "p12"}
DEV = {f"p{i:02d}" for i in range(1, 17)} - SEALED_TEST
ROOT = Path(__file__).resolve().parents[1]
# Preserve historical 13-feature group A membership; calendar feature is additional.
PERSONAL_COLUMNS = ["p_n", "p_mean", "p_median", "p_mean14", "p_std", "p_high_rate", "p_low_rate"]
FATIGUE_HISTORY_COLUMNS = ["history_wellness_fatigue_lag1", "history_wellness_fatigue_last7",
    "history_wellness_fatigue_mean7", "history_wellness_fatigue_mean28"]
ADDITIONAL_PERSONAL_COLUMNS = ["p_mean14_calendar", "dow", "fat_trend", "fat_vs_pers"]
_DEVIATION_BASES = ["sleep_score_overall_score", "sleep_minutesAsleep", "sleep_efficiency",
    "cardio_resting_heart_rate", "srpe_load", "wellness_mood", "wellness_stress",
    "wellness_soreness", "wellness_readiness", "wellness_sleep_quality",
    "cardio_heart_rate_mean", "movement_steps_total", "activity_very_active_minutes"]
_EXTRA_DEVIATION = ["history_srpe_acute_chronic_ratio", "history_srpe_load_sum7",
    "morning_sleep_score_overall_score_delta28", "morning_sleep_minutesAsleep_delta28",
    "morning_sleep_efficiency_delta28"]


def high_fatigue_labels(values) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all() or np.any((a < 1) | (a > 5)):
        raise ValueError("Expected finite raw fatigue scores in [1,5]")
    return (a <= HIGH_FATIGUE_THRESHOLD).astype(int)


def add_personal_features(data: pd.DataFrame) -> pd.DataFrame:
    """Use only preceding observed dates of the same participant.

    p_mean14 is the last 14 *reports*, preserving the old feature definition.
    p_mean14_calendar uses the previous 14 calendar days, at least 3 reports.
    p_std uses at least 5 prior reports (sample std). Missing history stays NaN.
    """
    required = {"participant", "date", "fatigue", *FATIGUE_HISTORY_COLUMNS}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    if frame[["participant", "date"]].isna().any().any() or frame.duplicated(["participant", "date"]).any():
        raise ValueError("Missing or duplicate participant-day")
    high_fatigue_labels(frame["fatigue"])
    frame["fatigue"] = frame["fatigue"].astype(float)
    frame = frame.sort_values(["participant", "date"]).copy()
    grouped = frame.groupby("participant")["fatigue"]
    frame["p_n"] = grouped.cumcount().astype(float)
    frame["p_mean"] = grouped.transform(lambda s: s.shift().expanding().mean())
    frame["p_median"] = grouped.transform(lambda s: s.shift().expanding().median())
    frame["p_mean14"] = grouped.transform(lambda s: s.shift().rolling(14, min_periods=3).mean())
    frame["p_std"] = grouped.transform(lambda s: s.shift().expanding(min_periods=5).std())
    frame["p_high_rate"] = grouped.transform(lambda s: (s <= HIGH_FATIGUE_THRESHOLD).astype(float).shift().expanding().mean())
    frame["p_low_rate"] = grouped.transform(lambda s: (s >= LOW_FATIGUE_THRESHOLD).astype(float).shift().expanding().mean())
    calendar_values = np.full(len(frame), np.nan)
    for positions in frame.groupby("participant", sort=False).indices.values():
        block = frame.iloc[positions]
        series = pd.Series(block["fatigue"].to_numpy(), index=block["date"])
        calendar_values[positions] = series.rolling("14D", closed="left", min_periods=3).mean().to_numpy()
    frame["p_mean14_calendar"] = calendar_values
    frame["dow"] = frame["date"].dt.day_of_week.astype(float)
    frame["fat_trend"] = frame["history_wellness_fatigue_mean7"] - frame["history_wellness_fatigue_mean28"]
    frame["fat_vs_pers"] = frame["history_wellness_fatigue_last7"] - frame["p_mean"]
    for base in _DEVIATION_BASES:
        lag, m7, m28 = (f"history_{base}_{k}" for k in ("lag1", "mean7", "mean28"))
        if lag in frame and m28 in frame:
            frame[f"dv_{base}"] = frame[lag] - frame[m28]
        if m7 in frame and m28 in frame:
            frame[f"dw_{base}"] = frame[m7] - frame[m28]
    return frame


def deviation_columns(data: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys([c for c in data if c.startswith(("dv_", "dw_"))] +
                              [c for c in _EXTRA_DEVIATION if c in data]))


def model_feature_columns(data: pd.DataFrame) -> list[str]:
    base = [c for c in data if c.startswith(("history_", "morning_"))]
    extra = PERSONAL_COLUMNS + ADDITIONAL_PERSONAL_COLUMNS + [c for c in data if c.startswith(("dv_", "dw_"))]
    return list(dict.fromkeys(base + [c for c in extra if c in data]))


def shrunk_personal_median(frame: pd.DataFrame, global_median: float, k: float = 5.) -> np.ndarray:
    if k <= 0:
        raise ValueError("k must be positive")
    n = frame["p_n"].to_numpy(dtype=float)
    personal = frame["p_median"].fillna(global_median).to_numpy(dtype=float)
    weight = n / (n + k)
    return weight * personal + (1. - weight) * global_median


def baseline_predictions(frame: pd.DataFrame, global_median: float) -> dict[str, np.ndarray]:
    previous = frame["history_wellness_fatigue_last7"].to_numpy(dtype=float)
    return {"baseline_train_median": np.full(len(frame), global_median),
            "baseline_previous_fatigue": np.where(np.isfinite(previous), previous, global_median),
            "baseline_personal_median": shrunk_personal_median(frame, global_median)}


def classification_baseline_scores(frame: pd.DataFrame, train_positive_rate: float, k: float = 5.) -> dict[str, np.ndarray]:
    """Scores from past reports; global rate must come from training fold only."""
    if not 0 <= train_positive_rate <= 1 or k <= 0:
        raise ValueError("Invalid prior or shrinkage")
    n = frame["p_n"].to_numpy(dtype=float)
    rate = frame["p_high_rate"].fillna(train_positive_rate).to_numpy(dtype=float)
    previous = frame["history_wellness_fatigue_last7"].to_numpy(dtype=float)
    return {"baseline_train_prevalence": np.full(len(frame), train_positive_rate),
            "baseline_previous_high": np.where(np.isfinite(previous), (previous <= HIGH_FATIGUE_THRESHOLD).astype(float), train_positive_rate),
            "baseline_personal_high_rate": (n * rate + k * train_positive_rate) / (n + k)}


def _select(columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer([("cols", "passthrough", columns)], remainder="drop")


def _imputer(indicator: bool = True) -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=indicator, keep_empty_features=True)


def _candidate_models(columns: list[str] | None = None) -> dict[str, Any]:
    """Historical regression registry, retained for existing experiment imports.
    All fit-dependent preprocessing lives inside the pipeline.
    """
    candidates = {f"ridge_alpha_{a}": make_pipeline(_imputer(), StandardScaler(), Ridge(alpha=float(a))) for a in (1,10,50)}
    candidates.update({
        "random_forest": make_pipeline(_imputer(), RandomForestRegressor(n_estimators=300,min_samples_leaf=8,max_features=.8,random_state=SEED,n_jobs=-1)),
        "extra_trees": make_pipeline(_imputer(), ExtraTreesRegressor(n_estimators=300,min_samples_leaf=8,max_features=.8,random_state=SEED,n_jobs=-1)),
        "gradient_boosting": make_pipeline(_imputer(), GradientBoostingRegressor(n_estimators=100,learning_rate=.03,max_depth=2,loss="huber",random_state=SEED)),
        "hist_gradient_boosting": make_pipeline(_imputer(), HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,random_state=SEED)),
    })
    if columns is not None:
        base = [c for c in columns if c.startswith(("history_", "morning_"))]
        candidates = {name: Pipeline([("select", _select(base))] + list(model.steps)) for name,model in candidates.items()}
        fat_dev = list(dict.fromkeys(c for c in PERSONAL_COLUMNS + FATIGUE_HISTORY_COLUMNS + ADDITIONAL_PERSONAL_COLUMNS + [c for c in columns if c.startswith(("dv_", "dw_"))] + _EXTRA_DEVIATION if c in columns))
        core_pers = [c for c in PERSONAL_COLUMNS + FATIGUE_HISTORY_COLUMNS if c in columns]
        group_a = PERSONAL_COLUMNS + FATIGUE_HISTORY_COLUMNS + ["fat_trend", "fat_vs_pers"]
        if not all(c in columns for c in group_a):
            raise ValueError(f"Missing group-A features: {sorted(set(group_a)-set(columns))}")
        def gbm(cols):
            return make_pipeline(_select(cols), _imputer(False), GradientBoostingRegressor(loss="absolute_error",n_estimators=150,learning_rate=.05,max_depth=2,subsample=.7,min_samples_leaf=30,random_state=0))
        candidates.update({"ridge_personal": make_pipeline(_select(fat_dev),_imputer(False),StandardScaler(),Ridge(alpha=1000.)),
                           "gbm_abs_personal": gbm(core_pers),
                           "ridge_personal_A": make_pipeline(_select(group_a),_imputer(False),StandardScaler(),Ridge(alpha=1000.)),
                           "gbm_abs_personal_A": gbm(group_a)})
    return candidates


def regression_candidates() -> dict[str, Any]:
    """New fixed-configuration candidates; pass exactly the feature set being tested."""
    models = _candidate_models()
    models.update({"dummy_median":make_pipeline(_imputer(), DummyRegressor(strategy="median")),
                   "decision_tree":make_pipeline(_imputer(),DecisionTreeRegressor(max_depth=4,min_samples_leaf=10,random_state=SEED)),
                   "knn":make_pipeline(_imputer(),StandardScaler(),KNeighborsRegressor(n_neighbors=15)),
                   "svr":make_pipeline(_imputer(),StandardScaler(),SVR(C=1.0))})
    return models


def classification_candidates() -> dict[str, Any]:
    """Unfitted candidate pipelines; SVC exposes decision scores, not probabilities."""
    return {
        "dummy_majority":make_pipeline(_imputer(),DummyClassifier(strategy="most_frequent")),
        "logistic":make_pipeline(_imputer(),StandardScaler(),LogisticRegression(C=1.,max_iter=3000,random_state=SEED)),
        "logistic_balanced":make_pipeline(_imputer(),StandardScaler(),LogisticRegression(C=1.,class_weight="balanced",max_iter=3000,random_state=SEED)),
        "decision_tree":make_pipeline(_imputer(),DecisionTreeClassifier(max_depth=4,min_samples_leaf=10,random_state=SEED)),
        "random_forest":make_pipeline(_imputer(),RandomForestClassifier(n_estimators=300,min_samples_leaf=8,random_state=SEED,n_jobs=-1)),
        "extra_trees":make_pipeline(_imputer(),ExtraTreesClassifier(n_estimators=300,min_samples_leaf=8,random_state=SEED,n_jobs=-1)),
        "gradient_boosting":make_pipeline(_imputer(),GradientBoostingClassifier(n_estimators=100,learning_rate=.03,max_depth=2,random_state=SEED)),
        "hist_gradient_boosting":make_pipeline(_imputer(),HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,random_state=SEED)),
        "knn":make_pipeline(_imputer(),StandardScaler(),KNeighborsClassifier(n_neighbors=15)),
        "svc":make_pipeline(_imputer(),StandardScaler(),SVC(C=1.,probability=False,random_state=SEED)),
    }


def classification_metrics(y_true, y_pred, scores=None) -> dict[str, Any]:
    """Inputs are binary 0/1 labels, optional continuous positive-class scores."""
    y, pred = np.asarray(y_true), np.asarray(y_pred)
    if not len(y) or y.shape != pred.shape or not np.isin(y,[0,1]).all() or not np.isin(pred,[0,1]).all():
        raise ValueError("Expected aligned nonempty binary labels")
    tn, fp, fn, tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    both = len(np.unique(y)) == 2
    result = {"accuracy":float(accuracy_score(y,pred)),
              "balanced_accuracy":float(balanced_accuracy_score(y,pred)) if both else None,
              "precision":float(precision_score(y,pred,zero_division=0)),
              "recall":float(recall_score(y,pred,zero_division=0)) if tp+fn else None,
              "f1":float(f1_score(y,pred,zero_division=0)) if tp+fn else None,
              "mcc":float(matthews_corrcoef(y,pred)) if both else None,
              "roc_auc":None,"average_precision":None,
              "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"high_fatigue_support":int(tp+fn)}
    if scores is not None:
        s = np.asarray(scores,dtype=float)
        if s.shape != y.shape or not np.isfinite(s).all():
            raise ValueError("Invalid classification scores")
        if both:
            result["roc_auc"] = float(roc_auc_score(y,s))
            result["average_precision"] = float(average_precision_score(y,s))
    return result


def _continuous_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(y_true,dtype=float)
    high_true = high_fatigue_labels(truth).astype(bool)
    bounded = np.clip(np.asarray(predictions,dtype=float),1,5)
    if truth.shape != bounded.shape or not np.isfinite(bounded).all():
        raise ValueError("Invalid regression predictions")
    rounded, rounded_truth = np.rint(bounded).astype(int), np.rint(truth).astype(int)
    recalls = [np.mean(rounded[rounded_truth==v]==v) for v in np.unique(rounded_truth)]
    high_pred = bounded <= REGRESSION_ALERT_THRESHOLD
    return {"mae":float(mean_absolute_error(truth,bounded)),
            "rmse":float(np.sqrt(mean_squared_error(truth,bounded))),
            "r2":float(r2_score(truth,bounded)) if len(truth)>1 and np.var(truth)>0 else None,
            "rounded_accuracy":float(accuracy_score(rounded_truth,rounded)),
            "rounded_balanced_accuracy":float(np.mean(recalls)),
            "rounded_macro_f1":float(f1_score(rounded_truth,rounded,labels=[1,2,3,4,5],average="macro",zero_division=0)),
            "high_fatigue_recall":float(np.mean(high_pred[high_true])) if high_true.any() else None,
            "high_fatigue_precision":float(np.mean(high_true[high_pred])) if high_pred.any() else None,
            "high_fatigue_support":int(high_true.sum())}


def validate_development_split(split: dict) -> None:
    if set(split["test"]) != SEALED_TEST or set(split["development"]) != DEV:
        raise ValueError("Unexpected participant split")
    if split.get("high_fatigue_threshold") != HIGH_FATIGUE_THRESHOLD:
        raise ValueError("Unexpected fatigue threshold")
    if len(split["folds"]) != 7:
        raise ValueError("Expected seven folds")
    seen = []
    for i, fold in enumerate(split["folds"],1):
        tr, va = set(fold["train"]), set(fold["validation"])
        if fold["fold"] != i or len(tr)!=12 or len(va)!=2 or tr&va or tr|va!=DEV:
            raise ValueError("Invalid grouped fold")
        seen.extend(va)
    if sorted(seen)!=sorted(DEV):
        raise ValueError("Invalid validation coverage")


def enrich_development(features_path: Path, split_path: Path, output: Path, audit_path: Path) -> dict:
    split_bytes = split_path.read_bytes()
    validate_development_split(json.loads(split_bytes))
    raw = pd.read_csv(features_path, parse_dates=["date"])
    if set(raw["participant"]) != DEV:
        raise ValueError("Only the 14 development participants are allowed")
    if any(p.resolve()==features_path.resolve() or p.resolve()==split_path.resolve() for p in (output,audit_path)) or output.resolve()==audit_path.resolve():
        raise ValueError("Output paths must be separate from inputs and each other")
    base = model_feature_columns(raw)
    enriched = add_personal_features(raw)
    cols = model_feature_columns(enriched)
    added = [c for c in cols if c not in base]
    if len(enriched)!=len(raw):
        raise ValueError("Enrichment changed row count")
    if np.isinf(enriched[cols].to_numpy(dtype=float)).any():
        raise ValueError("Infinite candidate feature values")
    report = {"participants":len(DEV),"rows":len(enriched),"high_fatigue_threshold":HIGH_FATIGUE_THRESHOLD,
              "high_fatigue_days":int(high_fatigue_labels(enriched["fatigue"]).sum()),
              "base_features":len(base),"added_features":len(added),"total_candidate_features":len(cols),
              "added_feature_names":added,"added_feature_missing_fraction":{c:float(enriched[c].isna().mean()) for c in added},
              "split_sha256":hashlib.sha256(split_bytes).hexdigest(),
              "features_sha256":hashlib.sha256(features_path.read_bytes()).hexdigest(),
              "sealed_test_included":[],"models_trained":False,
              "history_policy":"Earlier daily labels within participant; p_mean14 last 14 reports, p_mean14_calendar preceding 14 calendar days, both min 3. Prior report availability assumed.",
              "regression_alert_threshold":REGRESSION_ALERT_THRESHOLD,
              "feature_note":"Candidate inventory only; no feature selection or imputation performed."}
    output.parent.mkdir(parents=True,exist_ok=True)
    audit_path.parent.mkdir(parents=True,exist_ok=True)
    enriched.to_csv(output,index=False)
    audit_path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return report


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features",type=Path,default=ROOT/"outputs"/"fatigue_daily.csv")
    p.add_argument("--split",type=Path,default=ROOT/"outputs"/"split.json")
    p.add_argument("--out",type=Path,default=ROOT/"outputs"/"fatigue_enriched.csv")
    p.add_argument("--audit",type=Path,default=ROOT/"outputs"/"feature_enrichment.json")
    a=p.parse_args()
    r=enrich_development(a.features,a.split,a.out,a.audit)
    print(f"Katılımcı: {r['participants']} | Etiketli gün: {r['rows']} | Yüksek yorgunluk: {r['high_fatigue_days']}")
    print(f"Temel özellik: {r['base_features']} | Ek özellik: {r['added_features']} | Toplam aday: {r['total_candidate_features']}")
    print(f"Kapalı test: {sorted(SEALED_TEST)} | dahil edilmedi. Model eğitilmedi.")
    print(f"Çıktılar: {a.out} {a.audit}")

if __name__=="__main__":
    main()
