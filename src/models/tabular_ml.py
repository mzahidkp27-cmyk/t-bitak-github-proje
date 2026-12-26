from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from src.models.baseline import DistanceBaseline, StaticT0Baseline
from src.models.features import TABULAR_FEATURE_NAMES, extract_tabular_features, warmup_feature_kernels
from src.physics.config import load_config

DATA_DIR = Path("outputs/datasets")
OUT_DIR = Path("outputs/models")


def tune_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 181):
        f1 = f1_score(y_true, (probs >= t).astype(np.uint8), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _metrics(y: np.ndarray, probs: np.ndarray, thresh: float) -> dict:
    preds = (probs >= thresh).astype(np.uint8)
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    tp = int(np.sum((preds == 1) & (y == 1)))
    return {
        "acc": round(100.0 * float(accuracy_score(y, preds)), 2),
        "f1": round(100.0 * float(f1_score(y, preds, zero_division=0)), 2),
        "auc": round(100.0 * float(roc_auc_score(y, probs)), 2),
        "fpr": round(100.0 * fp / max(fp + tn, 1), 2),
        "fnr": round(100.0 * fn / max(fn + tp, 1), 2),
    }


def load_or_extract_features(cfg) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    cache_path = OUT_DIR / "tabular_features.npz"
    splits = ("train", "val", "test_id", "test_extrap")
    if cache_path.exists():
        print(f"Loading cached tabular features from {cache_path}")
        c = np.load(cache_path)
        return {s: (c[f"X_{s}"], c[f"y_{s}"]) for s in splits}

    warmup_feature_kernels(cfg)
    result: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    save_dict = {}
    t0 = time.perf_counter()
    for s in splits:
        d = np.load(DATA_DIR / f"{s}.npz")
        X, _ = extract_tabular_features(d["pos"], d["theta"], d["radii"], d["n_stones"], cfg)
        y = d["exploded"].astype(np.uint8)
        result[s] = (X, y)
        save_dict[f"X_{s}"] = X
        save_dict[f"y_{s}"] = y
    elapsed = time.perf_counter() - t0
    np.savez_compressed(cache_path, **save_dict)
    print(f"Extracted {len(TABULAR_FEATURE_NAMES)} tabular features for 40,000 samples in {elapsed:.2f}s")
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    feats = load_or_extract_features(cfg)

    X_train, y_train = feats["train"]
    X_val, y_val = feats["val"]
    X_id, y_id = feats["test_id"]
    X_ex, y_ex = feats["test_extrap"]

    preds_store: Dict[str, np.ndarray] = {}
    results: Dict[str, dict] = {}
    thresholds: Dict[str, float] = {}

    # 1) Baselines
    dist_idx = TABULAR_FEATURE_NAMES.index("cand_min_dist_norm")
    comb_idx = TABULAR_FEATURE_NAMES.index("max_combined_ratio")

    b_dist = DistanceBaseline(dist_idx).fit(X_val, y_val)
    thresholds["Baseline-Dist"] = float(-b_dist.threshold)
    results["Baseline-Dist"] = {}
    for split, X, y in (("val", X_val, y_val), ("test_id", X_id, y_id), ("test_extrap", X_ex, y_ex)):
        sc = b_dist.predict_score(X)
        preds_store[f"Baseline-Dist_{split}"] = sc.astype(np.float32)
        results["Baseline-Dist"][split] = _metrics(y, sc, -b_dist.threshold)

    b_t0 = StaticT0Baseline(comb_idx)
    thresholds["Baseline-t0"] = 1.0
    results["Baseline-t0"] = {}
    for split, X, y in (("val", X_val, y_val), ("test_id", X_id, y_id), ("test_extrap", X_ex, y_ex)):
        sc = b_t0.predict_score(X)
        preds_store[f"Baseline-t0_{split}"] = sc.astype(np.float32)
        results["Baseline-t0"][split] = _metrics(y, sc, 1.0)

    # 2) Random Forest
    print("\nTraining RandomForestClassifier...")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    rf_train_s = time.perf_counter() - t0
    joblib.dump(rf, OUT_DIR / "random_forest.joblib")

    p_val_rf = rf.predict_proba(X_val)[:, 1]
    t_rf = tune_f1_threshold(y_val, p_val_rf)
    thresholds["RandomForest"] = t_rf
    results["RandomForest"] = {"train_time_s": round(rf_train_s, 2), "threshold": round(t_rf, 3)}
    for split, X, y in (("val", X_val, y_val), ("test_id", X_id, y_id), ("test_extrap", X_ex, y_ex)):
        p = rf.predict_proba(X)[:, 1].astype(np.float32)
        preds_store[f"RandomForest_{split}"] = p
        results["RandomForest"][split] = _metrics(y, p, t_rf)

    # 3) XGBoost
    print("Training XGBClassifier...")
    t0 = time.perf_counter()
    xgb = XGBClassifier(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=42,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_train_s = time.perf_counter() - t0
    joblib.dump(xgb, OUT_DIR / "xgboost.joblib")

    p_val_xgb = xgb.predict_proba(X_val)[:, 1]
    t_xgb = tune_f1_threshold(y_val, p_val_xgb)
    thresholds["XGBoost"] = t_xgb
    results["XGBoost"] = {
        "train_time_s": round(xgb_train_s, 2),
        "best_iter": int(xgb.best_iteration),
        "threshold": round(t_xgb, 3),
    }
    for split, X, y in (("val", X_val, y_val), ("test_id", X_id, y_id), ("test_extrap", X_ex, y_ex)):
        p = xgb.predict_proba(X)[:, 1].astype(np.float32)
        preds_store[f"XGBoost_{split}"] = p
        results["XGBoost"][split] = _metrics(y, p, t_xgb)

    # 4) LightGBM
    print("Training LGBMClassifier...")
    t0 = time.perf_counter()
    lgbm = LGBMClassifier(
        n_estimators=800,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[early_stopping(40, verbose=False)],
    )
    lgbm_train_s = time.perf_counter() - t0
    joblib.dump(lgbm, OUT_DIR / "lightgbm.joblib")

    p_val_lgbm = lgbm.predict_proba(X_val)[:, 1]
    t_lgbm = tune_f1_threshold(y_val, p_val_lgbm)
    thresholds["LightGBM"] = t_lgbm
    results["LightGBM"] = {
        "train_time_s": round(lgbm_train_s, 2),
        "best_iter": int(lgbm.best_iteration_),
        "threshold": round(t_lgbm, 3),
    }
    for split, X, y in (("val", X_val, y_val), ("test_id", X_id, y_id), ("test_extrap", X_ex, y_ex)):
        p = lgbm.predict_proba(X)[:, 1].astype(np.float32)
        preds_store[f"LightGBM_{split}"] = p
        results["LightGBM"][split] = _metrics(y, p, t_lgbm)

    # Feature importances from XGBoost & LightGBM
    imp_idx = np.argsort(xgb.feature_importances_)[::-1][:15]
    top_features = [
        {"feature": TABULAR_FEATURE_NAMES[i], "xgb_importance": round(float(xgb.feature_importances_[i]), 5)}
        for i in imp_idx
    ]

    np.savez_compressed(OUT_DIR / "tabular_preds.npz", **preds_store)
    with open(OUT_DIR / "tabular_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {"metrics": results, "thresholds": thresholds, "top_features_xgb": top_features},
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n=== Tabular & Baseline Results ===")
    header = f"{'Model':15s} | {'ID Acc':>6s} | {'ID F1':>6s} | {'ID AUC':>6s} | {'ID FPR':>6s} | {'EX Acc':>6s} | {'EX F1':>6s} | {'EX AUC':>6s} | {'EX FPR':>6s}"
    print(header)
    print("-" * len(header))
    for name in ("Baseline-Dist", "Baseline-t0", "RandomForest", "XGBoost", "LightGBM"):
        mi = results[name]["test_id"]
        me = results[name]["test_extrap"]
        print(
            f"{name:15s} | {mi['acc']:5.2f}% | {mi['f1']:5.2f}% | {mi['auc']:5.2f}% | {mi['fpr']:5.2f}% | "
            f"{me['acc']:5.2f}% | {me['f1']:5.2f}% | {me['auc']:5.2f}% | {me['fpr']:5.2f}%"
        )

    print("\nTop 10 XGBoost Features:")
    for item in top_features[:10]:
        print(f"  {item['feature']:32s}: {item['xgb_importance']:.4f}")


if __name__ == "__main__":
    main()
