"""Task 20: introduce labelled examples of the emerging LOW class to the XAI model.

The final emerging-class test file is never used for fitting, threshold selection,
or SHAP background construction.  LOW update examples are taken only from the
historical training partition (train_selected.csv).
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from task18_xai_classifier import (
    FEATURES, ROOT, SEED, SELECTED_DIR, TARGET, shap_features,
)

TASK11_DIR = ROOT / "results" / "task_11_evaluation" / "datasets"
TASK11_MODELS = ROOT / "results" / "task_11_evaluation" / "evaluation"
XAI_MODEL_PATH = ROOT / "results" / "task_19_xai_optimization" / "best_xai_classifier.joblib"
OUTPUT_DIR = ROOT / "results" / "task_20_xai_evaluation" / "emerging_class_update"
EMERGING_LABEL = "LOW"
UNKNOWN_LABEL = "UNKNOWN"
UPDATE_FRACTIONS = (0.25, 0.50, 1.00)


def align_shap_columns(values: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    """Align attributions from the 3-class initial model to the 4-class XAI schema.

    The initial classifier has never seen LOW, so SHAP columns for LOW do not
    exist. They are explicitly zero-filled; all known-class attributions retain
    their original feature/class meaning and column order.
    """
    return values.reindex(columns=expected_columns, fill_value=0.0).astype(float)


def metric_row(stage: str, y_true, y_pred, update_n: int) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    row = {
        "stage": stage,
        "labelled_low_update_records": int(update_n),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "low_precision": float(precision[labels.index(EMERGING_LABEL)]) if EMERGING_LABEL in labels else 0.0,
        "low_recall": float(recall[labels.index(EMERGING_LABEL)]) if EMERGING_LABEL in labels else 0.0,
        "low_f1": float(f1[labels.index(EMERGING_LABEL)]) if EMERGING_LABEL in labels else 0.0,
        "low_support": int(support[labels.index(EMERGING_LABEL)]) if EMERGING_LABEL in labels else 0,
    }
    return row


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Initial classifier was trained only on known classes in Task 11.
    initial_base = joblib.load(TASK11_MODELS / "emerging_class_model.joblib")
    optimized_xai = joblib.load(XAI_MODEL_PATH)

    known_train = pd.read_csv(TASK11_DIR / "emerging_class_train.csv")
    known_validation = pd.read_csv(SELECTED_DIR / "validation_selected.csv")
    known_validation = known_validation[known_validation[TARGET] != EMERGING_LABEL].copy()
    test = pd.read_csv(TASK11_DIR / "emerging_class_test.csv")

    # New labelled LOW examples are selected only from the historical training split.
    historical_train = pd.read_csv(SELECTED_DIR / "train_selected.csv")
    low_pool = historical_train[historical_train[TARGET] == EMERGING_LABEL].copy()
    if low_pool.empty:
        raise ValueError("No labelled LOW records found in train_selected.csv")

    # Fixed SHAP background contains known-class historical training records only.
    background = known_train.sample(n=min(100, len(known_train)), random_state=SEED)
    expected_columns = [c for c in pd.read_csv(
        ROOT / "results" / "task_18_xai_classifier" / "train_shap.csv", nrows=0
    ).columns if c != TARGET]

    def explain(data: pd.DataFrame) -> pd.DataFrame:
        raw = shap_features(data, initial_base, background)
        return align_shap_columns(raw, expected_columns)

    print("Generating SHAP attributions for known-class training and validation records...")
    X_known = explain(known_train)
    y_known = known_train[TARGET].reset_index(drop=True)
    X_val = explain(known_validation)
    y_val = known_validation[TARGET].reset_index(drop=True)

    # Calibrate the pre-update unknown threshold on correctly classified known validation records.
    before_model = clone(optimized_xai).fit(X_known, y_known)
    val_prob = before_model.predict_proba(X_val)
    val_classes = np.asarray(before_model.classes_)
    val_pred = val_classes[val_prob.argmax(axis=1)]
    correct_conf = val_prob.max(axis=1)[val_pred == y_val.to_numpy()]
    if len(correct_conf) == 0:
        raise RuntimeError("Cannot calibrate unknown threshold: no correctly classified validation rows")
    threshold = float(np.quantile(correct_conf, 0.05))

    print("Generating SHAP attributions for untouched emerging-class test records...")
    X_test = explain(test)
    y_test = test[TARGET].astype(str).to_numpy()

    before_prob = before_model.predict_proba(X_test)
    before_known_pred = val_classes[before_prob.argmax(axis=1)]
    before_pred = np.where(before_prob.max(axis=1) < threshold, UNKNOWN_LABEL, before_known_pred)
    before_truth = np.where(y_test == EMERGING_LABEL, UNKNOWN_LABEL, y_test)

    rows = [{
        "stage": "before_update_unknown_detection",
        "labelled_low_update_records": 0,
        "accuracy": float(accuracy_score(before_truth, before_pred)),
        "macro_f1": float(f1_score(before_truth, before_pred, average="macro", zero_division=0)),
        "low_precision": np.nan,
        "low_recall": float(np.mean(before_pred[y_test == EMERGING_LABEL] == UNKNOWN_LABEL)) if np.any(y_test == EMERGING_LABEL) else np.nan,
        "low_f1": np.nan,
        "low_support": int(np.sum(y_test == EMERGING_LABEL)),
        "unknown_detection_recall": float(np.mean(before_pred[y_test == EMERGING_LABEL] == UNKNOWN_LABEL)) if np.any(y_test == EMERGING_LABEL) else np.nan,
        "known_false_rejection_rate": float(np.mean(before_pred[y_test != EMERGING_LABEL] == UNKNOWN_LABEL)) if np.any(y_test != EMERGING_LABEL) else np.nan,
    }]

    # Cache SHAP values for the labelled update pool once; vary only the amount added.
    print(f"Generating SHAP attributions for {len(low_pool)} labelled LOW update candidates...")
    X_low_pool = explain(low_pool)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(low_pool))

    for fraction in UPDATE_FRACTIONS:
        n_update = max(1, int(round(len(low_pool) * fraction)))
        chosen = order[:n_update]
        X_update = X_low_pool.iloc[chosen].reset_index(drop=True)
        y_update = low_pool.iloc[chosen][TARGET].reset_index(drop=True)

        X_augmented = pd.concat([X_known.reset_index(drop=True), X_update], ignore_index=True)
        y_augmented = pd.concat([y_known, y_update], ignore_index=True)
        updated_model = clone(optimized_xai).fit(X_augmented, y_augmented)
        updated_pred = updated_model.predict(X_test)

        row = metric_row(f"after_update_{int(fraction * 100)}pct", y_test, updated_pred, n_update)
        row["unknown_detection_recall"] = np.nan
        row["known_false_rejection_rate"] = np.nan
        rows.append(row)

        if fraction == 1.0:
            joblib.dump(updated_model, OUTPUT_DIR / "updated_xai_classifier.joblib")

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "emerging_class_update_results.csv", index=False)
    results.to_csv(ROOT / "results" / "task_20_xai_evaluation" / "emerging_class_update_comparison.csv", index=False)
    (OUTPUT_DIR / "experiment_configuration.json").write_text(json.dumps({
        "emerging_class": EMERGING_LABEL,
        "unknown_label_before_update": UNKNOWN_LABEL,
        "update_source": "results/feature_selection/selected_dataset/train_selected.csv (LOW rows only)",
        "test_source": "results/task_11_evaluation/datasets/emerging_class_test.csv",
        "test_used_for_training_or_threshold": False,
        "update_fractions": list(UPDATE_FRACTIONS),
        "update_pool_size": int(len(low_pool)),
        "unknown_threshold": threshold,
        "shap_alignment": "Initial 3-class model has no LOW attribution output; missing LOW SHAP columns are zero-filled to preserve the Task 18 32-column schema.",
        "seed": SEED,
    }, indent=2))
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
