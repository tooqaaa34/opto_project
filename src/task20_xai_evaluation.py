import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from task18_xai_classifier import FEATURES, MODEL_PATH, ROOT, SEED, SELECTED_DIR, TARGET, shap_features

SCENARIO_DIR = ROOT / "results" / "task_11_evaluation" / "datasets"
ORIGINAL_RESULTS = ROOT / "results" / "task_11_evaluation" / "evaluation" / "task11_evaluation_summary.csv"
XAI_DIR = ROOT / "results" / "task_19_xai_optimization"
OUTPUT_DIR = ROOT / "results" / "task_20_xai_evaluation"


def scores(y_true, predictions):
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "macro_f1": f1_score(y_true, predictions, average="macro", zero_division=0),
    }


def main():
    base_model = joblib.load(MODEL_PATH)
    xai_model = joblib.load(XAI_DIR / "best_xai_classifier.joblib")
    train = pd.read_csv(SELECTED_DIR / "train_selected.csv")
    validation = pd.read_csv(SELECTED_DIR / "validation_selected.csv")
    background = train.sample(n=100, random_state=SEED)
    rows = []

    for name in ["historical", "covariate_shift", "label_shift", "concept_drift"]:
        print(f"Evaluating {name}...")
        data = pd.read_csv(SCENARIO_DIR / f"{name}_test.csv")
        predictions = xai_model.predict(shap_features(data, base_model, background))
        rows.append({"scenario": name, "rows": len(data), **scores(data[TARGET], predictions)})

    # Emerging class: neither model may see LOW during training
    print("Evaluating emerging_class...")
    known_train = train[train[TARGET] != "LOW"]
    known_validation = validation[validation[TARGET] != "LOW"]
    test = pd.read_csv(SCENARIO_DIR / "emerging_class_test.csv")
    emerging_base = joblib.load(
        ROOT / "results" / "task_11_evaluation" / "evaluation" / "emerging_class_model.joblib"
    )
    emerging_background = known_train.sample(n=100, random_state=SEED)
    # The initial emerging-class model has only three output classes (no LOW),
    # while the Task 18 XAI classifier expects the four-class SHAP schema.
    # Keep the original Task 18 feature order and zero-fill the absent LOW columns.
    expected_shap_columns = [
        c for c in pd.read_csv(
            ROOT / "results" / "task_18_xai_classifier" / "train_shap.csv", nrows=0
        ).columns if c != TARGET
    ]

    def explain(data):
        values = shap_features(data, emerging_base, emerging_background)
        return values.reindex(columns=expected_shap_columns, fill_value=0.0).astype(float)

    emerging_xai = clone(xai_model).fit(explain(known_train), known_train[TARGET])

    # Same rejection rule as Task 11: 5th percentile of correct validation confidences
    probabilities = emerging_xai.predict_proba(explain(known_validation))
    correct = emerging_xai.classes_[probabilities.argmax(axis=1)] == known_validation[TARGET].to_numpy()
    threshold = float(np.quantile(probabilities.max(axis=1)[correct], 0.05))

    probabilities = emerging_xai.predict_proba(explain(test))
    predictions = np.where(
        probabilities.max(axis=1) < threshold,
        "UNKNOWN",
        emerging_xai.classes_[probabilities.argmax(axis=1)],
    )
    truth = np.where(test[TARGET] == "LOW", "UNKNOWN", test[TARGET])
    unknown = truth == "UNKNOWN"
    rows.append({
        "scenario": "emerging_class",
        "rows": len(test),
        **scores(truth, predictions),
        "unknown_detection_recall": float(np.mean(predictions[unknown] == "UNKNOWN")),
        "false_rejection_rate": float(np.mean(predictions[~unknown] == "UNKNOWN")),
    })

    results = pd.DataFrame(rows)
    comparison = pd.read_csv(ORIGINAL_RESULTS).drop(columns="rows").merge(
        results.drop(columns="rows"), on="scenario", suffixes=("_original", "_xai")
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "xai_evaluation_summary.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "original_vs_xai.csv", index=False)
    (OUTPUT_DIR / "emerging_threshold.json").write_text(json.dumps({"threshold": threshold}))
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()