"""Task 18: train a classifier on SHAP attribution values with the original labels."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
SELECTED_DIR = ROOT / "results" / "feature_selection" / "selected_dataset"
MODEL_PATH = ROOT / "results" / "hyperparameter_optimization" / "best_optimized_mlp.joblib"
OUTPUT_DIR = ROOT / "results" / "task_18_xai_classifier"

FEATURES = [
    "attack_vector", "attack_complexity", "privileges_required", "user_interaction",
    "scope", "confidentiality_impact", "integrity_impact", "availability_impact",
]
TARGET = "base_severity"
MISSING = "MISSING"
SEED = 42


def shap_features(data, model, background):
    """SHAP values of every feature for every class (8 features x 4 classes)."""
    values = data[FEATURES].fillna(MISSING).astype(str)
    both = pd.concat([background[FEATURES].fillna(MISSING).astype(str), values])
    categories = [sorted(both[f].unique()) for f in FEATURES]

    def encode(df):
        return np.column_stack(
            [pd.Categorical(df[f], categories=c).codes for f, c in zip(FEATURES, categories)]
        ).astype(float)

    def predict_proba(codes):
        decoded = pd.DataFrame(
            {f: np.array(c, dtype=object)[codes[:, i].astype(int)]
             for i, (f, c) in enumerate(zip(FEATURES, categories))}
        )
        return model.predict_proba(decoded.replace(MISSING, np.nan))

    # Records with the same feature values are explained once
    unique, inverse = np.unique(encode(values), axis=0, return_inverse=True)
    masker = shap.maskers.Independent(encode(background[FEATURES].fillna(MISSING).astype(str)))
    explainer = shap.Explainer(predict_proba, masker, algorithm="permutation", seed=SEED)
    shap_values = explainer(unique, max_evals=85, batch_size=256).values

    columns = [f"SHAP_{f}_{c}" for f in FEATURES for c in model.classes_]
    flat = shap_values.reshape(len(unique), -1)[inverse.ravel()]
    return pd.DataFrame(flat, columns=columns)


def main():
    model = joblib.load(MODEL_PATH)
    train = pd.read_csv(SELECTED_DIR / "train_selected.csv")
    validation = pd.read_csv(SELECTED_DIR / "validation_selected.csv")
    background = train.sample(n=100, random_state=SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {}
    for name, data in [("train", train), ("validation", validation)]:
        print(f"Computing SHAP values for {name} data...")
        datasets[name] = shap_features(data, model, background)
        output = datasets[name].assign(**{TARGET: data[TARGET].values})
        output.to_csv(OUTPUT_DIR / f"{name}_shap.csv", index=False)

    classifier = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, early_stopping=True, random_state=SEED)
    classifier.fit(datasets["train"], train[TARGET])
    predictions = classifier.predict(datasets["validation"])

    results = pd.DataFrame([{
        "model": "XAI classifier (before optimization)",
        "validation_accuracy": accuracy_score(validation[TARGET], predictions),
        "validation_macro_f1": f1_score(validation[TARGET], predictions, average="macro"),
    }])
    results.to_csv(OUTPUT_DIR / "xai_classifier_summary.csv", index=False)
    joblib.dump(classifier, OUTPUT_DIR / "xai_classifier.joblib")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
