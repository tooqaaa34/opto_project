import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from adaptation import ADAPT_SIZES, DRIFT_FILE, EVAL_SIZE
from task18_xai_classifier import FEATURES, MODEL_PATH, ROOT, SEED, SELECTED_DIR, TARGET, shap_features

XAI_MODEL_PATH = ROOT / "results" / "task_19_xai_optimization" / "best_xai_classifier.joblib"
OUTPUT_DIR = ROOT / "results" / "adaptation"


def main():
    base_model = joblib.load(MODEL_PATH)
    old_xai = joblib.load(XAI_MODEL_PATH)
    train = pd.read_csv(SELECTED_DIR / "train_selected.csv")[FEATURES + [TARGET]]
    drift = pd.read_csv(DRIFT_FILE)[FEATURES + [TARGET]]
    background = train.sample(n=100, random_state=SEED)

    # Same split as adaptation.py, so the results can be compared directly
    pool, evaluation = train_test_split(
        drift, test_size=EVAL_SIZE, random_state=SEED, stratify=drift[TARGET]
    )

    print("Computing SHAP values...")
    everything = pd.concat([train, pool, evaluation], ignore_index=True)
    attributions = shap_features(everything, base_model, background)
    train_x = attributions.iloc[:len(train)]
    pool_x = attributions.iloc[len(train):len(train) + len(pool)].set_axis(pool.index)
    eval_x = attributions.iloc[len(train) + len(pool):]

    def score(model):
        predictions = model.predict(eval_x)
        return {
            "accuracy": accuracy_score(evaluation[TARGET], predictions),
            "macro_f1": f1_score(evaluation[TARGET], predictions, average="macro"),
        }

    rows = [{"method": "No adaptation", "new_records": 0, **score(old_xai)}]

    for size in ADAPT_SIZES:
        new_data = pool.sample(n=int(round(len(drift) * size)), random_state=SEED)
        new_x = pool_x.loc[new_data.index]

        # Drop old records whose feature combination appears in the new data
        outdated = pd.MultiIndex.from_frame(train[FEATURES]).isin(
            pd.MultiIndex.from_frame(new_data[FEATURES])
        )

        for name, keep in [("XAI retrain (append)", slice(None)), ("XAI retrain (replace outdated)", ~outdated)]:
            X = pd.concat([train_x.iloc[keep], new_x], ignore_index=True)
            y = pd.concat([train[TARGET].iloc[keep], new_data[TARGET]], ignore_index=True)
            rows.append({"method": name, "new_records": len(new_data), **score(clone(old_xai).fit(X, y))})

    results = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "xai_concept_drift_adaptation.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
