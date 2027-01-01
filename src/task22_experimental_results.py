"""
Part 6 - Task 22
Experimental Results and Model Comparison
"""

import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from missing_values_comparison import (
    build_unknown_preprocessor,
)

from task18_xai_classifier import (
    ROOT,
    FEATURES,
    TARGET,
    SEED,
    SELECTED_DIR,
    shap_features,
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

RESULTS = ROOT / "results"

SCENARIO_DIR = (
    RESULTS / "task_11_evaluation" / "datasets"
)

TASK11_DIR = (
    RESULTS / "task_11_evaluation" / "evaluation"
)

TASK18_DIR = RESULTS / "task_18_xai_classifier"
TASK19_DIR = RESULTS / "task_19_xai_optimization"
TASK20_DIR = RESULTS / "task_20_xai_evaluation"

OUTPUT_DIR = RESULTS / "task_22_experimental_results"

BASELINE_PATH = (
    RESULTS
    / "missing_values_comparison"
    / "best_model.joblib"
)

OPTIMIZED_PATH = (
    RESULTS
    / "hyperparameter_optimization"
    / "best_optimized_mlp.joblib"
)

XAI_RETRAINED_PATH = (
    TASK18_DIR / "xai_classifier.joblib"
)

XAI_OPTIMIZED_PATH = (
    TASK19_DIR / "best_xai_classifier.joblib"
)

EMERGING_MODEL_PATH = (
    TASK11_DIR / "emerging_class_model.joblib"
)

MODEL_PATHS = {
    "Baseline": BASELINE_PATH,
    "Optimized": OPTIMIZED_PATH,
    "XAI Retrained": XAI_RETRAINED_PATH,
    "XAI Optimized": XAI_OPTIMIZED_PATH,
}

SCENARIOS = {
    "historical": "historical_test.csv",
    "covariate_shift": "covariate_shift_test.csv",
    "label_shift": "label_shift_test.csv",
    "concept_drift": "concept_drift_test.csv",
    "emerging_class": "emerging_class_test.csv",
}

EMERGING_LABEL = "LOW"
UNKNOWN_LABEL = "UNKNOWN"

CLASSES = [
    "LOW",
    "MEDIUM",
    "HIGH",
    "CRITICAL",
]


# ============================================================
# 2. DATA VALIDATION
# ============================================================

def read_dataset(path):

    if not path.exists():
        raise FileNotFoundError(path)

    data = pd.read_csv(path)

    required = FEATURES + [TARGET]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"{path.name}: missing columns {missing}"
        )

    if data[TARGET].isna().any():
        raise ValueError(
            f"{path.name}: missing target labels."
        )

    if not set(data[TARGET]).issubset(CLASSES):
        raise ValueError(
            f"{path.name}: unexpected target labels."
        )

    return data


# ============================================================
# 3. EXTRACT ACTUAL MODEL HYPERPARAMETERS
# ============================================================

def get_hyperparameters(model):

    if isinstance(model, Pipeline):
        classifier = model.steps[-1][1]
    else:
        classifier = model

    params = classifier.get_params(deep=False)

    selected_keys = [
        "hidden_layer_sizes",
        "activation",
        "solver",
        "learning_rate_init",
        "alpha",
        "batch_size",
        "max_iter",
        "early_stopping",
        "validation_fraction",
        "n_iter_no_change",
        "random_state",
    ]

    return {
        key: params[key]
        for key in selected_keys
        if key in params
    }


# ============================================================
# 4. SHAP FEATURE GENERATION
# ============================================================

def generate_shap(
    data,
    base_model,
    background,
    expected_columns,
    emerging=False,
):

    values = shap_features(
        data,
        base_model,
        background,
    )

    missing = (
        set(expected_columns) - set(values.columns)
    )

    extra = (
        set(values.columns) - set(expected_columns)
    )

    if extra:
        raise ValueError(
            f"Unexpected SHAP columns: {extra}"
        )

    if emerging:

        # The emerging-class model has never seen LOW.
        # Align its SHAP output with the Task 18 schema.

        allowed_missing = {
            f"SHAP_{feature}_{EMERGING_LABEL}"
            for feature in FEATURES
        }

        if missing != allowed_missing:
            raise ValueError(
                f"Unexpected missing SHAP columns: "
                f"{missing}"
            )

        values = values.reindex(
            columns=expected_columns,
            fill_value=0.0,
        )

    else:

        if missing:
            raise ValueError(
                f"Missing SHAP columns: {missing}"
            )

        values = values[expected_columns]

    values = values.astype(float)

    if len(values) != len(data):
        raise ValueError(
            "SHAP row count does not match input."
        )

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(
            "SHAP contains invalid numeric values."
        )

    return values


# ============================================================
# 5. EVALUATION METRICS
# ============================================================

def evaluate(
    scenario,
    model_name,
    y_true,
    y_pred,
    original_labels,
    summary_rows,
    class_rows,
    prediction_rows,
    threshold=None,
):

    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    original_labels = np.asarray(
        original_labels
    ).astype(str)

    if not (
        len(y_true)
        == len(y_pred)
        == len(original_labels)
    ):
        raise ValueError(
            "Prediction and target lengths do not match."
        )

    labels = sorted(
        set(y_true) | set(y_pred)
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
    )

    precision_by_class = dict(
        zip(labels, precision)
    )

    recall_by_class = dict(
        zip(labels, recall)
    )

    f1_by_class = dict(
        zip(labels, f1)
    )

    support_by_class = dict(
        zip(labels, support)
    )

    is_emerging = (
        scenario == "emerging_class"
    )

    rare_label = (
        UNKNOWN_LABEL
        if is_emerging
        else EMERGING_LABEL
    )

    unknown_detection_recall = np.nan
    false_rejection_rate = np.nan

    if is_emerging:

        unknown_mask = (
            original_labels == EMERGING_LABEL
        )

        known_mask = ~unknown_mask

        if unknown_mask.any():
            unknown_detection_recall = float(
                np.mean(
                    y_pred[unknown_mask]
                    == UNKNOWN_LABEL
                )
            )

        if known_mask.any():
            false_rejection_rate = float(
                np.mean(
                    y_pred[known_mask]
                    == UNKNOWN_LABEL
                )
            )

    row = {
        "scenario": scenario,
        "model": model_name,
        "rows": len(y_true),

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "macro_precision": float(
            np.mean(precision)
        ),

        "macro_recall": float(
            np.mean(recall)
        ),

        "macro_f1": float(
            np.mean(f1)
        ),

        "recall_LOW": recall_by_class.get(
            "LOW", np.nan
        ),

        "recall_MEDIUM": recall_by_class.get(
            "MEDIUM", np.nan
        ),

        "recall_HIGH": recall_by_class.get(
            "HIGH", np.nan
        ),

        "recall_CRITICAL": recall_by_class.get(
            "CRITICAL", np.nan
        ),

        "rare_emerging_class_recall":
            recall_by_class.get(
                rare_label, np.nan
            ),

        "unknown_detection_recall":
            unknown_detection_recall,

        "false_rejection_rate":
            false_rejection_rate,

        "unknown_threshold": threshold,
    }

    summary_rows.append(row)

    for label in labels:

        class_rows.append({
            "scenario": scenario,
            "model": model_name,
            "class": label,

            "precision":
                precision_by_class[label],

            "recall":
                recall_by_class[label],

            "f1_score":
                f1_by_class[label],

            "support": int(
                support_by_class[label]
            ),
        })

    prediction_rows.append(
        pd.DataFrame({
            "scenario": scenario,
            "model": model_name,
            "record_index": np.arange(len(y_true)),
            "original_label": original_labels,
            "evaluation_label": y_true,
            "predicted_label": y_pred,
        })
    )

    print(
        f"{scenario:18s} | "
        f"{model_name:15s} | "
        f"Accuracy: {row['accuracy']:.6f} | "
        f"Macro-F1: {row['macro_f1']:.6f}"
    )


# ============================================================
# 6. UNKNOWN-CLASS DETECTION
# ============================================================

def predict_with_rejection(
    model,
    X_validation,
    y_validation,
    X_test,
    label_encoder=None,
):

    classes = np.asarray(model.classes_)

    if label_encoder is not None:
        classes = label_encoder.inverse_transform(
            classes.astype(int)
        )

    if EMERGING_LABEL in classes:
        raise ValueError(
            "Emerging LOW class exists in initial model."
        )

    validation_probabilities = (
        model.predict_proba(X_validation)
    )

    validation_predictions = classes[
        validation_probabilities.argmax(axis=1)
    ]

    validation_confidence = (
        validation_probabilities.max(axis=1)
    )

    correct_mask = (
        validation_predictions
        == np.asarray(y_validation)
    )

    correct_confidence = (
        validation_confidence[correct_mask]
    )

    if len(correct_confidence) == 0:
        raise ValueError(
            "Cannot calculate an unknown threshold."
        )

    # Same rejection rule used in Tasks 11 and 20.
    threshold = float(
        np.quantile(
            correct_confidence,
            0.05,
        )
    )

    test_probabilities = (
        model.predict_proba(X_test)
    )

    test_confidence = (
        test_probabilities.max(axis=1)
    )

    test_predictions = classes[
        test_probabilities.argmax(axis=1)
    ]

    predictions = np.where(
        test_confidence < threshold,
        UNKNOWN_LABEL,
        test_predictions,
    )

    return predictions, threshold


# ============================================================
# 7. VERIFY AGAINST PREVIOUS TASKS
# ============================================================

def verify_previous_results(summary):

    verification_rows = []

    references = [
        (
            "Optimized",
            TASK11_DIR
            / "task11_evaluation_summary.csv",
        ),
        (
            "XAI Optimized",
            TASK20_DIR
            / "xai_evaluation_summary.csv",
        ),
    ]

    for model_name, reference_path in references:

        previous = pd.read_csv(reference_path)

        current = summary[
            summary["model"] == model_name
        ]

        merged = previous.merge(
            current,
            on="scenario",
            suffixes=("_previous", "_current"),
        )

        for _, row in merged.iterrows():

            for metric in [
                "accuracy",
                "macro_f1",
            ]:

                old = float(
                    row[f"{metric}_previous"]
                )

                new = float(
                    row[f"{metric}_current"]
                )

                matched = bool(
                    np.isclose(
                        old,
                        new,
                        rtol=0.0,
                        atol=1e-10,
                    )
                )

                verification_rows.append({
                    "scenario": row["scenario"],
                    "model": model_name,
                    "metric": metric,
                    "previous_result": old,
                    "current_result": new,
                    "absolute_difference":
                        abs(new - old),
                    "matched": matched,
                })

    return pd.DataFrame(
        verification_rows
    )


# ============================================================
# 8. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 75)
    print("PART 6 - TASK 22")
    print("EXPERIMENTAL RESULTS AND MODEL COMPARISON")
    print("=" * 75)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load original saved models.

    models = {}

    for name, path in MODEL_PATHS.items():

        if not path.exists():
            raise FileNotFoundError(path)

        models[name] = joblib.load(path)

        print(f"Loaded: {name}")

    baseline = models["Baseline"]
    optimized = models["Optimized"]

    xai_retrained = models["XAI Retrained"]
    xai_optimized = models["XAI Optimized"]

    # Use the original historical data partitions.

    train = read_dataset(
        SELECTED_DIR / "train_selected.csv"
    )

    validation = read_dataset(
        SELECTED_DIR / "validation_selected.csv"
    )

    scenarios = {
        name: read_dataset(
            SCENARIO_DIR / filename
        )
        for name, filename in SCENARIOS.items()
    }

    # Preserve the same Task 18 SHAP feature schema.

    shap_columns = [
        column
        for column in pd.read_csv(
            TASK18_DIR / "train_shap.csv",
            nrows=0,
        ).columns
        if column != TARGET
    ]

    if len(shap_columns) != 32:
        raise ValueError(
            "Expected 32 SHAP attribution features."
        )

    for model in [baseline, optimized]:

        if list(model.feature_names_in_) != FEATURES:
            raise ValueError(
                "Original model feature order mismatch."
            )

    for model in [
        xai_retrained,
        xai_optimized,
    ]:

        if (
            list(model.feature_names_in_)
            != shap_columns
        ):
            raise ValueError(
                "XAI model feature order mismatch."
            )

    background = train.sample(
        n=100,
        random_state=SEED,
    )

    summary_rows = []
    class_rows = []
    prediction_rows = []

    # --------------------------------------------------------
    # 9. HISTORICAL AND THREE DISTRIBUTION SHIFTS
    # --------------------------------------------------------

    for scenario_name in [
        "historical",
        "covariate_shift",
        "label_shift",
        "concept_drift",
    ]:

        print(
            f"\nEvaluating {scenario_name}..."
        )

        data = scenarios[scenario_name]

        X = data[FEATURES]
        y = data[TARGET].to_numpy()

        # Original saved baseline.

        baseline_predictions = (
            baseline.predict(X)
        )

        evaluate(
            scenario_name,
            "Baseline",
            y,
            baseline_predictions,
            y,
            summary_rows,
            class_rows,
            prediction_rows,
        )

        # Original saved PSO-optimized model.

        optimized_predictions = (
            optimized.predict(X)
        )

        evaluate(
            scenario_name,
            "Optimized",
            y,
            optimized_predictions,
            y,
            summary_rows,
            class_rows,
            prediction_rows,
        )

        # Generate identical SHAP inputs for both XAI models.

        print("Generating SHAP features...")

        X_shap = generate_shap(
            data=data,
            base_model=optimized,
            background=background,
            expected_columns=shap_columns,
        )

        # Original Task 18 XAI classifier.

        xai_predictions = (
            xai_retrained.predict(X_shap)
        )

        evaluate(
            scenario_name,
            "XAI Retrained",
            y,
            xai_predictions,
            y,
            summary_rows,
            class_rows,
            prediction_rows,
        )

        # Original Task 19 PSO-optimized XAI classifier.

        xai_optimized_predictions = (
            xai_optimized.predict(X_shap)
        )

        evaluate(
            scenario_name,
            "XAI Optimized",
            y,
            xai_optimized_predictions,
            y,
            summary_rows,
            class_rows,
            prediction_rows,
        )

    # --------------------------------------------------------
    # 10. EMERGING CLASS SCENARIO
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("EMERGING CLASS EVALUATION")
    print("=" * 75)

    known_train = read_dataset(
        SCENARIO_DIR
        / "emerging_class_train.csv"
    )

    known_validation = validation[
        validation[TARGET] != EMERGING_LABEL
    ].copy()

    emerging_test = scenarios[
        "emerging_class"
    ]

    if EMERGING_LABEL in known_train[TARGET].values:
        raise ValueError(
            "LOW must not exist in initial training."
        )

    if (
        EMERGING_LABEL
        in known_validation[TARGET].values
    ):
        raise ValueError(
            "LOW must not exist in threshold validation."
        )

    if (
        EMERGING_LABEL
        not in emerging_test[TARGET].values
    ):
        raise ValueError(
            "Emerging class is missing from test."
        )

    original_truth = (
        emerging_test[TARGET].to_numpy()
    )

    emerging_truth = np.where(
        original_truth == EMERGING_LABEL,
        UNKNOWN_LABEL,
        original_truth,
    )

    # Encode labels for newly fitted known-class models.
    # The original class meanings remain unchanged.

    label_encoder = LabelEncoder()

    y_known_encoded = (
        label_encoder.fit_transform(
            known_train[TARGET]
        )
    )

    # --------------------------------------------------------
    # 10.1 BASELINE WITHOUT LOW
    # --------------------------------------------------------

    # Reuse the exact Task 8 preprocessing and
    # hyperparameters from the saved baseline.
    # Only the emerging-class training subset is different.

    emerging_baseline = Pipeline([
        (
            "preprocessor",
            build_unknown_preprocessor(),
        ),
        (
            "classifier",
            clone(baseline.steps[-1][1]),
        ),
    ])

    emerging_baseline.fit(
        known_train[FEATURES],
        y_known_encoded,
    )

    predictions, threshold = (
        predict_with_rejection(
            emerging_baseline,
            known_validation[FEATURES],
            known_validation[TARGET],
            emerging_test[FEATURES],
            label_encoder=label_encoder,
        )
    )

    evaluate(
        "emerging_class",
        "Baseline",
        emerging_truth,
        predictions,
        original_truth,
        summary_rows,
        class_rows,
        prediction_rows,
        threshold,
    )

    # --------------------------------------------------------
    # 10.2 SAVED TASK 11 EMERGING OPTIMIZED MODEL
    # --------------------------------------------------------

    emerging_optimized = joblib.load(
        EMERGING_MODEL_PATH
    )

    predictions, threshold = (
        predict_with_rejection(
            emerging_optimized,
            known_validation[FEATURES],
            known_validation[TARGET],
            emerging_test[FEATURES],
        )
    )

    evaluate(
        "emerging_class",
        "Optimized",
        emerging_truth,
        predictions,
        original_truth,
        summary_rows,
        class_rows,
        prediction_rows,
        threshold,
    )

    # --------------------------------------------------------
    # 10.3 EMERGING CLASS SHAP GENERATION
    # --------------------------------------------------------

    emerging_background = (
        known_train.sample(
            n=100,
            random_state=SEED,
        )
    )

    print(
        "Generating known-class training SHAP features..."
    )

    X_known_shap = generate_shap(
        known_train,
        emerging_optimized,
        emerging_background,
        shap_columns,
        emerging=True,
    )

    print(
        "Generating known validation SHAP features..."
    )

    X_validation_shap = generate_shap(
        known_validation,
        emerging_optimized,
        emerging_background,
        shap_columns,
        emerging=True,
    )

    print(
        "Generating emerging test SHAP features..."
    )

    X_test_shap = generate_shap(
        emerging_test,
        emerging_optimized,
        emerging_background,
        shap_columns,
        emerging=True,
    )

    # --------------------------------------------------------
    # 10.4 XAI RETRAINED AND XAI OPTIMIZED WITHOUT LOW
    # --------------------------------------------------------

    emerging_xai_models = {}

    for model_name, original_model in [
        ("XAI Retrained", xai_retrained),
        ("XAI Optimized", xai_optimized),
    ]:

        print(f"Training known-class {model_name}...")


        if isinstance(original_model, Pipeline):
            emerging_xai = Pipeline([
                (step_name, clone(step))
                for step_name, step in original_model.steps
            ])
        else:
            emerging_xai = clone(original_model)

        emerging_xai.fit(
            X_known_shap,
            y_known_encoded,
        )

        predictions, threshold = (
            predict_with_rejection(
                emerging_xai,
                X_validation_shap,
                known_validation[TARGET],
                X_test_shap,
                label_encoder=label_encoder,
            )
        )

        evaluate(
            "emerging_class",
            model_name,
            emerging_truth,
            predictions,
            original_truth,
            summary_rows,
            class_rows,
            prediction_rows,
            threshold,
        )

        emerging_xai_models[model_name] = (
            emerging_xai
        )

    # ========================================================
    # 11. MODEL HYPERPARAMETER COMPARISON
    # ========================================================

    hyperparameter_rows = []

    for name, model in models.items():

        params = get_hyperparameters(model)

        hyperparameter_rows.append({
            "model": name,
            "source": MODEL_PATHS[name]
                .relative_to(ROOT)
                .as_posix(),

            "optimization_algorithm": (
                "PSO"
                if name in [
                    "Optimized",
                    "XAI Optimized",
                ]
                else "None"
            ),

            "input_features": (
                32
                if name.startswith("XAI")
                else len(FEATURES)
            ),

            **params,
        })

    hyperparameters = pd.DataFrame(
        hyperparameter_rows
    )

    # ========================================================
    # 12. VALIDATION RESULTS
    # ========================================================

    validation_shap = pd.read_csv(
        TASK18_DIR / "validation_shap.csv"
    )

    if not np.array_equal(
        validation_shap[TARGET].to_numpy(),
        validation[TARGET].to_numpy(),
    ):
        raise ValueError(
            "Task 18 validation labels do not match."
        )

    validation_rows = []

    for name, model in models.items():

        X_val = (
            validation_shap[shap_columns]
            if name.startswith("XAI")
            else validation[FEATURES]
        )

        y_val = validation[TARGET]

        predictions = model.predict(X_val)

        precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average=None,
            zero_division=0,
        )
    )

        validation_rows.append({
            "model": name,
            "accuracy": accuracy_score(
                y_val,
                predictions,
            ),
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
        })

    validation_results = pd.DataFrame(
        validation_rows
    )

    # ========================================================
    # 13. RESULT VALIDATION
    # ========================================================

    summary = pd.DataFrame(summary_rows)

    per_class = pd.DataFrame(class_rows)

    predictions = pd.concat(
        prediction_rows,
        ignore_index=True,
    )

    expected_rows = (
        len(SCENARIOS) * len(MODEL_PATHS)
    )

    if len(summary) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} results, "
            f"found {len(summary)}."
        )

    if summary.duplicated(
        subset=["scenario", "model"]
    ).any():
        raise ValueError(
            "Duplicate scenario-model results."
        )

    if not (
        summary.groupby("scenario")["model"]
        .nunique()
        .eq(4)
        .all()
    ):
        raise ValueError(
            "Every scenario must contain four models."
        )

    verification = verify_previous_results(
        summary
    )

    # ========================================================
    # 14. SAVE ALL RESULTS
    # ========================================================

    summary.to_csv(
        OUTPUT_DIR / "scenario_comparison.csv",
        index=False,
    )

    per_class.to_csv(
        OUTPUT_DIR / "per_class_metrics.csv",
        index=False,
    )

    hyperparameters.to_csv(
        OUTPUT_DIR / "model_hyperparameters.csv",
        index=False,
    )

    validation_results.to_csv(
        OUTPUT_DIR / "validation_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT_DIR / "all_predictions.csv",
        index=False,
    )

    verification.to_csv(
        OUTPUT_DIR / "previous_results_verification.csv",
        index=False,
    )

    # Preserve the previously completed Task 20
    # supervised emerging-class update results separately.

    previous_update = pd.read_csv(
        TASK20_DIR
        / "emerging_class_update_comparison.csv"
    )

    previous_update.to_csv(
        OUTPUT_DIR
        / "emerging_class_update_reference.csv",
        index=False,
    )

    # Save the newly fitted emerging-class variants
    # together with their label encoder.

    emerging_models_dir = (
        OUTPUT_DIR / "emerging_models"
    )

    emerging_models_dir.mkdir(
        exist_ok=True,
    )

    joblib.dump(
        {
            "model": emerging_baseline,
            "label_encoder": label_encoder,
        },
        emerging_models_dir
        / "emerging_baseline.joblib",
    )

    for name, model in emerging_xai_models.items():

        filename = (
            name.lower().replace(" ", "_")
            + ".joblib"
        )

        joblib.dump(
            {
                "model": model,
                "label_encoder": label_encoder,
            },
            emerging_models_dir / filename,
        )

    configuration = {
        "task": 22,
        "random_state": SEED,
        "target": TARGET,
        "selected_features": FEATURES,
        "shap_features": shap_columns,
        "models": list(MODEL_PATHS),
        "scenarios": list(SCENARIOS),
        "expected_comparison_rows": expected_rows,

        "unknown_threshold_method":
            "5th percentile of correctly classified "
            "known validation confidences",

        "historical_training_only": True,

        "emerging_label": EMERGING_LABEL,

        "emerging_label_excluded_from_initial_fit":
            True,

        "test_used_for_training": False,

        "test_used_for_threshold_selection": False,

        "optimization_configuration":
            "Reused existing Task 9 and Task 19 "
            "hyperparameters without retuning",

        "emerging_hyperparameter_limitation":
            "Original PSO hyperparameters were selected "
            "using the original historical classes, "
            "including LOW.",

        "emerging_update_results":
            "Copied from the existing Task 20 experiment",
    }

    with open(
        OUTPUT_DIR / "experiment_configuration.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4,
        )

    # ========================================================
    # 15. FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 75)
    print("FINAL SCENARIO COMPARISON")
    print("=" * 75)

    print(
        summary[[
            "scenario",
            "model",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "rare_emerging_class_recall",
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 75)
    print("MODEL HYPERPARAMETERS")
    print("=" * 75)

    print(
        hyperparameters.to_string(
            index=False
        )
    )

    print("\n" + "=" * 75)
    print("PREVIOUS RESULTS VERIFICATION")
    print("=" * 75)

    if verification["matched"].all():

        print(
            "All checked results match "
            "previous Task 11 and Task 20 results."
        )

    else:

        print(
            "WARNING: Some results differ "
            "from previous saved results."
        )

        print(
            verification[
                ~verification["matched"]
            ].to_string(index=False)
        )

    print("\nComparison rows:", len(summary))

    print(
        "Results saved in:",
        OUTPUT_DIR,
    )

    print("\nTask 22 execution completed.")


if __name__ == "__main__":
    main()