
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyswarms as ps

from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PROJECT SETUP
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "results" / "task_18_xai_classifier"
OUTPUT_DIR = ROOT / "results" / "task_19_xai_optimization"

TARGET = "base_severity"
SEED = 42

ARCHITECTURES = [
    (32,),
    (64, 32),
    (128, 64),
    (64, 32, 16),
    (128, 64, 32),
]

ACTIVATIONS = ["relu", "tanh"]
BATCH_SIZES = [32, 64, 128]

LOWER = np.array([0, 0, -4, -4, 0], dtype=float)
UPPER = np.array([4, 1, -2, -2, 2], dtype=float)


# ============================================================
# 2. DECODE PSO PARTICLE
# ============================================================

def decode(position):
    position = np.clip(position, LOWER, UPPER)

    architecture_index = int(
        np.clip(np.rint(position[0]), 0, len(ARCHITECTURES) - 1)
    )

    activation_index = int(
        np.clip(np.rint(position[1]), 0, len(ACTIVATIONS) - 1)
    )

    batch_index = int(
        np.clip(np.rint(position[4]), 0, len(BATCH_SIZES) - 1)
    )

    return {
        "hidden_layer_sizes": ARCHITECTURES[architecture_index],
        "activation": ACTIVATIONS[activation_index],
        "learning_rate_init": float(10 ** position[2]),
        "alpha": float(10 ** position[3]),
        "batch_size": BATCH_SIZES[batch_index],
    }


# ============================================================
# 3. BUILD XAI CLASSIFIER
# ============================================================

def build(params):
    model = MLPClassifier(
        **params,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=SEED,
    )

    return make_pipeline(
        StandardScaler(),
        model
    )


# ============================================================
# 4. MAIN
# ============================================================

def main():

    train_path = DATA_DIR / "train_shap.csv"
    validation_path = DATA_DIR / "validation_shap.csv"

    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            "Task 18 SHAP datasets were not found. "
            "Run task18_xai_classifier.py first."
        )

    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    X_val = validation.drop(columns=[TARGET])
    y_val = validation[TARGET]

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError(
            "Training and validation SHAP feature columns do not match."
        )

    if X_train.isna().any().any() or X_val.isna().any().any():
        raise ValueError("SHAP datasets contain missing values.")

    print("Training XAI classifier using PSO...")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("SHAP features:", X_train.shape[1])

    history = []

    # --------------------------------------------------------
    # 5. PSO OBJECTIVE FUNCTION
    # --------------------------------------------------------

    def objective(particles):

        costs = []

        for particle in particles:

            params = decode(particle)

            model = build(params)
            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            score = f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )

            history.append({
                "evaluation": len(history) + 1,
                "hidden_layer_sizes": str(params["hidden_layer_sizes"]),
                "activation": params["activation"],
                "learning_rate_init": params["learning_rate_init"],
                "alpha": params["alpha"],
                "batch_size": params["batch_size"],
                "validation_macro_f1": score,
                "objective_value": 1.0 - score,
            })

            print(
                f"Evaluation {len(history):03d}/80 | "
                f"Macro-F1: {score:.6f}"
            )

            costs.append(1.0 - score)

        return np.array(costs)

    # --------------------------------------------------------
    # 6. RUN PARTICLE SWARM OPTIMIZATION
    # --------------------------------------------------------

    np.random.seed(SEED)

    optimizer = ps.single.GlobalBestPSO(
        n_particles=8,
        dimensions=5,
        options={
            "c1": 1.5,
            "c2": 1.5,
            "w": 0.7,
        },
        bounds=(LOWER, UPPER),
    )

    best_cost, best_position = optimizer.optimize(
        objective,
        iters=10,
        verbose=False,
    )

    # --------------------------------------------------------
    # 7. TRAIN FINAL OPTIMIZED XAI CLASSIFIER
    # --------------------------------------------------------

    best_params = decode(best_position)

    best_model = build(best_params)
    best_model.fit(X_train, y_train)

    predictions = best_model.predict(X_val)

    best_accuracy = accuracy_score(y_val, predictions)

    best_macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    summary = pd.DataFrame([{
        "model": "XAI classifier - PSO optimized",
        "validation_accuracy": best_accuracy,
        "validation_macro_f1": best_macro_f1,
        "best_objective_value": float(best_cost),
        "optimization_algorithm": "PSO",
        "number_of_particles": 8,
        "number_of_iterations": 10,
    }])

    # --------------------------------------------------------
    # 8. SAVE RESULTS
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        OUTPUT_DIR / "optimization_summary.csv",
        index=False
    )

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "pso_history.csv",
        index=False
    )

    pd.DataFrame({
        "iteration": range(1, len(optimizer.cost_history) + 1),
        "best_objective_value": optimizer.cost_history,
    }).to_csv(
        OUTPUT_DIR / "pso_iteration_history.csv",
        index=False
    )

    best_information = {
        "optimization_algorithm": "Particle Swarm Optimization",
        "classifier": "MLP Neural Network",
        "objective": "Minimize 1 - Validation Macro-F1",
        "best_hyperparameters": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in best_params.items()
        },
        "best_objective_value": float(best_cost),
        "validation_accuracy": float(best_accuracy),
        "validation_macro_f1": float(best_macro_f1),
        "number_of_particles": 8,
        "number_of_iterations": 10,
        "random_state": SEED,
    }

    with open(
        OUTPUT_DIR / "best_hyperparameters.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(best_information, file, indent=4)

    joblib.dump(
        best_model,
        OUTPUT_DIR / "best_xai_classifier.joblib"
    )

    print("\nOptimization completed successfully.")
    print("\nFinal validation results:")
    print(summary.to_string(index=False))

    print("\nBest hyperparameters:")
    print(best_params)

    print("\nResults saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
