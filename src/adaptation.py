from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DRIFT_FILE = (
    ROOT / "results" / "task_11_evaluation"
    / "datasets" / "concept_drift_test.csv"
)

EVAL_SIZE = 0.5

ADAPT_SIZES = (0.10, 0.30, 0.50)