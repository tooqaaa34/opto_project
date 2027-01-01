
# Cybersecurity Vulnerability Severity Prediction

## Project Overview

An Optimization Algorithms course project that predicts
cybersecurity vulnerability severity using machine learning
and evaluates model robustness under distribution shifts.

## Dataset

- Source: [Kaggle - Vulnerability Management Datasets](https://www.kaggle.com/datasets/francescomanzoni/vulnerability-management-datasets)
- Original records: 388,610
- Columns: 17
- Experimental dataset: 30,000 records
- Target variable: `base_severity`
- Timestamp: `published_date`

## Methodology

- Data preprocessing and temporal splitting.
- Genetic Algorithm for feature selection.
- Machine learning classification using MLP.
- Hyperparameter optimization using PSO, GA, and SA.
- Optimizer comparison using GD, SGD, Newton, Adam, and RMSprop.
- Explainable AI using SHAP.
- Model retraining and adaptation.

## Distribution Shift Scenarios

- Covariate Shift
- Label Shift
- Concept Drift
- Emerging Class

## Key Results

| Metric | Result |
|---|---:|
| Selected features | 8 out of 11 |
| Optimized historical test accuracy | 99.78% |
| Concept drift Macro-F1 before adaptation | 83.00% |
| Concept drift Macro-F1 after adaptation | 97.92% |
| Emerging class Macro-F1 after supervised update | 92.97% |

## Project Structure

- `datasets/`: Dataset and distribution shift scenarios.
- `notebooks/`: Data exploration and experiments.
- `src/`: Python source code.
- `models/`: Trained machine learning models.
- `results/`: Experimental results and visualizations.

## Final Experiments

Run from the project root after installing the required
Python dependencies and preparing the trained models:

```bash
python src/xai_adaptation.py
python src/task22_experimental_results.py
```

## Target Classes

- LOW
- MEDIUM
- HIGH
- CRITICAL

## Conclusion

The experiments demonstrate the benefits of feature selection,
hyperparameter optimization, and supervised adaptation.
Replacing outdated training records substantially improves
performance under simulated concept drift, while SHAP provides
insights into model predictions.

## University

Jordan University of Science and Technology

Optimization Algorithms — Fall 2026/2027
