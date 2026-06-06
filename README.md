# Pitcher Level Classifier

Binary classifier to distinguish **professional (MiLB)** from **amateur (college, high school, independent)** pitchers using biomechanical features from the OpenBiomechanics baseball pitching dataset.

## Overview

This project builds an interpretable machine learning pipeline to identify biomechanical differences between professional and amateur pitchers. The goal is to provide actionable insights for player development by identifying which movement patterns distinguish higher-level pitchers.

### Dataset Summary

- **Samples**: 411 pitches from 100 athletes
- **Features**: 76 continuous biomechanical metrics
- **Binary Target**: Professional (23 pitches, 6 athletes) vs Amateur (388 pitches, 94 athletes)
- **Class Ratio**: 5.6% professional, 94.4% amateur

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/pitcher-level-classifier.git
cd pitcher-level-classifier

# Install dependencies
pip install -r requirements.txt

# Or install as a package
pip install -e .
```

## Data Setup

This project expects the OpenBiomechanics dataset to be available. By default, it looks for the data at:

```
../openbiomechanics/baseball_pitching/data/
```

You can configure a custom path by setting the environment variable:

```bash
export OPENBIOMECHANICS_PATH=/path/to/openbiomechanics
```

Required data files:
- `poi/poi_metrics.csv` - Biomechanical features at points of interest
- `metadata.csv` - Athlete metadata including playing level

## Usage

### Quick Start

```python
from src.data import load_data, create_binary_target, get_feature_matrix
from src.models import compare_models_cv, fit_final_models

# Load and prepare data
df = load_data()
df = create_binary_target(df)
X, y, groups, feature_names = get_feature_matrix(df)

# Evaluate all models with repeated, athlete-grouped, stratified
# cross-validation and per-repeat decision-threshold tuning
summary, details = compare_models_cv(X, y, groups, n_splits=3, n_repeats=15)
print(summary)

# Fit final models on the full dataset and save to outputs/models/
fitted = fit_final_models(X, y, save=True)
```

### Jupyter Notebook

For a complete walkthrough, see `notebooks/main_analysis.ipynb`.

## Project Structure

```
pitcher-level-classifier/
├── src/
│   ├── config.py                   # Configuration constants
│   ├── data/
│   │   ├── loader.py               # Data loading functions
│   │   └── preprocessing.py        # Scaling, encoding, train/test split
│   ├── models/
│   │   ├── train.py                # Training pipeline with CV
│   │   └── evaluate.py             # Metrics and evaluation
│   ├── analysis/
│   │   └── feature_importance.py   # SHAP, permutation importance
│   └── visualization/
│       └── plots.py                # Feature importance plots
├── notebooks/
│   └── main_analysis.ipynb         # End-to-end demonstration
├── outputs/
│   ├── models/                     # Saved model files
│   ├── figures/                    # Generated plots
│   └── reports/                    # Classification reports
├── requirements.txt
└── README.md
```

## Models

Three interpretable models are implemented:

| Model | Purpose |
|-------|---------|
| Logistic Regression | Coefficient interpretation |
| Random Forest | Feature importance |
| XGBoost | SHAP values for detailed feature analysis |

## Key Technical Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Target framing | Binary (pro vs amateur) | Better balance, clearer interpretation |
| Evaluation | Repeated CV, no single held-out test | With only 6 professional athletes, one split is too small and high-variance to trust |
| CV strategy | Repeated StratifiedGroupKFold (3 folds × 15 repeats) | Prevents athlete leakage, maintains class ratio, averages out variance from few pro athletes |
| Preprocessing | Imputer + scaler inside an sklearn Pipeline | Refits per fold, so no validation-fold statistics leak into training |
| Decision threshold | Tuned on out-of-fold predictions | Default 0.5 gives zero recall on professionals under heavy imbalance |
| Class imbalance | class_weight='balanced' / scale_pos_weight | Safer than SMOTE with such a small minority class |
| Scaling | RobustScaler | Handles biomechanics outliers |
| Primary metric | Balanced Accuracy | Accounts for class imbalance |

## Feature Analysis

The pipeline provides multiple perspectives on feature importance:

- **Random Forest Importance**: Built-in feature importance from tree splits
- **Permutation Importance**: Model-agnostic importance measure
- **Logistic Regression Coefficients**: Direct interpretation of feature effects
- **SHAP Values**: Detailed feature attribution for individual predictions

## Results

Evaluated with repeated, athlete-grouped, stratified cross-validation (3 folds × 15 repeats), with the decision threshold tuned for balanced accuracy on out-of-fold predictions:

| Model | ROC AUC | Balanced accuracy (tuned) | Recall (pro) |
|-------|---------|---------------------------|--------------|
| Random Forest | 0.74 | 0.76 ± 0.07 | 0.78 |
| Logistic Regression | 0.63 | 0.69 ± 0.05 | 0.74 |
| XGBoost | 0.64 | 0.68 ± 0.07 | 0.84 |

**Read these as real but modest signal with wide uncertainty.** The dominant caveat is the data: only 23 professional pitches from 6 athletes. The cross-validation spread (±0.05–0.07) reflects how much a single professional athlete moves the result. At the default 0.5 threshold every model collapses to ~0.50 balanced accuracy with zero recall on professionals — the signal only becomes usable after threshold tuning, which is why honest, threshold-aware evaluation is central to this project.

Alongside the classifier, the pipeline produces a ranked, multi-method view of the biomechanical features that most distinguish playing levels (see `outputs/figures/`).

## License

This project uses data from the OpenBiomechanics Project. Please see their license for data usage terms.
