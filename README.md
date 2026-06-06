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
from src.data.preprocessing import preprocess_pipeline
from src.models import train_all_models, compare_models

# Load and prepare data
df = load_data()
df = create_binary_target(df)
X, y, groups, feature_names = get_feature_matrix(df)

# Preprocess
data = preprocess_pipeline(X, y, groups)

# Train models
results = train_all_models(
    data["X_train"], data["y_train"], data["groups_train"]
)

# Compare performance
comparison = compare_models(results, data["X_test"], data["y_test"])
print(comparison)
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
| CV strategy | StratifiedGroupKFold | Prevents athlete leakage, maintains class ratio |
| Class imbalance | class_weight='balanced' | Safer than SMOTE with small minority class |
| Scaling | RobustScaler | Handles biomechanics outliers |
| Primary metric | Balanced Accuracy | Accounts for class imbalance |

## Feature Analysis

The pipeline provides multiple perspectives on feature importance:

- **Random Forest Importance**: Built-in feature importance from tree splits
- **Permutation Importance**: Model-agnostic importance measure
- **Logistic Regression Coefficients**: Direct interpretation of feature effects
- **SHAP Values**: Detailed feature attribution for individual predictions

## Expected Outcomes

- Binary classifier achieving ~70-85% balanced accuracy
- Ranked list of biomechanical features distinguishing professional pitchers
- Interpretable insights for coaching applications

## License

This project uses data from the OpenBiomechanics Project. Please see their license for data usage terms.
