"""Model training and evaluation modules."""

from .train import (
    get_cv_splitter,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
    cross_validate_model,
    train_all_models,
    make_pipeline,
    get_estimators,
    repeated_grouped_cv,
    compare_models_cv,
    fit_final_models,
    save_model,
    load_model,
)
from .evaluate import (
    evaluate_model,
    generate_classification_report,
    compare_models,
    tune_threshold,
)

__all__ = [
    "get_cv_splitter",
    "train_logistic_regression",
    "train_random_forest",
    "train_xgboost",
    "cross_validate_model",
    "train_all_models",
    "make_pipeline",
    "get_estimators",
    "repeated_grouped_cv",
    "compare_models_cv",
    "fit_final_models",
    "save_model",
    "load_model",
    "evaluate_model",
    "generate_classification_report",
    "compare_models",
    "tune_threshold",
]
