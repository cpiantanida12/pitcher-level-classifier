"""Preprocessing functions for the pitcher level classifier."""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer

from ..config import RANDOM_SEED, TEST_SIZE


def athlete_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Split data at the athlete level to prevent data leakage.

    Uses GroupShuffleSplit to ensure no athlete appears in both
    train and test sets.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    groups : pd.Series
        Athlete IDs for grouping.
    test_size : float, default=0.2
        Proportion of athletes to include in test set.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    X_train, X_test : pd.DataFrame
        Train and test feature matrices.
    y_train, y_test : pd.Series
        Train and test targets.
    groups_train, groups_test : pd.Series
        Train and test athlete groups.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)

    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    groups_test = groups.iloc[test_idx].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, groups_train, groups_test


def handle_missing(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    strategy: str = "median",
) -> Tuple[pd.DataFrame, pd.DataFrame, SimpleImputer]:
    """
    Handle missing values using imputation.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    X_test : pd.DataFrame
        Test feature matrix.
    strategy : str, default="median"
        Imputation strategy. Options: "mean", "median", "most_frequent".

    Returns
    -------
    X_train_imputed : pd.DataFrame
        Imputed training features.
    X_test_imputed : pd.DataFrame
        Imputed test features.
    imputer : SimpleImputer
        Fitted imputer for future use.
    """
    imputer = SimpleImputer(strategy=strategy)

    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    return X_train_imputed, X_test_imputed, imputer


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, RobustScaler]:
    """
    Scale features using RobustScaler.

    RobustScaler is used because biomechanics data often contains
    outliers, and RobustScaler is less sensitive to outliers than
    StandardScaler.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    X_test : pd.DataFrame
        Test feature matrix.

    Returns
    -------
    X_train_scaled : pd.DataFrame
        Scaled training features.
    X_test_scaled : pd.DataFrame
        Scaled test features.
    scaler : RobustScaler
        Fitted scaler for future use.
    """
    scaler = RobustScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> dict:
    """
    Complete preprocessing pipeline.

    Performs train/test split, imputation, and scaling.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    groups : pd.Series
        Athlete IDs for grouping.
    test_size : float, default=0.2
        Proportion of athletes to include in test set.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary containing:
        - X_train, X_test: Preprocessed feature matrices
        - y_train, y_test: Target variables
        - groups_train, groups_test: Athlete groups
        - imputer: Fitted imputer
        - scaler: Fitted scaler
        - feature_names: List of feature names
    """
    # Split at athlete level
    X_train, X_test, y_train, y_test, groups_train, groups_test = athlete_train_test_split(
        X, y, groups, test_size=test_size, random_state=random_state
    )

    # Handle missing values
    X_train, X_test, imputer = handle_missing(X_train, X_test)

    # Scale features
    X_train, X_test, scaler = scale_features(X_train, X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "groups_train": groups_train,
        "groups_test": groups_test,
        "imputer": imputer,
        "scaler": scaler,
        "feature_names": list(X_train.columns),
    }
