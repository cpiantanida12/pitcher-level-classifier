"""Data loading functions for the pitcher level classifier."""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional

from ..config import (
    POI_METRICS_PATH,
    METADATA_PATH,
    EXCLUDE_COLUMNS,
    TARGET_COLUMN,
    ATHLETE_ID_COLUMN,
    PROFESSIONAL_LEVELS,
    AMATEUR_LEVELS,
    TARGET_MAPPING,
)


def load_data(
    poi_path: Optional[str] = None,
    metadata_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load and merge POI metrics with metadata.

    Parameters
    ----------
    poi_path : str, optional
        Path to poi_metrics.csv. Uses config default if not provided.
    metadata_path : str, optional
        Path to metadata.csv. Uses config default if not provided.

    Returns
    -------
    pd.DataFrame
        Merged dataframe with biomechanical features and metadata.
    """
    poi_path = poi_path or POI_METRICS_PATH
    metadata_path = metadata_path or METADATA_PATH

    # Load POI metrics
    poi_df = pd.read_csv(poi_path)

    # Load metadata
    metadata_df = pd.read_csv(metadata_path)

    # Merge on session_pitch (unique per-pitch key) - include user (athlete ID)
    # and playing_level from metadata. Merging on `session` alone would explode
    # rows, since each session contains multiple pitches.
    merged_df = poi_df.merge(
        metadata_df[["session_pitch", "user", "playing_level"]],
        on="session_pitch",
        how="left",
    )

    return merged_df


def create_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary target column from playing_level.

    Maps professional levels (MiLB) to 1 and amateur levels
    (College, High School, Independent) to 0.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with playing_level column.

    Returns
    -------
    pd.DataFrame
        Dataframe with added 'target' and 'target_label' columns.
    """
    df = df.copy()

    def map_level(level):
        if level in PROFESSIONAL_LEVELS:
            return "professional"
        elif level in AMATEUR_LEVELS:
            return "amateur"
        else:
            return None

    df["target_label"] = df[TARGET_COLUMN].apply(map_level)
    df["target"] = df["target_label"].map(TARGET_MAPPING)

    # Remove rows with unmapped levels
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)

    return df


def get_feature_matrix(
    df: pd.DataFrame,
    exclude_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Extract feature matrix, target, and groups from dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with features, target, and athlete ID columns.
    exclude_columns : list of str, optional
        Columns to exclude from features. Uses config default if not provided.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary target variable.
    groups : pd.Series
        Athlete IDs for grouping in cross-validation.
    feature_names : list of str
        Names of feature columns.
    """
    exclude_columns = exclude_columns or EXCLUDE_COLUMNS

    # Add target columns to exclusion list
    exclude_cols = set(exclude_columns + ["target", "target_label"])

    # Get feature columns (numeric columns not in exclude list)
    feature_cols = [
        col for col in df.columns
        if col not in exclude_cols and df[col].dtype in [np.float64, np.int64, np.float32, np.int32]
    ]

    X = df[feature_cols].copy()
    y = df["target"].copy()
    groups = df[ATHLETE_ID_COLUMN].copy()

    return X, y, groups, feature_cols


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Get summary statistics about the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with target and athlete ID columns.

    Returns
    -------
    dict
        Summary statistics including sample counts, athlete counts,
        and class distribution.
    """
    summary = {
        "total_samples": len(df),
        "total_athletes": df[ATHLETE_ID_COLUMN].nunique(),
        "class_distribution": df["target_label"].value_counts().to_dict(),
        "athletes_by_class": df.groupby("target_label")[ATHLETE_ID_COLUMN].nunique().to_dict(),
        "class_ratio": df["target"].mean(),
        "missing_values": df.isnull().sum().sum(),
        "features_with_missing": (df.isnull().sum() > 0).sum(),
    }
    return summary
