from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List

TARGET_COLUMN: str = "target"


def detect_schema(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> Dict[str, List[str]]:
    """
    Detect which columns are numeric vs. categorical.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe that includes the target column.
    target_col : str, default "target"

    Returns
    ---------
    Dict[str, List[str]]
        A mapping with two keys:
          - "numeric": list of numeric feature column names
          - "categorical": list of non-numeric column names

    Raises
    ------
    ValueError
        If the target column is missing.
    """
    if target_col not in df.columns:
        raise ValueError(f"target column '{target_col}' not found")

    X = df.drop(columns=[target_col])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    return {"numeric": numeric_cols, "categorical": categorical_cols}


def load_dataset(csv_path: str, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """
    Load a CSV into a DataFrame and validate the binary target.

    Parameters
    ----------
    csv_path : str
        Path to the input CSV file.
    target_col : str, default "target"

    Returns
    ---------
    pd.DataFrame
        The loaded dataframe with the validation.

    Raises
    ---------
    FileNotFoundError
        If the path does not exist.
    ValueError
        If the target column is missing or is not strictly binary (0/1).
    """
    df = pd.read_csv(csv_path)

    if target_col not in df.columns:
        raise ValueError(f"CSV must contain a '{target_col}' column")

    # Collect unique non-null target values 
    unique_non_null = pd.Series(df[target_col].unique()).dropna().unique()
    if not set(unique_non_null).issubset({0, 1}):
        raise ValueError("target must be binary (0/1)")

    return df


def train_valid_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    target_col: str = TARGET_COLUMN,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/validation split on the target column.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset including the binary target column.
    test_size : float
        Fraction of rows to place in the validation split.
    random_state : int
        Random seed for reproducibility.
    target_col : str, default "target"

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        train_df, valid_df

    Raises
    ------
    ValueError
        If test_size is out of (0,1) or target column is missing.
    """
    if target_col not in df.columns:
        raise ValueError(f"target column '{target_col}' not found")
    if not (0.0 < float(test_size) < 1.0):
        raise ValueError("test_size must be a float in (0, 1)")

    # Use stratify to preserve class balance across splits
    train_df, valid_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    return train_df, valid_df
