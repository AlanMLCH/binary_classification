from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer

def build_preprocessor(schema: Dict[str, List[str]], clip_outliers: bool = True) -> ColumnTransformer:
    """
    Minimal preprocessing:
      - Numeric: median impute -> RobustScaler (outlier-resistant).
      - Categorical: most-frequent impute -> OneHotEncoder(ignore unknowns).
    """
    # Numeric
    num_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ]

    # Categorical
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline(cat_steps)

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, schema.get("numeric", [])),
            ("cat", cat_pipe, schema.get("categorical", [])),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
