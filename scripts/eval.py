import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import argparse, os, json
from pathlib import Path
import pandas as pd
import numpy as np

from src.data import load_dataset, TARGET_COLUMN
from src.utils import load_model
from src.evaluate import evaluate_and_save


def load_schema_from_model_dir(model_path: Path) -> dict | None:
    """Load schema.json from the same directory as the model, if present."""
    schema_path = model_path.parent / "schema.json"
    if schema_path.exists():
        with open(schema_path, "r") as f:
            return json.load(f)
    return None


def align_to_training_schema(df: pd.DataFrame, schema: dict, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """
    Make eval dataframe compatible with the training-time ColumnTransformer:
    - numeric cols: ensure they exist and are numeric (coerce invalids to np.nan)
    - categorical cols: ensure they exist, are object dtype, and use np.nan as missing
    - extra columns are kept; ColumnTransformer(remainder="drop") will ignore them
    """

    num_cols = list(schema.get("numeric", []))
    cat_cols = list(schema.get("categorical", []))

    #numeric: create missing as np.nan and coerce to numeric
    for c in num_cols:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    #categorical: create missing as np.nan, cast to object, and normalize pd.NA -> np.nan
    for c in cat_cols:
        if c not in df.columns:
            df[c] = np.nan
        # force object dtype (good for OneHotEncoder after imputation)
        df[c] = df[c].astype(object)
        # normalize pandas NA sentinel to numpy NaN so SimpleImputer can handle it
        df[c] = df[c].where(pd.notna(df[c]), np.nan)

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, type=str)
    ap.add_argument("--data_path", required=True, type=str)
    ap.add_argument("--output_dir", required=True, type=str)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = Path(args.model_path)

    # Load eval CSV 
    df = load_dataset(args.data_path, target_col=TARGET_COLUMN)

    # Try to align incoming data to the training schema 
    schema = load_schema_from_model_dir(model_path)
    if schema is not None:
        df = align_to_training_schema(df, schema, target_col=TARGET_COLUMN)

    # Split into X/y and evaluate
    X, y = df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN].values
    model = load_model(str(model_path))
    metrics = evaluate_and_save(model, X, y, args.output_dir)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
