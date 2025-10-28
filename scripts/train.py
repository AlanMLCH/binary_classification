import argparse
import os
import sys
import json
import pandas as pd
import yaml

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data import load_dataset, detect_schema, train_valid_split, TARGET_COLUMN
from src.preprocess import build_preprocessor
from src.model import build_pipeline, tune
from src.evaluate import evaluate_and_save
from src.utils import save_model, save_json


def main() -> None:
    """
    Orchestrate the end-to-end training flow using a YAML config.

    Steps
    -----
    1) Parse CLI args and load YAML config.
    2) Load dataset and infer schema.
    3) Train/validation split.
    4) Build preprocessing pipeline.
    5) Build model pipeline and run RandomizedSearchCV for a single estimator selected by alias.
    6) Persist CV results and best params.
    7) Evaluate best model on validation set and save metrics and plots.
    8) Save the final fitted pipeline to disk and print a short JSON summary.
    """
    ap = argparse.ArgumentParser(description="Train + tune + validate a single classifier.")
    ap.add_argument("--data_path", required=True, type=str, help="Path to input CSV with target column.")
    ap.add_argument("--output_dir", required=True, type=str, help="Directory for artifacts (will be created).")
    ap.add_argument("--config", type=str, default="configs/default.yaml", help="YAML config path.")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg.get("seed", 42)
    test_size = cfg.get("test_size", 0.2)
    clip_outliers = cfg.get("preprocessing", {}).get("clip_outliers", True)
    use_fs = cfg.get("feature_selection", {}).get("use", True)

    ms = cfg.get("model_selection", {})
    estimator_alias = ms.get("estimator", "random_forest")  
    params = ms.get("params", {})                          
    n_iter = ms.get("n_iter", 30)
    cv_splits = ms.get("cv_splits", 5)

    #Data
    df = load_dataset(args.data_path, target_col=TARGET_COLUMN)
    schema = detect_schema(df, TARGET_COLUMN)  
    save_json(schema, os.path.join(args.output_dir, "schema.json"))

    #Split
    train_df, valid_df = train_valid_split(
        df, test_size=test_size, random_state=seed, target_col=TARGET_COLUMN
    )
    X_tr, y_tr = train_df.drop(columns=[TARGET_COLUMN]), train_df[TARGET_COLUMN].values
    X_va, y_va = valid_df.drop(columns=[TARGET_COLUMN]), valid_df[TARGET_COLUMN].values

    #Preprocess
    pre = build_preprocessor(schema, clip_outliers=clip_outliers)

    #Pipeline + Tuning
    pipe = build_pipeline(pre, use_feature_selection=use_fs)
    search = tune(
        pipe, X_tr, y_tr,
        estimator_alias=estimator_alias,
        params=params,
        n_iter=n_iter,
        cv_splits=cv_splits,
        random_state=seed,
    )

    pd.DataFrame(search.cv_results_).to_csv(
        os.path.join(args.output_dir, "cv_results.csv"), index=False
    )
    save_json(
        {"best_score": float(search.best_score_), "best_params": search.best_params_},
        os.path.join(args.output_dir, "best_params.json"),
    )

    #Validate best model
    best_model = search.best_estimator_
    metrics = evaluate_and_save(best_model, X_va, y_va, args.output_dir)

    save_model(best_model, os.path.join(args.output_dir, "model.joblib"))

    print(json.dumps({"val_metrics": metrics, "best_params": search.best_params_}, indent=2))


if __name__ == "__main__":
    main()
