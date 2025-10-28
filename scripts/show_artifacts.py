from __future__ import annotations
import argparse, json, os, sys, pathlib, subprocess, shutil
from typing import Optional
import pandas as pd

def read_json(path: pathlib.Path) -> Optional[dict]:
    try:
        with path.open("r") as f:
            return json.load(f)
    except Exception as e:
        print(f"[warn] could not read JSON: {path} ({e})")
        return None

def read_csv_head(path: pathlib.Path, n: int = 10) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path).head(n)
    except Exception as e:
        print(f"[warn] could not read CSV: {path} ({e})")
        return None


def show_json(run_dir: pathlib.Path, name: str):
    path = run_dir / name
    if path.exists():
        obj = read_json(path)
        if obj is not None:
            print(f"\n== {name} ==")
            print(json.dumps(obj, indent=2))
    else:
        print(f"\n== {name} ==\n[missing] {path}")

def show_csv_head(run_dir: pathlib.Path, name: str, n: int):
    path = run_dir / name
    print(f"\n== {name} (head {n}) ==")
    if path.exists():
        df = read_csv_head(path, n=n)
        if df is not None:
            with pd.option_context("display.max_columns", 20, "display.width", 160):
                print(df)
    else:
        print(f"[missing] {path}")

def open_file(path: pathlib.Path):
    opener = None
    if shutil.which("xdg-open"):
        opener = ["xdg-open", str(path)]
    elif shutil.which("wslview"):
        opener = ["wslview", str(path)]
    elif shutil.which("explorer.exe"):
        opener = ["explorer.exe", str(path)]
    if opener:
        try:
            subprocess.Popen(opener, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as e:
            print(f"[warn] could not open {path.name}: {e}")
    else:
        print("[info] No desktop opener found (xdg-open, wslview, explorer.exe).")
    return False

def main():
    ap = argparse.ArgumentParser(description="Inspect artifacts from a training run.")
    ap.add_argument("--run_dir", type=str, default="artifacts/run1", help="Path to a run directory under artifacts/")
    ap.add_argument("--top", type=int, default=10, help="Rows to show from CSVs (cv_results, feature_importance)")
    ap.add_argument("--open_plots", action="store_true", help="Open ROC/PR/Confusion plots via xdg-open")
    args = ap.parse_args()

    run_dir = pathlib.Path(args.run_dir)

    print(f"# Inspecting: {run_dir.resolve()}")

    # JSON summaries
    show_json(run_dir, "metrics.json")
    show_json(run_dir, "best_params.json")
    show_json(run_dir, "schema.json")

    # CSV heads
    show_csv_head(run_dir, "cv_results.csv", n=args.top)
    show_csv_head(run_dir, "feature_importance.csv", n=args.top)

    # Plots
    for plot in ["roc_curve.png", "pr_curve.png", "confusion_matrix.png"]:
        p = run_dir / plot
        print(f"\n[plot] {plot}: {p if p.exists() else '[missing]'}")
        if args.open_plots and p.exists():
            opened = open_file(p)
            if not opened:
                print(f"[hint] You can open it manually: {p}")

    # Model
    model_path = run_dir / "model.joblib"
    if model_path.exists():
        print(f"\n[model] {model_path}")
    else:
        print(f"\n[model] [missing] {model_path}")

if __name__ == "__main__":
    main()
