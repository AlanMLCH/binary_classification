from __future__ import annotations
import argparse
import subprocess
import sys
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]      
SCRIPTS = ROOT / "scripts"                      
GENERATED_CSV = ROOT / "data" / "example.csv"   


def run(cmd, cwd: Path = ROOT) -> None:
    """Run a subprocess in project root with PYTHONPATH set. Raise on failure."""
    print("RUN:", " ".join(map(str, cmd)))
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    subprocess.run(cmd, check=True, cwd=str(cwd), env=env)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="End-to-end (train + eval)."
    )
    ap.add_argument("--data_path", required=True, help="CSV to use. If missing, the script will generate data/example.csv.")
    ap.add_argument("--output_path", required=True, help="Directory to write training artifacts.")
    ap.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    return ap.parse_args()


def ensure_dataset(data_path_arg: str) -> Path:
    """
    If the provided data path exists, use it.
    Otherwise, generate data/example.csv and return that path.
    """
    candidate = Path(data_path_arg)
    if candidate.exists():
        print(f"[info] Using provided dataset: {candidate}")
        return candidate

    print(f"[warn] --data_path not found: {candidate}")
    print(f"[info] Generating dataset via make_data.py -> {GENERATED_CSV}")
    run([sys.executable, str(SCRIPTS / "make_data.py")])

    if not GENERATED_CSV.exists():
        raise FileNotFoundError(
            f"Expected generated CSV not found at {GENERATED_CSV}. "
            "make_data.py failed to create it."
        )
    return GENERATED_CSV

def main() -> None:
    args = parse_args()

    # Resolve output directories
    out_dir = Path(args.output_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Ensure we have a dataset to use
    dataset_csv = ensure_dataset(args.data_path)

    # 2) Train on the dataset; scripts/train.py performs its own train/validation split
    #    and writes validation metrics/plots to --output_dir.
    run([
        sys.executable, str(SCRIPTS / "train.py"),
        "--data_path", str(dataset_csv),
        "--output_dir", str(out_dir),
        "--config", args.config,
    ])


    print("\nDone.")
    print(f"- Train artifacts: {out_dir}")


if __name__ == "__main__":
    main()
