import os
import subprocess
import sys
import pathlib
import logging

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = logging.getLogger("e2e")

def run(cmd):
    """Run a command in the project root with PYTHONPATH set.
    Logs CMD, STDOUT, and STDERR to pytest's live log. Raises on non-zero exit.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)  

    LOG.info("RUN: %s", " ".join(map(str, cmd)))
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),            
        env=env,
        capture_output=True,
        text=True,
    )

    if proc.stdout:
        LOG.info("STDOUT:\n%s", proc.stdout.rstrip())
    if proc.stderr:
        LOG.info("STDERR:\n%s", proc.stderr.rstrip())

    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed (code {proc.returncode}): {' '.join(map(str, cmd))}"
        )
    return proc

def test_end_to_end(tmp_path):
    # 1) Generate data with the provided script
    run([sys.executable, str(ROOT / "scripts" / "make_data.py")])
    data_csv = ROOT / "data" / "example.csv"
    assert data_csv.exists(), "Data was not generated"

    # 2) Train
    out_dir = tmp_path / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    run([
        sys.executable, str(ROOT / "scripts" / "train.py"),
        "--data_path", str(data_csv),
        "--output_dir", str(out_dir),
        "--config", str(ROOT / "configs" / "default.yaml"),
    ])

    LOG.info("Artifacts produced in: %s", out_dir)
    for f in [
        "model.joblib", "metrics.json", "cv_results.csv", "best_params.json", "schema.json",
        "roc_curve.png", "pr_curve.png", "confusion_matrix.png"
    ]:
        path = out_dir / f
        assert path.exists(), f"Missing artifact: {f}"
        LOG.info("%s", path.name)

    # 3) Evaluate the saved model
    eval_out = tmp_path / "eval"
    eval_out.mkdir(exist_ok=True)
    run([
        sys.executable, str(ROOT / "scripts" / "eval.py"),
        "--model_path", str(out_dir / "model.joblib"),
        "--data_path", str(data_csv),
        "--output_dir", str(eval_out),
    ])

    assert (eval_out / "metrics.json").exists()
    LOG.info("eval/metrics.json present")
