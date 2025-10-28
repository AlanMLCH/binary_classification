from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def evaluate_and_save(model, X, y, out_dir: str) -> dict:
    """
    Evaluate a fitted classifier and save metrics and plots.

    Parameters
    ----------
    model :
        A fitted scikit-learn estimator exposing predict_proba.
    X :
        Feature matrix.
    y :
        Ground-truth labels (0 and 1s).
    out_dir : str
        Directory where artifacts are written. Created if missing.

    Returns
    -------
    dict
        A dictionary of scalar metrics:
        - roc_auc, pr_auc, accuracy, precision, recall, f1

    - Writes `metrics.json`
    - Saves `roc_curve.png`, `pr_curve.png`, `confusion_matrix.png`
    """
    os.makedirs(out_dir, exist_ok=True)

    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
    }

    # Persist metrics as JSON
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    #ROC curve
    fpr, tpr, _ = roc_curve(y, proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curve.png"))
    plt.close()

    #Precision–Recall curve
    precision, recall, _ = precision_recall_curve(y, proba)
    plt.figure()
    plt.plot(recall, precision, label=f"AP={metrics['pr_auc']:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curve.png"))
    plt.close()

    #Confusion matrix
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots()
    ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion Matrix")

    # draw cell counts
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, int(val), ha="center", va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close(fig)

    return metrics


