from __future__ import annotations
from typing import Dict, List, Mapping, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# Small registry of supported estimators.
ESTIMATOR_MAP: Mapping[str, object] = {
    "logreg": LogisticRegression(max_iter=200),
    "random_forest": RandomForestClassifier(n_estimators=300),
}


def build_pipeline(preprocessor, use_feature_selection: bool = True) -> Pipeline:
    """
    Build a sklearn Pipeline: preprocessing -> feature selection -> classifier placeholder.

    Parameters
    ----------
    preprocessor :
        A fitted-or-unfitted transformer that handles
        numeric/categorical preprocessing.
    use_feature_selection : bool, default True
        If True, add a SelectFromModel step using L1-penalized LogisticRegression
        to prune weak features after one-hot encoding.

    Returns
    -------
    Pipeline
        A pipeline with named steps:
          - "pre": the provided preprocessor
          - "select": optional SelectFromModel (L1 LR)
          - "clf": a placeholder LogisticRegression (will be replaced in `tune`)
    """
    steps = [("pre", preprocessor)]

    # Optional and fast model-based selector
    if use_feature_selection:
        steps.append(
            (
                "select",
                SelectFromModel(
                    LogisticRegression(
                        penalty="l1", solver="liblinear", max_iter=200
                    )
                ),
            )
        )
    # Placeholder classifier
    steps.append(("clf", LogisticRegression(max_iter=200)))
    return Pipeline(steps)


def tune(
    pipe: Pipeline,
    X,
    y,
    *,
    estimator_alias: str,
    params: Optional[Dict[str, List]] = None,
    n_iter: int = 20,
    cv_splits: int = 5,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """
    Swap in a single estimator and run RandomizedSearchCV.

    This function keeps selection/tuning extremely simple:
    - Exactly one classifier per run, chosen from ESTIMATOR_MAP with `estimator_alias`.
    - Only parameters under that classifier are tuned. Use "clf__" prefixes in YAML
    - If `params` is empty or None, we still run a single fit (n_iter=1) so the code path is uniform.

    Parameters
    ----------
    pipe : Pipeline
        A pipeline produced by `build_pipeline`. Its "clf" step will be replaced.
    X, y :
        Training features and labels.
    estimator_alias : str
        Key into ESTIMATOR_MAP.
    params : dict[str, list], optional
        RandomizedSearch param distributions for the chosen classifier.
    n_iter : int
        Number of random samples from `params`. Ignored if `params` is falsy.
    cv_splits : int
        Stratified K-fold splits for cross-validation.
    random_state : int
        Seed for CV shuffling and RandomizedSearch sampling.
    Returns
    -------
    RandomizedSearchCV
        A fitted RandomizedSearchCV object with the best estimator refit on the full training set.
    Raises
    ------
    ValueError
        If `estimator_alias` is unknown.
    """
    if estimator_alias not in ESTIMATOR_MAP:
        raise ValueError(f"Unknown estimator alias: {estimator_alias}")

    pipe = Pipeline(pipe.steps)

    # Inject the chosen classifier into the "clf" step.
    pipe.set_params(clf=ESTIMATOR_MAP[estimator_alias])

    # Stratified CV to preserve class balance per fold.
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    # If no params are provided, do a single fit (n_iter=1) for consistency.
    effective_n_iter = (n_iter if params else 1)

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=params or {},  
        n_iter=effective_n_iter,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        random_state=random_state,
        verbose=1,
        return_train_score=True,
    )

    search.fit(X, y)
    return search
