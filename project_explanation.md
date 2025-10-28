# MLOps Takehome Project: Technical Walkthrough

## 1. High-Level Architecture

This project implements a modular and reproducible machine learning pipeline for binary classification. The architecture is designed to be simple, scalable, and easy to maintain, following best practices in MLOps.

The pipeline is composed of several independent components, each responsible for a specific task in the machine learning workflow:

- **Data Ingestion and Preparation:** Loads the data, detects the schema, and splits the data into training and validation sets.
- **Preprocessing:** Cleans and transforms the data to prepare it for the model.
- **Model Training and Tuning:** Trains the model and tunes its hyperparameters.
- **Evaluation:** Evaluates the model's performance and generates evaluation artifacts.

These components are orchestrated by a main script that reads a configuration file, allowing for easy experimentation and reproducibility.

## 2. Project Structure

The project is organized into the following directories:

- `src/`: Contains the core logic of the pipeline, with each module representing a different component of the pipeline.
- `scripts/`: Contains helper scripts for tasks like creating the data and showing the artifacts.
- `configs/`: Contains the configuration files for the pipeline.
- `data/`: Contains the input data for the pipeline.
- `artifacts/`: Contains the output of the pipeline, such as the trained model and the evaluation artifacts.
- `tests/`: Contains the tests for the project.

This separation of concerns makes the project easy to understand, maintain, and extend.

## 3. Execution Flow

The pipeline is executed from the command line using the `src/main.py` script. This script orchestrates the entire pipeline, from data ingestion to model evaluation.

The execution flow is as follows:

1.  `main()` in `src/main.py` is called.
2.  `main()` calls `load_dataset()` from `src/data.py` to load the data.
3.  `main()` calls `detect_schema()` from `src/data.py` to detect the schema of the data.
4.  `main()` calls `train_valid_split()` from `src/data.py` to split the data into training and validation sets.
5.  `main()` calls `build_preprocessor()` from `src/preprocess.py` to build the preprocessing pipeline.
6.  `main()` calls `build_pipeline()` from `src/model.py` to build the final machine learning pipeline.
7.  `main()` calls `tune()` from `src/model.py` to train and tune the model.
8.  `main()` calls `evaluate_and_save()` from `src/evaluate.py` to evaluate the model and save the evaluation artifacts.
9.  `main()` calls `export_feature_importance()` from `src/evaluate.py` to save the feature importance.
10. `main()` calls `save_model()` from `src/utils.py` to save the trained model.

## 4. Data Ingestion and Preparation (`src/data.py`)

### `load_dataset(csv_path: str, target_col: str) -> pd.DataFrame`

- **Description:** This function is responsible for loading the data from a CSV file into a pandas DataFrame. It also performs some initial data validation checks.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `pd.read_csv`, `pd.Series`, `set`, `issubset`, `dropna`, `unique`.

### `detect_schema(df: pd.DataFrame, target_col: str) -> Dict[str, list]`

- **Description:** This function programmatically detects the numeric and categorical columns in the DataFrame. This is a crucial feature of the pipeline, as it makes it robust to changes in the input data. The schema is then used to apply the correct preprocessing steps to each column.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `select_dtypes`, `tolist`.

### `train_valid_split(df: pd.DataFrame, test_size: float, random_state: int, target_col: str)`

- **Description:** This function splits the data into training and validation sets using `sklearn.model_selection.train_test_split`. It uses stratified sampling (`stratify=df[target_col]`) to ensure that the distribution of the target variable is the same in both the training and validation sets. This is particularly important for classification tasks, especially when dealing with imbalanced datasets.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `train_test_split`.

## 5. Preprocessing (`src/preprocess.py`)

### `build_preprocessor(schema: Dict[str, List[str]], clip_outliers: bool) -> ColumnTransformer`

- **Description:** This function builds the preprocessing pipeline using `sklearn.compose.ColumnTransformer` and `sklearn.pipeline.Pipeline`. This approach allows for a modular and reusable preprocessing pipeline.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `SimpleImputer`, `RobustScaler`, `OneHotEncoder`, `Pipeline`, `ColumnTransformer`.

## 6. Model Training and Tuning (`src/model.py`)

### `build_pipeline(preprocessor, use_feature_selection: bool)`

- **Description:** This function builds the final machine learning pipeline by chaining the preprocessor and the model using `sklearn.pipeline.Pipeline`. This is a crucial step, as it encapsulates the entire workflow, from preprocessing to model training, into a single object. This prevents data leakage and makes the pipeline easier to use and deploy.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `Pipeline`, `SelectFromModel`, `LogisticRegression`.

### `tune(pipe, X, y, *, estimator_alias: str, params: Dict[str, list], n_iter: int, cv_splits: int, random_state: int) -> RandomizedSearchCV`

- **Description:** This function performs hyperparameter tuning using `sklearn.model_selection.RandomizedSearchCV`.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `RandomizedSearchCV`, `StratifiedKFold`.

## 7. Evaluation (`src/evaluate.py`)

### `evaluate_and_save(model, X, y, out_dir: str) -> dict`

- **Description:** This function evaluates the model's performance on the validation set and saves the evaluation artifacts to the output directory.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `roc_auc_score`, `average_precision_score`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_curve`, `precision_recall_curve`, `confusion_matrix`, `json.dump`, `plt.figure`, `plt.plot`, `plt.xlabel`, `plt.ylabel`, `plt.title`, `plt.legend`, `plt.tight_layout`, `plt.savefig`, `plt.close`.

### `export_feature_importance(model, feature_names, out_dir: str)`

- **Description:** This function extracts and saves the feature importance from the trained model. This is an important step for model interpretability, as it allows us to understand which features are most important for the model's predictions.
- **Called by:** `main()` in `src/main.py`.
- **Calls:** `hasattr`, `pd.DataFrame`, `to_csv`.

## 8. Artifacts

The pipeline generates the following artifacts:

- **`model.joblib`:** The trained `sklearn.pipeline.Pipeline` object, serialized using `joblib`. This file contains the entire pipeline, including the preprocessor and the trained model, and can be used to make predictions on new data.
- **`metrics.json`:** A JSON file containing the evaluation metrics for the model on the validation set. The metrics include ROC AUC, PR AUC, accuracy, precision, recall, and F1-score.
- **`cv_results.csv`:** A CSV file containing the results of the cross-validation from `RandomizedSearchCV`. This file can be used to analyze the performance of the different hyperparameter settings.
- **`best_params.json`:** A JSON file containing the best hyperparameters found during the hyperparameter tuning.
- **`schema.json`:** A JSON file containing the schema of the data used for training. This file can be used to validate new data before making predictions.
- **`roc_curve.png`, `pr_curve.png`, `confusion_matrix.png`:** PNG images of the ROC curve, precision-recall curve, and confusion matrix. These plots are useful for visualizing the model's performance.

## 9. Testing

The project includes an end-to-end test in `tests/test_pipeline.py` that runs the entire pipeline and checks that the expected artifacts are created. This test is crucial for ensuring the integrity of the pipeline and for preventing regressions.

## 10. Potential Improvements

While the project is in a good state, there are several areas where it could be improved:

- **Experiment Tracking:** Integrate an experiment tracking tool like [MLflow](https://mlflow.org/) or [Weights & Biases](https://wandb.ai/) to log the parameters, metrics, and artifacts for each run. This would make it easier to compare different experiments and to track the model's performance over time.
- **Data Validation:** Use a data validation library like [Great Expectations](https://greatexpectations.io/) or [Pandera](https://pandera.readthedocs.io/) to define and enforce data quality constraints. This would help to ensure the quality of the data and to prevent data-related issues in the pipeline.
- **CI/CD:** Set up a CI/CD pipeline using a tool like GitHub Actions or Jenkins to automate the testing and deployment of the pipeline. This would help to ensure that the pipeline is always in a deployable state and that new changes are automatically tested.
- **Model Serving:** The trained model can be served as a REST API using a web framework like Flask or FastAPI. This would allow other applications to easily consume the model's predictions.