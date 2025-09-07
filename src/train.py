import os, joblib, mlflow, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from src.preprocessing import build_preprocess_pipeline, split_X_y, ensure_columns
from src.logger import get_logger

logger = get_logger("train")

DATA_PATH = "data/titanic_train.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df = ensure_columns(df)
    X, y = split_X_y(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pre = build_preprocess_pipeline()
    clf = LogisticRegression(max_iter=200, n_jobs=None)

    pipe = Pipeline([("pre", pre), ("clf", clf)])

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment("titanic_experiment")

    with mlflow.start_run(run_name="logreg"):
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        logger.info(f"Accuracy={acc:.4f} F1={f1:.4f}")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1", f1)
        mlflow.sklearn.log_model(pipe, "model")
        joblib.dump(pipe, MODEL_PATH)
        mlflow.log_artifact(MODEL_PATH)

    logger.info(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
