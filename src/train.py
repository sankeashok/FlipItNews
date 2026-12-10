"""MLflow-tracked training and model selection pipeline for FlipItNews."""

import json
import time
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    MAX_FEATURES,
    METRICS_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.preprocessing import preprocess_text


def build_candidate_models() -> dict[str, Any]:
    """Return candidate classifiers to benchmark."""
    return {
        "NaiveBayes": MultinomialNB(),
        "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def build_vectorizers() -> dict[str, Any]:
    """Return text vectorization strategies to benchmark."""
    return {
        "BoW": CountVectorizer(max_features=MAX_FEATURES),
        "TFIDF": TfidfVectorizer(max_features=MAX_FEATURES),
    }


def train_and_track() -> dict[str, Any]:
    """Run full preprocessing, MLflow experiment tracking, and save best model bundle."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df["processed_article"] = df["Article"].apply(preprocess_text)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Category"])
    class_names = list(label_encoder.classes_)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["processed_article"],
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    best_f1 = -1.0
    best_run_info: dict[str, Any] = {}
    best_pipeline: Pipeline | None = None
    all_runs: list[dict[str, Any]] = []

    vectorizers = build_vectorizers()
    classifiers = build_candidate_models()

    for vec_name, vectorizer in vectorizers.items():
        for clf_name, classifier in classifiers.items():
            run_name = f"{vec_name}_{clf_name}"
            pipeline = Pipeline(
                [
                    ("vectorizer", vectorizer),
                    ("classifier", classifier),
                ]
            )

            with mlflow.start_run(run_name=run_name):
                start_t = time.perf_counter()
                pipeline.fit(X_train_text, y_train)
                train_time_s = round(time.perf_counter() - start_t, 3)

                y_pred = pipeline.predict(X_test_text)
                acc = float(accuracy_score(y_test, y_pred))
                prec = float(precision_score(y_test, y_pred, average="weighted"))
                rec = float(recall_score(y_test, y_pred, average="weighted"))
                f1 = float(f1_score(y_test, y_pred, average="weighted"))

                mlflow.log_param("vectorizer", vec_name)
                mlflow.log_param("classifier", clf_name)
                mlflow.log_param("max_features", MAX_FEATURES)
                mlflow.log_param("test_size", TEST_SIZE)

                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("precision_weighted", prec)
                mlflow.log_metric("recall_weighted", rec)
                mlflow.log_metric("f1_weighted", f1)
                mlflow.log_metric("train_time_seconds", train_time_s)

                mlflow.sklearn.log_model(
                    pipeline,
                    name="model",
                    serialization_format="cloudpickle",
                    pip_requirements=["scikit-learn", "numpy", "scipy"],
                )

                run_summary = {
                    "run_name": run_name,
                    "vectorizer": vec_name,
                    "classifier": clf_name,
                    "accuracy": round(acc, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1_weighted": round(f1, 4),
                    "train_time_seconds": train_time_s,
                }
                all_runs.append(run_summary)
                print(
                    f"[{run_name}] Accuracy: {acc:.4f} | F1: {f1:.4f} | Time: {train_time_s}s"
                )

                if f1 > best_f1:
                    best_f1 = f1
                    best_pipeline = pipeline
                    report = classification_report(
                        y_test, y_pred, target_names=class_names, output_dict=True
                    )
                    best_run_info = {
                        **run_summary,
                        "classes": class_names,
                        "classification_report": report,
                    }

    if best_pipeline is None:
        raise RuntimeError("No models were trained.")

    bundle = {
        "pipeline": best_pipeline,
        "label_encoder": label_encoder,
        "metadata": best_run_info,
    }
    joblib.dump(bundle, MODEL_PATH)

    metrics_payload = {
        "best_model": best_run_info,
        "all_runs": sorted(all_runs, key=lambda r: r["f1_weighted"], reverse=True),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nBest model saved to: {MODEL_PATH}")
    print(f"Metrics summary saved to: {METRICS_PATH}")
    return metrics_payload


if __name__ == "__main__":
    train_and_track()
