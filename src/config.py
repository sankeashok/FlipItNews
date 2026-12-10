"""Central configuration and paths for the FlipItNews MLOps pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "flipitnews-data.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MLFLOW_TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT_NAME = "FlipItNews_NLP_Classification"

RANDOM_STATE = 42
TEST_SIZE = 0.25
MAX_FEATURES = 5000
CATEGORIES = ["Business", "Entertainment", "Politics", "Sports", "Technology"]
