# FlipItNews — End-to-End NLP MLOps Pipeline

Production-ready multi-class news categorization system built on the FlipItNews dataset (2,225 articles across `Business`, `Entertainment`, `Politics`, `Sports`, and `Technology`).

## Live Deployments
- **Web UI (Vercel):** https://flipitnews-web.vercel.app/
- **REST API (Render):** https://flipitnews-api.onrender.com/
- **Swagger API Docs:** https://flipitnews-api.onrender.com/docs

## Architecture Overview

- **NLP Preprocessing (`src/preprocessing.py`):** Non-letter removal, tokenization, stopword filtering, and lemmatization with offline-safe fallbacks.
- **Experiment Tracking & Model Selection (`src/train.py`):** Benchmarks **Bag of Words** vs **TF-IDF** across **Multinomial Naive Bayes**, **Decision Tree**, **K-Nearest Neighbors**, and **Random Forest** (8 runs) in **MLflow** (`mlflow.db`), exporting the top-performing pipeline to `artifacts/best_model.joblib`.
- **REST API (`app/api.py`):** FastAPI service with `/health`, `/model-info`, `/predict`, and `/predict/batch` endpoints + Pydantic validation.
- **Interactive UI (`app/ui.py`):** Streamlit web application with sample article quick-fill, live classification confidence, probability distribution chart, and MLflow benchmark leaderboard.
- **Containerization (`Dockerfile`, `Dockerfile.ui`, `docker-compose.yml`):** Multi-service orchestration for API (`:8000`), Streamlit UI (`:8501`), and MLflow Tracking UI (`:5000`).
- **CI/CD (`.github/workflows/ci-cd.yml`):** Automated Ruff linting, model training, Pytest suite, and Docker image builds on every push/PR to `main`.

---

## Quickstart (Local)

```bash
# 1. Create virtual environment & install dependencies
uv venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt

# 2. Run training & MLflow tracking
python -m src.train

# 3. Run unit & API tests
pytest -v

# 4. Start FastAPI server (Terminal 1)
uvicorn app.api:app --host 0.0.0.0 --port 8000

# 5. Start Streamlit UI (Terminal 2)
streamlit run app/ui.py --server.port 8501

# 6. View MLflow Tracking UI (Terminal 3)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Docker Compose Deployment

```bash
docker compose up --build
```
- **FastAPI Docs:** http://localhost:8000/docs
- **Streamlit UI:** http://localhost:8501
- **MLflow UI:** http://localhost:5000

---

## Project Structure

```text
FlipItNews/
├── .github/workflows/ci-cd.yml
├── app/
│   ├── api.py
│   └── ui.py
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   └── train.py
├── tests/
│   ├── test_api.py
│   └── test_preprocessing.py
├── artifacts/
├── Dockerfile
├── Dockerfile.ui
├── docker-compose.yml
├── requirements.txt
└── flipitnews-data.csv
```
