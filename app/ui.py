"""Streamlit interactive UI for FlipItNews NLP classification."""

import json
import os
from typing import Any

import joblib
import pandas as pd
import requests
import streamlit as st

from src.config import METRICS_PATH, MODEL_PATH
from src.preprocessing import preprocess_text

API_URL = os.getenv("API_URL", "").strip()

SAMPLE_ARTICLES = {
    "Business": (
        "Global equity markets rallied on Thursday after central bank officials signaled "
        "a pause in interest rate hikes, boosting investor confidence across banking, "
        "retail, and manufacturing stocks."
    ),
    "Technology": (
        "Semiconductor manufacturers unveiled next-generation AI accelerator chips built "
        "on a 2-nanometer process, promising double the compute efficiency for cloud "
        "data centers and edge devices."
    ),
    "Sports": (
        "The national cricket team sealed a thrilling five-wicket victory in the final "
        "over of the championship match after an unbeaten century from the captain."
    ),
    "Politics": (
        "Parliamentary lawmakers debated the new fiscal budget bill today, focusing on "
        "infrastructure spending, tax reforms, and renewable energy subsidies."
    ),
    "Entertainment": (
        "The acclaimed independent film swept four major awards at the international "
        "cinema festival, earning praise for its screenplay and orchestral score."
    ),
}


st.set_page_config(
    page_title="FlipItNews article classifier",
    page_icon=":material/newspaper:",
    layout="wide",
)


@st.cache_resource(max_entries=1)
def load_local_bundle() -> dict[str, Any] | None:
    """Load the trained model bundle from disk for standalone inference."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=60, max_entries=1)
def load_metrics() -> dict[str, Any] | None:
    """Load MLflow benchmark metrics from artifacts/metrics.json."""
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_article(text: str) -> dict[str, Any]:
    """Predict category via FastAPI when API_URL is configured, else local model."""
    if API_URL:
        resp = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=10)
        resp.raise_for_status()
        return resp.json()

    bundle = load_local_bundle()
    if bundle is None:
        raise FileNotFoundError(
            "Model artifact not found. Run `python -m src.train` first."
        )

    cleaned = preprocess_text(text)
    if not cleaned:
        raise ValueError("Input text has no valid alphabetic tokens after preprocessing.")

    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]
    model_name = bundle.get("metadata", {}).get("run_name", "unknown")

    pred_idx = int(pipeline.predict([cleaned])[0])
    category = str(label_encoder.inverse_transform([pred_idx])[0])

    if hasattr(pipeline, "predict_proba"):
        probs_arr = pipeline.predict_proba([cleaned])[0]
        probs = {
            str(cls): round(float(p), 4)
            for cls, p in zip(label_encoder.classes_, probs_arr)
        }
        confidence = round(float(max(probs_arr)), 4)
    else:
        probs = {
            str(cls): (1.0 if str(cls) == category else 0.0)
            for cls in label_encoder.classes_
        }
        confidence = 1.0

    return {
        "category": category,
        "confidence": confidence,
        "probabilities": probs,
        "model_name": model_name,
    }


st.title(":material/newspaper: FlipItNews article classifier")
st.caption(
    "End-to-end NLP MLOps pipeline classifying news articles into Business, "
    "Entertainment, Politics, Sports, or Technology."
)

if "article_input" not in st.session_state:
    st.session_state.article_input = SAMPLE_ARTICLES["Business"]

sample_choice = st.segmented_control(
    "Load a sample article",
    options=list(SAMPLE_ARTICLES.keys()),
    default="Business",
)
if sample_choice and st.button(
    "Insert sample text",
    icon=":material/content_paste:",
    width="content",
):
    st.session_state.article_input = SAMPLE_ARTICLES[sample_choice]

col_input, col_output = st.columns([3, 2], gap="large")

with col_input, st.container(border=True):
    st.subheader("Article input")
    with st.form("classify_form"):
        article_text = st.text_area(
            "News article text",
            value=st.session_state.article_input,
            height=220,
            placeholder="Paste a news article (minimum 10 characters)...",
        )
        submitted = st.form_submit_button(
            "Classify article",
            icon=":material/analytics:",
            type="primary",
            width="stretch",
        )

with col_output, st.container(border=True):
    st.subheader("Prediction results")
    if submitted:
        if len(article_text.strip()) < 10:
            st.warning(
                "Please enter at least 10 characters of news text.",
                title="Input too short",
            )
        else:
            try:
                result = predict_article(article_text)
                m1, m2 = st.columns(2)
                m1.metric("Predicted category", result["category"])
                m2.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
                st.caption(f"Served by model: `{result['model_name']}`")

                prob_df = pd.DataFrame(
                    {
                        "Category": list(result["probabilities"].keys()),
                        "Probability": list(result["probabilities"].values()),
                    }
                ).set_index("Category")
                st.bar_chart(prob_df, width="stretch")
            except (requests.RequestException, FileNotFoundError, ValueError) as exc:
                st.error(f"Prediction failed: {exc}", title="Inference error")
    else:
        st.info(
            "Click **Classify article** to view the predicted category and class probabilities.",
            title="Ready for inference",
        )

st.divider()
st.subheader(":material/leaderboard: MLflow model benchmark leaderboard")
metrics_data = load_metrics()
if metrics_data and "all_runs" in metrics_data:
    runs_df = pd.DataFrame(metrics_data["all_runs"])
    st.dataframe(runs_df, width="stretch", hide_index=True)
else:
    st.info(
        "No benchmark metrics found yet. Run `python -m src.train` to train models and log MLflow runs.",
        title="Training required",
    )
