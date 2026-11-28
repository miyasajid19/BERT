from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "artifacts" / "bert-imdb-sentiment"
MAX_LENGTH = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="BERT Sentiment Analyzer", page_icon="🎬", layout="wide")
st.title("BERT Sentiment Analyzer")
st.caption("IMDb-trained BERT model · Binary sentiment classification")

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model

def predict_sentiment(text: str, tokenizer, model) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Review text must not be empty.")
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(DEVICE)
    with torch.inference_mode():
        logits = model(**inputs).logits
    probabilities = torch.softmax(logits.float(), dim=-1)[0]
    index = int(probabilities.argmax())
    labels = model.config.id2label
    return {
        "sentiment": labels[index],
        "confidence": float(probabilities[index]),
        "negative": float(probabilities[0]),
        "positive": float(probabilities[1]),
    }

if not MODEL_DIR.is_dir():
    st.error(f"Trained model not found: {MODEL_DIR}")
    st.stop()
try:
    tokenizer, model = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("Model information")
    st.write("**Architecture:** BERT Base Uncased")
    st.write("**Dataset:** IMDb movie reviews")
    st.write(f"**Inference device:** {DEVICE}")
    if DEVICE.type == "cuda":
        st.write(f"**GPU:** {torch.cuda.get_device_name(0)}")
    st.caption("Loaded from this project's local artifacts folder.")

single_tab, batch_tab = st.tabs(["Single review", "Batch CSV analysis"])
with single_tab:
    st.subheader("Analyze a movie review")
    st.write("Enter a review to estimate whether its sentiment is positive or negative.")
    sample = st.selectbox("Try an example", ["Write my own review", "Positive example", "Negative example"])
    examples = {
        "Positive example": "A wonderful film with excellent performances and a moving story.",
        "Negative example": "The movie was boring, poorly written, and disappointing.",
    }
    review = st.text_area("Review text", value=examples.get(sample, ""), placeholder="Paste a movie review here...", height=170, key="single_review")
    if st.button("Analyze sentiment", type="primary", key="analyze_single"):
        if not review.strip():
            st.warning("Enter a review before running the analysis.")
        else:
            try:
                result = predict_sentiment(review, tokenizer, model)
                left, right = st.columns([1, 1])
                with left:
                    st.metric("Predicted sentiment", result["sentiment"].upper())
                    st.metric("Model confidence", f'{result["confidence"]:.2%}')
                with right:
                    fig = go.Figure(go.Bar(
                        x=[result["negative"], result["positive"]],
                        y=["Negative", "Positive"],
                        orientation="h",
                        text=[f'{result["negative"]:.1%}', f'{result["positive"]:.1%}'],
                        textposition="auto",
                        marker_color=["#E07868", "#39A98A"],
                    ))
                    fig.update_layout(title="Class probabilities", xaxis_title="Probability", xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis_title=None, height=230, margin=dict(l=10, r=10, t=45, b=35))
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

with batch_tab:
    st.subheader("Analyze multiple reviews")
    st.write("Upload a CSV file containing a column named text.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            input_data = pd.read_csv(uploaded_file)
            if "text" not in input_data.columns:
                st.error("The uploaded CSV must contain a column named text.")
            elif input_data.empty:
                st.warning("The uploaded CSV has no rows to analyze.")
            else:
                st.write(f"Loaded **{len(input_data):,}** reviews.")
                if st.button("Analyze CSV", type="primary", key="analyze_batch"):
                    progress = st.progress(0, text="Analyzing reviews...")
                    results = []
                    total = len(input_data)
                    for index, value in enumerate(input_data["text"].fillna("")):
                        if not str(value).strip():
                            results.append({"sentiment": "UNKNOWN", "confidence": 0.0, "negative": 0.0, "positive": 0.0})
                        else:
                            results.append(predict_sentiment(str(value), tokenizer, model))
                        progress.progress((index + 1) / total, text=f"Analyzed {index + 1:,} of {total:,} reviews")
                    output = pd.concat([input_data.reset_index(drop=True), pd.DataFrame(results)], axis=1)
                    st.success("Batch analysis completed.")
                    st.dataframe(output, use_container_width=True)
                    st.download_button("Download analyzed CSV", data=output.to_csv(index=False).encode("utf-8"), file_name="sentiment_results.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not process the uploaded CSV: {exc}")
