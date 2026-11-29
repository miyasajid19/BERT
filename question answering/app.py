from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
RESULTS_FILE = MODEL_DIR / "evaluation_results.json"

st.set_page_config(page_title="BERT Question Answering", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem;}
.hero {padding: 1.6rem 1.8rem; border: 1px solid rgba(120,140,170,.25);
       border-radius: 18px; background: linear-gradient(120deg, rgba(45,95,160,.12), rgba(20,160,150,.08));}
.muted {color: #8b95a7; font-size: .94rem;}
div[data-testid="stTextArea"] textarea {border-radius: 12px;}
div[data-testid="stButton"] button {border-radius: 10px; min-height: 2.8rem; font-weight: 650;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the fine-tuned BERT model...")
def load_qa_model(model_path: str):
    path = Path(model_path)
    if not path.exists() or not (path / "config.json").exists():
        raise FileNotFoundError(f"Trained model not found at {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device

def load_threshold() -> float:
    try:
        return float(json.loads(RESULTS_FILE.read_text(encoding="utf-8")).get("best_no_answer_threshold", 0.0))
    except (OSError, ValueError, TypeError):
        return 0.0

def answer_question(context: str, question: str, tokenizer: Any, model: Any,
                    device: torch.device, threshold: float, max_answer_tokens: int = 30):
    encoded = tokenizer(
        question.strip(), context, truncation="only_second", max_length=384,
        stride=128, return_overflowing_tokens=True, return_offsets_mapping=True,
        padding="max_length", return_tensors="pt"
    )
    offsets = encoded.pop("offset_mapping").tolist()
    encoded.pop("overflow_to_sample_mapping", None)
    sequence_ids = [encoded.sequence_ids(i) for i in range(len(offsets))]
    model_inputs = {key: value.to(device) for key, value in encoded.items()}

    with torch.inference_mode():
        output = model(**model_inputs)

    best = {"text": "", "score": float("-inf"), "confidence": 0.0}
    null_score = float("inf")

    for feature_index, feature_offsets in enumerate(offsets):
        start_logits = output.start_logits[feature_index].float()
        end_logits = output.end_logits[feature_index].float()
        cls_index = int(torch.argmax(
            (encoded["input_ids"][feature_index] == tokenizer.cls_token_id).int()
        ).item())
        null_score = min(null_score, float(start_logits[cls_index] + end_logits[cls_index]))
        start_probs = torch.softmax(start_logits, dim=-1)
        end_probs = torch.softmax(end_logits, dim=-1)
        start_candidates = torch.topk(start_logits, k=min(20, len(start_logits))).indices.tolist()
        end_candidates = torch.topk(end_logits, k=min(20, len(end_logits))).indices.tolist()

        for start in start_candidates:
            for end in end_candidates:
                if end < start or end - start + 1 > max_answer_tokens:
                    continue
                if sequence_ids[feature_index][start] != 1 or sequence_ids[feature_index][end] != 1:
                    continue
                start_char, end_char = feature_offsets[start][0], feature_offsets[end][1]
                if end_char <= start_char:
                    continue
                score = float(start_logits[start] + end_logits[end])
                if score > best["score"]:
                    best = {
                        "text": context[start_char:end_char].strip(),
                        "score": score,
                        "confidence": float(start_probs[start] * end_probs[end]),
                    }

    score_difference = null_score - best["score"]
    no_answer = not best["text"] or score_difference > threshold
    return {
        "answer": "" if no_answer else best["text"],
        "no_answer": no_answer,
        "confidence": best["confidence"],
        "score_difference": score_difference,
    }

st.markdown("""
<div class="hero">
  <h1 style="margin:0 0 .4rem 0;">🧠 BERT Question Answering</h1>
  <div class="muted">Ask questions about your text. BERT extracts answers directly from the supplied context.</div>
</div>
""", unsafe_allow_html=True)

if not (MODEL_DIR / "config.json").exists():
    st.error(f"Model files are missing. Expected the trained model at: {MODEL_DIR}")
    st.info("The application is ready, but it needs the GPU-trained model exported from the remote training server.")
    st.stop()

try:
    tokenizer, model, device = load_qa_model(str(MODEL_DIR))
except Exception as exc:
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.subheader("Model information")
    st.write("Architecture: BERT-base-uncased")
    st.write(f"Inference device: {device}")
    st.write("Model directory: model/")
    if RESULTS_FILE.exists():
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        st.metric("Validation F1", f"{results.get('validation_f1_percent', 'N/A')}%")
        st.metric("Validation Exact Match", f"{results.get('validation_exact_match_percent_at_best_f1_threshold', 'N/A')}%")
        st.caption(f"Dataset: {results.get('dataset', 'SQuAD 2.0')} · Epochs: {results.get('epochs', 'N/A')}")

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.subheader("Your context")
    context = st.text_area(
        "Paste the passage or document text", height=330,
        placeholder="The Eiffel Tower is located in Paris, France. It was completed in 1889...",
        label_visibility="collapsed",
    )
with right:
    st.subheader("Your question")
    question = st.text_area(
        "Ask a question about the context", height=150,
        placeholder="Where is the Eiffel Tower located?",
        label_visibility="collapsed",
    )
    max_tokens = st.slider("Maximum answer length (tokens)", 5, 50, 30)
    threshold = st.number_input(
        "No-answer threshold", value=load_threshold(), step=0.25,
        help="Loaded from validation threshold tuning.",
    )
    ask = st.button("Find answer", type="primary", use_container_width=True)

if ask:
    if not context.strip() or not question.strip():
        st.warning("Enter both a context and a question.")
    else:
        with st.spinner("Reading the context and finding the answer..."):
            try:
                result = answer_question(context, question, tokenizer, model, device, threshold, max_tokens)
            except Exception as exc:
                st.exception(exc)
                st.stop()

        st.divider()
        st.subheader("Answer")
        if result["no_answer"]:
            st.warning("I couldn't find a supported answer in the supplied context.")
        else:
            st.success(result["answer"])
            st.caption(f"Span confidence (not a calibrated probability): {result['confidence']:.4f}")
        with st.expander("Prediction diagnostics"):
            st.write(f"Null-vs-answer score difference: {result['score_difference']:.4f}")
            st.write(f"Decision threshold: {threshold:.4f}")
