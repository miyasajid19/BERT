from pathlib import Path
import torch
import torch.nn.functional as F
import streamlit as st
from transformers import AutoModelForMaskedLM, AutoTokenizer

st.set_page_config(page_title="BERT Text Continuation", page_icon="🧠", layout="wide")
MODEL_DIR = Path(__file__).parent / "model"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_DIR, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return tokenizer, model.to(device).eval(), device

def generate(prompt, tokenizer, model, device, max_tokens, strategy, top_k, temperature, repetition_penalty, stop_punctuation):
    token_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    cls = torch.tensor([[tokenizer.cls_token_id]], device=device)
    ids = torch.cat([cls, token_ids], dim=1)
    generated = []
    end_ids = {tokenizer.convert_tokens_to_ids(p) for p in [".", "!", "?"]}
    end_ids.discard(tokenizer.unk_token_id)
    stop_reason = "Maximum token limit reached"
    for _ in range(max_tokens):
        context = ids[:, -510:]
        masked = torch.cat([context, torch.tensor([[tokenizer.mask_token_id]], device=device)], dim=1)
        with torch.no_grad():
            logits = model(input_ids=masked, attention_mask=torch.ones_like(masked)).logits[0, -1].clone()
        for special_id in tokenizer.all_special_ids:
            logits[special_id] = -torch.inf
        for token_id in set(ids[0].tolist()):
            if token_id not in tokenizer.all_special_ids:
                logits[token_id] = logits[token_id] / repetition_penalty if logits[token_id] > 0 else logits[token_id] * repetition_penalty
        if strategy == "Greedy":
            token_id = int(logits.argmax())
        else:
            scores = logits / max(temperature, 0.05)
            values, indices = torch.topk(scores, min(top_k, scores.numel()))
            token_id = int(indices[torch.multinomial(F.softmax(values, dim=-1), 1)])
        generated.append(token_id)
        ids = torch.cat([ids, torch.tensor([[token_id]], device=device)], dim=1)
        if stop_punctuation and len(generated) >= 2 and token_id in end_ids:
            stop_reason = "Sentence-ending punctuation predicted"
            break
    continuation = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return (prompt.rstrip() + " " + continuation).strip(), continuation, len(generated), stop_reason

st.title("🧠 BERT Iterative Text Continuation")
st.caption("Fine-tuned BERT Masked Language Model · WikiText-2 · H100 training")
with st.sidebar:
    st.header("Generation settings")
    max_tokens = st.slider("Maximum new tokens", 5, 60, 20)
    strategy = st.selectbox("Decoding strategy", ["Greedy", "Top-k sampling"])
    top_k = st.slider("Top-k candidates", 2, 50, 10, disabled=strategy == "Greedy")
    temperature = st.slider("Temperature", 0.2, 2.0, 0.8, 0.1, disabled=strategy == "Greedy")
    repetition_penalty = st.slider("Repetition penalty", 1.0, 2.0, 1.15, 0.05)
    stop_punctuation = st.checkbox("Stop on sentence punctuation", True)
prompt = st.text_area("Starting text", "The capital of France is", height=110)
if st.button("Generate continuation", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Enter a starting phrase.")
    else:
        try:
            tokenizer, model, device = load_model()
            with st.spinner("Predicting continuation..."):
                full, continuation, count, reason = generate(prompt.strip(), tokenizer, model, device, max_tokens, strategy, top_k, temperature, repetition_penalty, stop_punctuation)
            st.subheader("Generated text")
            st.markdown(f"> {full}")
            a, b = st.columns(2)
            a.metric("Generated tokens", count)
            b.metric("Inference device", str(device).upper())
            st.caption(reason)
            with st.expander("Continuation only"):
                st.write(continuation)
        except Exception as exc:
            st.error(f"Model loading or generation failed: {exc}")
st.divider()
st.caption("Research note: BERT is bidirectional, not autoregressive. Repeated masked-token prediction is an experimental continuation strategy and can be less coherent than a causal language model.")
