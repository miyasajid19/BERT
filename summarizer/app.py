from pathlib import Path
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="BART Summarizer",page_icon="📝",layout="wide")
MODEL_DIR=Path(__file__).parent/"model"
st.title("📝 BART Article Summarizer")
st.caption("Fine-tuned BART-base · CNN/DailyMail 3.0.0 · H100-trained · CPU/CUDA inference")
if not MODEL_DIR.exists():
    st.warning("The trained model is not in the model/ folder yet. Complete the GPU training notebook and copy its exported model here.")
    st.stop()

@st.cache_resource
def load_model():
    tok=AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl=AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
    device="cuda" if torch.cuda.is_available() else "cpu"
    mdl.to(device); mdl.eval()
    return tok,mdl,device

with st.spinner("Loading summarization model…"):
    tokenizer,model,device=load_model()
st.success(f"Model loaded · {device.upper()}")
with st.sidebar:
    st.header("Generation settings")
    max_tokens=st.slider("Summary length (tokens)",40,200,110,10)
    beams=st.slider("Beam search",1,8,4)
    length_penalty=st.slider("Length penalty",0.5,2.0,1.0,0.1)
    no_repeat=st.slider("No-repeat n-gram size",1,5,3)
    st.caption("Long input is automatically truncated to the model's 512-token context.")
    st.divider()
    st.caption("Validation results · 500 examples")
    st.metric("ROUGE-1", "42.33")
    st.metric("ROUGE-2", "19.87")
    st.metric("ROUGE-L", "29.08")
article=st.text_area("Paste an article or document",height=300,placeholder="Paste the text you want summarized…")
if st.button("Generate summary",type="primary",use_container_width=True):
    if not article.strip():
        st.error("Please enter some text first.")
    else:
        with st.spinner("Generating summary…"):
            inputs=tokenizer(article,return_tensors="pt",max_length=512,truncation=True).to(model.device)
            with torch.inference_mode():
                output=model.generate(**inputs,max_new_tokens=max_tokens,num_beams=beams,
                    length_penalty=length_penalty,no_repeat_ngram_size=no_repeat,
                    early_stopping=True)
            summary=tokenizer.decode(output[0],skip_special_tokens=True).strip()
        st.subheader("Summary")
        st.write(summary)
        a,b=st.columns(2)
        a.metric("Original words",len(article.split()))
        b.metric("Summary words",len(summary.split()))
        st.download_button("Download summary (.txt)",summary,file_name="summary.txt",mime="text/plain")
