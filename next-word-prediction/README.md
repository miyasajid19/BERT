# BERT Iterative Text Continuation

A small research project that fine-tunes **BERT-base-uncased** as a masked language model (MLM) on WikiText-2 and uses repeated masked-token prediction to experiment with text continuation.

> **Research note:** BERT is bidirectional, not autoregressive. This project demonstrates an iterative MLM-based continuation strategy; it is not expected to match the coherence or long-form generation quality of a causal language model.

## Features

- Fine-tune BERT-base-uncased on WikiText-2.
- Train for three epochs using a CUDA GPU.
- Generate continuations with greedy decoding or top-k sampling.
- Tune maximum generated tokens, temperature, top-k, and repetition penalty.
- Optionally stop when sentence-ending punctuation is generated.
- Run inference locally through a Streamlit interface.

## Training data and configuration

| Setting | Value |
|---|---|
| Base model | `bert-base-uncased` |
| Dataset | `Salesforce/wikitext-2-raw-v1` (WikiText-2 raw) |
| Objective | Masked language modeling (15% masking probability) |
| Epochs | 3 |
| Sequence block size | 128 tokens |
| Learning rate | `5e-5` |
| Weight decay | `0.01` |
| Effective batch | 16 per device × 2 gradient accumulation steps |

The notebook tokenizes the non-empty text, concatenates and groups tokens into fixed-size blocks, then trains with Hugging Face `Trainer` and `DataCollatorForLanguageModeling`.

## Training results

The completed three-epoch GPU run reported:

- Training runtime: approximately **82.48 seconds**.
- Validation loss: **1.7398**.
- MLM perplexity: **5.6964**.
- Parameter count: approximately **109.5 million**.

These are masked-language-model evaluation metrics, not a direct measure of open-ended generation quality.

## Local setup

Use Python 3.10+ in a virtual environment. Install the runtime packages:

```bash
pip install torch transformers streamlit
```

The training notebook additionally requires:

```bash
pip install datasets accelerate jupyter
```

The trained model must be available in the local `model/` directory before starting the app. Launch Streamlit from this project directory:

```bash
python -m streamlit run app.py
```

By default, Streamlit serves the app at `http://localhost:8501`.

