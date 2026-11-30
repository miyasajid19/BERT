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

