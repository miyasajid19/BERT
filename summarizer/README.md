# BART Summarizer

Fine-tuned `facebook/bart-base` on a reproducible subset of CNN/DailyMail 3.0.0 using the college NVIDIA H100 MIG GPU.

## Training
1. Open `summarizer_training.ipynb` in the college JupyterLab GPU environment.
2. Run all cells. The default run uses 20,000 training and 500 validation examples, one epoch, BF16 mixed precision, gradient checkpointing, and effective batch size 16. Source text is truncated to 512 tokens and summaries to 128 tokens; ROUGE evaluation runs once at the end to avoid repeated validation overhead.
3. The script exports `bart_summarizer_output/model/` and `bart_summarizer_output/metrics.json`.
4. Copy the exported model folder into this project as `model/`.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

The app automatically uses CUDA when available and otherwise falls back to CPU. Input is truncated to 512 tokens; generated summaries are controlled by the sidebar.

## Training results

| Metric | Score |
|---|---:|
| Training loss | 2.3090 |
| Validation loss | 1.8103 |
| ROUGE-1 | 42.3329 |
| ROUGE-2 | 19.8683 |
| ROUGE-L | 29.0829 |
| ROUGE-Lsum | 39.3914 |

These results are from the 500-example validation subset, not the full CNN/DailyMail validation split. Training used one epoch over 20,000 examples on the NVIDIA H100 3g.40gb MIG allocation.
