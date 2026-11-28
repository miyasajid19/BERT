# BERT Sentiment Analyzer

A GPU-accelerated BERT fine-tuning project for binary sentiment classification on IMDb reviews. The trained model was fine-tuned on an NVIDIA H100 GPU and is saved locally for inference.

## Hardware and model

Training used an NVIDIA H100 80GB HBM3 MIG 3g.40gb GPU with BF16 mixed precision. The application automatically uses CUDA when available and otherwise runs inference on CPU.

## Setup (Windows PowerShell)

Run these commands from this folder. Python 3.12 is recommended for the pinned package set.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m ipykernel install --user --name bert-sentiment --display-name "Python 3.12 (BERT Sentiment)"
```

Verify CUDA before running GPU workloads:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Launch the Streamlit application

Install the project dependencies, then start the app:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens the BERT Sentiment Analyzer in your browser. It loads the fine-tuned model directly from `artifacts/bert-imdb-sentiment/`; no retraining or model download is needed.

## Launch the training notebook

```powershell
jupyter lab --ip=127.0.0.1 --port=8888 --no-browser
```

Open `bert_sentiment_analyzer.ipynb` and select the `Python 3.12 (BERT Sentiment)` kernel. The notebook documents the H100 training run and evaluation.

## Outputs

Training creates the following local-only files, which are excluded from Git because model weights are large:

- `artifacts/bert-imdb-sentiment/` - fine-tuned model and tokenizer
- `artifacts/metrics/evaluation_metrics.json` - held-out test metrics and confusion matrix
- `artifacts/metrics/training_history.json` - per-epoch training and validation history

## Model evaluation

The saved model achieved 92.12% accuracy and 92.24% F1 on the official 25,000-review IMDb test split. These are the recorded results from the completed training notebook. Model weights and generated artifacts are intentionally excluded from this repository; run the notebook to recreate them before launching the app.

