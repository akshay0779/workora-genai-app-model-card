# Gen AI App with a Model Card — Workora GenAI Internship (Task 7)

This capstone repository wraps the guarded Help-Desk RAG assistant into a **Gradio web application** (`app.py`) alongside a standardized **Model Card** (`MODEL_CARD.md`).

## Quick Launch in Google Colab (Generates Public Gradio URL)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akshay0779/workora-genai-app-model-card/blob/main/notebooks/launch_gradio_colab.ipynb)

Direct Colab URL:
`https://colab.research.google.com/github/akshay0779/workora-genai-app-model-card/blob/main/notebooks/launch_gradio_colab.ipynb`

## Features
- **Gradio UI (`app.py`):**
  - **Assistant Tab:** Question input, clickable example prompts (valid queries, prompt injection, off-topic, out-of-scope), grounded answers with `[KB-XX]` citations, guardrail status, and retrieved source snippets.
  - **Model Card Tab:** Renders `MODEL_CARD.md` directly inside the web app for user transparency.
- **Dual Runtime Modes:**
  - `USE_HF_MODELS=1` — Runs `sentence-transformers/all-MiniLM-L6-v2` + `Qwen/Qwen2.5-0.5B-Instruct` (for Colab / Hugging Face Spaces).
  - `USE_HF_MODELS=0` (default) — Runs deterministic BM25 + grounded extractive mode locally with zero model downloads.
- **Model Card (`MODEL_CARD.md`):** Documents architecture, intended use, out-of-scope boundaries, corpus provenance, safety checks, and limitations.

## Run Locally & Test
```bash
python -m unittest discover -s tests -v
python app.py
```
