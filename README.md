# slm-125m-pretraining

A 125M-parameter Llama-style language model for legal and financial text, pretrained from scratch on [Modal](https://modal.com).

## Model

Defined in `config.py` and `model.py`:
- 12 layers, hidden size 768, 12 heads, SwiGLU (inner size 3072)
- RoPE, RMSNorm, tied embeddings
- 16,384-token vocabulary, 1,024-token context

## Data

Streamed from Hugging Face, then cleaned, deduplicated and tokenized:
- US case law ([HFforLegal/case-law](https://huggingface.co/datasets/HFforLegal/case-law))
- SEC filings ([PleIAs/SEC](https://huggingface.co/datasets/PleIAs/SEC))
- Educational web text ([HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu))

## Files

| File | What it does |
|---|---|
| `config.py` | The single source of truth for paths, model shape, data mix and thresholds |
| `cleaning.py`, `dedup.py` | Document cleaning (including an OCR-noise gate) and exact plus near-duplicate removal |
| `modal_app.py` | Phases 0–4: measure, clean, dedup, train the tokenizer, tokenize |
| `pretrain_app.py`, `train_loop.py` | Phase 5: DDP pretraining on 8×H100 (AdamW, warmup + cosine, grad clipping) |
| `model.py`, `check_model_app.py` | A from-scratch model implementation, checked against `transformers`' Llama |
| `results/metrics.jsonl` | Training curve (loss, LR, throughput, cost) |

## Result

The run took 4,769 steps, and final validation loss was **2.62**. `results/metrics.jsonl` logs the cost to date at every step.

## Run

```bash
pip install modal && modal setup
modal secret create huggingface-token HF_TOKEN=<your token>
modal run modal_app.py::<phase>
modal run pretrain_app.py::dryrun     # 1×H100 smoke test
modal run pretrain_app.py::pretrain   # full run
```

Set `HF_REPO` in `config.py` to your own Hugging Face namespace before pushing.
