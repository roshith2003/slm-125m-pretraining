"""Phase 5: pretraining on Modal GPUs. Separate app so modal_app.py stays as the brief gives it.

  modal run pretrain_app.py::dryrun     # 1xH100, random tokens, ~40 steps: checks code + throughput
  modal run pretrain_app.py::pretrain   # 8xH100, full run (Option A: config.TARGET_TOKENS = 2.5B)
"""

from __future__ import annotations

import modal

import config

app = modal.App(f"{config.PROJECT}-pretrain")

# Modal on-demand H100 list price per GPU-hour (check modal.com/pricing before a big run).
H100_USD_PER_HOUR = 3.95

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")  # Triton (torch.compile) builds a small C launcher
    .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4")
    .add_local_python_source("config", "train_loop")
)

volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
VOLUMES = {config.DATA_ROOT: volume}


def _launch(n_gpus: int, extra: list[str], copy_data: bool) -> int:
    import os
    import shutil
    import subprocess
    import time

    os.environ["SLM_START_TIME"] = str(time.time())
    data_dir = "/tmp/tokens"
    if copy_data:
        t = time.time()
        shutil.copytree(config.TOKENS_DIR, data_dir, dirs_exist_ok=True)
        print(f"copied tokens to local disk in {time.time() - t:.0f}s")
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpus}", "-m", "train_loop",
           "--data-dir", data_dir, "--usd-per-hour", str(H100_USD_PER_HOUR * n_gpus), *extra]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    volume.commit()
    return rc


@app.function(image=gpu_image, gpu="H100", volumes=VOLUMES, timeout=60 * 30,
              cpu=4.0, memory=32_768)
def dryrun_1x(max_steps: int = 40, micro_batch: int = 64, compile: bool = True) -> int:
    extra = ["--dry-run", "--max-steps", str(max_steps), "--micro-batch", str(micro_batch)]
    if not compile:
        extra.append("--no-compile")
    return _launch(1, extra, copy_data=False)


# Hard wall-clock cap derived from the budget, on top of the in-loop budget guard.
_PRETRAIN_TIMEOUT = int(config.BUDGET_CAP_USD / (H100_USD_PER_HOUR * config.PRETRAIN_GPU_COUNT) * 3600)


@app.function(image=gpu_image, gpu=f"{config.PRETRAIN_GPU}:{config.PRETRAIN_GPU_COUNT}",
              volumes=VOLUMES, timeout=_PRETRAIN_TIMEOUT, cpu=16.0, memory=65_536,
              retries=modal.Retries(max_retries=1, initial_delay=0.0))
def pretrain_8x(micro_batch: int = 64, total_tokens: int = config.TARGET_TOKENS) -> int:
    extra = ["--micro-batch", str(micro_batch), "--total-tokens", str(total_tokens)]
    return _launch(config.PRETRAIN_GPU_COUNT, extra, copy_data=True)


MODEL_CARD = """---
license: apache-2.0
language: en
tags: [legal, finance, llama, pretraining, small-language-model]
---
# slm-125m-base

A 125.8M-parameter Llama-style base model, pretrained from scratch on ~2.5B tokens of
legal and financial text (US case law, SEC filings) plus a small slice of FineWeb-Edu.

- Architecture: 12 layers, 768 hidden, 12 heads, SwiGLU, RoPE, tied embeddings, 1024 context
- Tokenizer: 16,384-token byte-level BPE trained on the same corpus
- Data mix (real tokens): ~40% case-law, ~40% SEC, ~20% FineWeb-Edu
- Decontaminated against CaseHOLD (13-gram overlap)

This is a base model (no instruction tuning). Final validation loss: {val_loss}
"""


@app.function(image=gpu_image, volumes=VOLUMES, timeout=60 * 20,
              secrets=[modal.Secret.from_name(config.HF_SECRET_NAME)])
def push_to_hub(private: bool = True) -> str:
    import json
    import os

    from huggingface_hub import HfApi

    val_loss = "n/a"
    if os.path.exists(config.METRICS_PATH):
        with open(config.METRICS_PATH, encoding="utf-8") as fh:
            finals = [json.loads(l) for l in fh if '"final"' in l]
        if finals:
            val_loss = f"{finals[-1]['val_loss']:.4f}"
    with open(f"{config.BASE_CKPT_DIR}/README.md", "w", encoding="utf-8") as fh:
        fh.write(MODEL_CARD.format(val_loss=val_loss))
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(config.HF_REPO, private=private, exist_ok=True)
    api.upload_folder(folder_path=config.BASE_CKPT_DIR, repo_id=config.HF_REPO,
                      commit_message="Upload slm-125m base model")
    url = f"https://huggingface.co/{config.HF_REPO}"
    print(f"pushed to {url} (private={private})")
    return url


@app.function(image=gpu_image, volumes=VOLUMES, timeout=60 * 10, cpu=4.0, memory=8_192)
def sample_model(max_new_tokens: int = 60) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.BASE_CKPT_DIR)
    model = AutoModelForCausalLM.from_pretrained(config.BASE_CKPT_DIR).eval()
    torch.manual_seed(0)
    for prompt in ["The court held that the defendant",
                   "The Company's revenue for the fiscal year",
                   "Photosynthesis is the process by which"]:
        ids = tok(prompt, return_tensors="pt").input_ids
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id)
        print(f"\n>>> {tok.decode(out[0], skip_special_tokens=True)}")


@app.local_entrypoint()
def sample(max_new_tokens: int = 60):
    sample_model.remote(max_new_tokens)


@app.local_entrypoint()
def deploy(public: bool = False):
    print(push_to_hub.remote(private=not public))


@app.local_entrypoint()
def dryrun(max_steps: int = 40, micro_batch: int = 64, compile: bool = True):
    rc = dryrun_1x.remote(max_steps, micro_batch, compile)
    print(f"dry run exit code: {rc}")


@app.local_entrypoint()
def pretrain(micro_batch: int = 64, total_tokens: int = config.TARGET_TOKENS):
    print(f"Pretraining {total_tokens/1e9:.2f}B tokens on "
          f"{config.PRETRAIN_GPU_COUNT}x{config.PRETRAIN_GPU}; timeout {_PRETRAIN_TIMEOUT//60} min")
    rc = pretrain_8x.remote(micro_batch, total_tokens)
    print(f"pretrain exit code: {rc}")
