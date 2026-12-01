"""Checks that model.py matches transformers' Llama on the trained weights (CPU, ~1 min).

    modal run check_model_app.py
"""

import modal

import config

app = modal.App(f"{config.PROJECT}-check-model")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.5.1", "transformers==4.46.3", "numpy==1.26.4")
         .add_local_python_source("config", "model"))
volume = modal.Volume.from_name(config.VOLUME_NAME)


@app.function(image=image, volumes={config.DATA_ROOT: volume}, cpu=4.0, memory=8_192, timeout=600)
def check():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from model import SLM

    d = config.BASE_CKPT_DIR
    tok = AutoTokenizer.from_pretrained(d)
    hf = AutoModelForCausalLM.from_pretrained(d, attn_implementation="sdpa").eval()
    mine = SLM.from_pretrained(d)
    ids = tok("The Company's revenue for the fiscal year increased", return_tensors="pt").input_ids
    with torch.no_grad():
        a, b = hf(ids).logits, mine(ids)
    print(f"params: {sum(p.numel() for p in mine.parameters()):,}")
    print(f"max |logit diff| vs transformers: {(a - b).abs().max().item():.2e}")
    torch.manual_seed(0)
    print(tok.decode(mine.generate(ids, max_new_tokens=40)[0], skip_special_tokens=True))
