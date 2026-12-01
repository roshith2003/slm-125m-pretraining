"""The slm-125m model written out by hand: the same Llama architecture that
transformers.LlamaForCausalLM builds, with matching weight names, so it loads the
trained model.safetensors directly.

    python model.py <dir with model.safetensors + tokenizer files>

Shapes in comments: B = batch, T = tokens in the sequence, D = 768, H = 12 heads, d = 64 per head.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MODEL


class RMSNorm(nn.Module):
    """Rescale each token vector to unit RMS, then multiply by a learned per-dim weight."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_tables(seq_len: int, head_dim: int, theta: float, device=None):
    """cos/sin tables for rotary position embeddings, shape (T, d)."""
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)               # (T, d/2): angle = position * frequency
    emb = torch.cat([freqs, freqs], dim=-1)        # (T, d)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs of dims by a position-dependent angle (x: B,H,T,d)."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, D: int, H: int):
        super().__init__()
        self.H, self.d = H, D // H
        self.q_proj = nn.Linear(D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)
        self.v_proj = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        # project, then split 768 -> 12 heads x 64: (B, H, T, d)
        q = self.q_proj(x).view(B, T, self.H, self.d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.H, self.d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.H, self.d).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # softmax(q k^T / sqrt(d)) v, with a causal mask: token t sees only tokens <= t
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    """SwiGLU feed-forward: down( silu(gate(x)) * up(x) ), 768 -> 3072 -> 768."""

    def __init__(self, D: int, I: int):
        super().__init__()
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """One transformer layer: x + Attn(Norm(x)), then x + MLP(Norm(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg.hidden_size, cfg.num_attention_heads)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Backbone(nn.Module):
    """Named `model` inside SLM so weight names match HF ('model.layers.0....')."""

    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)  # 16384 x 768 table
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class SLM(nn.Module):
    def __init__(self, cfg=MODEL):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight  # tied: same matrix in and out
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        cos, sin = rope_tables(cfg.max_position_embeddings, head_dim, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, ids, targets=None):
        T = ids.shape[1]
        x = self.model.embed_tokens(ids)                  # token IDs -> vectors (B, T, D)
        cos, sin = self.cos[:T], self.sin[:T]
        for layer in self.model.layers:                   # 12 x (attention + MLP)
            x = layer(x, cos, sin)
        logits = self.lm_head(self.model.norm(x))         # (B, T, 16384) score per token
        if targets is None:
            return logits
        # the training objective: cross-entropy against the actual next token IDs
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @classmethod
    def from_pretrained(cls, ckpt_dir: str) -> "SLM":
        from safetensors.torch import load_file

        m = cls()
        state = load_file(f"{ckpt_dir}/model.safetensors")
        state.pop("lm_head.weight", None)  # tied, so it is the embedding table
        missing, unexpected = m.load_state_dict(state, strict=False)
        missing = [k for k in missing if k != "lm_head.weight"]
        assert not missing and not unexpected, (missing, unexpected)
        return m.eval()

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=60, temperature=0.8, top_k=50):
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.cfg.max_position_embeddings:])[:, -1] / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -math.inf      # keep only the top_k candidates
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            ids = torch.cat([ids, nxt], dim=1)
        return ids


if __name__ == "__main__":
    import sys

    from transformers import AutoTokenizer

    ckpt = sys.argv[1] if len(sys.argv) > 1 else "."
    tok = AutoTokenizer.from_pretrained(ckpt)
    m = SLM.from_pretrained(ckpt)
    print(f"params: {sum(p.numel() for p in m.parameters()):,}")
    torch.manual_seed(0)
    ids = tok("The court held that the defendant", return_tensors="pt").input_ids
    print(tok.decode(m.generate(ids)[0], skip_special_tokens=True))
