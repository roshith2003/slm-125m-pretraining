"""Phase 5 worker: DDP pretraining loop. Launched by torchrun inside Modal (see pretrain_app.py)."""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

import config

T = config.TRAIN
SEQ = config.SEQ_LEN


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="")            # local copy of /data/tokens
    p.add_argument("--total-tokens", type=int, default=config.TARGET_TOKENS)
    p.add_argument("--micro-batch", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=0)  # >0 overrides (dry run)
    p.add_argument("--dry-run", action="store_true")    # random tokens, no checkpoints
    p.add_argument("--usd-per-hour", type=float, required=True)  # whole machine
    p.add_argument("--budget-usd", type=float, default=config.BUDGET_CAP_USD)
    p.add_argument("--no-compile", action="store_true")
    return p.parse_args()


class Windows:
    """All packed uint16 windows of one split, as one virtual (n, SEQ) array."""

    def __init__(self, split_dir: str):
        self.maps, offsets = [], [0]
        for path in sorted(glob.glob(f"{split_dir}/*.bin")):
            m = np.memmap(path, dtype=np.uint16, mode="r")
            n = m.size // SEQ
            if n:
                self.maps.append(m[: n * SEQ].reshape(n, SEQ))
                offsets.append(offsets[-1] + n)
        self.offsets = np.asarray(offsets)
        self.n = int(self.offsets[-1])

    def get(self, idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx), SEQ), dtype=np.uint16)
        files = np.searchsorted(self.offsets, idx, side="right") - 1
        for j, (f, g) in enumerate(zip(files, idx)):
            out[j] = self.maps[f][g - self.offsets[f]]
        return out


class Order:
    """Deterministic shuffled window order across epochs (resume needs no loader state)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self._e, self._perm = n, seed, -1, None

    def _perm_for(self, e: int) -> np.ndarray:
        if e != self._e:
            self._e, self._perm = e, np.random.default_rng(self.seed + e).permutation(self.n)
        return self._perm

    def take(self, start: int, count: int) -> np.ndarray:
        pos = np.arange(start, start + count, dtype=np.int64)
        out = np.empty(count, dtype=np.int64)
        epochs = pos // self.n
        for e in np.unique(epochs):
            mask = epochs == e
            out[mask] = self._perm_for(int(e))[pos[mask] % self.n]
        return out


def main():
    args = parse_args()
    start_time = float(os.environ.get("SLM_START_TIME", time.time()))

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    master = rank == 0
    torch.manual_seed(T.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    def log(msg: str):
        if master:
            print(msg, flush=True)

    # ---- batch geometry ----
    global_windows = T.global_batch_tokens // SEQ                # 512
    assert global_windows % (args.micro_batch * world) == 0, "batch must divide evenly"
    accum = global_windows // (args.micro_batch * world)
    step_tokens = global_windows * SEQ
    total_steps = args.max_steps or math.ceil(args.total_tokens / step_tokens)
    warmup_steps = max(1, T.warmup_tokens // step_tokens)

    # ---- data ----
    if args.dry_run:
        train = val = None
        n_train = 10**9
    else:
        train = Windows(f"{args.data_dir}/train")
        val = Windows(f"{args.data_dir}/val")
        n_train = train.n
    order = Order(n_train, T.seed)

    def train_batch(step: int, micro: int):
        if args.dry_run:
            w = torch.randint(0, config.MODEL.vocab_size, (args.micro_batch, SEQ), device=dev)
        else:
            start = step * global_windows + (micro * world + rank) * args.micro_batch
            arr = train.get(order.take(start, args.micro_batch)).astype(np.int64)
            w = torch.from_numpy(arr).pin_memory().to(dev, non_blocking=True)
        return w[:, :-1], w[:, 1:]

    def val_batch(i: int):
        if args.dry_run:
            w = torch.randint(0, config.MODEL.vocab_size, (args.micro_batch, SEQ), device=dev)
        else:
            idx = (np.arange(args.micro_batch) + (i * world + rank) * args.micro_batch) % val.n
            w = torch.from_numpy(val.get(idx).astype(np.int64)).to(dev)
        return w[:, :-1], w[:, 1:]

    log(f"world={world} micro={args.micro_batch} accum={accum} step_tokens={step_tokens:,} "
        f"total_steps={total_steps:,} warmup={warmup_steps} train_windows={n_train:,} "
        f"epochs~{total_steps * global_windows / n_train:.2f}")

    # ---- model ----
    from transformers import LlamaConfig, LlamaForCausalLM

    special_ids = {"bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2}
    if os.path.isdir(config.TOKENIZER_DIR):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(config.TOKENIZER_DIR)
        special_ids = {"bos_token_id": tok.bos_token_id, "eos_token_id": tok.eos_token_id,
                       "pad_token_id": tok.pad_token_id}
    mcfg = LlamaConfig(**config.MODEL.to_llama_kwargs(), **special_ids, use_cache=False)
    raw = LlamaForCausalLM._from_config(mcfg, attn_implementation="sdpa").to(dev)
    n_params = sum(p.numel() for p in raw.parameters())
    log(f"model params: {n_params:,}")

    decay = [p for p in raw.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": T.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=T.lr, betas=(T.beta1, T.beta2), fused=True)

    start_step = 0
    if not args.dry_run and os.path.exists(config.RESUME_CKPT_PATH):
        ck = torch.load(config.RESUME_CKPT_PATH, map_location=dev, weights_only=False)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        log(f"resumed from step {start_step}")

    model = raw if args.no_compile else torch.compile(raw)
    model = DDP(model, device_ids=[local_rank])

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return T.lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return T.min_lr + 0.5 * (T.lr - T.min_lr) * (1 + math.cos(math.pi * prog))

    def loss_fn(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))

    @torch.no_grad()
    def evaluate(n_batches: int = 20) -> float:
        model.eval()
        tot = torch.zeros((), device=dev)
        for i in range(n_batches):
            tot += loss_fn(*val_batch(i))
        dist.all_reduce(tot)
        model.train()
        return (tot / (n_batches * world)).item()

    def save_ckpt(step: int):
        if master and not args.dry_run:
            os.makedirs(config.CKPT_DIR, exist_ok=True)
            tmp = config.RESUME_CKPT_PATH + ".tmp"
            torch.save({"model": raw.state_dict(), "opt": opt.state_dict(), "step": step,
                        "total_steps": total_steps}, tmp)
            os.replace(tmp, config.RESUME_CKPT_PATH)
            print(f"  [ckpt] saved step {step}", flush=True)
        dist.barrier()

    def write_metric(rec: dict):
        if master and not args.dry_run:
            os.makedirs(config.CKPT_DIR, exist_ok=True)
            with open(config.METRICS_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    flops_per_token = 6 * n_params + 12 * config.MODEL.num_hidden_layers * config.MODEL.hidden_size * SEQ
    peak = 989e12 * world  # H100 dense bf16

    # ---- train ----
    model.train()
    t_log = time.time()
    loss_acc = torch.zeros((), device=dev)
    stopped_early = False
    step = start_step
    for step in range(start_step, total_steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        for m in range(accum):
            x, y = train_batch(step, m)
            sync = contextlib.nullcontext() if m == accum - 1 else model.no_sync()
            with sync:
                loss = loss_fn(x, y) / accum
                loss.backward()
            loss_acc += loss.detach()
        gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), T.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        done = step + 1
        if done % T.log_every_steps == 0 or done == total_steps:
            dist.all_reduce(loss_acc)
            n_logged = (done - start_step - 1) % T.log_every_steps + 1
            avg = loss_acc.item() / (world * n_logged)
            loss_acc.zero_()
            dt = time.time() - t_log
            t_log = time.time()
            tps = n_logged * step_tokens / dt
            spent = (time.time() - start_time) / 3600 * args.usd_per_hour
            log(f"step {done:>6}/{total_steps} loss {avg:.4f} lr {lr:.2e} gnorm {gnorm.item():.2f} "
                f"tok/s {tps/1e6:.2f}M mfu {tps*flops_per_token/peak:.0%} spent ${spent:.2f}")
            write_metric({"step": done, "loss": avg, "lr": lr, "tok_per_s": tps, "usd": spent})
            # Budget guard: rank 0 decides, every rank follows.
            stop = torch.tensor(int(spent > 0.95 * args.budget_usd), device=dev)
            dist.broadcast(stop, 0)
            if stop.item():
                log(f"BUDGET GUARD: ${spent:.2f} spent of ${args.budget_usd:.2f} cap; stopping.")
                stopped_early = True
                break
        if done % T.eval_every_steps == 0 and done < total_steps:
            vl = evaluate()
            log(f"  [eval] step {done} val_loss {vl:.4f} ppl {math.exp(vl):.1f}")
            write_metric({"step": done, "val_loss": vl})
        if done % T.ckpt_every_steps == 0 and done < total_steps:
            save_ckpt(done)

    final_step = step + 1
    vl = evaluate()
    log(f"[final] step {final_step} val_loss {vl:.4f} ppl {math.exp(vl):.1f}")
    write_metric({"step": final_step, "val_loss": vl, "final": True})
    save_ckpt(final_step)
    if master and not args.dry_run:
        raw.save_pretrained(config.BASE_CKPT_DIR, safe_serialization=True)
        if os.path.isdir(config.TOKENIZER_DIR):
            from transformers import AutoTokenizer

            AutoTokenizer.from_pretrained(config.TOKENIZER_DIR).save_pretrained(config.BASE_CKPT_DIR)
        print(f"saved HF model to {config.BASE_CKPT_DIR} (stopped_early={stopped_early})", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
