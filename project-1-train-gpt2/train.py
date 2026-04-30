"""GPT training loop. Adapted/simplified from Karpathy's nanoGPT.

Usage:
  uv run python train.py --config configs/shakespeare_tiny.py
"""

import argparse
import math
import os
import pickle
import time
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig


def load_config(path: str) -> dict:
    """Load a config .py file as a dict of UPPER/lowercase module-level vars."""
    cfg: dict = {}
    with open(path, "r") as f:
        code = f.read()
    exec(code, cfg)
    return {k: v for k, v in cfg.items() if not k.startswith("__")}


def pick_device(requested: str) -> str:
    if requested == "cuda" and torch.cuda.is_available():
        return "cuda"
    if requested == "mps" and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def get_lr(it: int, cfg: dict) -> float:
    if not cfg.get("decay_lr", True):
        return cfg["learning_rate"]
    if it < cfg["warmup_iters"]:
        return cfg["learning_rate"] * (it + 1) / (cfg["warmup_iters"] + 1)
    if it > cfg["lr_decay_iters"]:
        return cfg["min_lr"]
    decay_ratio = (it - cfg["warmup_iters"]) / (cfg["lr_decay_iters"] - cfg["warmup_iters"])
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg["min_lr"] + coeff * (cfg["learning_rate"] - cfg["min_lr"])


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, device):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            X, Y = get_batch(data, cfg["block_size"], cfg["batch_size"], device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = pick_device(cfg.get("device", "auto"))
    print(f"Config: {args.config}")
    print(f"Device: {device}")

    torch.manual_seed(cfg.get("seed", 1337))

    # Data
    data_dir = os.path.join(os.path.dirname(__file__), "data", cfg["dataset"])
    train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    vocab_size = meta["vocab_size"]
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,} | Vocab: {vocab_size}")

    # Model
    model_cfg = GPTConfig(
        block_size=cfg["block_size"],
        vocab_size=vocab_size,
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=cfg["dropout"],
        bias=cfg["bias"],
    )
    model = GPT(model_cfg).to(device)

    # Optimizer
    decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": cfg["weight_decay"]},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=cfg["learning_rate"],
        betas=(cfg["beta1"], cfg["beta2"]),
        fused=(device == "cuda"),
    )

    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    iter_num = 0
    best_val = float("inf")
    t0 = time.time()
    grad_accum = cfg.get("gradient_accumulation_steps", 1)

    print(f"\nStarting training for {cfg['max_iters']} iters")
    print("=" * 60)

    while iter_num < cfg["max_iters"]:
        lr = get_lr(iter_num, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # eval
        if iter_num % cfg["eval_interval"] == 0:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            print(
                f"step {iter_num:5d} | train {losses['train']:.4f} | "
                f"val {losses['val']:.4f} | lr {lr:.2e}"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                ckpt = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_cfg": asdict(model_cfg),
                    "iter_num": iter_num,
                    "best_val": best_val,
                    "config": cfg,
                }
                torch.save(ckpt, os.path.join(out_dir, "ckpt.pt"))

        # forward/backward with grad accumulation
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            X, Y = get_batch(train_data, cfg["block_size"], cfg["batch_size"], device)
            _, loss = model(X, Y)
            loss = loss / grad_accum
            loss.backward()

        if cfg.get("grad_clip", 0) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()

        if iter_num % cfg["log_interval"] == 0:
            dt = time.time() - t0
            t0 = time.time()
            tok_per_sec = (cfg["batch_size"] * cfg["block_size"] * grad_accum * cfg["log_interval"]) / dt if iter_num > 0 else 0
            print(
                f"iter {iter_num:5d} | loss {loss.item() * grad_accum:.4f} | "
                f"{tok_per_sec:,.0f} tok/s"
            )

        iter_num += 1

    print(f"\nDone. Best val loss: {best_val:.4f}")
    print(f"Checkpoint: {os.path.join(out_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
