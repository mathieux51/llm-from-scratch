"""Sample from a trained checkpoint.

Usage:
  uv run python sample.py --out_dir=out-shakespeare-tiny --num_samples=3
"""

import argparse
import os
import pickle

import torch

from model import GPT, GPTConfig


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_samples", type=int, default=3)
    ap.add_argument("--max_new_tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=200)
    ap.add_argument("--prompt", default="\n")
    args = ap.parse_args()

    device = pick_device()

    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = GPTConfig(**ckpt["model_cfg"])
    model = GPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # load char-level meta
    cfg = ckpt["config"]
    data_dir = os.path.join(os.path.dirname(__file__), "data", cfg["dataset"])
    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: "".join([itos[i] for i in l])

    start_ids = encode(args.prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

    with torch.no_grad():
        for k in range(args.num_samples):
            y = model.generate(x, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
            print(f"\n--- sample {k+1} ---")
            print(decode(y[0].tolist()))


if __name__ == "__main__":
    main()
