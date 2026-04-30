"""Download TinyShakespeare and tokenize at the character level.

Produces:
  data/shakespeare/train.bin
  data/shakespeare/val.bin
  data/shakespeare/meta.pkl   (vocab info)
"""

import os
import pickle
import requests
import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT_DIR = os.path.join(os.path.dirname(__file__), "data", "shakespeare")
os.makedirs(OUT_DIR, exist_ok=True)

input_path = os.path.join(OUT_DIR, "input.txt")
if not os.path.exists(input_path):
    print(f"Downloading TinyShakespeare to {input_path}")
    r = requests.get(URL, timeout=30)
    r.raise_for_status()
    with open(input_path, "w") as f:
        f.write(r.text)

with open(input_path, "r") as f:
    data = f.read()

print(f"Dataset length in characters: {len(data):,}")

chars = sorted(set(data))
vocab_size = len(chars)
print(f"Unique characters: {vocab_size}")
print(f"Vocab: {''.join(chars)!r}")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

n = len(data)
train_data = data[: int(n * 0.9)]
val_data = data[int(n * 0.9) :]

train_ids = np.array(encode(train_data), dtype=np.uint16)
val_ids = np.array(encode(val_data), dtype=np.uint16)

print(f"Train tokens: {len(train_ids):,}")
print(f"Val tokens:   {len(val_ids):,}")

train_ids.tofile(os.path.join(OUT_DIR, "train.bin"))
val_ids.tofile(os.path.join(OUT_DIR, "val.bin"))

meta = {"vocab_size": vocab_size, "itos": itos, "stoi": stoi}
with open(os.path.join(OUT_DIR, "meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

print(f"\nWrote {OUT_DIR}/train.bin, val.bin, meta.pkl")
