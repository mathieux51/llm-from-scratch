# Project 1: Train GPT-2 from Scratch

**Goal**: Train a transformer language model from scratch. Understand the full training loop.

**Stack**: PyTorch (MPS on Apple M5, CUDA on rented H100), tiktoken, optionally W&B.

## Stages

We do this in 3 stages of increasing scope:

| Stage | Dataset | Model | Hardware | Time | Cost |
|-------|---------|-------|----------|------|------|
| 1A | TinyShakespeare (1MB) | ~10M params | M5 (MPS) | ~10 min | $0 |
| 1B | TinyShakespeare | ~50M params | M5 (MPS) | ~1 hr | $0 |
| 1C (optional) | FineWeb-Edu 10B | 124M params (GPT-2 small) | 1× H100 | ~4 hrs | ~$10 |

Stage 1A and 1B run entirely on the M5. Stage 1C reproduces Karpathy's "Reproduce GPT-2" video on rented hardware.

## Setup

```bash
cd project-1-train-gpt2
uv sync

# Get the dataset
uv run python prepare_shakespeare.py
```

## Stage 1A: Tiny model on Shakespeare (M5)

```bash
uv run python train.py --config configs/shakespeare_tiny.py
```

Watch the loss go from ~4.2 down to ~1.5. Then:

```bash
uv run python sample.py --out_dir=out-shakespeare-tiny --num_samples=3
```

## Stage 1B: Bigger model, same data (M5)

```bash
uv run python train.py --config configs/shakespeare_medium.py
```

Loss should reach ~1.0. Samples should look much more Shakespeare-like.

## Stage 1C: Reproduce GPT-2 124M on FineWeb-Edu (rented H100)

Skip until 1A and 1B work. Documented in `STAGE_1C.md`.

## Concepts You'll Hit

- **Tokenization**: character-level (Shakespeare) vs BPE (tiktoken/GPT-2)
- **Transformer block**: attention + MLP + residual + layer norm
- **Causal masking**: why the model can't cheat
- **Mixed precision**: bf16 on H100, fp32 on MPS (mixed precision support is limited)
- **Gradient accumulation**: simulating large batches on small hardware
- **Learning rate schedule**: warmup + cosine decay
- **AdamW**: betas, weight decay, why it matters
- **Loss curves**: what healthy training looks like

## Deliverables

- [ ] Stage 1A: model trained, sample output committed to `samples/stage_1a.txt`
- [ ] Stage 1B: model trained, sample output committed to `samples/stage_1b.txt`
- [ ] Loss curves saved to `runs/`
- [ ] Notes on what surprised you in `NOTES.md`

## Reference

- nanoGPT repo (https://github.com/karpathy/nanoGPT) — this project is a stripped-down adaptation
- Karpathy "Let's build GPT" video
- Karpathy "Let's reproduce GPT-2 (124M)" video (for Stage 1C)
