"""Tiny GPT config: ~10M params. Trains in ~5-10 minutes on M5."""

# I/O
out_dir = "out-shakespeare-tiny"
eval_interval = 250
log_interval = 10
eval_iters = 100

# data
dataset = "shakespeare"
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

# model
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
bias = False

# optimizer
learning_rate = 1e-3
max_iters = 2000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

# lr schedule
decay_lr = True
warmup_iters = 100
lr_decay_iters = 2000
min_lr = 1e-4

# system
device = "mps"   # auto-detected and overridden if not available
dtype = "float32"  # MPS doesn't fully support bf16 yet
compile = False    # torch.compile flaky on MPS
seed = 1337
