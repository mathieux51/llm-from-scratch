# Project 6: Custom Triton Kernel

**Status**: Pending

**Goal**: Write a Triton kernel that beats `torch.nn.functional` for a specific shape.

**Stack**: Triton, PyTorch, CUDA.

**Deliverable**: Fused softmax → matmul → tiny attention kernel, benchmarked vs PyTorch baseline.

**Concepts**: GPU memory hierarchy, tiling, why FlashAttention exists, when custom kernels matter.

**Reading**: PyTorch Triton tutorials, GPU Mode "Lecture 14: Triton" on YouTube.

**Note**: Requires CUDA GPU. Will use rented H100.
