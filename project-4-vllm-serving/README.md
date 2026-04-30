# Project 4: Production Inference Server

**Status**: Pending

**Goal**: Serve the fine-tuned model from Project 2 with vLLM. Benchmark and tune.

**Stack**: vLLM, OpenAI-compatible API.

**Deliverable**: Load-tested endpoint with measured tokens/sec, TTFT, and throughput vs latency curves.

**Concepts**: PagedAttention, continuous batching, KV cache, quantization (AWQ/GPTQ), why vLLM beats naive HF generate by 10x.

**Benchmark**: `vllm bench serve` with varying batch sizes and concurrency.
