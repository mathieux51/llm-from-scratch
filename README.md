# llm-from-scratch

Hands-on LLM engineering. Seven projects, one per weekend. Every project ends with a working artifact and a benchmark number.

Built on an Apple M5 (32GB unified memory) with rented H100s for the training-heavy projects.

## Rules

- No tutorials longer than 30 minutes
- No frameworks until done raw (no LangChain, LlamaIndex, AutoGen)
- Every project ends with a benchmark or eval number
- Push everything to GitHub with a README

## Projects

| # | Project | Status | Key tech | Deliverable |
|---|---------|--------|----------|-------------|
| 1 | [Train GPT-2 from scratch](./project-1-train-gpt2) | In progress | PyTorch, MPS/CUDA | 124M model generating coherent text |
| 2 | [Fine-tune Llama 3 with LoRA](./project-2-finetune-lora) | Pending | Unsloth, PEFT | Domain-tuned model in GGUF |
| 3 | [RAG with real evals](./project-3-rag-evals) | Pending | pgvector, LLM-as-judge | RAG pipeline + eval suite in CI |
| 4 | [Production inference server](./project-4-vllm-serving) | Pending | vLLM, OpenAI API | Load-tested endpoint with benchmarks |
| 5 | [DPO post-training](./project-5-dpo) | Pending | TRL | Aligned model with eval delta |
| 6 | [Custom Triton kernel](./project-6-triton-kernel) | Pending | Triton, CUDA | Kernel beating PyTorch baseline |
| 7 | [Agent with tools from scratch](./project-7-agent) | Pending | Plain Python | Useful agent in ~200 LOC |

## Reference reading (skim while training)

1. Karpathy, "Intro to LLMs" (1 hr video)
2. Horace He, "Making Deep Learning Go Brrrr From First Principles"
3. Hugging Face, "Ultra-Scale Playbook"
4. Hamel Husain, "Your AI Product Needs Evals"
5. Anthropic, "Building Effective Agents"
6. Dao et al., "FlashAttention" paper

## Setup

This repo uses [`uv`](https://docs.astral.sh/uv/) for all Python work. Each project is a self-contained `uv` project.

```bash
cd project-1-train-gpt2
uv sync                    # creates .venv, installs deps from pyproject.toml
uv run python script.py    # run anything inside the project env
```

## Hardware

- Local: Apple M5, 32GB unified memory (PyTorch MPS backend)
- Cloud: rented H100s for Project 1 full run, Project 5, Project 6
