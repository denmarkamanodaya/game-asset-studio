#!/bin/bash
# Container entrypoint: Triton (in-process) + OpenAI-compatible frontend for the Qwen3-4B NVFP4 engine.
# OpenAI API :9000, KServe HTTP :8000 / gRPC :8001. Model name for clients: "ensemble".
exec python3 /opt/tritonserver/python/openai/openai_frontend/main.py \
  --model-repository /work/serving/llm_repository \
  --tokenizer /work/models/llm/Qwen3-4B-Instruct-2507 \
  --backend tensorrtllm --openai-port 9000 --host 0.0.0.0 \
  --default-max-tokens 512
