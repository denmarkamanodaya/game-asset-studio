#!/bin/bash
# Runs INSIDE nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3 (TensorRT-LLM 1.2.1).
# Qwen3-4B-Instruct-2507 -> quantised TensorRT-LLM engine. The format follows the GPU (override: QFORMAT=...):
#   Blackwell (RTX 50xx, compute 10.x/12.x): nvfp4 + FP8 KV cache. NVFP4 = 4-bit float weights+activations in 16-element
#     blocks with FP8 scales, run natively by Blackwell tensor cores. (INT4 is not an option there: TRT-LLM 1.2.1 has no
#     INT4 weight-only/AWQ GEMM for SM120, "SM120 GEMM only supports nvfp4".)
#   Ada / Hopper (RTX 40xx, compute 8.9/9.0): fp8 weights+activations + FP8 KV cache.
#   Ampere (RTX 30xx, compute 8.x): int4_awq (4-bit weights, 16-bit activations), FP16 KV cache.
# Output: /work/models/llm/qwen3-4b-<format>-engine (setup_llm_repo.sh picks it up).
set -e
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
MAJOR=${CC%%.*}; MINOR=${CC##*.}
if [ -z "$QFORMAT" ]; then
  if [ "$MAJOR" -ge 10 ]; then QFORMAT=nvfp4
  elif [ "$MAJOR" -eq 9 ] || { [ "$MAJOR" -eq 8 ] && [ "$MINOR" -ge 9 ]; }; then QFORMAT=fp8
  elif [ "$MAJOR" -eq 8 ]; then QFORMAT=int4_awq
  else echo "GPU compute capability $CC is not supported by TensorRT-LLM 1.2; use an external LLM server (LLM_BASE_URL)"; exit 1
  fi
fi
KV=fp8; FMHA=enable
if [ "$QFORMAT" = "int4_awq" ]; then KV=""; FMHA=disable; fi
echo "GPU compute $CC -> qformat $QFORMAT, KV cache ${KV:-fp16}"
HF=/work/models/llm/Qwen3-4B-Instruct-2507
CKPT=/work/models/llm/qwen3-4b-$QFORMAT-ckpt
ENG=/work/models/llm/qwen3-4b-$QFORMAT-engine
if [ ! -f $CKPT/config.json ]; then
  python3 /app/examples/quantization/quantize.py --model_dir $HF --output_dir $CKPT --dtype bfloat16 \
    --qformat $QFORMAT ${KV:+--kv_cache_dtype $KV} --calib_dataset /work/data/llm_calib --calib_size 160 \
    --calib_max_seq_length 768 --batch_size 4
fi
trtllm-build --checkpoint_dir $CKPT --output_dir $ENG --gemm_plugin auto --gpt_attention_plugin auto \
  --max_batch_size 4 --max_input_len 3072 --max_seq_len 4096 --max_num_tokens 4096 \
  --use_paged_context_fmha enable --kv_cache_type paged --use_fp8_context_fmha $FMHA
ls -la $ENG
