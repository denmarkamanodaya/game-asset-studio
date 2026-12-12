#!/bin/bash
# Runs INSIDE nvcr.io/nvidia/tritonserver:26.07-trtllm-python-py3 (TensorRT-LLM 1.2.1, TensorRT 10.14).
# Qwen3-4B-Instruct-2507 -> NVFP4 (4-bit) TensorRT-LLM engine.
# Why NVFP4, not INT4: TRT-LLM 1.2.1 has no INT4 weight-only/AWQ GEMM for SM120 (RTX 50xx):
#   "Not Implemented: SM120 GEMM only supports nvfp4". NVFP4 = 4-bit float weights+activations,
#   16-element blocks with FP8 scales, executed natively by Blackwell tensor cores.
set -e
HF=/work/models/llm/Qwen3-4B-Instruct-2507
CKPT=/work/models/llm/qwen3-4b-nvfp4-ckpt
ENG=/work/models/llm/qwen3-4b-nvfp4-engine
if [ ! -f $CKPT/config.json ]; then
  python3 /app/examples/quantization/quantize.py --model_dir $HF --output_dir $CKPT --dtype bfloat16 \
    --qformat nvfp4 --kv_cache_dtype fp8 --calib_dataset /work/data/llm_calib --calib_size 160 \
    --calib_max_seq_length 768 --batch_size 4
fi
trtllm-build --checkpoint_dir $CKPT --output_dir $ENG --gemm_plugin auto --gpt_attention_plugin auto \
  --max_batch_size 4 --max_input_len 3072 --max_seq_len 4096 --max_num_tokens 4096 \
  --use_paged_context_fmha enable --kv_cache_type paged --use_fp8_context_fmha enable
ls -la $ENG
