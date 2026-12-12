#!/bin/bash
# Runs INSIDE the trtllm container. Creates serving/llm_repository from the inflight_batcher_llm templates.
set -e
SRC=/app/all_models/inflight_batcher_llm
R=/work/serving/llm_repository
# the engine build_llm.sh made (qwen3-4b-<format>-engine); override with ENG=...
ENG=${ENG:-$(ls -d /work/models/llm/qwen3-4b-*-engine | head -1)}
[ -f "$ENG/config.json" ] || { echo "no engine under /work/models/llm: run build_llm.sh first"; exit 1; }
TOK=/work/models/llm/Qwen3-4B-Instruct-2507
FILL="python3 /app/tools/fill_template.py -i"
rm -rf $R && mkdir -p $R && cp -r $SRC/preprocessing $SRC/postprocessing $SRC/tensorrt_llm $SRC/ensemble $SRC/tensorrt_llm_bls $R/
BS=4
$FILL $R/preprocessing/config.pbtxt tokenizer_dir:$TOK,triton_max_batch_size:$BS,preprocessing_instance_count:1,add_special_tokens:false,max_queue_delay_microseconds:0,max_queue_size:0,engine_dir:$ENG,max_num_images:0,multimodal_model_path:
$FILL $R/postprocessing/config.pbtxt tokenizer_dir:$TOK,triton_max_batch_size:$BS,postprocessing_instance_count:1,skip_special_tokens:true
# KV cache: fixed 8k tokens (FP8 KV ~72 KB/token -> ~0.56 GB) instead of "90% of free VRAM": SDXL shares the GPU.
$FILL $R/tensorrt_llm/config.pbtxt triton_backend:tensorrtllm,triton_max_batch_size:$BS,decoupled_mode:true,max_beam_width:1,engine_dir:$ENG,tokenizer_dir:$TOK,max_tokens_in_paged_kv_cache:8192,kv_cache_free_gpu_mem_fraction:0.2,exclude_input_in_output:true,enable_kv_cache_reuse:true,batching_strategy:inflight_fused_batching,batch_scheduler_policy:guaranteed_no_evict,max_queue_delay_microseconds:0,max_queue_size:0,enable_chunked_context:true,encoder_input_features_data_type:TYPE_FP16,logits_datatype:TYPE_FP32,prompt_embedding_table_data_type:TYPE_FP16,cuda_graph_mode:false,stats_check_period_ms:1000,cancellation_check_period_ms:100,lora_cache_gpu_memory_fraction:0.01,lora_cache_host_memory_bytes:67108864
$FILL $R/ensemble/config.pbtxt triton_max_batch_size:$BS,logits_datatype:TYPE_FP32
$FILL $R/tensorrt_llm_bls/config.pbtxt triton_max_batch_size:$BS,decoupled_mode:true,bls_instance_count:1,accumulate_tokens:false,tensorrt_llm_model_name:tensorrt_llm,logits_datatype:TYPE_FP32,prompt_embedding_table_data_type:TYPE_FP16,tensorrt_llm_draft_model_name:,multimodal_encoders_name:
# Unfilled ${...} placeholders are the backend's "unset" marker: leave them.
