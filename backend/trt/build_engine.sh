#!/bin/bash
# Runs INSIDE the Triton container (same TensorRT 11.5 that serves the engine).
# Usage: build_engine.sh <onnx dir under /work/models/onnx> <triton model name> [extra trtexec flags]
# MAX_BATCH (default 8): largest U-Net batch (= images x 2 for CFG). Use 4 on GPUs with less than 16 GB.
set -e
SRC=/work/models/onnx/$1; DST=/work/serving/model_repository/$2/1; shift 2
mkdir -p $DST
S="sample:1x4x112x112,timestep:1,encoder_hidden_states:1x77x2048,text_embeds:1x1280,time_ids:1x6"
B=${MAX_BATCH:-8}
O="sample:${B}x4x128x128,timestep:${B},encoder_hidden_states:${B}x77x2048,text_embeds:${B}x1280,time_ids:${B}x6"
M="sample:${B}x4x144x144,timestep:${B},encoder_hidden_states:${B}x77x2048,text_embeds:${B}x1280,time_ids:${B}x6"
time trtexec --onnx=$SRC/model.onnx --saveEngine=$DST/model.plan --minShapes=$S --optShapes=$O --maxShapes=$M \
  --builderOptimizationLevel=4 --memPoolSize=workspace:8192M --skipInference "$@"
ls -la $DST
