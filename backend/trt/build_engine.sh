#!/bin/bash
# Runs INSIDE the Triton container (same TensorRT 11.5 that serves the engine).
# Usage: build_engine.sh <onnx dir under /work/models/onnx> <triton model name> [extra trtexec flags]
set -e
SRC=/work/models/onnx/$1; DST=/work/serving/model_repository/$2/1; shift 2
mkdir -p $DST
S="sample:1x4x112x112,timestep:1,encoder_hidden_states:1x77x2048,text_embeds:1x1280,time_ids:1x6"
O="sample:8x4x128x128,timestep:8,encoder_hidden_states:8x77x2048,text_embeds:8x1280,time_ids:8x6"
M="sample:8x4x144x144,timestep:8,encoder_hidden_states:8x77x2048,text_embeds:8x1280,time_ids:8x6"
time trtexec --onnx=$SRC/model.onnx --saveEngine=$DST/model.plan --minShapes=$S --optShapes=$O --maxShapes=$M \
  --builderOptimizationLevel=4 --memPoolSize=workspace:8192M --skipInference "$@"
ls -la $DST
