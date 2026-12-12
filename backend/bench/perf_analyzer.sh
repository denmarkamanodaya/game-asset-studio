#!/bin/bash
# Runs inside a throwaway Triton container on the server's network namespace:
#   docker run --rm --network container:asset-studio-triton -v "C:\Users\Denmark Daya\Projects\asset-studio:/work" nvcr.io/nvidia/tritonserver:26.11-py3 bash /work/backend/bench/perf_analyzer.sh
# Each request = one SDXL denoising step for 1 image with CFG (batch 2), like the app sends per image.
set -e
pip install -q --break-system-packages perf-analyzer==2.61.0 tritonclient[http]==2.75.0 2>&1 | tail -1 || true
OUT=/work/outputs/bench; mkdir -p $OUT
SHAPES="--shape sample:4,128,128 --shape timestep:1 --shape encoder_hidden_states:77,2048 --shape text_embeds:1280 --shape time_ids:6"
load() {  # $1 model, $2 config json override ("" = repository config)
  if [ -z "$2" ]; then body='{}'; else body="{\"parameters\":{\"config\":$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$2")}}"; fi
  curl -sf -X POST localhost:8000/v2/repository/models/$1/load -d "$body" >/dev/null
  until curl -sf localhost:8000/v2/models/$1/ready >/dev/null; do sleep 1; done
}
SHAPE_SET=${SHAPE_SET:-full}
if [ "$SHAPE_SET" = small ]; then   # smallest engine shape, 1 row per request: where batching can help
  SHAPES="--shape sample:4,112,112 --shape timestep:1 --shape encoder_hidden_states:77,2048 --shape text_embeds:1280 --shape time_ids:6"; BS=1
else BS=2; fi
for MODEL in ${MODELS:-unet_fp16 unet_int8}; do
  for other in unet_fp16 unet_int8; do [ $other != $MODEL ] && curl -s -X POST localhost:8000/v2/repository/models/$other/unload -d '{}' >/dev/null; done
  load $MODEL ""
  NOBATCH=$(python3 - "$MODEL" <<'PY'
import json, sys, urllib.request
c = json.load(urllib.request.urlopen(f"http://localhost:8000/v2/models/{sys.argv[1]}/config"))
c.pop("dynamic_batching", None)
print(json.dumps(c))
PY
)
  for MODE in ${MODES:-batching nobatching}; do
    if [ $MODE = nobatching ]; then load $MODEL "$NOBATCH"; else load $MODEL ""; fi
    echo "== $MODEL $MODE"
    perf_analyzer -m $MODEL -u localhost:8001 -i grpc $SHAPES -b $BS --concurrency-range 1:4:1 \
      --measurement-interval 8000 --stability-percentage 25 --max-trials 6 -f $OUT/perf_${MODEL}_${SHAPE_SET}_${MODE}.csv 2>&1 \
      | grep -E "Concurrency:|Avg latency|Throughput" || true
  done
  load $MODEL ""
done
