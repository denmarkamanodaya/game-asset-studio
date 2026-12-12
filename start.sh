#!/usr/bin/env bash
# Start AI Game Asset Studio on Linux (EXPERIMENTAL). ./start.sh [--no-triton]   Stop: ./stop.sh
set -uo pipefail
R="$(cd "$(dirname "$0")" && pwd)"; cd "$R"
NOTRITON=0; [ "${1:-}" = "--no-triton" ] && NOTRITON=1
mkdir -p data/run tools/logs
set -a; [ -f .env ] && . <(sed -E 's/[[:space:]]+#.*$//; /^[[:space:]]*$/d; /^#/d; /=$/d' .env); set +a
PORT=${STUDIO_PORT:-8000}; HOST=${STUDIO_HOST:-127.0.0.1}
wait_http() { for _ in $(seq 1 "$2"); do curl -sf -m 2 "$1" >/dev/null && return 0; sleep 1; done; return 1; }
if [ $NOTRITON = 0 ] && docker info >/dev/null 2>&1; then
  SVC=()
  [ -f serving/model_repository/unet_fp16/1/model.plan ] && [ "${USE_TRITON:-true}" != false ] && SVC+=(triton dcgm-exporter)
  [ -d serving/llm_repository/ensemble ] && [ "${LLM_ENABLED:-true}" != false ] && SVC+=(llm)
  if [ ${#SVC[@]} -gt 0 ]; then
    (cd serving && docker compose up -d "${SVC[@]}")
    [[ " ${SVC[*]} " == *" triton "* ]] && { wait_http http://127.0.0.1:8100/v2/models/unet_fp16/ready 120 && echo "Triton ready" || echo "Triton not ready"; }
    [[ " ${SVC[*]} " == *" llm "* ]] && { wait_http http://127.0.0.1:9000/v1/models 180 && echo "LLM ready" || echo "LLM not ready"; }
  fi
fi
if [ -f data/run/backend.pid ] && kill -0 "$(cat data/run/backend.pid)" 2>/dev/null; then echo "backend already running"; else
  nohup .venv/bin/python -m uvicorn backend.app.main:app --host "$HOST" --port "$PORT" \
    > tools/logs/backend.log 2> tools/logs/backend.err.log &
  echo $! > data/run/backend.pid
fi
wait_http "http://127.0.0.1:$PORT/api/health" 60 && echo "Asset Studio up: http://127.0.0.1:$PORT" || echo "backend not up: see tools/logs/backend.err.log"
