#!/usr/bin/env bash
# Stop what start.sh started (EXPERIMENTAL). ./stop.sh [--keep-triton]
R="$(cd "$(dirname "$0")" && pwd)"; cd "$R"
if [ -f data/run/backend.pid ]; then kill "$(cat data/run/backend.pid)" 2>/dev/null && echo "stopped backend"; rm -f data/run/backend.pid; fi
[ "${1:-}" = "--keep-triton" ] || { docker info >/dev/null 2>&1 && (cd serving && docker compose stop) && echo "stopped containers"; }
