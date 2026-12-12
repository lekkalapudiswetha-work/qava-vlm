#!/usr/bin/env bash
set -euo pipefail
workers="${QAVA_WORKERS:-2}"
port="${QAVA_PORT:-29500}"
exec torchrun --nnodes=1 --nproc-per-node="$workers" --master-addr=127.0.0.1 \
  --master-port="$port" -m qava.cli train "$@"
