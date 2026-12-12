#!/usr/bin/env bash
set -euo pipefail
workers="${QAVA_WORKERS:-2}"
exec torchrun --standalone --nproc-per-node="$workers" -m qava.cli train "$@"
