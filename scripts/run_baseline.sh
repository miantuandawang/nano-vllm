#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$ROOT"

source .venv/bin/activate

export MODEL_PATH="${MODEL_PATH:-$HOME/huggingface/Qwen3-0.6B}"

mkdir -p \
    env \
    results/baseline \
    profiles/baseline

echo "======================================"
echo "1. Capture runtime"
echo "======================================"

python tools/capture_runtime.py


echo "======================================"
echo "2. Kernel benchmark"
echo "======================================"

python benchmarks/bench_kernels.py \
    --model "$MODEL_PATH"


echo "======================================"
echo "3. Attention benchmark"
echo "======================================"

python benchmarks/bench_attention.py \
    --model "$MODEL_PATH"


echo "======================================"
echo "4. Engine benchmark"
echo "======================================"

python benchmarks/bench_engine.py \
    --model "$MODEL_PATH"


echo "======================================"
echo "DONE"
echo "======================================"
