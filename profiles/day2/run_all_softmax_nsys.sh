#!/usr/bin/env bash

set -e

cd /home/zhj/nano-vllm

PROFILE_DIR="profiles/day2"

mkdir -p "${PROFILE_DIR}"


ROWS=(
    1
    8
    32
    128
    512
)


WIDTHS=(
    128
    1024
    4096
    8192
)


PROVIDERS=(
    triton
    naive
    torch
)


ITERS=10
WARMUP=50


for rows in "${ROWS[@]}"; do
    for width in "${WIDTHS[@]}"; do
        for provider in "${PROVIDERS[@]}"; do

            NAME="${provider}_r${rows}_w${width}"

            echo
            echo "============================================================"
            echo "PROFILE"
            echo "provider = ${provider}"
            echo "rows     = ${rows}"
            echo "width    = ${width}"
            echo "output   = ${PROFILE_DIR}/${NAME}.nsys-rep"
            echo "============================================================"

            nsys profile \
                --trace=cuda,nvtx \
                --sample=none \
                --cpuctxsw=none \
                --capture-range=cudaProfilerApi \
                --capture-range-end=stop \
                --force-overwrite=true \
                -o "${PROFILE_DIR}/${NAME}" \
                python "${PROFILE_DIR}/profile_softmax_nsys.py" \
                    --provider "${provider}" \
                    --rows "${rows}" \
                    --width "${width}" \
                    --warmup "${WARMUP}" \
                    --iters "${ITERS}"

        done
    done
done


echo
echo "============================================================"
echo "All 60 profiles finished."
echo "============================================================"