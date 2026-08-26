#!/usr/bin/env bash

set -e

cd /home/zhj/nano-vllm

PROFILE_DIR="profiles/day2"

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
    torch
    triton
    naive
)

for provider in "${PROVIDERS[@]}"; do
    for rows in "${ROWS[@]}"; do
        for width in "${WIDTHS[@]}"; do

            report="${PROFILE_DIR}/${provider}_r${rows}_w${width}.nsys-rep"

            echo
            echo "======================================================================"
            echo "Provider=${provider}  Rows=${rows}  Width=${width}"
            echo "======================================================================"

            nsys stats \
                --report cuda_gpu_kern_gb_sum:nvtx-name:base \
                "${report}"

        done
    done
done
