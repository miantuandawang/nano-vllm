import json
import math
import os
import statistics
from datetime import datetime

import numpy as np
import torch
import triton

from kernels.triton_softmax import (
    naive_softmax,
    triton_softmax,
)


ROWS = [
    1,
    8,
    32,
    128,
    512,
]

WIDTHS = [
    128,
    1024,
    4096,
    8192,
]

WARMUP_MS = 200
REP_MS = 500


def percentile(values, q):
    return float(np.percentile(values, q))


def summarize(samples_ms):
    samples_us = np.asarray(samples_ms, dtype=np.float64) * 1000.0

    p25 = percentile(samples_us, 25)
    p50 = percentile(samples_us, 50)
    p75 = percentile(samples_us, 75)
    p95 = percentile(samples_us, 95)

    median = p50

    mad = float(
        np.median(
            np.abs(samples_us - median)
        )
    )

    mad_pct = (
        mad / median * 100.0
        if median > 0
        else 0.0
    )

    iqr = p75 - p25

    return {
        "num_samples": int(len(samples_us)),
        "min_us": float(np.min(samples_us)),
        "p25_us": p25,
        "p50_us": p50,
        "p75_us": p75,
        "p95_us": p95,
        "max_us": float(np.max(samples_us)),
        "mean_us": float(np.mean(samples_us)),
        "mad_us": mad,
        "mad_pct": mad_pct,
        "iqr_us": iqr,
        "p95_over_p50": (
            p95 / p50
            if p50 > 0
            else 0.0
        ),
    }


def logical_gbps(x, latency_us):
    # Fused Softmax 最低逻辑流量：
    #
    # read x
    # write y
    #
    # = 2 * numel * element_size
    #
    logical_bytes = (
        2
        * x.numel()
        * x.element_size()
    )

    seconds = latency_us * 1e-6

    return (
        logical_bytes
        / seconds
        / 1e9
    )


def do_bench_raw(fn):
    samples_ms = triton.testing.do_bench(
        fn,
        warmup=WARMUP_MS,
        rep=REP_MS,
        return_mode="all",
    )

    return np.asarray(
        samples_ms,
        dtype=np.float64,
    )


def run_provider(provider, x):
    if provider == "torch":
        fn = lambda: torch.softmax(
            x,
            dim=-1,
        )

    elif provider == "triton":
        fn = lambda: triton_softmax(x)

    elif provider == "naive":
        fn = lambda: naive_softmax(x)

    else:
        raise ValueError(provider)

    torch.cuda.synchronize()

    return do_bench_raw(fn)


def correctness_check(x):
    y_triton = triton_softmax(x)

    y_ref = torch.softmax(
        x.float(),
        dim=-1,
    ).to(x.dtype)

    max_abs_error = (
        y_triton.float() - y_ref.float()
    ).abs().max().item()

    row_sums = (
        y_triton.float()
        .sum(dim=-1)
    )

    max_row_sum_error = (
        row_sums - 1.0
    ).abs().max().item()

    has_nan = bool(
        torch.isnan(y_triton)
        .any()
        .item()
    )

    has_inf = bool(
        torch.isinf(y_triton)
        .any()
        .item()
    )

    return {
        "max_abs_error": max_abs_error,
        "max_row_sum_error": max_row_sum_error,
        "has_nan": has_nan,
        "has_inf": has_inf,
    }


def benchmark_shape(rows, width):
    print(
        f"\n"
        f"========================================\n"
        f"rows={rows}, width={width}\n"
        f"========================================"
    )

    torch.manual_seed(0)

    x = torch.randn(
        (rows, width),
        device="cuda",
        dtype=torch.float16,
    )

    correctness = correctness_check(x)

    block_size = triton.next_power_of_2(
        width
    )

    # 和 Day1 一样：
    #
    # Round 1:
    # Torch -> Triton -> Naive
    #
    # Round 2:
    # Naive -> Triton -> Torch
    #
    orders = [
        ["torch", "triton", "naive"],
        ["naive", "triton", "torch"],
    ]

    samples = {
        "torch": [],
        "triton": [],
        "naive": [],
    }

    per_round = []

    for round_id, order in enumerate(
        orders,
        start=1,
    ):
        round_result = {}

        print(
            f"Round {round_id}: "
            f"{' -> '.join(order)}"
        )

        for provider in order:
            raw = run_provider(
                provider,
                x,
            )

            samples[provider].append(raw)

            stats = summarize(raw)

            round_result[provider] = stats

            print(
                f"{provider:>8s}: "
                f"p50={stats['p50_us']:.3f} us, "
                f"p95={stats['p95_us']:.3f} us, "
                f"MAD={stats['mad_pct']:.2f}%"
            )

        per_round.append(
            {
                "round": round_id,
                "order": order,
                "providers": round_result,
            }
        )

    merged = {}

    for provider in samples:
        raw = np.concatenate(
            samples[provider]
        )

        stats = summarize(raw)

        stats["logical_gbps"] = logical_gbps(
            x,
            stats["p50_us"],
        )

        merged[provider] = stats

    torch_p50 = merged["torch"]["p50_us"]

    for provider in merged:
        merged[provider]["speedup_vs_torch"] = (
            torch_p50
            / merged[provider]["p50_us"]
        )

    print("\nMerged:")

    for provider in [
        "torch",
        "triton",
        "naive",
    ]:
        stats = merged[provider]

        print(
            f"{provider:>8s}: "
            f"p50={stats['p50_us']:.3f} us, "
            f"p95={stats['p95_us']:.3f} us, "
            f"MAD={stats['mad_pct']:.2f}%, "
            f"GB/s={stats['logical_gbps']:.2f}, "
            f"vs_torch={stats['speedup_vs_torch']:.3f}x"
        )

    return {
        "rows": rows,
        "width": width,
        "numel": rows * width,
        "block_size": block_size,
        "dtype": str(x.dtype),
        "correctness": correctness,
        "rounds": per_round,
        "merged": merged,
    }


def main():
    output_path = (
        "results/week1/day2/"
        "softmax.json"
    )

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True,
    )

    device_name = torch.cuda.get_device_name(0)

    results = {
        "meta": {
            "timestamp": datetime.now().isoformat(),
            "gpu": device_name,
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda_runtime": torch.version.cuda,
            "dtype": "torch.float16",
            "warmup_ms": WARMUP_MS,
            "rep_ms": REP_MS,
            "rows": ROWS,
            "widths": WIDTHS,
        },
        "cases": [],
    }

    print(f"GPU: {device_name}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Triton: {triton.__version__}")
    print(f"CUDA Runtime: {torch.version.cuda}")

    for rows in ROWS:
        for width in WIDTHS:
            result = benchmark_shape(
                rows,
                width,
            )

            results["cases"].append(
                result
            )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print(
        f"\nSaved to: {output_path}"
    )


if __name__ == "__main__":
    main()