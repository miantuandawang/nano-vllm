import argparse
import json
import statistics
from pathlib import Path

import torch
import triton

from nanovllm.kernels.triton_basics import (
    triton_sum,
    triton_max,
    make_sum_workspace,
    make_max_workspace,
)


DEFAULT_BLOCK_SIZES = [512, 1024, 2048, 4096]

DEFAULT_SIZES = [
    257,
    1000,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
]


# ============================================================
# Statistics
# ============================================================

def percentile(values, q):
    values = sorted(values)

    if len(values) == 1:
        return values[0]

    pos = (len(values) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(values) - 1)
    weight = pos - lower

    return (
        values[lower] * (1.0 - weight)
        + values[upper] * weight
    )


def summarize_times(times_ms):
    """
    Summarize timing samples returned by triton.testing.do_bench.

    do_bench returns milliseconds. Latency fields are converted to
    microseconds here so the JSON is easier to read for small kernels.
    """

    values_us = [
        float(value) * 1000.0
        for value in times_ms
    ]

    if not values_us:
        raise RuntimeError(
            "Benchmark returned no timing samples."
        )

    p25 = percentile(values_us, 0.25)
    p50 = percentile(values_us, 0.50)
    p75 = percentile(values_us, 0.75)
    p95 = percentile(values_us, 0.95)

    mad = statistics.median(
        abs(value - p50)
        for value in values_us
    )

    return {
        "samples": len(values_us),
        "p25_us": p25,
        "p50_us": p50,
        "p75_us": p75,
        "p95_us": p95,
        "min_us": min(values_us),
        "max_us": max(values_us),
        "mean_us": statistics.mean(values_us),
        "mad_us": mad,
        "iqr_us": p75 - p25,
        "mad_percent": (
            100.0 * mad / p50
            if p50 > 0.0
            else 0.0
        ),
        "p95_over_p50": (
            p95 / p50
            if p50 > 0.0
            else 0.0
        ),
    }


# ============================================================
# Stable GPU timing
# ============================================================

def bench_cuda_once(
    fn,
    warmup_ms=200,
    rep_ms=250,
):
    """
    Run one benchmark provider with Triton's benchmark helper.

    Important:
    - warmup_ms and rep_ms are milliseconds.
    - return_mode="all" keeps the raw per-run timing samples.
    - Triton's benchmark helper performs cache flushing on NVIDIA.
    """

    times_ms = triton.testing.do_bench(
        fn,
        warmup=warmup_ms,
        rep=rep_ms,
        return_mode="all",
    )

    if isinstance(times_ms, (float, int)):
        times_ms = [times_ms]

    return [
        float(value)
        for value in times_ms
    ]


def bench_cuda_pair(
    torch_fn,
    triton_fn,
    warmup_ms=200,
    rep_ms=500,
):
    """
    Measure Torch and Triton in two opposite provider orders.

    Round 1:
        Torch -> Triton

    Round 2:
        Triton -> Torch

    The merged statistics are used for the final comparison, while each
    round is also retained in JSON so clock/power/order effects can be seen.
    """

    merged_samples = {
        "torch": [],
        "triton": [],
    }

    round_orders = [
        [
            ("torch", torch_fn),
            ("triton", triton_fn),
        ],
        [
            ("triton", triton_fn),
            ("torch", torch_fn),
        ],
    ]

    per_round_rep_ms = max(
        50,
        rep_ms // len(round_orders),
    )

    round_results = []

    for round_index, order in enumerate(
        round_orders,
        start=1,
    ):
        current_round = {
            "round": round_index,
            "order": "->".join(
                name
                for name, _ in order
            ),
        }

        for name, fn in order:
            raw_times = bench_cuda_once(
                fn,
                warmup_ms=warmup_ms,
                rep_ms=per_round_rep_ms,
            )

            merged_samples[name].extend(
                raw_times
            )

            current_round[name] = (
                summarize_times(raw_times)
            )

        round_results.append(
            current_round
        )

    torch_stats = summarize_times(
        merged_samples["torch"]
    )

    triton_stats = summarize_times(
        merged_samples["triton"]
    )

    return (
        torch_stats,
        triton_stats,
        round_results,
    )


# ============================================================
# Reduction helpers
# ============================================================

def bandwidth_gbps(
    n_bytes,
    latency_us,
):
    return (
        n_bytes
        / (latency_us * 1e-6)
        / 1e9
    )


def reduction_stage_count(
    n_elements,
    block_size,
):
    """
    Number of hierarchical reduction kernel launches.

    Example:
        N=4096, BLOCK_SIZE=1024

        4096 -> 4 -> 1

        stages = 2
    """

    stages = 0
    current_n = n_elements

    while current_n > 1:
        current_n = triton.cdiv(
            current_n,
            block_size,
        )
        stages += 1

    return stages


def add_bandwidth_metrics(
    stats,
    logical_bytes,
):
    result = dict(stats)

    result["logical_input_gbps"] = (
        bandwidth_gbps(
            logical_bytes,
            stats["p50_us"],
        )
    )

    result["logical_input_gbps_p95"] = (
        bandwidth_gbps(
            logical_bytes,
            stats["p95_us"],
        )
    )

    return result


def add_round_bandwidth_metrics(
    rounds,
    logical_bytes,
):
    result = []

    for item in rounds:
        round_item = {
            "round": item["round"],
            "order": item["order"],
        }

        for provider in (
            "torch",
            "triton",
        ):
            round_item[provider] = (
                add_bandwidth_metrics(
                    item[provider],
                    logical_bytes,
                )
            )

        result.append(round_item)

    return result


# ============================================================
# Sum benchmark
# ============================================================

def bench_sum(
    x,
    block_size,
    warmup_ms,
    rep_ms,
):
    workspace = make_sum_workspace(
        x,
        block_size,
    )

    torch_fn = lambda: torch.sum(
        x,
        dtype=torch.float32,
    )

    triton_fn = lambda: triton_sum(
        x,
        block_size=block_size,
        workspace=workspace,
    )

    (
        torch_stats,
        triton_stats,
        rounds,
    ) = bench_cuda_pair(
        torch_fn,
        triton_fn,
        warmup_ms=warmup_ms,
        rep_ms=rep_ms,
    )

    logical_bytes = (
        x.numel()
        * x.element_size()
    )

    torch_stats = add_bandwidth_metrics(
        torch_stats,
        logical_bytes,
    )

    triton_stats = add_bandwidth_metrics(
        triton_stats,
        logical_bytes,
    )

    rounds = add_round_bandwidth_metrics(
        rounds,
        logical_bytes,
    )

    return {
        "n": x.numel(),
        "block_size": block_size,
        "reduction_stages": (
            reduction_stage_count(
                x.numel(),
                block_size,
            )
        ),
        "torch": torch_stats,
        "triton": triton_stats,
        "speedup_torch_over_triton": (
            torch_stats["p50_us"]
            / triton_stats["p50_us"]
        ),
        "rounds": rounds,
    }


# ============================================================
# Max benchmark
# ============================================================

def bench_max(
    x,
    block_size,
    warmup_ms,
    rep_ms,
):
    # Keep the helper signature used by the current project.
    workspace = make_max_workspace(
        x.numel(),
        x.device,
        block_size,
    )

    torch_fn = lambda: torch.max(x)

    triton_fn = lambda: triton_max(
        x,
        block_size=block_size,
        workspace=workspace,
    )

    (
        torch_stats,
        triton_stats,
        rounds,
    ) = bench_cuda_pair(
        torch_fn,
        triton_fn,
        warmup_ms=warmup_ms,
        rep_ms=rep_ms,
    )

    logical_bytes = (
        x.numel()
        * x.element_size()
    )

    torch_stats = add_bandwidth_metrics(
        torch_stats,
        logical_bytes,
    )

    triton_stats = add_bandwidth_metrics(
        triton_stats,
        logical_bytes,
    )

    rounds = add_round_bandwidth_metrics(
        rounds,
        logical_bytes,
    )

    return {
        "n": x.numel(),
        "block_size": block_size,
        "reduction_stages": (
            reduction_stage_count(
                x.numel(),
                block_size,
            )
        ),
        "torch": torch_stats,
        "triton": triton_stats,
        "speedup_torch_over_triton": (
            torch_stats["p50_us"]
            / triton_stats["p50_us"]
        ),
        "rounds": rounds,
    }


# ============================================================
# Printing
# ============================================================

def print_result(
    label,
    result,
):
    torch_stats = result["torch"]
    triton_stats = result["triton"]

    print(
        f"  {label:<3} "
        f"BS={result['block_size']:4d} "
        f"stages={result['reduction_stages']} | "
        f"torch={torch_stats['p50_us']:.3f} us "
        f"p95={torch_stats['p95_us']:.3f} us "
        f"MAD={torch_stats['mad_percent']:.2f}% "
        f"{torch_stats['logical_input_gbps']:.2f} GB/s | "
        f"triton={triton_stats['p50_us']:.3f} us "
        f"p95={triton_stats['p95_us']:.3f} us "
        f"MAD={triton_stats['mad_percent']:.2f}% "
        f"{triton_stats['logical_input_gbps']:.2f} GB/s | "
        f"speedup={result['speedup_torch_over_triton']:.3f}x"
    )


def find_best_block_size(
    results,
    n,
):
    candidates = [
        item
        for item in results
        if item["n"] == n
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda item: (
            item["triton"]["p50_us"]
        ),
    )


# ============================================================
# CLI
# ============================================================

def parse_int_list(value):
    values = []

    for item in value.split(","):
        item = item.strip()

        if not item:
            continue

        values.append(
            int(item)
        )

    if not values:
        raise argparse.ArgumentTypeError(
            "Expected at least one integer."
        )

    return values


def validate_block_sizes(
    block_sizes,
):
    for block_size in block_sizes:
        if block_size < 512:
            raise ValueError(
                "BLOCK_SIZE must be >= 512."
            )

        if block_size > 4096:
            raise ValueError(
                "BLOCK_SIZE must be <= 4096."
            )

        if (
            block_size
            & (block_size - 1)
        ) != 0:
            raise ValueError(
                "BLOCK_SIZE must be a power of two."
            )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Triton Day1 Sum/Max reduction "
            "BLOCK_SIZE sweep benchmark."
        )
    )

    parser.add_argument(
        "--block-sizes",
        type=parse_int_list,
        default=DEFAULT_BLOCK_SIZES,
        help=(
            "Comma-separated Triton BLOCK_SIZE values. "
            "Default: 512,1024,2048,4096"
        ),
    )

    parser.add_argument(
        "--sizes",
        type=parse_int_list,
        default=DEFAULT_SIZES,
        help=(
            "Comma-separated input sizes."
        ),
    )

    parser.add_argument(
        "--warmup-ms",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--rep-ms",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--output",
        default=(
            "results/day1/"
            "reduction_blocksize_sweep.json"
        ),
    )

    args = parser.parse_args()

    validate_block_sizes(
        args.block_sizes
    )

    dtype = torch.float16

    result = {
        "device": (
            torch.cuda.get_device_name(0)
        ),
        "compute_capability": (
            list(
                torch.cuda.get_device_capability(
                    0
                )
            )
        ),
        "torch_version": (
            torch.__version__
        ),
        "torch_cuda_version": (
            torch.version.cuda
        ),
        "triton_version": (
            triton.__version__
        ),
        "dtype": str(dtype),
        "block_sizes": (
            args.block_sizes
        ),
        "sizes": (
            args.sizes
        ),
        "timer": (
            "triton.testing.do_bench"
        ),
        "warmup_ms": (
            args.warmup_ms
        ),
        "rep_ms": (
            args.rep_ms
        ),
        "benchmark_rounds": 2,
        "provider_order": [
            "torch->triton",
            "triton->torch",
        ],
        "cache_policy": (
            "triton do_bench benchmark cache flush"
        ),
        "notes": [
            (
                "Only SUM and MAX are benchmarked."
            ),
            (
                "Triton BLOCK_SIZE is swept from "
                "512 to 4096 using powers of two."
            ),
            (
                "p50 is the primary latency metric."
            ),
            (
                "p95 reports tail latency."
            ),
            (
                "MAD percent is used to evaluate jitter."
            ),
            (
                "Per-round statistics are retained "
                "to detect provider-order / GPU-state effects."
            ),
            (
                "reduction_stages reports the number "
                "of hierarchical Triton reduction launches."
            ),
            (
                "logical_input_gbps is based only on "
                "the logical input tensor size and is not "
                "physical DRAM traffic."
            ),
        ],
        "sum": [],
        "max": [],
        "best_block_size_by_n": {
            "sum": [],
            "max": [],
        },
    }

    print()
    print(
        "=" * 100
    )
    print(
        "Triton Day1 Reduction BLOCK_SIZE Sweep"
    )
    print(
        "=" * 100
    )
    print(
        f"GPU         : "
        f"{torch.cuda.get_device_name(0)}"
    )
    print(
        f"dtype       : {dtype}"
    )
    print(
        f"BLOCK_SIZE  : "
        f"{args.block_sizes}"
    )
    print(
        f"warmup      : "
        f"{args.warmup_ms} ms"
    )
    print(
        f"measurement : "
        f"{args.rep_ms} ms"
    )
    print(
        "operators   : SUM, MAX"
    )
    print(
        "=" * 100
    )

    for n in args.sizes:
        # Reuse the same input tensor across all BLOCK_SIZE values
        # for this shape to reduce unnecessary experiment variation.
        torch.manual_seed(0)

        x = torch.randn(
            n,
            device="cuda",
            dtype=dtype,
        )

        print()
        print(
            "-" * 100
        )
        print(
            f"N={n:,}"
        )

        for block_size in args.block_sizes:
            sum_result = bench_sum(
                x,
                block_size,
                args.warmup_ms,
                args.rep_ms,
            )

            max_result = bench_max(
                x,
                block_size,
                args.warmup_ms,
                args.rep_ms,
            )

            result["sum"].append(
                sum_result
            )

            result["max"].append(
                max_result
            )

            print_result(
                "SUM",
                sum_result,
            )

            print_result(
                "MAX",
                max_result,
            )

    # Summarize the best Triton BLOCK_SIZE for every N.
    for n in args.sizes:
        best_sum = find_best_block_size(
            result["sum"],
            n,
        )

        best_max = find_best_block_size(
            result["max"],
            n,
        )

        if best_sum is not None:
            result[
                "best_block_size_by_n"
            ]["sum"].append(
                {
                    "n": n,
                    "block_size": (
                        best_sum[
                            "block_size"
                        ]
                    ),
                    "p50_us": (
                        best_sum[
                            "triton"
                        ]["p50_us"]
                    ),
                    "p95_us": (
                        best_sum[
                            "triton"
                        ]["p95_us"]
                    ),
                    "mad_percent": (
                        best_sum[
                            "triton"
                        ]["mad_percent"]
                    ),
                    "reduction_stages": (
                        best_sum[
                            "reduction_stages"
                        ]
                    ),
                }
            )

        if best_max is not None:
            result[
                "best_block_size_by_n"
            ]["max"].append(
                {
                    "n": n,
                    "block_size": (
                        best_max[
                            "block_size"
                        ]
                    ),
                    "p50_us": (
                        best_max[
                            "triton"
                        ]["p50_us"]
                    ),
                    "p95_us": (
                        best_max[
                            "triton"
                        ]["p95_us"]
                    ),
                    "mad_percent": (
                        best_max[
                            "triton"
                        ]["mad_percent"]
                    ),
                    "reduction_stages": (
                        best_max[
                            "reduction_stages"
                        ]
                    ),
                }
            )

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
        )
    )

    print()
    print(
        "=" * 100
    )
    print(
        "Best Triton BLOCK_SIZE by N"
    )
    print(
        "=" * 100
    )

    for operator in (
        "sum",
        "max",
    ):
        print()
        print(
            operator.upper()
        )

        for item in (
            result[
                "best_block_size_by_n"
            ][operator]
        ):
            print(
                f"  N={item['n']:>9,d} "
                f"BS={item['block_size']:4d} "
                f"p50={item['p50_us']:.3f} us "
                f"p95={item['p95_us']:.3f} us "
                f"MAD={item['mad_percent']:.2f}% "
                f"stages={item['reduction_stages']}"
            )

    print()
    print(
        f"saved to: {output_path}"
    )
    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()
