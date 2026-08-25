import argparse
import json
import statistics
from pathlib import Path

import torch
import triton

from nanovllm.kernels.triton_basics import (
    triton_vector_add,
    triton_sum,
    triton_max,
    make_sum_workspace,
    make_max_workspace,
)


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
    Summarize raw per-run latency samples returned by Triton's benchmarker.

    All input/output latency values are milliseconds here.
    JSON output is converted to microseconds at the end.
    """

    times_ms = [
        float(value)
        for value in times_ms
    ]

    if not times_ms:
        raise RuntimeError(
            "Benchmark returned no timing samples."
        )

    p25 = percentile(times_ms, 0.25)
    p50 = percentile(times_ms, 0.50)
    p75 = percentile(times_ms, 0.75)
    p95 = percentile(times_ms, 0.95)

    abs_deviations = [
        abs(value - p50)
        for value in times_ms
    ]

    mad = statistics.median(
        abs_deviations
    )

    iqr = p75 - p25

    return {
        "samples": len(times_ms),

        "p25_ms": p25,
        "p50_ms": p50,
        "p75_ms": p75,
        "p95_ms": p95,

        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "mean_ms": statistics.mean(times_ms),

        "mad_ms": mad,
        "iqr_ms": iqr,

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
# Stable GPU Benchmark
# ============================================================

def bench_cuda_once(
    fn,
    warmup_ms=200,
    rep_ms=250,
):
    """
    Benchmark one implementation using Triton's official benchmark helper.

    warmup_ms:
        Total warmup duration in milliseconds.

    rep_ms:
        Total measurement duration in milliseconds.

    triton.testing.do_bench:
        - performs warmup
        - uses CUDA events internally
        - automatically determines the number of repetitions
        - flushes benchmark cache between timed invocations
        - returns raw per-run timing samples when return_mode="all"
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
    Compare Torch and Triton while reducing ordering bias.

    Round 1:
        Torch -> Triton

    Round 2:
        Triton -> Torch

    Samples from both rounds are merged before computing statistics.

    This helps reduce systematic bias caused by:
        - GPU boost-clock ramp-up
        - thermal state
        - provider always being measured first/second
    """

    samples = {
        "torch": [],
        "triton": [],
    }

    orders = [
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
        rep_ms // len(orders),
    )

    for order in orders:
        for name, fn in order:
            values = bench_cuda_once(
                fn,
                warmup_ms=warmup_ms,
                rep_ms=per_round_rep_ms,
            )

            samples[name].extend(
                values
            )

    torch_stats = summarize_times(
        samples["torch"]
    )

    triton_stats = summarize_times(
        samples["triton"]
    )

    return (
        torch_stats,
        triton_stats,
    )


# ============================================================
# Metrics
# ============================================================

def bandwidth_gbps(
    n_bytes,
    latency_ms,
):
    """
    Effective/logical bandwidth.

    GB/s = bytes / seconds / 1e9
    """

    return (
        n_bytes
        / (latency_ms * 1e-3)
        / 1e9
    )


def add_bandwidth_metrics(
    stats,
    n_bytes,
    metric_name,
):
    """
    Add bandwidth metrics based on both p50 and p95 latency.
    """

    result = dict(stats)

    result[metric_name] = bandwidth_gbps(
        n_bytes,
        stats["p50_ms"],
    )

    result[f"{metric_name}_p95"] = bandwidth_gbps(
        n_bytes,
        stats["p95_ms"],
    )

    return result


# ============================================================
# JSON conversion
# ============================================================

def convert_time_fields_to_us(value):
    """
    Convert every dictionary field ending with "_ms" into "_us".

    Example:
        p50_ms -> p50_us
        mad_ms -> mad_us

    Other fields such as warmup_ms / rep_ms are intentionally preserved
    because they represent benchmark configuration rather than latency.

    Therefore this function should only be applied to benchmark-result
    sub-dictionaries, not the whole top-level result object.
    """

    if isinstance(value, dict):
        converted = {}

        for key, item in value.items():
            if key.endswith("_ms"):
                converted[
                    key[:-3] + "_us"
                ] = item * 1000
            else:
                converted[key] = (
                    convert_time_fields_to_us(item)
                )

        return converted

    if isinstance(value, list):
        return [
            convert_time_fields_to_us(item)
            for item in value
        ]

    return value


def convert_benchmark_results_to_us(result):
    """
    Convert only operator timing fields to microseconds.

    Keep top-level warmup_ms / rep_ms unchanged.
    """

    converted = dict(result)

    for operator in (
        "vector_add",
        "sum",
        "max",
    ):
        converted[operator] = (
            convert_time_fields_to_us(
                result[operator]
            )
        )

    return converted


# ============================================================
# Vector Add Benchmark
# ============================================================

def bench_vector_add(
    n,
    dtype,
    block_size,
    warmup_ms,
    rep_ms,
):
    x = torch.randn(
        n,
        device="cuda",
        dtype=dtype,
    )

    y = torch.randn_like(x)

    out_torch = torch.empty_like(x)
    out_triton = torch.empty_like(x)

    torch_fn = lambda: torch.add(
        x,
        y,
        out=out_torch,
    )

    triton_fn = lambda: triton_vector_add(
        x,
        y,
        out=out_triton,
        block_size=block_size,
    )

    (
        torch_stats,
        triton_stats,
    ) = bench_cuda_pair(
        torch_fn,
        triton_fn,
        warmup_ms=warmup_ms,
        rep_ms=rep_ms,
    )

    # Vector Add:
    #
    # read x
    # read y
    # write output
    #
    # logical traffic = 3 * N * sizeof(dtype)

    bytes_moved = (
        3
        * n
        * x.element_size()
    )

    torch_stats = add_bandwidth_metrics(
        torch_stats,
        bytes_moved,
        "effective_gbps",
    )

    triton_stats = add_bandwidth_metrics(
        triton_stats,
        bytes_moved,
        "effective_gbps",
    )

    return {
        "n": n,
        "torch": torch_stats,
        "triton": triton_stats,
    }


# ============================================================
# Sum Reduction Benchmark
# ============================================================

def bench_sum(
    n,
    dtype,
    block_size,
    warmup_ms,
    rep_ms,
):
    x = torch.randn(
        n,
        device="cuda",
        dtype=dtype,
    )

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
    ) = bench_cuda_pair(
        torch_fn,
        triton_fn,
        warmup_ms=warmup_ms,
        rep_ms=rep_ms,
    )

    # Report logical input bandwidth only.
    #
    # Multi-stage Triton reduction also reads/writes partial buffers,
    # therefore this is NOT actual DRAM traffic.

    logical_bytes = (
        n
        * x.element_size()
    )

    torch_stats = add_bandwidth_metrics(
        torch_stats,
        logical_bytes,
        "logical_input_gbps",
    )

    triton_stats = add_bandwidth_metrics(
        triton_stats,
        logical_bytes,
        "logical_input_gbps",
    )

    return {
        "n": n,
        "torch": torch_stats,
        "triton": triton_stats,
    }


# ============================================================
# Max Reduction Benchmark
# ============================================================

def bench_max(
    n,
    dtype,
    block_size,
    warmup_ms,
    rep_ms,
):
    x = torch.randn(
        n,
        device="cuda",
        dtype=dtype,
    )

    # Preserve the existing kernel helper interface from your code.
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
    ) = bench_cuda_pair(
        torch_fn,
        triton_fn,
        warmup_ms=warmup_ms,
        rep_ms=rep_ms,
    )

    logical_bytes = (
        n
        * x.element_size()
    )

    torch_stats = add_bandwidth_metrics(
        torch_stats,
        logical_bytes,
        "logical_input_gbps",
    )

    triton_stats = add_bandwidth_metrics(
        triton_stats,
        logical_bytes,
        "logical_input_gbps",
    )

    return {
        "n": n,
        "torch": torch_stats,
        "triton": triton_stats,
    }


# ============================================================
# Pretty Printing
# ============================================================

def print_provider(
    name,
    stats,
    bandwidth_name,
):
    latency_us = (
        stats["p50_ms"] * 1000
    )

    p95_us = (
        stats["p95_ms"] * 1000
    )

    mad_percent = (
        stats["mad_percent"]
    )

    p95_ratio = (
        stats["p95_over_p50"]
    )

    bandwidth = (
        stats[bandwidth_name]
    )

    return (
        f"{name}="
        f"{latency_us:.3f} us "
        f"p95={p95_us:.3f} us "
        f"MAD={mad_percent:.2f}% "
        f"p95/p50={p95_ratio:.2f} "
        f"BW={bandwidth:.2f} GB/s"
    )


def print_result(
    label,
    result,
    bandwidth_name,
):
    torch_text = print_provider(
        "torch",
        result["torch"],
        bandwidth_name,
    )

    triton_text = print_provider(
        "triton",
        result["triton"],
        bandwidth_name,
    )

    print(
        f"  {label:<4} "
        f"{torch_text}"
    )

    print(
        f"       "
        f"{triton_text}"
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--block-size",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--warmup-ms",
        type=int,
        default=200,
        help=(
            "Warmup duration for each benchmark "
            "provider in milliseconds."
        ),
    )

    parser.add_argument(
        "--rep-ms",
        type=int,
        default=500,
        help=(
            "Total measurement budget for each "
            "Torch/Triton comparison in milliseconds."
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "results/day1/"
            "triton_basics_stable.json"
        ),
    )

    args = parser.parse_args()

    dtype = torch.float16

    # Include:
    # - non-power-of-two sizes
    # - small launch-bound workloads
    # - medium workloads
    # - large memory-bandwidth workloads
    sizes = [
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

    result = {
        "device": (
            torch.cuda.get_device_name(0)
        ),

        "dtype": str(dtype),

        "block_size": (
            args.block_size
        ),

        "timer": (
            "triton.testing.do_bench"
        ),

        "timing_unit": (
            "latency fields stored as us"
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
                "p50 is the primary latency metric"
            ),
            (
                "p95 reports tail latency"
            ),
            (
                "MAD percent is used to evaluate jitter"
            ),
            (
                "vector add bandwidth is logical "
                "read/read/write effective bandwidth"
            ),
            (
                "sum/max bandwidth is logical input "
                "bandwidth, not physical DRAM traffic"
            ),
        ],

        "vector_add": [],
        "sum": [],
        "max": [],
    }

    print()
    print(
        "=" * 80
    )

    print(
        "Triton Day1 Stable Microbenchmark"
    )

    print(
        "=" * 80
    )

    print(
        f"GPU         : "
        f"{torch.cuda.get_device_name(0)}"
    )

    print(
        f"dtype       : {dtype}"
    )

    print(
        f"BLOCK_SIZE  : {args.block_size}"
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
        "timer       : "
        "triton.testing.do_bench"
    )

    print(
        "order       : "
        "Torch->Triton + Triton->Torch"
    )

    print(
        "=" * 80
    )

    for n in sizes:
        add_result = bench_vector_add(
            n,
            dtype,
            args.block_size,
            args.warmup_ms,
            args.rep_ms,
        )

        sum_result = bench_sum(
            n,
            dtype,
            args.block_size,
            args.warmup_ms,
            args.rep_ms,
        )

        max_result = bench_max(
            n,
            dtype,
            args.block_size,
            args.warmup_ms,
            args.rep_ms,
        )

        result["vector_add"].append(
            add_result
        )

        result["sum"].append(
            sum_result
        )

        result["max"].append(
            max_result
        )

        print()
        print(
            "-" * 80
        )

        print(
            f"N={n:,}"
        )

        print_result(
            "ADD",
            add_result,
            "effective_gbps",
        )

        print_result(
            "SUM",
            sum_result,
            "logical_input_gbps",
        )

        print_result(
            "MAX",
            max_result,
            "logical_input_gbps",
        )

    # Convert latency statistics:
    #
    # p50_ms -> p50_us
    # p95_ms -> p95_us
    # MAD_ms -> MAD_us
    #
    # Top-level warmup_ms / rep_ms remain milliseconds.

    result_to_save = (
        convert_benchmark_results_to_us(
            result
        )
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
            result_to_save,
            indent=2,
        )
    )

    print()
    print(
        "=" * 80
    )

    print(
        f"saved to: {output_path}"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()