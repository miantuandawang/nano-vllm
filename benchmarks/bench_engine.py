from __future__ import annotations

import argparse
import random
import time

import torch
from transformers import AutoConfig

from nanovllm import LLM, SamplingParams

from common import (
    resolve_model_path,
    runtime_metadata,
    save_json,
)


def make_prompts(
    num_requests: int,
    lengths: list[int],
    vocab_size: int,
    seed: int,
):
    rng = random.Random(seed)

    vocab_limit = min(
        vocab_size,
        10000,
    )

    prompts = []

    for length in lengths:
        prompt = [
            rng.randrange(vocab_limit)
            for _ in range(length)
        ]

        prompts.append(prompt)

    assert len(prompts) == num_requests

    return prompts


def run_workload(
    llm,
    name,
    prompt_lengths,
    output_lengths,
    vocab_size,
    seed,
):
    prompts = make_prompts(
        len(prompt_lengths),
        prompt_lengths,
        vocab_size,
        seed,
    )

    sampling_params = [
        SamplingParams(
            temperature=0.6,
            ignore_eos=True,
            max_tokens=output_len,
        )
        for output_len in output_lengths
    ]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    outputs = llm.generate(
        prompts,
        sampling_params,
        use_tqdm=False,
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    actual_output_tokens = sum(
        len(output["token_ids"])
        for output in outputs
    )

    prompt_tokens = sum(
        prompt_lengths
    )

    peak_memory_mb = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    result = {
        "workload": name,
        "num_requests": len(prompts),
        "prompt_tokens": prompt_tokens,
        "output_tokens": actual_output_tokens,
        "elapsed_s": elapsed,
        "output_tokens_per_second": (
            actual_output_tokens / elapsed
        ),
        "requests_per_second": (
            len(prompts) / elapsed
        ),
        "peak_allocated_memory_mb": peak_memory_mb,
    }

    print(
        f"{name:16s} "
        f"time={elapsed:8.3f}s "
        f"output_tok/s="
        f"{result['output_tokens_per_second']:10.2f} "
        f"req/s="
        f"{result['requests_per_second']:8.3f}"
    )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--output",
        default="results/baseline/engine.json",
    )

    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
    )

    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
    )

    args = parser.parse_args()

    model_path = resolve_model_path(
        args.model
    )

    config = AutoConfig.from_pretrained(
        model_path
    )

    llm = LLM(
        model_path,
        enforce_eager=False,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=(
            args.gpu_memory_utilization
        ),
    )

    #
    # Warmup.
    #
    llm.generate(
        [[1, 2, 3, 4]],
        SamplingParams(
            temperature=0.6,
            ignore_eos=True,
            max_tokens=8,
        ),
        use_tqdm=False,
    )

    results = []

    #
    # 1. Prefill-heavy
    #
    results.append(
        run_workload(
            llm=llm,
            name="prefill_heavy",
            prompt_lengths=[2048] * 8,
            output_lengths=[32] * 8,
            vocab_size=config.vocab_size,
            seed=0,
        )
    )

    #
    # 2. Decode-heavy
    #
    results.append(
        run_workload(
            llm=llm,
            name="decode_heavy",
            prompt_lengths=[128] * 32,
            output_lengths=[256] * 32,
            vocab_size=config.vocab_size,
            seed=1,
        )
    )

    #
    # 3. Mixed
    #
    rng = random.Random(2)

    mixed_prompt_lengths = [
        rng.randint(128, 1024)
        for _ in range(32)
    ]

    mixed_output_lengths = [
        rng.randint(64, 256)
        for _ in range(32)
    ]

    results.append(
        run_workload(
            llm=llm,
            name="mixed",
            prompt_lengths=mixed_prompt_lengths,
            output_lengths=mixed_output_lengths,
            vocab_size=config.vocab_size,
            seed=2,
        )
    )

    dtype = getattr(
        config,
        "dtype",
        torch.float16,
    )

    output = {
        "metadata": runtime_metadata(
            model_path,
            dtype,
        ),
        "results": results,
    }

    save_json(
        args.output,
        output,
    )


if __name__ == "__main__":
    main()