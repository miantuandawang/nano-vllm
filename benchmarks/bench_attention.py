from __future__ import annotations

import argparse
import math

import torch
from flash_attn import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from transformers import AutoConfig

from common import (
    cuda_benchmark,
    parse_dtype,
    parse_int_list,
    resolve_model_path,
    runtime_metadata,
    save_json,
)


def benchmark_prefill(
    config,
    dtype,
    seq_lens,
    batch_sizes,
    warmup,
    repeat,
):
    device = "cuda"

    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads

    head_dim = getattr(
        config,
        "head_dim",
        config.hidden_size // num_heads,
    )

    scale = head_dim ** -0.5

    results = []

    for batch_size in batch_sizes:
        for seq_len in seq_lens:
            total_tokens = batch_size * seq_len

            q = torch.randn(
                total_tokens,
                num_heads,
                head_dim,
                device=device,
                dtype=dtype,
            )

            k = torch.randn(
                total_tokens,
                num_kv_heads,
                head_dim,
                device=device,
                dtype=dtype,
            )

            v = torch.randn_like(k)

            cu_seqlens = torch.arange(
                0,
                total_tokens + 1,
                seq_len,
                device=device,
                dtype=torch.int32,
            )

            def run():
                return flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    max_seqlen_q=seq_len,
                    cu_seqlens_q=cu_seqlens,
                    max_seqlen_k=seq_len,
                    cu_seqlens_k=cu_seqlens,
                    softmax_scale=scale,
                    causal=True,
                )

            stats = cuda_benchmark(
                run,
                warmup,
                repeat,
            )

            p50_s = stats["p50_ms"] / 1000.0

            row = {
                "phase": "prefill",
                "batch_size": batch_size,
                "seq_len": seq_len,
                "total_query_tokens": total_tokens,
                "tokens_per_second": (
                    total_tokens / p50_s
                ),
                **stats,
            }

            results.append(row)

            print(
                "PREFILL "
                f"bs={batch_size:3d} "
                f"seq={seq_len:6d} "
                f"p50={stats['p50_ms']:9.4f} ms "
                f"tok/s={row['tokens_per_second']:12.1f}"
            )

            del q, k, v, cu_seqlens
            torch.cuda.empty_cache()

    return results


def benchmark_decode(
    config,
    dtype,
    context_lens,
    batch_sizes,
    page_size,
    warmup,
    repeat,
):
    device = "cuda"

    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads

    head_dim = getattr(
        config,
        "head_dim",
        config.hidden_size // num_heads,
    )

    scale = head_dim ** -0.5

    results = []

    for batch_size in batch_sizes:
        for context_len in context_lens:
            blocks_per_seq = math.ceil(
                context_len / page_size
            )

            total_blocks = (
                batch_size * blocks_per_seq
            )

            q = torch.randn(
                batch_size,
                num_heads,
                head_dim,
                device=device,
                dtype=dtype,
            )

            k_cache = torch.randn(
                total_blocks,
                page_size,
                num_kv_heads,
                head_dim,
                device=device,
                dtype=dtype,
            )

            v_cache = torch.randn_like(k_cache)

            block_table = torch.arange(
                total_blocks,
                device=device,
                dtype=torch.int32,
            ).view(
                batch_size,
                blocks_per_seq,
            )

            cache_seqlens = torch.full(
                (batch_size,),
                context_len,
                device=device,
                dtype=torch.int32,
            )

            def run():
                return flash_attn_with_kvcache(
                    q.unsqueeze(1),
                    k_cache,
                    v_cache,
                    cache_seqlens=cache_seqlens,
                    block_table=block_table,
                    softmax_scale=scale,
                    causal=True,
                )

            stats = cuda_benchmark(
                run,
                warmup,
                repeat,
            )

            p50_s = stats["p50_ms"] / 1000.0

            row = {
                "phase": "decode",
                "batch_size": batch_size,
                "q_len": 1,
                "context_len": context_len,
                "page_size": page_size,
                "query_tokens_per_second": (
                    batch_size / p50_s
                ),
                "kv_tokens_read_per_second": (
                    batch_size
                    * context_len
                    / p50_s
                ),
                **stats,
            }

            results.append(row)

            print(
                "DECODE  "
                f"bs={batch_size:3d} "
                f"ctx={context_len:6d} "
                f"p50={stats['p50_ms']:9.4f} ms "
                f"query tok/s="
                f"{row['query_tokens_per_second']:12.1f}"
            )

            del (
                q,
                k_cache,
                v_cache,
                block_table,
                cache_seqlens,
            )

            torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--dtype",
        default="float16",
    )

    parser.add_argument(
        "--prefill-seq-lens",
        default="128,512,2048,4096",
    )

    parser.add_argument(
        "--prefill-batch-sizes",
        default="1",
    )

    parser.add_argument(
        "--decode-context-lens",
        default="128,512,2048,4096,8192",
    )

    parser.add_argument(
        "--decode-batch-sizes",
        default="1,8,32",
    )

    parser.add_argument(
        "--page-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--output-dir",
        default="results/baseline",
    )

    args = parser.parse_args()

    assert torch.cuda.is_available()

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    model_path = resolve_model_path(
        args.model
    )

    dtype = parse_dtype(
        args.dtype
    )

    config = AutoConfig.from_pretrained(
        model_path
    )

    prefill_results = benchmark_prefill(
        config=config,
        dtype=dtype,
        seq_lens=parse_int_list(
            args.prefill_seq_lens
        ),
        batch_sizes=parse_int_list(
            args.prefill_batch_sizes
        ),
        warmup=args.warmup,
        repeat=args.repeat,
    )

    decode_results = benchmark_decode(
        config=config,
        dtype=dtype,
        context_lens=parse_int_list(
            args.decode_context_lens
        ),
        batch_sizes=parse_int_list(
            args.decode_batch_sizes
        ),
        page_size=args.page_size,
        warmup=args.warmup,
        repeat=args.repeat,
    )

    metadata = runtime_metadata(
        model_path,
        dtype,
    )

    save_json(
        f"{args.output_dir}/attention_prefill.json",
        {
            "metadata": metadata,
            "results": prefill_results,
        },
    )

    save_json(
        f"{args.output_dir}/attention_decode.json",
        {
            "metadata": metadata,
            "results": decode_results,
        },
    )


if __name__ == "__main__":
    main()