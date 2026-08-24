from __future__ import annotations

import argparse
import math

import torch
from transformers import AutoConfig

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import get_rope

from common import (
    cuda_benchmark,
    parse_dtype,
    parse_int_list,
    resolve_model_path,
    runtime_metadata,
    save_json,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
    )

    parser.add_argument(
        "--tokens",
        type=str,
        default="1,8,32,128,512,2048",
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
        "--output",
        type=str,
        default="results/baseline/kernels.json",
    )

    args = parser.parse_args()

    assert torch.cuda.is_available()

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    model_path = resolve_model_path(args.model)
    dtype = parse_dtype(args.dtype)
    tokens_list = parse_int_list(args.tokens)

    config = AutoConfig.from_pretrained(model_path)

    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size

    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads

    head_dim = getattr(
        config,
        "head_dim",
        hidden_size // num_heads,
    )

    eps = getattr(
        config,
        "rms_norm_eps",
        1e-6,
    )

    max_position = config.max_position_embeddings

    rope_theta = getattr(
        config,
        "rope_theta",
        1_000_000,
    )

    device = "cuda"

    hidden_norm = RMSNorm(
        hidden_size,
        eps=eps,
    ).to(
        device=device,
        dtype=dtype,
    )

    silu_and_mul = SiluAndMul().to(device)

    rope = get_rope(
        head_dim,
        head_dim,
        max_position,
        rope_theta,
    ).to(device)

    results = []

    def add_result(
        op: str,
        tokens: int,
        stats: dict,
        extra: dict | None = None,
    ):
        row = {
            "op": op,
            "tokens": tokens,
            **stats,
        }

        if extra:
            row.update(extra)

        results.append(row)

        print(
            f"{op:24s} "
            f"tokens={tokens:5d} "
            f"p50={stats['p50_ms'] * 1000:9.3f} us "
            f"p95={stats['p95_ms'] * 1000:9.3f} us"
        )

    for tokens in tokens_list:
        print(f"\n=== tokens={tokens} ===")

        #
        # RMSNorm
        #
        x = torch.randn(
            tokens,
            hidden_size,
            device=device,
            dtype=dtype,
        )

        stats = cuda_benchmark(
            lambda: hidden_norm(x),
            args.warmup,
            args.repeat,
        )

        add_result(
            "rmsnorm_hidden",
            tokens,
            stats,
            {
                "hidden_size": hidden_size,
            },
        )

        #
        # Add + RMSNorm
        #
        residual = torch.randn_like(x)

        stats = cuda_benchmark(
            lambda: hidden_norm(x, residual),
            args.warmup,
            args.repeat,
        )

        add_result(
            "add_rmsnorm_hidden",
            tokens,
            stats,
            {
                "hidden_size": hidden_size,
            },
        )

        #
        # SiLU-and-Mul
        #
        gate_up = torch.randn(
            tokens,
            2 * intermediate_size,
            device=device,
            dtype=dtype,
        )

        stats = cuda_benchmark(
            lambda: silu_and_mul(gate_up),
            args.warmup,
            args.repeat,
        )

        add_result(
            "silu_and_mul",
            tokens,
            stats,
            {
                "intermediate_size": intermediate_size,
            },
        )

        #
        # RoPE
        #
        positions = torch.arange(
            tokens,
            device=device,
            dtype=torch.long,
        )

        query = torch.randn(
            tokens,
            num_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )

        key = torch.randn(
            tokens,
            num_kv_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )

        stats = cuda_benchmark(
            lambda: rope(
                positions,
                query,
                key,
            ),
            args.warmup,
            args.repeat,
        )

        add_result(
            "rope",
            tokens,
            stats,
            {
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
            },
        )

        #
        # KV cache store
        #
        page_size = 256

        num_blocks = max(
            1,
            math.ceil(tokens / page_size),
        )

        key_small = torch.randn(
            tokens,
            num_kv_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )

        value_small = torch.randn_like(key_small)

        k_cache = torch.empty(
            num_blocks,
            page_size,
            num_kv_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )

        v_cache = torch.empty_like(k_cache)

        slot_mapping = torch.arange(
            tokens,
            device=device,
            dtype=torch.int32,
        )

        stats = cuda_benchmark(
            lambda: store_kvcache(
                key_small,
                value_small,
                k_cache,
                v_cache,
                slot_mapping,
            ),
            args.warmup,
            args.repeat,
        )

        add_result(
            "kv_cache_store",
            tokens,
            stats,
            {
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "page_size": page_size,
            },
        )

        del (
            x,
            residual,
            gate_up,
            query,
            key,
            key_small,
            value_small,
            k_cache,
            v_cache,
            slot_mapping,
        )

        torch.cuda.empty_cache()

    output = {
        "metadata": runtime_metadata(
            model_path,
            dtype,
        ),
        "config": {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
        },
        "results": results,
    }

    save_json(
        args.output,
        output,
    )


if __name__ == "__main__":
    main()