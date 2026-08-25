import pytest
import torch
from nanovllm.kernels.triton_basics import (
    triton_vector_add,
    triton_sum,
    triton_max,
)

@pytest.mark.parametrize(
    "n",
    [
        1,
        7,
        31,
        127,
        128,
        129,
        255,
        256,
        257,
        1000,
        1023,
        1024,
        1025,
        4097,
        100003,
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
def test_vector_add(n, dtype):
    torch.manual_seed(0)

    x = torch.randn(
        n,
        device="cuda",
        dtype=dtype,
    )

    y = torch.randn(
        n,
        device="cuda",
        dtype=dtype,
    )

    expected = x + y

    actual = triton_vector_add(
        x,
        y,
        block_size=256,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    "n",
    [
        1,
        7,
        31,
        255,
        256,
        257,
        1000,
        1023,
        1024,
        1025,
        4097,
        100003,
        1048579,
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
def test_sum(n, dtype):
    torch.manual_seed(0)

    x = torch.randn(
        n,
        device="cuda",
        dtype=dtype,
    )

    # FP32 reference
    expected = torch.sum(
        x,
        dtype=torch.float32,
    )

    actual = triton_sum(
        x,
        block_size=1024,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-2,
    )





@pytest.mark.parametrize(
    "n",
    [
        1,
        7,
        31,
        255,
        256,
        257,
        1000,
        1023,
        1024,
        1025,
        4097,
        100003,
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
def test_max(n, dtype):
    torch.manual_seed(0)

    # 故意让大量数值为负
    # 可以检测你是否错误地使用 other=0
    x = (
        torch.rand(
            n,
            device="cuda",
            dtype=dtype,
        )
        - 2.0
    )

    expected = torch.max(x).float()

    actual = triton_max(
        x,
        block_size=1024,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.0,
        atol=0.0,
    )