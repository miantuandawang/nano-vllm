import torch

from kernels.triton_softmax import triton_softmax


@torch.no_grad()
def check_shape(rows, width, dtype=torch.float16):
    torch.manual_seed(0)

    x = torch.randn(
        (rows, width),
        device="cuda",
        dtype=dtype,
    )

    y_triton = triton_softmax(x)

    # 使用 FP32 作为 reference，再转回原 dtype
    y_ref = torch.softmax(
        x.float(),
        dim=-1,
    ).to(dtype)

    torch.testing.assert_close(
        y_triton,
        y_ref,
        atol=3e-3,
        rtol=3e-3,
    )

    row_sum = y_triton.float().sum(dim=-1)

    torch.testing.assert_close(
        row_sum,
        torch.ones_like(row_sum),
        atol=3e-3,
        rtol=3e-3,
    )

    assert torch.isfinite(y_triton).all()


def test_softmax_regular():
    shapes = [
        (1, 128),
        (8, 1024),
        (32, 4096),
        (128, 8192),
    ]

    for shape in shapes:
        check_shape(*shape)


def test_softmax_irregular():
    shapes = [
        (1, 127),
        (3, 129),
        (7, 1000),
        (5, 1023),
        (9, 1025),
        (3, 4095),
        (3, 4097),
    ]

    for shape in shapes:
        check_shape(*shape)


def test_softmax_large_values():
    x = torch.tensor(
        [
            [1000.0, 1001.0, 1002.0],
            [-1000.0, -1001.0, -1002.0],
        ],
        device="cuda",
        dtype=torch.float16,
    )

    y_triton = triton_softmax(x)

    y_ref = torch.softmax(
        x.float(),
        dim=-1,
    ).half()

    torch.testing.assert_close(
        y_triton,
        y_ref,
        atol=3e-3,
        rtol=3e-3,
    )

    assert torch.isfinite(y_triton).all()