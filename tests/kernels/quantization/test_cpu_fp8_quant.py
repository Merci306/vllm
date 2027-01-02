# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the CPU static and dynamic per-token FP8 quant ops.

Run `pytest tests/kernels/quantization/test_cpu_fp8_quant.py -v`.
"""

import pytest
import torch

import vllm._custom_ops as ops
from tests.kernels.quant_utils import FP8_DTYPE, ref_dynamic_per_token_quant
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    scaled_quantize,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

DTYPES = [torch.bfloat16, torch.float16, torch.float32]
NUM_TOKENS = [1, 7, 128]
HIDDEN_SIZES = [17, 256, 1025]


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("do_scale_ub", [True, False])
@torch.inference_mode()
def test_dynamic_per_token_fp8_quant(
    num_tokens: int, hidden_size: int, dtype: torch.dtype, do_scale_ub: bool
) -> None:
    set_random_seed(0)
    x = torch.rand(num_tokens, hidden_size, dtype=dtype) + 1e-6
    scale_ub = torch.mean(x).to(torch.float32) if do_scale_ub else None

    ref_out, ref_scales = ref_dynamic_per_token_quant(x, FP8_DTYPE, scale_ub)
    out, scales = ops.scaled_fp8_quant(
        x, scale_ub=scale_ub, use_per_token_if_dynamic=True
    )

    torch.testing.assert_close(ref_scales, scales)
    torch.testing.assert_close(ref_out.float(), out.float())


@pytest.mark.parametrize("hidden_size", [256, 1025])
@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_dynamic_per_token_fp8_quant_token_padding(
    hidden_size: int, dtype: torch.dtype
) -> None:
    """Padded output rows must not disturb the quantized real rows."""
    set_random_seed(0)
    x = torch.rand(5, hidden_size, dtype=dtype) + 1e-6
    ref_out, ref_scales = ref_dynamic_per_token_quant(x, FP8_DTYPE)
    out, scales = ops.scaled_fp8_quant(
        x, use_per_token_if_dynamic=True, num_token_padding=16
    )

    assert out.shape[0] == 16
    torch.testing.assert_close(ref_scales, scales[:5])
    torch.testing.assert_close(ref_out.float(), out[:5].float())


@pytest.mark.parametrize("num_tokens", [1, 7, 128])
@pytest.mark.parametrize("hidden_size", [256, 1024])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "group_shape", [(-1, -1), (-1, 1), (1, -1), (1, 128), (-1, 128)]
)
@torch.inference_mode()
def test_static_fp8_quant(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    group_shape: tuple[int, int],
) -> None:
    set_random_seed(0)
    x = torch.rand(num_tokens, hidden_size, dtype=dtype)
    ref_out, scale = scaled_quantize(
        x, GroupShape(*group_shape), FP8_DTYPE, compute_dtype=torch.float32
    )
    if group_shape in [(-1, 1), (1, -1)]:
        scale = scale.flatten()

    out, out_scale = ops.scaled_fp8_quant(x, scale=scale, group_shape=group_shape)

    torch.testing.assert_close(scale, out_scale)
    torch.testing.assert_close(ref_out.float(), out.float(), rtol=0.12, atol=1e-5)


@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_static_fp8_quant_saturates_per_tensor(dtype: torch.dtype) -> None:
    """Values beyond the FP8 range must clamp rather than become NaN."""
    x = torch.tensor([[1000.0, -1000.0, 1.0, 0.0]], dtype=dtype)
    scale = torch.tensor([1.0], dtype=torch.float32)

    out, _ = ops.scaled_fp8_quant(x, scale=scale)

    fp8_max = torch.finfo(FP8_DTYPE).max
    assert out.float().tolist() == [[fp8_max, -fp8_max, 1.0, 0.0]]


@pytest.mark.parametrize("dtype", DTYPES)
@torch.inference_mode()
def test_fp8_quant_valid_3d_views(dtype: torch.dtype) -> None:
    """Contiguous, column-sliced, and size-1 sliced 3D views must match reference."""
    set_random_seed(0)
    base = torch.rand(4, 6, 128, dtype=dtype) + 1e-6
    scale = torch.tensor([0.5], dtype=torch.float32)

    for view in [
        base,
        base[:, :, :64],
        base[:, :1, :],
        base[:, :1, :64],
    ]:
        out = torch.empty_like(view, dtype=FP8_DTYPE)
        ref = torch.empty_like(view, dtype=FP8_DTYPE)
        torch.ops._C.static_scaled_fp8_quant(out, view, scale)
        torch.ops._C.static_scaled_fp8_quant(ref, view.contiguous(), scale)
        torch.testing.assert_close(out.float(), ref.float())

        num_tokens = view.numel() // view.size(-1)
        dyn_out = torch.empty_like(view, dtype=FP8_DTYPE)
        dyn_ref = torch.empty_like(view, dtype=FP8_DTYPE)
        dyn_scale = torch.empty(num_tokens, dtype=torch.float32)
        dyn_ref_scale = torch.empty(num_tokens, dtype=torch.float32)
        torch.ops._C.dynamic_per_token_scaled_fp8_quant(dyn_out, view, dyn_scale, None)
        torch.ops._C.dynamic_per_token_scaled_fp8_quant(
            dyn_ref, view.contiguous(), dyn_ref_scale, None
        )
        torch.testing.assert_close(dyn_scale, dyn_ref_scale)
        torch.testing.assert_close(dyn_out.float(), dyn_ref.float())


@torch.inference_mode()
def test_fp8_quant_rejects_non_uniform_3d_and_overlapping_views() -> None:
    """Non-uniform 3D+ strides, 1D outputs, and overlapping outputs must error."""
    scale = torch.tensor([1.0], dtype=torch.float32)

    bad_inputs = [
        torch.randn(2, 6, 64)[:, :3, :],
        torch.randn(2, 4, 64).transpose(0, 1),
        torch.randn(2, 5, 3, 64)[:, :1, :, :],
        torch.randn(1, 4, 64).expand(2, 4, 64),
    ]
    for bad_in in bad_inputs:
        out = torch.empty(bad_in.shape, dtype=FP8_DTYPE)
        with pytest.raises(RuntimeError, match="uniform row stride"):
            torch.ops._C.static_scaled_fp8_quant(out, bad_in, scale)
        tok_scale = torch.empty(bad_in.numel() // 64, dtype=torch.float32)
        with pytest.raises(RuntimeError, match="uniform row stride"):
            torch.ops._C.dynamic_per_token_scaled_fp8_quant(
                out, bad_in, tok_scale, None
            )

    out_full = torch.zeros(2, 6, 64, dtype=FP8_DTYPE)
    x_good = torch.ones(2, 3, 64, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="uniform row stride"):
        torch.ops._C.static_scaled_fp8_quant(out_full[:, :3, :], x_good, scale)
    assert (out_full.view(torch.uint8) == 0).all()

    with pytest.raises(RuntimeError, match="at least 2 dims"):
        torch.ops._C.static_scaled_fp8_quant(
            torch.empty(64, dtype=FP8_DTYPE), torch.ones(1, 64), scale
        )

    expanded_out = torch.empty(1, 64, dtype=FP8_DTYPE).expand(4, 64)
    with pytest.raises(RuntimeError, match="overlap"):
        torch.ops._C.static_scaled_fp8_quant(expanded_out, torch.ones(4, 64), scale)
    with pytest.raises(RuntimeError, match="overlap"):
        torch.ops._C.dynamic_per_token_scaled_fp8_quant(
            expanded_out, torch.ones(4, 64), torch.empty(4), None
        )


@torch.inference_mode()
def test_fp8_quant_zero_sized_dims_and_invalid_group_shapes() -> None:
    """Zero-sized dims and invalid group/scale shapes must not divide by zero."""
    scale = torch.tensor([1.0], dtype=torch.float32)

    # Empty batch (num_tokens == 0) across per-tensor, 1D, 2D, and dynamic modes.
    x_empty_tok = torch.empty(0, 64, dtype=torch.bfloat16)
    out_empty_tok, _ = ops.scaled_fp8_quant(x_empty_tok, scale=scale)
    assert out_empty_tok.shape == (0, 64)

    out_pc, _ = ops.scaled_fp8_quant(
        x_empty_tok, scale=torch.ones(64, dtype=torch.float32), group_shape=(-1, 1)
    )
    assert out_pc.shape == (0, 64)

    out_pt, _ = ops.scaled_fp8_quant(
        x_empty_tok, scale=torch.empty(0, dtype=torch.float32), group_shape=(1, -1)
    )
    assert out_pt.shape == (0, 64)

    out_2d, _ = ops.scaled_fp8_quant(
        x_empty_tok, scale=torch.empty(0, 2, dtype=torch.float32)
    )
    assert out_2d.shape == (0, 64)

    out_dyn, dyn_scale = ops.scaled_fp8_quant(
        x_empty_tok, use_per_token_if_dynamic=True
    )
    assert out_dyn.shape == (0, 64)
    assert dyn_scale.shape == (0, 1)

    # Zero hidden size (hidden_size == 0).
    x_empty_hid = torch.empty(4, 0, dtype=torch.float32)
    out_hid, _ = ops.scaled_fp8_quant(x_empty_hid, scale=scale)
    assert out_hid.shape == (4, 0)
    out_hid_dyn, scale_hid_dyn = ops.scaled_fp8_quant(
        x_empty_hid, use_per_token_if_dynamic=True
    )
    assert out_hid_dyn.shape == (4, 0)
    assert scale_hid_dyn.shape == (4, 1)

    # Invalid zero/negative group_shape and zero-sized 2D scale on non-empty input.
    x = torch.ones(4, 64, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="positive or -1"):
        ops.scaled_fp8_quant(x, scale=torch.ones(4), group_shape=(0, -1))
    with pytest.raises(RuntimeError, match="positive or -1"):
        ops.scaled_fp8_quant(x, scale=torch.ones(4), group_shape=(-2, -1))
    with pytest.raises(RuntimeError, match="divisible by 2D scale"):
        ops.scaled_fp8_quant(x, scale=torch.empty(0, 2, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="divisible by 2D scale"):
        ops.scaled_fp8_quant(x, scale=torch.empty(4, 0, dtype=torch.float32))
