# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only integration tests for the UltraQuant cache dtype."""

import torch

from vllm.v1.attention.backends.ultraquant_attn import (
    UltraQuantAttentionBackend,
)
from vllm.v1.attention.ops.flydsl_ultraquant_decode import (
    ultraquant_flydsl_decode_eligible,
)
from vllm.v1.attention.ops.ultraquant.triton_store import _kv_cache_flat


def test_ultraquant_prefers_block_size_64():
    # FlyDSL D=256 decode geometry requires a 64-token KV block.
    assert UltraQuantAttentionBackend.get_preferred_block_size(16) == 64
    assert UltraQuantAttentionBackend.get_preferred_block_size(128) == 64


def test_ultraquant_flydsl_decode_routing():
    """CPU check of FlyDSL vs unified-Triton decode eligibility."""
    eligible = dict(
        head_size=256,
        num_kv_groups=8,
        has_sinks=False,
        sliding_window=None,
        flydsl_loaded=True,
    )
    assert ultraquant_flydsl_decode_eligible(**eligible)
    for gqa in (6, 8, 16):
        assert ultraquant_flydsl_decode_eligible(**{**eligible, "num_kv_groups": gqa})

    assert not ultraquant_flydsl_decode_eligible(**{**eligible, "flydsl_loaded": False})
    assert not ultraquant_flydsl_decode_eligible(**{**eligible, "head_size": 128})
    assert not ultraquant_flydsl_decode_eligible(**{**eligible, "num_kv_groups": 4})
    assert not ultraquant_flydsl_decode_eligible(**{**eligible, "has_sinks": True})
    assert not ultraquant_flydsl_decode_eligible(**{**eligible, "sliding_window": 4096})


def test_ultraquant_kv_cache_flat_preserves_storage_offset():
    """Multi-layer and hybrid padded KV caches carry positive storage_offset()."""
    num_layers, num_blocks, block_size, num_kv_heads, slot_b = 3, 2, 4, 2, 16
    padded_page_bytes = block_size * num_kv_heads * slot_b + 64

    # 1. Contiguous multi-layer LBNHC view sliced by layer.
    contig_buf = torch.arange(
        num_layers * num_blocks * block_size * num_kv_heads * slot_b,
        dtype=torch.uint8,
    ).view(num_layers, num_blocks, block_size, num_kv_heads, slot_b)
    contig_layer1 = contig_buf[1]
    contig_flat = _kv_cache_flat(contig_layer1)
    assert contig_flat.data_ptr() == contig_layer1.data_ptr()
    assert contig_flat.storage_offset() == contig_layer1.storage_offset()

    # 2. Non-contiguous hybrid padded-page view sliced by layer (layer >= 1).
    padded_buf = torch.zeros(
        num_layers, num_blocks, padded_page_bytes, dtype=torch.uint8
    )
    padded_view = torch.as_strided(
        padded_buf,
        size=(num_layers, num_blocks, num_kv_heads, block_size, slot_b),
        stride=(
            num_blocks * padded_page_bytes,
            padded_page_bytes,
            slot_b,
            num_kv_heads * slot_b,
            1,
        ),
    )
    # Matches TurboQuantAttentionImpl's (B, H, N, C) -> (B, N, H, C) transpose.
    layer1 = padded_view[1].transpose(1, 2)
    assert not layer1.is_contiguous()
    assert layer1.storage_offset() > 0

    flat = _kv_cache_flat(layer1)
    assert flat.data_ptr() == layer1.data_ptr()
    assert flat.storage_offset() == layer1.storage_offset()
    assert flat.numel() == (
        padded_buf.untyped_storage().nbytes() // layer1.element_size()
        - layer1.storage_offset()
    )

    # Strided writes into flat[blk*s0 + pos*s1 + head*s2] must land in layer 1
    # without touching layer 0.
    s0, s1, s2, _ = layer1.stride()
    flat[1 * s0 + 2 * s1 + 1 * s2] = 0x5A
    assert int(layer1[1, 2, 1, 0].item()) == 0x5A
    assert (padded_buf[0] == 0).all()

    # 3. Non-contiguous BLNHC layout (blocks outermost, layers interleaved).
    blnhc_buf = torch.zeros(
        num_blocks, num_layers, block_size, num_kv_heads, slot_b, dtype=torch.uint8
    )
    blnhc_layer2 = blnhc_buf[:, 2]
    assert not blnhc_layer2.is_contiguous()
    assert blnhc_layer2.storage_offset() > 0

    blnhc_flat = _kv_cache_flat(blnhc_layer2)
    assert blnhc_flat.data_ptr() == blnhc_layer2.data_ptr()
    assert blnhc_flat.storage_offset() == blnhc_layer2.storage_offset()
    bs0, bs1, bs2, _ = blnhc_layer2.stride()
    blnhc_flat[1 * bs0 + 3 * bs1 + 1 * bs2] = 0xA5
    assert int(blnhc_layer2[1, 3, 1, 0].item()) == 0xA5
    assert (blnhc_buf[:, 0] == 0).all()
    assert (blnhc_buf[:, 1] == 0).all()
