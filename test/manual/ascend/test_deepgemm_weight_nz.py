# SPDX-License-Identifier: Apache-2.0
"""Physical MegaMoE weight ABI parity on Ascend 950.

Requires the pinned DeepGEMM-Ascend build, torch-npu and Triton-Ascend.
Run: python test/manual/ascend/test_deepgemm_weight_nz.py
"""

import unittest

import deep_gemm
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from sglang.srt.hardware_backend.npu.moe.deepgemm_prefill import (
    _pack_deepgemm_weights_nz,
)
from sglang.test.test_utils import CustomTestCase


@triton.jit
def _read_storage(src, dst, count: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    data = tl.load(src + offsets, offsets < count, other=0)
    tl.store(dst + offsets, data, offsets < count)


def _physical_bytes(weight):
    # .cpu() on an NZ tensor converts to ND and would hide an ABI mismatch.
    # Read the same raw pointer that DeepGEMM's native binding consumes.
    size = weight.numel() * weight.element_size()
    result = torch.empty(size, dtype=torch.uint8, device=weight.device)
    _read_storage[(triton.cdiv(size, 1024),)](
        triton.reinterpret(weight, tl.uint8), result, size, BLOCK=1024
    )
    return result.cpu()


def _pair(shape, fp4):
    k = shape[-1]
    packed_shape = (*shape[:-1], k // 2 if fp4 else k)
    # Exercise all byte patterns, including both FP4 nibbles and FP8 NaNs.
    numel = 1
    for dim in packed_shape:
        numel *= dim
    weight = torch.arange(numel).remainder(256).to(torch.uint8).reshape(packed_shape)
    weight = weight.view(torch.int8 if fp4 else torch.float8_e4m3fn).npu()
    scale_shape = (*shape[:-1], k // 32)
    num_scales = numel // packed_shape[-1] * scale_shape[-1]
    scales = torch.tensor([0, 127, 248, 255], dtype=torch.uint8)
    scales = scales.repeat((num_scales + 3) // 4)[:num_scales].reshape(scale_shape)
    return weight, scales.view(torch.int16).npu()


class TestDeepGemmWeightNZ(CustomTestCase):
    def test_physical_weights_and_scales_match_vendor(self):
        # Multiple experts, N blocks, and unequal N/K expose axis/interleave
        # mistakes that square single-tile tensors would fail to detect.
        for fp4 in (True, False):
            for hidden, intermediate in ((512, 512), (1024, 768)):
                with self.subTest(fp4=fp4, hidden=hidden, intermediate=intermediate):
                    batch = (3,) if fp4 else ()
                    l1 = _pair((*batch, 2 * intermediate, hidden), fp4)
                    l2 = _pair((*batch, hidden, intermediate), fp4)
                    expected = deep_gemm.transform_weights_for_mega_moe(l1, l2)
                    actual = _pack_deepgemm_weights_nz(l1, l2)
                    for (weight, scale), (ref_weight, ref_scale) in zip(
                        actual, expected, strict=True
                    ):
                        self.assertEqual(weight.shape, ref_weight.shape)
                        self.assertEqual(weight.dtype, ref_weight.dtype)
                        self.assertTrue(weight.is_contiguous())
                        self.assertTrue(scale.is_contiguous())
                        # No hidden NZ padding may change the expert/N strides.
                        self.assertEqual(
                            weight.untyped_storage().nbytes(),
                            weight.numel() * weight.element_size(),
                        )
                        torch.testing.assert_close(
                            _physical_bytes(weight),
                            ref_weight.view(torch.uint8).flatten().cpu(),
                            rtol=0,
                            atol=0,
                        )
                        torch.testing.assert_close(
                            scale.cpu(), ref_scale.cpu(), rtol=0, atol=0
                        )


if __name__ == "__main__":
    unittest.main()
