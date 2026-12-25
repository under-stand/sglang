"""OCP MX E8M0 scales decode 0 as 2^-127 and 255 as NaN through MXFP8 conversion."""

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=6, stage="base-b", runner_config="1-gpu-small")

import unittest

import torch

from sglang.srt.layers.quantization.mxfp8_block_convert import (
    _ue8m0_to_fp32,
    convert_mxfp8_weight_to_block_fp8,
    dequant_mxfp8_2d_to_bf16,
)
from sglang.test.test_utils import CustomTestCase

_E8M0_MIN_SCALE_BITS = 0x00400000
_MXFP8_GROUP = 32


def _devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _fp32_bits(value: torch.Tensor) -> int:
    return (
        int(value.detach().to("cpu").contiguous().view(torch.int32).item()) & 0xFFFFFFFF
    )


class TestMxfp8Ue8m0Endpoints(CustomTestCase):
    def test_all_256_e8m0_codes_match_ocp_mx(self):
        """A bare ``(code << 23)`` bitcast turns 0 into 0.0 and 255 into +inf."""
        for device in _devices():
            with self.subTest(device=device):
                codes = torch.arange(256, dtype=torch.uint8, device=device)
                decoded = _ue8m0_to_fp32(codes)

                self.assertEqual(decoded.dtype, torch.float32)
                self.assertEqual(_fp32_bits(decoded[0]), _E8M0_MIN_SCALE_BITS)
                self.assertEqual(decoded[0].item(), float(2.0**-127))

                expected = torch.pow(2.0, codes[1:255].to(torch.float32) - 127.0)
                self.assertTrue(torch.equal(decoded[1:255], expected))

                self.assertTrue(torch.isnan(decoded[255]).item())
                self.assertFalse(torch.isinf(decoded[255]).item())

    def test_dequant_and_block_convert_honor_endpoint_scales(self):
        """Scale 0 must keep 16*2^-127, and scale 255 must poison with NaN not +inf."""
        for device in _devices():
            with self.subTest(device=device):
                weight = torch.full(
                    (2, _MXFP8_GROUP),
                    16.0,
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                scales = torch.tensor([[0], [255]], dtype=torch.uint8, device=device)
                dequant = dequant_mxfp8_2d_to_bf16(weight, scales)

                expected_tiny = torch.tensor(16.0 * (2.0**-127), dtype=torch.bfloat16)
                self.assertEqual(dequant[0, 0].item(), expected_tiny.item())
                self.assertTrue(torch.isfinite(dequant[0]).all().item())
                self.assertTrue((dequant[0] != 0).all().item())
                self.assertTrue(torch.isnan(dequant[1]).all().item())
                self.assertFalse(torch.isinf(dequant[1]).any().item())

                _, scale_nan = convert_mxfp8_weight_to_block_fp8(
                    weight, scales[1:].expand(2, 1).contiguous()
                )
                self.assertTrue(torch.isnan(scale_nan).all().item())
                self.assertFalse(torch.isinf(scale_nan).any().item())

                _, scale_zero = convert_mxfp8_weight_to_block_fp8(
                    weight, scales[:1].expand(2, 1).contiguous()
                )
                self.assertTrue(torch.isfinite(scale_zero).all().item())
                self.assertFalse(torch.isnan(scale_zero).any().item())


if __name__ == "__main__":
    unittest.main()
