"""Unit tests for pure-PyTorch / Apple Silicon (MPS) spconv.pytorch drop-in."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

import spconv.pytorch as spconv


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def _random_sparse_tensor(
    batch_size: int,
    spatial_shape: tuple[int, int, int],
    in_channels: int,
    density: float,
    device: torch.device,
    seed: int = 123,
    dtype: torch.dtype = torch.float32,
) -> tuple[spconv.SparseConvTensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    D, H, W = spatial_shape
    mask = torch.rand((batch_size, D, H, W), generator=g) < density
    mask[0, D // 2, H // 2, W // 2] = True
    coords = torch.nonzero(mask, as_tuple=False).to(dtype=torch.int32, device=device)
    feats = torch.randn((coords.shape[0], in_channels), generator=g).to(device=device, dtype=dtype)
    spt = spconv.SparseConvTensor(feats, coords, spatial_shape, batch_size)
    dense = spt.dense(channels_first=True)
    return spt, dense


def _spconv_weight_to_dense(w_krsc: torch.Tensor) -> torch.Tensor:
    # spconv KRSC (C_out, kD, kH, kW, C_in) -> PyTorch (C_out, C_in, kD, kH, kW)
    return w_krsc.permute(0, 4, 1, 2, 3).contiguous()


class TestSpconvMPSParity(unittest.TestCase):
    def test_subm_conv3d_matches_dense_conv3d_on_active_sites(self) -> None:
        for dev in _devices():
            with self.subTest(device=str(dev)):
                spt, dense = _random_sparse_tensor(2, (8, 9, 7), 6, 0.25, dev, seed=10)
                layer = spconv.SubMConv3d(6, 10, kernel_size=3, dilation=1, bias=True, indice_key="subm0").to(dev)
                out_sp = layer(spt)
                # Second call exercises cached rulebook
                out_sp2 = layer(spt)
                self.assertTrue(torch.allclose(out_sp.features, out_sp2.features, atol=1e-6))

                w_dense = _spconv_weight_to_dense(layer.weight)
                ref_dense = F.conv3d(dense, w_dense, bias=layer.bias, stride=1, padding=1, dilation=1)
                idx = spt.indices.long()
                ref_active = ref_dense[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]]
                max_err = float((out_sp.features - ref_active).abs().max().item())
                self.assertLess(max_err, 2e-5, f"SubMConv3d mismatch on {dev}: {max_err}")

    def test_subm_conv3d_dilated_matches_dense(self) -> None:
        for dev in _devices():
            with self.subTest(device=str(dev)):
                spt, dense = _random_sparse_tensor(2, (10, 10, 10), 4, 0.2, dev, seed=20)
                layer = spconv.SubMConv3d(4, 5, kernel_size=3, dilation=2, bias=True, indice_key="subm_d2").to(dev)
                out_sp = layer(spt)
                w_dense = _spconv_weight_to_dense(layer.weight)
                ref_dense = F.conv3d(dense, w_dense, bias=layer.bias, stride=1, padding=2, dilation=2)
                idx = spt.indices.long()
                ref_active = ref_dense[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]]
                max_err = float((out_sp.features - ref_active).abs().max().item())
                self.assertLess(max_err, 2e-5, f"Dilated SubMConv3d mismatch on {dev}: {max_err}")

    def test_strided_sparse_conv3d_matches_dense_conv3d(self) -> None:
        for dev in _devices():
            with self.subTest(device=str(dev)):
                spt, dense = _random_sparse_tensor(2, (8, 8, 8), 5, 0.3, dev, seed=30)
                layer = spconv.SparseConv3d(5, 8, kernel_size=3, stride=2, padding=1, bias=True, indice_key="down1").to(dev)
                out_sp = layer(spt)
                w_dense = _spconv_weight_to_dense(layer.weight)
                ref_dense = F.conv3d(dense, w_dense, bias=layer.bias, stride=2, padding=1)
                self.assertEqual(out_sp.spatial_shape, list(ref_dense.shape[2:]))
                idx = out_sp.indices.long()
                ref_active = ref_dense[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]]
                max_err = float((out_sp.features - ref_active).abs().max().item())
                self.assertLess(max_err, 2e-5, f"SparseConv3d mismatch on {dev}: {max_err}")

    def test_sparse_inverse_conv3d_matches_dense_conv_transpose3d(self) -> None:
        for dev in _devices():
            with self.subTest(device=str(dev)):
                spt, _ = _random_sparse_tensor(2, (8, 8, 8), 5, 0.25, dev, seed=40)
                down = spconv.SparseConv3d(5, 8, kernel_size=2, stride=2, padding=0, bias=False, indice_key="pair0").to(dev)
                up = spconv.SparseInverseConv3d(8, 5, kernel_size=2, bias=True, indice_key="pair0").to(dev)
                mid = down(spt)
                rec = up(mid)
                self.assertTrue(torch.equal(rec.indices, spt.indices))
                self.assertEqual(rec.spatial_shape, spt.spatial_shape)

                w_tr = up.weight.permute(4, 0, 1, 2, 3).contiguous()
                ref_dense = F.conv_transpose3d(mid.dense(channels_first=True), w_tr, bias=up.bias, stride=2, padding=0)
                idx = spt.indices.long()
                ref_active = ref_dense[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]]
                max_err = float((rec.features - ref_active).abs().max().item())
                self.assertLess(max_err, 2e-5, f"SparseInverseConv3d mismatch on {dev}: {max_err}")

    def test_autograd_backward_matches_dense_gradients(self) -> None:
        for dev in _devices():
            with self.subTest(device=str(dev)):
                spt, _ = _random_sparse_tensor(1, (6, 6, 6), 4, 0.35, dev, seed=55)
                feats_sp = spt.features.detach().clone().requires_grad_(True)
                spt_grad = spconv.SparseConvTensor(feats_sp, spt.indices, spt.spatial_shape, spt.batch_size)

                layer = spconv.SubMConv3d(4, 6, kernel_size=3, bias=True, indice_key="g0").to(dev)
                out_sp = layer(spt_grad)
                loss_sp = (out_sp.features ** 2).sum()
                loss_sp.backward()

                # Dense reference with identical weights and loss on active sites only
                feats_ref = spt.features.detach().clone().requires_grad_(True)
                dense_cl = torch.zeros((1, 6, 6, 6, 4), device=dev)
                idx = spt.indices.long()
                dense_cl = dense_cl.index_put(
                    (idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]), feats_ref
                )
                dense_ref = dense_cl.permute(0, 4, 1, 2, 3)
                w_ref = _spconv_weight_to_dense(layer.weight.detach()).requires_grad_(True)
                b_ref = layer.bias.detach().clone().requires_grad_(True)
                out_dense = F.conv3d(dense_ref, w_ref, bias=b_ref, stride=1, padding=1)
                active_dense = out_dense[idx[:, 0], :, idx[:, 1], idx[:, 2], idx[:, 3]]
                loss_ref = (active_dense ** 2).sum()
                loss_ref.backward()

                self.assertLess(float((feats_sp.grad - feats_ref.grad).abs().max().item()), 1e-4)
                w_grad_sp = _spconv_weight_to_dense(layer.weight.grad)
                self.assertLess(float((w_grad_sp - w_ref.grad).abs().max().item()), 1e-4)
                self.assertLess(float((layer.bias.grad - b_ref.grad).abs().max().item()), 1e-4)

    def test_sparse_sequential_with_standard_modules(self) -> None:
        for dev in _devices():
            with self.subTest(device=str(dev)):
                spt, _ = _random_sparse_tensor(2, (8, 8, 8), 4, 0.25, dev, seed=77)
                net = spconv.SparseSequential(
                    spconv.SubMConv3d(4, 8, kernel_size=3, indice_key="s0", name="subm0"),
                    nn.LayerNorm(8),
                    nn.SiLU(),
                    spconv.SparseConv3d(8, 12, kernel_size=2, stride=2, indice_key="d0"),
                    nn.ReLU(),
                    spconv.SparseInverseConv3d(12, 4, kernel_size=2, indice_key="d0"),
                ).to(dev)
                out = net(spt)
                self.assertEqual(out.features.shape, spt.features.shape)
                self.assertEqual(out.spatial_shape, spt.spatial_shape)
                self.assertTrue(torch.isfinite(out.features).all())
                out.features.sum().backward()
                self.assertIsNotNone(net[0].weight.grad)

    def test_fp16_execution_and_from_dense_roundtrip(self) -> None:
        for dev in _devices():
            with self.subTest(device=str(dev)):
                spt, _ = _random_sparse_tensor(1, (6, 6, 6), 8, 0.3, dev, seed=88, dtype=torch.float16)
                layer = spconv.SubMConv3d(8, 8, kernel_size=3, indice_key="fp16").to(device=dev, dtype=torch.float16)
                with torch.inference_mode():
                    out = layer(spt)
                self.assertEqual(out.features.dtype, torch.float16)
                self.assertTrue(torch.isfinite(out.features).all())

                # Round-trip SparseConvTensor.from_dense(channels_last)
                dense_cl = spt.dense(channels_first=False)
                rebuilt = spconv.SparseConvTensor.from_dense(dense_cl)
                self.assertTrue(torch.allclose(rebuilt.dense(channels_first=False), dense_cl))
                copy_t = rebuilt.shadow_copy()
                self.assertIs(copy_t.indices, rebuilt.indices)

    def test_empty_tensor_and_coordinate_bounds(self) -> None:
        dev = torch.device("cpu")
        empty_f = torch.empty((0, 4), dtype=torch.float32, device=dev)
        empty_c = torch.empty((0, 4), dtype=torch.int32, device=dev)
        spt = spconv.SparseConvTensor(empty_f, empty_c, [8, 8, 8], batch_size=1)
        out = spconv.SubMConv3d(4, 6, 3, indice_key="empty")(spt)
        self.assertEqual(out.features.shape, (0, 6))

        bad_c = torch.tensor([[0, 9000, 0, 0]], dtype=torch.int32, device=dev)
        bad_f = torch.ones((1, 4), dtype=torch.float32, device=dev)
        bad_spt = spconv.SparseConvTensor(bad_f, bad_c, [9001, 8, 8], batch_size=1)
        with self.assertRaises(ValueError):
            spconv.SubMConv3d(4, 4, 3)(bad_spt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
