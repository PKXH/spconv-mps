"""Unit tests for Open Marching Cubes (permissive FlexiCubes inference replacement)."""

from __future__ import annotations

import unittest

import torch

from open_marching_cubes import OpenMarchingCubesExtractor, construct_voxel_grid_fast


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def _dense_grid(res_xyz: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    rx, ry, rz = res_xyz
    xs = torch.linspace(-0.5, 0.5, rx + 1, device=device)
    ys = torch.linspace(-0.5, 0.5, ry + 1, device=device)
    zs = torch.linspace(-0.5, 0.5, rz + 1, device=device)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


class TestOpenMarchingCubes(unittest.TestCase):
    def test_dense_cubic_sphere_and_attribute_interpolation(self) -> None:
        radius = 0.32
        res = 32
        for dev in _devices():
            with self.subTest(device=str(dev)):
                vg = _dense_grid((res, res, res), dev)
                sdf = vg.norm(dim=-1) - radius
                # Apply a known translation + scale deformation and linear 6-channel attributes
                shift = torch.tensor([0.1, -0.05, 0.02], device=dev)
                deformed_vg = vg * 1.2 + shift
                attrs = torch.cat([vg + 0.5, (vg * 2.0)], dim=-1)  # [N, 6]

                ext = OpenMarchingCubesExtractor(device=dev)
                verts, faces, l_dev, colors = ext(
                    voxelgrid_vertices=deformed_vg,
                    scalar_field=sdf,
                    cube_idx=None,
                    resolution=res,
                    voxelgrid_colors=attrs,
                )
                self.assertEqual(verts.device.type, dev.type)
                self.assertEqual(faces.device.type, dev.type)
                self.assertGreater(verts.shape[0], 500)
                self.assertGreater(faces.shape[0], 1000)
                self.assertEqual(l_dev.shape, (1,))
                self.assertIsNotNone(colors)
                self.assertEqual(colors.shape, (verts.shape[0], 6))

                # Undo linear deformation -> every vertex should lie on the sphere of radius 0.32
                unshifted = (verts - shift) / 1.2
                radii = unshifted.norm(dim=-1)
                max_rad_err = float((radii - radius).abs().max().item())
                self.assertLess(max_rad_err, 5e-3, f"Sphere radius error too high: {max_rad_err}")

                # Trilinearly interpolated linear color field should be exact!
                expected_rgb = unshifted + 0.5
                color_err = float((colors[:, :3] - expected_rgb).abs().max().item())
                self.assertLess(color_err, 1e-4, f"Color interpolation mismatch: {color_err}")

    def test_non_cubic_resolution_and_3tuple_mode(self) -> None:
        dev = torch.device("cpu")
        res_xyz = (16, 20, 24)
        vg = _dense_grid(res_xyz, dev)
        sdf = vg.norm(dim=-1) - 0.30

        ext = OpenMarchingCubesExtractor(device=dev, return_colors=False)
        out = ext(voxelgrid_vertices=vg, scalar_field=sdf, cube_idx=None, resolution=res_xyz)
        self.assertEqual(len(out), 3)
        verts, faces, l_dev = out
        self.assertGreater(verts.shape[0], 200)
        self.assertGreater(faces.shape[0], 400)
        self.assertLess(float((verts.norm(dim=-1) - 0.30).abs().max().item()), 1e-2)
        self.assertEqual(float(l_dev.item()), 0.0)

    def test_sparse_active_shell_extraction(self) -> None:
        dev = torch.device("cpu")
        res = 32
        radius = 0.30
        vg_dense = _dense_grid((res, res, res), dev)
        sdf_dense = vg_dense.norm(dim=-1) - radius
        # Keep only a narrow sparse band of vertices near the surface (|sdf| < 0.12)
        active_mask = sdf_dense.abs() < 0.12
        vg_sparse = vg_dense[active_mask]
        sdf_sparse = sdf_dense[active_mask]
        colors_sparse = vg_sparse + 0.5
        self.assertLess(vg_sparse.shape[0], vg_dense.shape[0] // 2)

        ext = OpenMarchingCubesExtractor(device=dev, sparse_bounds=(-0.5, 0.5), sparse_fill_value=1.0)
        verts, faces, _, colors = ext(
            voxelgrid_vertices=vg_sparse,
            scalar_field=sdf_sparse,
            cube_idx=None,
            resolution=res,
            voxelgrid_colors=colors_sparse,
        )
        self.assertGreater(verts.shape[0], 400)
        self.assertGreater(faces.shape[0], 800)
        max_rad_err = float((verts.norm(dim=-1) - radius).abs().max().item())
        self.assertLess(max_rad_err, 6e-3, f"Sparse shell radius error: {max_rad_err}")
        self.assertIsNotNone(colors)

    def test_dense_grid_with_subset_cube_idx(self) -> None:
        dev = torch.device("cpu")
        res = 24
        radius = 0.32
        vg = _dense_grid((res, res, res), dev)
        sdf = vg.norm(dim=-1) - radius
        n = res + 1
        # Build cube_idx only for the x >= 0 hemisphere (cx >= res // 2)
        cxs = torch.arange(res // 2, res, dtype=torch.long)
        cys = torch.arange(0, res, dtype=torch.long)
        czs = torch.arange(0, res, dtype=torch.long)
        gx, gy, gz = torch.meshgrid(cxs, cys, czs, indexing="ij")
        origins = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        corners = torch.tensor(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
            dtype=torch.long,
        )
        c_ijk = origins.unsqueeze(1) + corners.unsqueeze(0)
        cube_idx = c_ijk[:, :, 0] * (n * n) + c_ijk[:, :, 1] * n + c_ijk[:, :, 2]

        ext = OpenMarchingCubesExtractor(device=dev)
        verts, faces, _, _ = ext(vg, sdf, cube_idx, res)
        self.assertGreater(verts.shape[0], 100)
        self.assertGreater(faces.shape[0], 200)
        # Every extracted vertex must lie in the x >= 0 hemisphere (within fp tolerance)
        self.assertGreaterEqual(float(verts[:, 0].min().item()), -1e-5)
        self.assertLess(float((verts.norm(dim=-1) - radius).abs().max().item()), 1e-2)

    def test_sparse_grid_with_explicit_cube_idx_and_empty_cube_idx(self) -> None:
        dev = torch.device("cpu")
        res = 24
        radius = 0.30
        # Build active voxel cells via construct_voxel_grid_fast on the x >= 0 hemisphere only,
        # while passing a superset of vertices that also covers x < 0.
        xs = torch.arange(0, res, dtype=torch.int32)
        gx, gy, gz = torch.meshgrid(xs, xs, xs, indexing="ij")
        all_cells = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        centers = (all_cells.float() + 0.5) / float(res) - 0.5
        shell_cells = all_cells[(centers.norm(dim=-1) - radius).abs() < 0.12]
        verts_ijk, all_cubes = construct_voxel_grid_fast(shell_cells)
        vg_sparse = verts_ijk.float() / float(res) - 0.5
        sdf_sparse = vg_sparse.norm(dim=-1) - radius

        # Keep only cubes whose origin has cx >= res // 2
        keep_cubes = shell_cells[:, 0] >= (res // 2)
        subset_cubes = all_cubes[keep_cubes]

        ext = OpenMarchingCubesExtractor(device=dev)
        verts, faces, _, _ = ext(vg_sparse, sdf_sparse, subset_cubes, res)
        self.assertGreater(verts.shape[0], 100)
        self.assertGreater(faces.shape[0], 200)
        self.assertGreaterEqual(float(verts[:, 0].min().item()), -1e-5)
        self.assertLess(float((verts.norm(dim=-1) - radius).abs().max().item()), 1e-2)

        # Empty cube_idx must return empty mesh cleanly
        ev, ef, _, _ = ext(vg_sparse, sdf_sparse, torch.empty((0, 8), dtype=torch.long), res)
        self.assertEqual(ev.shape, (0, 3))
        self.assertEqual(ef.shape, (0, 3))

    def test_sparse_neg1_pos1_bounds_autodetect(self) -> None:
        dev = torch.device("cpu")
        res = 24
        radius = 0.65
        xs = torch.linspace(-1.0, 1.0, res + 1, device=dev)
        gx, gy, gz = torch.meshgrid(xs, xs, xs, indexing="ij")
        vg_dense = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        sdf_dense = vg_dense.norm(dim=-1) - radius
        mask = sdf_dense.abs() < 0.25
        ext = OpenMarchingCubesExtractor(device=dev)  # default sparse_bounds=None auto-detects [-1, 1]
        verts, faces, _, _ = ext(vg_dense[mask], sdf_dense[mask], None, res)
        self.assertGreater(verts.shape[0], 200)
        self.assertGreater(faces.shape[0], 400)
        self.assertLess(float((verts.norm(dim=-1) - radius).abs().max().item()), 2e-2)

    def test_empty_sdf_and_unsupported_modes(self) -> None:
        dev = torch.device("cpu")
        vg = _dense_grid((8, 8, 8), dev)
        sdf_all_pos = torch.ones((vg.shape[0],), device=dev)
        ext = OpenMarchingCubesExtractor(device=dev)
        verts, faces, _, colors = ext(vg, sdf_all_pos, None, 8, voxelgrid_colors=vg)
        self.assertEqual(verts.shape, (0, 3))
        self.assertEqual(faces.shape, (0, 3))
        self.assertEqual(colors.shape, (0, 3))

        with self.assertRaises(NotImplementedError):
            ext(vg, sdf_all_pos, None, 8, training=True)
        with self.assertRaises(NotImplementedError):
            ext(vg, sdf_all_pos, None, 8, output_tetmesh=True)

    def test_construct_voxel_grid_fast_matches_reference(self) -> None:
        corners = torch.tensor(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
            dtype=torch.int64,
        )
        g = torch.Generator().manual_seed(42)
        coords_cpu = torch.randint(0, 64, (500, 3), generator=g, dtype=torch.int32)
        coords_cpu = torch.unique(coords_cpu, dim=0)

        # Reference on CPU
        ref_verts_raw = (corners.unsqueeze(0) + coords_cpu.long().unsqueeze(1)).reshape(-1, 3)
        ref_verts, ref_inv = torch.unique(ref_verts_raw, dim=0, return_inverse=True)
        ref_cubes = ref_inv.reshape(-1, 8)
        ref_expanded = ref_verts[ref_cubes]

        for dev in _devices():
            with self.subTest(device=str(dev)):
                coords = coords_cpu.to(dev)
                verts_u, cubes = construct_voxel_grid_fast(coords)
                self.assertEqual(verts_u.device.type, dev.type)
                self.assertEqual(cubes.device.type, dev.type)
                self.assertEqual(verts_u.shape, ref_verts.shape)
                self.assertEqual(cubes.shape, ref_cubes.shape)
                # Every cube's 8 corner coordinates must match the reference exactly
                got_expanded = verts_u[cubes].cpu().long()
                self.assertTrue(torch.equal(got_expanded, ref_expanded))

        # Empty & out-of-bounds checks
        ev, ec = construct_voxel_grid_fast(torch.empty((0, 3), dtype=torch.int32))
        self.assertEqual(ev.shape, (0, 3))
        self.assertEqual(ec.shape, (0, 8))
        with self.assertRaises(ValueError):
            construct_voxel_grid_fast(torch.tensor([[5000, 0, 0]], dtype=torch.int32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
