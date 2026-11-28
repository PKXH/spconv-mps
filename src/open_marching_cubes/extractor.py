"""Open Marching Cubes: permissive inference-time replacement for NVIDIA FlexiCubes.

Provides a drop-in callable matching FlexiCubes.__call__(...) using standard
scikit-image Marching Cubes (Lorensen & Cline 1987; Lewiner 2003; BSD-3-Clause)
paired with trilinear F.grid_sample interpolation of learned vertex deformations
and multi-channel attributes (e.g. RGB colors + surface normals).

Also includes construct_voxel_grid_fast(coords), a CPU int64-packed replacement
for torch.unique(verts, dim=0, return_inverse=True) that eliminates Apple MPS
stalls on high-resolution (e.g. 256^3) sparse voxel grids.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_CUBE_CORNERS = torch.tensor(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=torch.int64,
)


def _normalize_resolution(resolution: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(resolution, int):
        r = int(resolution)
        if r <= 0:
            raise ValueError(f"resolution must be positive, got {r}")
        return (r, r, r)
    t = tuple(int(x) for x in resolution)
    if len(t) != 3 or any(x <= 0 for x in t):
        raise ValueError(f"Expected positive int or 3-tuple resolution, got {resolution!r}")
    return t


def construct_voxel_grid_fast(coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast CPU int64-packed replacement for FlexiCubes/TRELLIS construct_voxel_grid.

    Given active voxel cell origins `coords` of shape [M, 3] (integer coordinates in [0, 4094]),
    returns `(verts_unique, cubes)` where `verts_unique` has shape [V, 3] and `cubes` has
    shape [M, 8] indexing into `verts_unique`. Avoids Apple MPS `torch.unique(dim=0)` stalls.
    """
    dev = coords.device
    if coords.numel() == 0:
        empty_v = torch.empty((0, 3), dtype=coords.dtype, device=dev)
        empty_c = torch.empty((0, 8), dtype=torch.long, device=dev)
        return empty_v, empty_c

    c_cpu = coords.detach().to("cpu", dtype=torch.int64)
    if int(c_cpu.min().item()) < 0 or int(c_cpu.max().item()) >= 4095:
        raise ValueError(
            "construct_voxel_grid_fast supports voxel coordinates in [0, 4094]; "
            f"got min={int(c_cpu.min().item())}, max={int(c_cpu.max().item())}"
        )
    verts = (_CUBE_CORNERS.unsqueeze(0) + c_cpu.unsqueeze(1)).reshape(-1, 3)
    keys = (verts[:, 0] << 24) | (verts[:, 1] << 12) | verts[:, 2]
    uniq_keys, inverse_indices = torch.unique(keys, sorted=True, return_inverse=True)
    mask12 = (1 << 12) - 1
    verts_unique = torch.stack(
        [uniq_keys >> 24, (uniq_keys >> 12) & mask12, uniq_keys & mask12], dim=1
    )
    cubes = inverse_indices.reshape(-1, 8).to(dev)
    return verts_unique.to(device=dev, dtype=coords.dtype), cubes


class OpenMarchingCubesExtractor:
    """Permissive open-source drop-in replacement for NVIDIA FlexiCubes at inference time.

    Args:
        device: Target device string or torch.device (default: "cpu").
        return_colors: If True (default, matching Cupid3D/TRELLIS), returns a 4-tuple
            `(vertices, faces, l_dev, colors)`. If False (matching upstream NVIDIA FlexiCubes
            3-tuple callers), returns `(vertices, faces, l_dev)`.
        sparse_bounds: Canonical coordinate bounds `(lo, hi)` assumed when unpacking sparse
            vertex grids whose coordinates lie in normalized space. When `None` (default),
            automatically detects lattice index space `[0, res]`, `(-1.0, 1.0)`, or `(-0.5, 0.5)`.
        sparse_fill_value: SDF fill value for unoccupied cells when unpacking a sparse grid
            (default: `1.0`, i.e., outside for standard negative-inside SDFs).
    """

    def __init__(
        self,
        device: str | torch.device = "cpu",
        return_colors: bool = True,
        sparse_bounds: tuple[float, float] | None = None,
        sparse_fill_value: float = 1.0,
    ) -> None:
        self.device = torch.device(device)
        self.return_colors = bool(return_colors)
        self.sparse_bounds = (
            None
            if sparse_bounds is None
            else (float(sparse_bounds[0]), float(sparse_bounds[1]))
        )
        self.sparse_fill_value = float(sparse_fill_value)

    def _unpack_volumes(
        self,
        voxelgrid_vertices: torch.Tensor,
        scalar_field: torch.Tensor,
        voxelgrid_colors: torch.Tensor | None,
        res_xyz: tuple[int, int, int],
        cube_idx: torch.Tensor | None = None,
        grid_coords: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor | None, tuple[np.ndarray, np.ndarray] | None]:
        rx, ry, rz = res_xyz
        nx, ny, nz = rx + 1, ry + 1, rz + 1
        dense_count = nx * ny * nz
        full_cube_count = rx * ry * rz

        sdf_flat = scalar_field.detach().float().cpu().reshape(-1)
        vg_flat = voxelgrid_vertices.detach().float().cpu().reshape(-1, 3)
        c_flat = (
            None
            if voxelgrid_colors is None
            else voxelgrid_colors.detach().float().cpu().reshape(sdf_flat.shape[0], -1)
        )

        # Fast path: dense indexing='ij' grid of shape (nx, ny, nz)
        if sdf_flat.shape[0] == dense_count and grid_coords is None:
            sdf_np = sdf_flat.numpy().reshape(nx, ny, nz)
            vg_vol = vg_flat.reshape(nx, ny, nz, 3).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            c_vol = (
                None
                if c_flat is None
                else c_flat.reshape(nx, ny, nz, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            )
            sparse_masks = None
            # Honor subset cube_idx even when full dense vertices/SDF are passed
            if cube_idx is not None and cube_idx.shape[0] < full_cube_count:
                c_idx = cube_idx.detach().cpu().long().reshape(-1, 8)
                c_ix = c_idx // (ny * nz)
                c_iy = (c_idx // nz) % ny
                c_iz = c_idx % nz
                ox = c_ix.min(dim=1).values.clamp(0, rx - 1).numpy()
                oy = c_iy.min(dim=1).values.clamp(0, ry - 1).numpy()
                oz = c_iz.min(dim=1).values.clamp(0, rz - 1).numpy()
                valid_cells = np.zeros((rx, ry, rz), dtype=bool)
                valid_cells[ox, oy, oz] = True
                vert_mask = np.zeros((nx, ny, nz), dtype=bool)
                vert_mask[c_ix.reshape(-1).numpy(), c_iy.reshape(-1).numpy(), c_iz.reshape(-1).numpy()] = True
                sparse_masks = (vert_mask, valid_cells)
            return sdf_np, vg_vol, c_vol, sparse_masks

        # Sparse path: scatter active vertices onto dense (nx, ny, nz) lattice and build active mask
        v_min = float(vg_flat.min().item()) if vg_flat.numel() > 0 else 0.0
        v_max = float(vg_flat.max().item()) if vg_flat.numel() > 0 else 0.0
        is_index_space = False
        if self.sparse_bounds is not None:
            lo, hi = self.sparse_bounds
        elif grid_coords is None and v_min >= -1.0 and v_max > 1.5:
            is_index_space = True
            lo, hi = 0.0, float(max(rx, ry, rz))
        elif v_min < -0.55 or v_max > 0.55:
            lo, hi = -1.0, 1.0
        else:
            lo, hi = -0.5, 0.5
        span = hi - lo

        if grid_coords is not None:
            ijk = grid_coords.detach().cpu().long().reshape(-1, 3)
        elif is_index_space:
            ijk = torch.round(vg_flat).long()
        else:
            res_t = torch.tensor([rx, ry, rz], dtype=torch.float32)
            ijk = torch.round(((vg_flat - lo) / span) * res_t).long()

        ix = ijk[:, 0].clamp(0, rx)
        iy = ijk[:, 1].clamp(0, ry)
        iz = ijk[:, 2].clamp(0, rz)

        sdf_vol = torch.full((nx, ny, nz), self.sparse_fill_value, dtype=torch.float32)
        sdf_vol[ix, iy, iz] = sdf_flat

        vert_mask = np.zeros((nx, ny, nz), dtype=bool)
        vert_mask[ix.numpy(), iy.numpy(), iz.numpy()] = True

        if cube_idx is not None:
            c_idx = cube_idx.detach().cpu().long().reshape(-1, 8)
            ijk_clamped = torch.stack([ix, iy, iz], dim=1)
            cube_ijk = ijk_clamped[c_idx]  # [M, 8, 3]
            ox = cube_ijk[:, :, 0].min(dim=1).values.clamp(0, rx - 1).numpy()
            oy = cube_ijk[:, :, 1].min(dim=1).values.clamp(0, ry - 1).numpy()
            oz = cube_ijk[:, :, 2].min(dim=1).values.clamp(0, rz - 1).numpy()
            valid_cells = np.zeros((rx, ry, rz), dtype=bool)
            valid_cells[ox, oy, oz] = True
        else:
            # A Marching Cubes cell (i, j, k) is valid only when all 8 of its corners
            # are present in the sparse active set (prevents spurious shells against fill values).
            valid_cells = (
                vert_mask[:-1, :-1, :-1]
                & vert_mask[1:, :-1, :-1]
                & vert_mask[:-1, 1:, :-1]
                & vert_mask[1:, 1:, :-1]
                & vert_mask[:-1, :-1, 1:]
                & vert_mask[1:, :-1, 1:]
                & vert_mask[:-1, 1:, 1:]
                & vert_mask[1:, 1:, 1:]
            )

        # Initialize unoccupied grid positions to canonical lattice coordinates so
        # trilinear interpolation near the sparse shell boundary stays well-behaved.
        if is_index_space:
            gx = torch.arange(nx, dtype=torch.float32)
            gy = torch.arange(ny, dtype=torch.float32)
            gz = torch.arange(nz, dtype=torch.float32)
        else:
            gx = torch.linspace(lo, hi, nx, dtype=torch.float32)
            gy = torch.linspace(lo, hi, ny, dtype=torch.float32)
            gz = torch.linspace(lo, hi, nz, dtype=torch.float32)
        mx, my, mz = torch.meshgrid(gx, gy, gz, indexing="ij")
        vg_dense = torch.stack([mx, my, mz], dim=-1)  # [nx, ny, nz, 3]
        vg_dense[ix, iy, iz] = vg_flat
        vg_vol = vg_dense.permute(3, 0, 1, 2).unsqueeze(0).contiguous()

        c_vol = None
        if c_flat is not None:
            c_dense = torch.zeros((nx, ny, nz, c_flat.shape[-1]), dtype=torch.float32)
            c_dense[ix, iy, iz] = c_flat
            c_vol = c_dense.permute(3, 0, 1, 2).unsqueeze(0).contiguous()

        return sdf_vol.numpy(), vg_vol, c_vol, (vert_mask, valid_cells)

    @torch.inference_mode()
    def __call__(
        self,
        voxelgrid_vertices: torch.Tensor,
        scalar_field: torch.Tensor,
        cube_idx: torch.Tensor | None,
        resolution: int | Sequence[int],
        beta: torch.Tensor | None = None,
        alpha: torch.Tensor | None = None,
        gamma_f: torch.Tensor | None = None,
        voxelgrid_colors: torch.Tensor | None = None,
        training: bool = False,
        output_tetmesh: bool = False,
        grad_func: Any = None,
        level: float = 0.0,
        grid_coords: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if training:
            raise NotImplementedError(
                "OpenMarchingCubesExtractor is an inference-time replacement and does not support training=True."
            )
        if output_tetmesh:
            raise NotImplementedError(
                "OpenMarchingCubesExtractor extracts triangle surface meshes only (output_tetmesh=False)."
            )

        try:
            from skimage.measure import marching_cubes
        except ImportError as exc:
            raise ImportError(
                "OpenMarchingCubesExtractor requires scikit-image. Install with: pip install 'spconv-mps[mesh]'"
            ) from exc

        out_dev = voxelgrid_vertices.device
        rx, ry, rz = _normalize_resolution(resolution)

        def _empty_result() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            empty_v = torch.zeros((0, 3), dtype=torch.float32, device=out_dev)
            empty_f = torch.zeros((0, 3), dtype=torch.long, device=out_dev)
            l_dev_empty = torch.zeros((1,), dtype=torch.float32, device=out_dev)
            if not self.return_colors:
                return empty_v, empty_f, l_dev_empty
            empty_c = (
                None
                if voxelgrid_colors is None
                else torch.zeros((0, voxelgrid_colors.shape[-1]), dtype=torch.float32, device=out_dev)
            )
            return empty_v, empty_f, l_dev_empty, empty_c

        if cube_idx is not None and cube_idx.numel() == 0:
            return _empty_result()

        sdf_np, vg_vol, c_vol, sparse_masks = self._unpack_volumes(
            voxelgrid_vertices,
            scalar_field,
            voxelgrid_colors,
            (rx, ry, rz),
            cube_idx=cube_idx,
            grid_coords=grid_coords,
        )

        if sdf_np.size == 0 or not (float(sdf_np.min()) < level < float(sdf_np.max())):
            return _empty_result()

        mc_mask = None if sparse_masks is None else sparse_masks[0]
        # marching_cubes returns vertices in [0, nx-1] x [0, ny-1] x [0, nz-1] (x, y, z)
        try:
            verts_idx, faces_np, _, _ = marching_cubes(
                sdf_np, level=level, allow_degenerate=False, mask=mc_mask
            )
        except RuntimeError:
            return _empty_result()

        # On sparse grids, keep only triangles inside cells where all 8 corners were active
        if sparse_masks is not None and faces_np.shape[0] > 0:
            valid_cells = sparse_masks[1]
            tri_centroids = verts_idx[faces_np].mean(axis=1)
            cell_ijk = np.floor(tri_centroids).astype(np.int64)
            cell_ijk[:, 0] = np.clip(cell_ijk[:, 0], 0, rx - 1)
            cell_ijk[:, 1] = np.clip(cell_ijk[:, 1], 0, ry - 1)
            cell_ijk[:, 2] = np.clip(cell_ijk[:, 2], 0, rz - 1)
            keep_faces = valid_cells[cell_ijk[:, 0], cell_ijk[:, 1], cell_ijk[:, 2]]
            if not np.any(keep_faces):
                return _empty_result()
            faces_np = faces_np[keep_faces]
            used_verts, inv = np.unique(faces_np.reshape(-1), return_inverse=True)
            verts_idx = verts_idx[used_verts]
            faces_np = inv.reshape(-1, 3)

        # Normalize index coords -> [-1, 1] for F.grid_sample (grid_sample expects (z, y, x) order)
        denom = np.array([float(rx), float(ry), float(rz)], dtype=np.float32)
        norm_xyz = (verts_idx.astype(np.float32) / denom) * 2.0 - 1.0
        grid_zyx = torch.from_numpy(norm_xyz[:, [2, 1, 0]].copy()).float().view(1, 1, 1, -1, 3)

        # Trilinearly interpolate learned/deformed 3D vertex positions
        verts_3d = F.grid_sample(
            vg_vol, grid_zyx, mode="bilinear", padding_mode="border", align_corners=True
        )
        verts_3d = verts_3d.squeeze(0).squeeze(1).squeeze(1).T.contiguous().to(out_dev)
        faces_t = torch.from_numpy(faces_np.copy()).long().to(out_dev)
        l_dev = torch.zeros((1,), dtype=torch.float32, device=out_dev)

        if not self.return_colors:
            return verts_3d, faces_t, l_dev

        colors_out = None
        if c_vol is not None:
            c_interp = F.grid_sample(
                c_vol, grid_zyx, mode="bilinear", padding_mode="border", align_corners=True
            )
            colors_out = c_interp.squeeze(0).squeeze(1).squeeze(1).T.contiguous().to(out_dev)

        return verts_3d, faces_t, l_dev, colors_out
