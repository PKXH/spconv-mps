# spconv-mps

[![CI](https://github.com/PKXH/spconv-mps/actions/workflows/ci.yml/badge.svg)](https://github.com/PKXH/spconv-mps/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Pure-PyTorch / Apple Silicon (MPS) drop-in for `spconv.pytorch`, bundled with Open Marching Cubes — a permissive, inference-time replacement for NVIDIA FlexiCubes.**

Built to run `Cupid3D` / `TRELLIS`-class sparse 3D neural networks natively on Apple Silicon (`mps`) and CPU without CUDA C++/PTX kernels or non-commercial FlexiCubes code at inference time.

---

## Why this exists

Two blockers stop Mac (Apple Silicon) and commercial open-source users from running modern sparse-voxel 3D models (`Cupid3D`, `TRELLIS`, and related SLAT architectures):

1. **`spconv` is CUDA-only.** Upstream `spconv` compiles CUDA C++/PTX kernels and has no Apple Silicon (`mps`) or pure-PyTorch backend.
2. **NVIDIA FlexiCubes is non-commercial (and stalls on MPS).** Many MIT/Apache-2.0 3D models rely on NVIDIA's FlexiCubes during training, carrying its non-commercial license into inference — and `torch.unique(verts, dim=0)` on `256³` voxel grids can stall on Apple MPS.

`spconv-mps` solves both in one lightweight, zero-C++, Apache-2.0 package:

- **`spconv.pytorch` drop-in:** Pure-PyTorch `SparseConvTensor`, `SubMConv3d`, `SparseConv3d`, `SparseInverseConv3d`, `SparseModule`, `SparseSequential`, and `ConvAlgo`. Uses exact `spconv` v2.x **KRSC** `(C_out, kD, kH, kW, C_in)` weights so pretrained checkpoints load unmodified.
- **`open_marching_cubes` (`OpenMarchingCubesExtractor`):** Drop-in callable matching FlexiCubes's inference signature using BSD-3-Clause `scikit-image` Marching Cubes (`skimage.measure.marching_cubes`) + trilinear `F.grid_sample` of the decoder's learned vertex deformations and multi-channel color/normal attributes.
- **`construct_voxel_grid_fast`:** CPU `int64`-packed coordinate hashing replacement for `torch.unique(verts, dim=0)` that eliminates the Apple MPS hang on `256³` sparse meshes.
- **`tools/patch_cupid3d.py`:** Idempotent CLI patcher to run `hbb1/Cupid` / `ComfyUI-Cupid3D` end-to-end on Apple Silicon MPS.

---

## Installation

> **Important:** Install `spconv-mps` in a **non-CUDA** virtual environment (Apple Silicon / CPU / ROCm / XPU). Do not install it in the same environment as CUDA `spconv-cuXXX`, because both provide the `spconv` import namespace.

```bash
# Install directly from GitHub with Open Marching Cubes mesh extraction (recommended)
pip install "spconv-mps[mesh] @ git+https://github.com/PKXH/spconv-mps.git"

# Or from a local clone (editable install with test tools)
git clone https://github.com/PKXH/spconv-mps.git
cd spconv-mps
pip install -e ".[dev]"
```

If you only need sparse 3D convolutions without mesh extraction, `pip install .` requires only `torch` and `numpy`.

---

## Quick Start

### 1. Drop-in `spconv.pytorch` on Apple Silicon MPS (or CPU)

Pretrained `spconv` v2.x checkpoints load directly without weight transposition:

```python
import torch
import spconv.pytorch as spconv

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Active voxel coordinates: [N, 4] as (batch_idx, x, y, z)
coords = torch.tensor([[0, 4, 4, 4], [0, 4, 4, 5], [0, 5, 4, 4]], dtype=torch.int32, device=device)
feats = torch.randn((3, 64), device=device)

x = spconv.SparseConvTensor(feats, coords, spatial_shape=[64, 64, 64], batch_size=1)

net = spconv.SparseSequential(
    spconv.SubMConv3d(64, 128, kernel_size=3, indice_key="subm0"),
    torch.nn.SiLU(),
    spconv.SparseConv3d(128, 128, kernel_size=2, stride=2, indice_key="down0"),
    torch.nn.SiLU(),
    spconv.SparseInverseConv3d(128, 64, kernel_size=2, indice_key="down0"),
).to(device)

y = net(x)
print(y.features.shape, y.spatial_shape)  # torch.Size([3, 64]) [64, 64, 64]
```

### 2. Open Marching Cubes (Permissive FlexiCubes Inference Replacement)

```python
from open_marching_cubes import OpenMarchingCubesExtractor, construct_voxel_grid_fast

extractor = OpenMarchingCubesExtractor(device="cpu")

# Matches FlexiCubes.__call__(...) inference signature:
verts, faces, l_dev, colors = extractor(
    voxelgrid_vertices=deformed_grid_verts,  # [(res+1)^3, 3] or sparse [V, 3]
    scalar_field=predicted_sdf,              # [(res+1)^3] or sparse [V]
    cube_idx=cube_indices,
    resolution=256,                          # int or (Dx, Dy, Dz)
    voxelgrid_colors=predicted_attrs,        # optional [..., C] (e.g. RGB + normals)
)
```

For upstream callers expecting the 3-tuple `(verts, faces, l_dev)` signature (no colors), instantiate `OpenMarchingCubesExtractor(return_colors=False)`.

### 3. Running `Cupid3D` on Apple Silicon MPS

```bash
python tools/patch_cupid3d.py /path/to/Cupid/cupid

# Run inference with zero NVIDIA FlexiCubes code:
export CUPID_MESH_EXTRACTOR=marching_cubes
```

---

## Verified Benchmarks (Apple M4 Max, 128 GB Unified Memory, PyTorch 2.10 MPS)

| Benchmark | Result |
|---|---|
| Numerical parity vs dense `F.conv3d` / `F.conv_transpose3d` (CPU & MPS) | `< 2e-5` max abs error across `SubMConv3d`, dilated `SubMConv3d`, strided `SparseConv3d`, and `SparseInverseConv3d` |
| `SubMConv3d` (`64³`, `11,168` active voxels, `C=128`, FP16 on MPS) | `3.6–3.9 ms` cached rulebook (`53–80 ms` cold) |
| End-to-end `Cupid3D` (`hbb1/Cupid`) single-image 3D + pose on MPS | `522.7 s` total (`6.82 GB` peak MPS driver RAM, `0` NaNs): Stage 1 + DLT `149.9 s`, Stage 2 SLAT `244.4 s`, Stage 3 `256³` decoder `68.2 s` |
| `256³` mesh extraction (`2.69M` active cubes): **Open Marching Cubes** vs **FlexiCubes** | **`1.81 s`** (`927,677` verts / `1,852,398` faces) vs **`10.84 s`** (`952,865` verts / `1,901,300` faces) — **6× faster**, `mean_surface_dist = 0.0209` |

---

## Scope & Honest Caveats

- **How `spconv-mps` works:** Neighbor rulebooks are built deterministically on CPU via collision-free `int64` packed coordinate hashing + `torch.searchsorted` (supporting spatial coordinates in `[0, 8191]`), then cached in `SparseConvTensor.indice_dict` by `indice_key`. All feature gathers, GEMMs, and scatter-adds run natively on the tensor's device (`mps`, `cpu`, etc.).
- **Inference & prototyping focus:** While autograd `backward()` is supported and unit-tested, pure-PyTorch scatter-gather loops are designed for inference, fine-tuning, and Apple Silicon portability—not to beat hand-tuned CUDA implicit-GEMM kernels on NVIDIA datacenter GPUs.
- **Open Marching Cubes is inference-only:** It replaces FlexiCubes during inference without retraining; it does not backpropagate through the isosurface extraction step (`training=True` or `output_tetmesh=True` raises `NotImplementedError`).
- **Grouped convolutions:** `groups == 1` only (matches standard `TRELLIS` / `Cupid3D` architectures).

---

## Running Tests

```bash
pytest -v
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).

`OpenMarchingCubesExtractor` calls `scikit-image`'s `skimage.measure.marching_cubes` (BSD-3-Clause) as an external runtime dependency. No NVIDIA FlexiCubes or CUDA `spconv` source code is included.
