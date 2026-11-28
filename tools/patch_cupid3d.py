#!/usr/bin/env python3
"""Idempotent Apple MPS + Open Marching Cubes patcher for hbb1/Cupid / ComfyUI-Cupid3D.

Usage:
    python tools/patch_cupid3d.py /path/to/Cupid/cupid

What this patches inside the target `cupid/` package directory:
  1. Makes default device arguments in cube2mesh.py, utils_cube.py, flexicubes.py,
     and decoder_mesh.py device-agnostic (auto-selecting CUDA -> MPS -> CPU).
  2. Adds `CUPID_MESH_EXTRACTOR=marching_cubes` env toggle in cube2mesh.py to swap
     NVIDIA non-commercial FlexiCubes for open_marching_cubes.OpenMarchingCubesExtractor.
  3. Replaces construct_voxel_grid in utils_cube.py with open_marching_cubes.construct_voxel_grid_fast
     to eliminate Apple MPS torch.unique(dim=0) hangs on 256^3 meshes.
  4. Routes the 3x3 RQ camera decomposition in pose_utils.py to CPU FP64 (MPS lacks float64).
  5. Fixes two hardcoded .cuda() calls in structured_latent_flow.py and pipeline files,
     fixes an upstream batch_size==1 guard in conv_spconv.py, and makes rembg optional.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def patch_file(root: Path, rel_path: str, old: str, new: str) -> str:
    p = root / rel_path
    if not p.exists():
        return f"missing:{rel_path}"
    txt = p.read_text(encoding="utf-8")
    if new in txt:
        return f"already_patched:{rel_path}"
    if old not in txt:
        return f"target_not_found:{rel_path}"
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    return f"patched:{rel_path}"


def patch_cupid_tree(cupid_dir: Path) -> list[str]:
    results: list[str] = []

    # 1. cube2mesh.py: device-agnostic default + CUPID_MESH_EXTRACTOR=marching_cubes toggle
    results.append(patch_file(
        cupid_dir,
        "representations/mesh/cube2mesh.py",
        "from .flexicubes.flexicubes import FlexiCubes\n",
        "import os\nfrom .flexicubes.flexicubes import FlexiCubes\n"
        "from open_marching_cubes import OpenMarchingCubesExtractor\n",
    ))
    results.append(patch_file(
        cupid_dir,
        "representations/mesh/cube2mesh.py",
        '    def __init__(self, device="cuda", res=64, use_color=True):\n'
        "        '''\n"
        "        a model to generate a mesh from sparse features structures using flexicube\n"
        "        '''\n"
        "        super().__init__()\n"
        "        self.device=device\n"
        "        self.res = res\n"
        "        self.mesh_extractor = FlexiCubes(device=device)",
        '    def __init__(self, device=None, res=64, use_color=True):\n'
        "        '''\n"
        "        a model to generate a mesh from sparse features structures using flexicube or open marching_cubes\n"
        "        '''\n"
        "        super().__init__()\n"
        "        if device is None:\n"
        '            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")\n'
        "        self.device=device\n"
        "        self.res = res\n"
        '        extractor_kind = os.environ.get("CUPID_MESH_EXTRACTOR", "flexicubes").lower()\n'
        '        if extractor_kind == "marching_cubes":\n'
        "            self.mesh_extractor = OpenMarchingCubesExtractor(device=device)\n"
        "        else:\n"
        "            self.mesh_extractor = FlexiCubes(device=device)",
    ))

    # 2. utils_cube.py: device-agnostic construct_dense_grid + fast CPU int64-packed construct_voxel_grid
    results.append(patch_file(
        cupid_dir,
        "representations/mesh/utils_cube.py",
        "def construct_dense_grid(res, device='cuda'):",
        "def construct_dense_grid(res, device=None):\n"
        "    if device is None:\n"
        "        device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')",
    ))
    results.append(patch_file(
        cupid_dir,
        "representations/mesh/utils_cube.py",
        "def construct_voxel_grid(coords):\n"
        "    verts = (cube_corners.unsqueeze(0).to(coords) + coords.unsqueeze(1)).reshape(-1, 3)\n"
        "    verts_unique, inverse_indices = torch.unique(verts, dim=0, return_inverse=True)\n"
        "    cubes = inverse_indices.reshape(-1, 8)\n"
        "    return verts_unique, cubes",
        "def construct_voxel_grid(coords):\n"
        "    from open_marching_cubes import construct_voxel_grid_fast\n"
        "    return construct_voxel_grid_fast(coords)",
    ))

    # 3. flexicubes.py: device-agnostic default
    results.append(patch_file(
        cupid_dir,
        "representations/mesh/flexicubes/flexicubes.py",
        '    def __init__(self, device="cuda"):',
        '    def __init__(self, device=None):\n'
        "        if device is None:\n"
        '            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")',
    ))

    # 4. decoder_mesh.py: replace hardcoded device='cuda'
    dec_mesh = cupid_dir / "models/structured_latent_vae/decoder_mesh.py"
    if dec_mesh.exists():
        txt = dec_mesh.read_text(encoding="utf-8")
        new_txt = txt.replace("device='cuda'", "device=None").replace('device="cuda"', "device=None")
        if new_txt != txt:
            dec_mesh.write_text(new_txt, encoding="utf-8")
            results.append("patched:models/structured_latent_vae/decoder_mesh.py")
        else:
            results.append("already_patched:models/structured_latent_vae/decoder_mesh.py")

    # 5. Make rembg lazy so RGBA inputs work without onnxruntime/rembg
    results.append(patch_file(
        cupid_dir,
        "pipelines/processing.py",
        "import numpy as np\nimport rembg",
        "import numpy as np\ntry:\n    import rembg\nexcept ImportError:\n    rembg = None",
    ))

    # 6. Fix upstream batch_size==1 guard mismatch in conv_spconv.py SparseInverseConv3d
    results.append(patch_file(
        cupid_dir,
        "modules/sparse/conv/conv_spconv.py",
        "        spatial_changed = any(s != 1 for s in self.stride)\n        if spatial_changed:",
        "        spatial_changed = any(s != 1 for s in self.stride)\n        if spatial_changed and (x.shape[0] != 1):",
    ))

    # 7. Run 3x3 RQ camera decomposition in pose_utils.py on CPU FP64 (Apple MPS has no float64)
    results.append(patch_file(
        cupid_dir,
        "utils/pose_utils.py",
        '    # Ensure input is a batch of 3x4 matrices\n'
        '    assert proj_matrix.dim() == 3 and proj_matrix.shape[1:] == (3, 4), "Input must be of shape (B, 3, 4)."\n'
        "    \n"
        "    # Step 1: Extract the left 3x3 submatrix (M = K * R)\n"
        "    M = proj_matrix[:, :3, :3].double()",
        '    # Ensure input is a batch of 3x4 matrices; run tiny 3x3 RQ decomposition on CPU for exact FP64 (MPS has no float64)\n'
        '    assert proj_matrix.dim() == 3 and proj_matrix.shape[1:] == (3, 4), "Input must be of shape (B, 3, 4)."\n'
        "    orig_device = proj_matrix.device\n"
        '    proj_matrix = proj_matrix.detach().to("cpu")\n\n'
        "    # Step 1: Extract the left 3x3 submatrix (M = K * R)\n"
        "    M = proj_matrix[:, :3, :3].double()",
    ))
    results.append(patch_file(
        cupid_dir,
        "utils/pose_utils.py",
        "    return K, torch.cat([R, t], dim=-1)",
        "    return K.to(orig_device), torch.cat([R, t], dim=-1).to(orig_device)",
    ))

    # 8. Fix hardcoded .cuda() inside structured_latent_flow.py and pipeline files
    results.append(patch_file(
        cupid_dir,
        "models/structured_latent_flow.py",
        "self.slat_enc[0] = encoder.eval().cuda()",
        "self.slat_enc[0] = encoder.eval().to(next(self.parameters()).device)",
    ))
    results.append(patch_file(
        cupid_dir,
        "models/structured_latent_flow.py",
        "dinov2_model = dinov2_model.eval().cuda()",
        "dinov2_model = dinov2_model.eval().to(next(self.parameters()).device)",
    ))

    for rel in ("pipelines/processing.py", "pipelines/pipeline.py", "pipelines/base.py"):
        p = cupid_dir / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            if ".cuda()" in txt:
                new_txt = txt.replace(
                    ".cuda()",
                    ".to('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))",
                )
                p.write_text(new_txt, encoding="utf-8")
                results.append(f"patched_cuda_calls:{rel}")

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patch hbb1/Cupid for Apple Silicon MPS + Open Marching Cubes.")
    parser.add_argument(
        "cupid_dir",
        type=Path,
        help="Path to the `cupid/` Python package directory (containing representations/, models/, pipelines/).",
    )
    args = parser.parse_args(argv)
    cupid_dir = args.cupid_dir.expanduser().resolve()
    if not (cupid_dir / "representations").is_dir():
        print(f"Error: {cupid_dir} does not look like a Cupid package directory (missing representations/).", file=sys.stderr)
        return 1

    results = patch_cupid_tree(cupid_dir)
    for item in results:
        print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
