"""Open Marching Cubes — permissive inference-time replacement for NVIDIA FlexiCubes."""

from .extractor import OpenMarchingCubesExtractor, construct_voxel_grid_fast

__version__ = "0.1.1"
__all__ = [
    "OpenMarchingCubesExtractor",
    "construct_voxel_grid_fast",
    "__version__",
]
