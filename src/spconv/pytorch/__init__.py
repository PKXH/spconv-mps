"""Pure-PyTorch / Apple Silicon (MPS) drop-in implementation of spconv.pytorch.

Implements the spconv v2.x API surface required by TRELLIS, Cupid3D, and related
sparse 3D architectures without CUDA C++/PTX kernels:
  - ConvAlgo
  - SparseConvTensor (with indice_dict, replace_feature, shadow_copy, dense, from_dense)
  - SubMConv3d (submanifold sparse 3D convolution, cached by indice_key)
  - SparseConv3d (strided/padded sparse 3D convolution, recording inverse rules by indice_key)
  - SparseInverseConv3d (exact inverse sparse 3D convolution sharing indice_key)
  - SparseModule, SparseSequential (supports mixed SparseModule & standard nn.Module layers)

Weight layout matches spconv v2.x KRSC convention: (C_out, kD, kH, kW, C_in).
Neighbor rulebooks are computed deterministically on CPU via int64 packed coordinate
hashing + searchsorted (zero collisions for spatial coords in [0, 8191]), while all
feature gathers, GEMMs, and scatter-adds execute natively on the tensor's device
(Apple MPS, CPU, CUDA, XPU, etc.).
"""

from __future__ import annotations

from enum import Enum
import math
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

_MAX_SPATIAL_COORD = 8192  # 13 bits per spatial axis (x, y, z) -> [0, 8191]
_MASK13 = (1 << 13) - 1


class ConvAlgo(Enum):
    Native = 0
    MaskImplicitGemm = 1
    MaskSplitImplicitGemm = 2


def _to_3tuple(v: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(v, int):
        return (v, v, v)
    t = tuple(int(x) for x in v)
    if len(t) != 3:
        raise ValueError(f"Expected int or 3-tuple, got {t}")
    return t


def _pack_coords_cpu(coords: torch.Tensor) -> torch.Tensor:
    """Pack [N, 4] (b, x, y, z) into collision-free non-negative int64 keys on CPU."""
    c = coords.detach().to("cpu", dtype=torch.int64)
    if c.numel() > 0:
        sp = c[:, 1:4]
        if int(sp.min().item()) < 0 or int(sp.max().item()) >= _MAX_SPATIAL_COORD:
            raise ValueError(
                f"Spatial coordinates must lie in [0, {_MAX_SPATIAL_COORD - 1}] for int64 key packing; "
                f"got min={int(sp.min().item())}, max={int(sp.max().item())}"
            )
        if int(c[:, 0].min().item()) < 0:
            raise ValueError("Batch indices must be non-negative")
    return (c[:, 0] << 39) | (c[:, 1] << 26) | (c[:, 2] << 13) | c[:, 3]


def _build_subm_rulebook(
    coords: torch.Tensor,
    kernel_size: tuple[int, int, int],
    dilation: tuple[int, int, int],
    device: torch.device,
) -> list[tuple[int, int, int, torch.Tensor, torch.Tensor]]:
    """Build exact SubMConv3d neighbor pairs (kd, kh, kw, src_idx, dst_idx)."""
    kD, kH, kW = kernel_size
    dD, dH, dW = dilation
    c_cpu = coords.detach().to("cpu", dtype=torch.int64)
    n = c_cpu.shape[0]
    if n == 0:
        return []
    keys = _pack_coords_cpu(c_cpu)
    order = torch.argsort(keys)
    sorted_keys = keys[order]

    pairs: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
    for kd in range(kD):
        od = (kd - kD // 2) * dD
        for kh in range(kH):
            oh = (kh - kH // 2) * dH
            for kw in range(kW):
                ow = (kw - kW // 2) * dW
                if od == 0 and oh == 0 and ow == 0:
                    idx = torch.arange(n, dtype=torch.long, device=device)
                    pairs.append((kd, kh, kw, idx, idx))
                    continue
                nx = c_cpu[:, 1] + od
                ny = c_cpu[:, 2] + oh
                nz = c_cpu[:, 3] + ow
                valid_bounds = (
                    (nx >= 0)
                    & (ny >= 0)
                    & (nz >= 0)
                    & (nx < _MAX_SPATIAL_COORD)
                    & (ny < _MAX_SPATIAL_COORD)
                    & (nz < _MAX_SPATIAL_COORD)
                )
                if not valid_bounds.any():
                    continue
                dst_cand = torch.nonzero(valid_bounds, as_tuple=False).squeeze(1)
                q_keys = (
                    (c_cpu[dst_cand, 0] << 39)
                    | (nx[dst_cand] << 26)
                    | (ny[dst_cand] << 13)
                    | nz[dst_cand]
                )
                pos = torch.searchsorted(sorted_keys, q_keys)
                in_range = pos < n
                if not in_range.any():
                    continue
                pos_safe = pos.clamp_max(n - 1)
                matched = in_range & (sorted_keys[pos_safe] == q_keys)
                if not matched.any():
                    continue
                src_idx = order[pos_safe[matched]].to(device=device, dtype=torch.long)
                dst_idx = dst_cand[matched].to(device=device, dtype=torch.long)
                pairs.append((kd, kh, kw, src_idx, dst_idx))
    return pairs


def _build_strided_rulebook(
    coords: torch.Tensor,
    spatial_shape: Sequence[int],
    kernel_size: tuple[int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dilation: tuple[int, int, int],
    device: torch.device,
) -> tuple[torch.Tensor, list[int], list[tuple[int, int, int, torch.Tensor, torch.Tensor]]]:
    """Build exact strided/padded SparseConv3d output coords and rulebook."""
    kD, kH, kW = kernel_size
    sD, sH, sW = stride
    pD, pH, pW = padding
    dD, dH, dW = dilation
    S = [int(x) for x in spatial_shape]
    out_spatial = [
        (S[0] + 2 * pD - dD * (kD - 1) - 1) // sD + 1,
        (S[1] + 2 * pH - dH * (kH - 1) - 1) // sH + 1,
        (S[2] + 2 * pW - dW * (kW - 1) - 1) // sW + 1,
    ]
    if any(dim > _MAX_SPATIAL_COORD for dim in out_spatial):
        raise ValueError(
            f"Output spatial_shape {out_spatial} exceeds maximum supported {_MAX_SPATIAL_COORD}"
        )

    c_cpu = coords.detach().to("cpu", dtype=torch.int64)
    n = c_cpu.shape[0]
    if n == 0:
        empty = torch.empty((0, 4), dtype=coords.dtype, device=device)
        return empty, out_spatial, []

    raw_entries: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
    all_out_keys: list[torch.Tensor] = []

    for kd in range(kD):
        num_x = c_cpu[:, 1] + pD - kd * dD
        ok_x = (num_x >= 0) & ((num_x % sD) == 0)
        ox_all = num_x // sD
        ok_x = ok_x & (ox_all < out_spatial[0])
        if not ok_x.any():
            continue
        for kh in range(kH):
            num_y = c_cpu[:, 2] + pH - kh * dH
            ok_xy = ok_x & (num_y >= 0) & ((num_y % sH) == 0)
            oy_all = num_y // sH
            ok_xy = ok_xy & (oy_all < out_spatial[1])
            if not ok_xy.any():
                continue
            for kw in range(kW):
                num_z = c_cpu[:, 3] + pW - kw * dW
                ok = ok_xy & (num_z >= 0) & ((num_z % sW) == 0)
                oz_all = num_z // sW
                ok = ok & (oz_all < out_spatial[2])
                if not ok.any():
                    continue
                src_idx = torch.nonzero(ok, as_tuple=False).squeeze(1)
                ob = c_cpu[src_idx, 0]
                ox = ox_all[src_idx]
                oy = oy_all[src_idx]
                oz = oz_all[src_idx]
                out_keys = (ob << 39) | (ox << 26) | (oy << 13) | oz
                raw_entries.append((kd, kh, kw, src_idx, out_keys))
                all_out_keys.append(out_keys)

    if not all_out_keys:
        empty = torch.empty((0, 4), dtype=coords.dtype, device=device)
        return empty, out_spatial, []

    unique_keys = torch.unique(torch.cat(all_out_keys, dim=0), sorted=True)
    ub = unique_keys >> 39
    ux = (unique_keys >> 26) & _MASK13
    uy = (unique_keys >> 13) & _MASK13
    uz = unique_keys & _MASK13
    out_coords = torch.stack([ub, ux, uy, uz], dim=1).to(device=device, dtype=coords.dtype)

    pairs: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
    for kd, kh, kw, src_idx_cpu, out_keys in raw_entries:
        dst_idx_cpu = torch.searchsorted(unique_keys, out_keys)
        pairs.append((
            kd,
            kh,
            kw,
            src_idx_cpu.to(device=device, dtype=torch.long),
            dst_idx_cpu.to(device=device, dtype=torch.long),
        ))
    return out_coords, out_spatial, pairs


def _scatter_matmul_accumulate(
    out: torch.Tensor,
    feats: torch.Tensor,
    weight: torch.Tensor,
    pairs: list[tuple[int, int, int, torch.Tensor, torch.Tensor]],
    swap_src_dst: bool = False,
) -> torch.Tensor:
    """Apply per-offset dense GEMMs + scatter-add (in-place in no_grad, autograd-safe otherwise)."""
    use_inplace = not (torch.is_grad_enabled() and (feats.requires_grad or weight.requires_grad))
    for kd, kh, kw, idx_a, idx_b in pairs:
        src_idx, dst_idx = (idx_b, idx_a) if swap_src_dst else (idx_a, idx_b)
        wk = weight[:, kd, kh, kw, :]  # [C_out, C_in]
        contrib = (feats.index_select(0, src_idx) @ wk.t()).to(out.dtype)
        if use_inplace:
            out.index_add_(0, dst_idx, contrib)
        else:
            out = out.index_add(0, dst_idx, contrib)
    return out


class SparseConvTensor:
    """Drop-in replacement for spconv.pytorch.SparseConvTensor."""

    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape: Sequence[int],
        batch_size: int,
        grid: Any = None,
        voxel_num: Any = None,
        indice_dict: Optional[dict[str, Any]] = None,
        benchmark: bool = False,
        permanent_thrust_allocator: bool = False,
        enable_timer: bool = False,
        force_algo: Any = None,
        int8_scale: Any = None,
    ) -> None:
        self._features = features
        self.indices = indices
        self.spatial_shape = [int(x) for x in spatial_shape]
        self.batch_size = int(batch_size)
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict: dict[str, Any] = {} if indice_dict is None else indice_dict
        self.benchmark = benchmark
        self.benchmark_record: dict[str, Any] = {}
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = force_algo
        self.int8_scale = int8_scale

    @property
    def features(self) -> torch.Tensor:
        return self._features

    @features.setter
    def features(self, value: torch.Tensor) -> None:
        self._features = value

    def replace_feature(self, feature: torch.Tensor) -> "SparseConvTensor":
        new_t = SparseConvTensor(
            feature,
            self.indices,
            self.spatial_shape,
            self.batch_size,
            grid=self.grid,
            voxel_num=self.voxel_num,
            indice_dict=self.indice_dict,
            benchmark=self.benchmark,
            force_algo=self.force_algo,
            int8_scale=self.int8_scale,
        )
        new_t.benchmark_record = self.benchmark_record
        new_t.thrust_allocator = self.thrust_allocator
        new_t._timer = self._timer
        return new_t

    def shadow_copy(self) -> "SparseConvTensor":
        """Create a shallow copy sharing features, indices, and indice_dict."""
        return self.replace_feature(self._features)

    @classmethod
    def from_dense(cls, x: torch.Tensor) -> "SparseConvTensor":
        """Create a SparseConvTensor from a channels-last dense tensor [B, D, H, W, C]."""
        if x.ndim != 5:
            raise ValueError(f"from_dense expects a 5D channels-last tensor [B, D, H, W, C], got {tuple(x.shape)}")
        batch_size = int(x.shape[0])
        spatial_shape = [int(s) for s in x.shape[1:4]]
        mask = (x != 0).any(dim=-1)
        indices = torch.nonzero(mask, as_tuple=False).to(dtype=torch.int32)
        if indices.shape[0] > 0:
            idx_l = indices.long()
            features = x[idx_l[:, 0], idx_l[:, 1], idx_l[:, 2], idx_l[:, 3]].contiguous()
        else:
            features = torch.empty((0, x.shape[-1]), dtype=x.dtype, device=x.device)
        return cls(features, indices, spatial_shape, batch_size)

    def dense(self, channels_first: bool = True) -> torch.Tensor:
        """Scatter sparse features into a dense [B, C, D, H, W] (or channels-last) tensor."""
        feat = self._features
        c_shape = feat.shape[1:]
        out_shape = [self.batch_size, *self.spatial_shape, *c_shape]
        out = torch.zeros(out_shape, dtype=feat.dtype, device=feat.device)
        if self.indices.shape[0] > 0:
            idx = self.indices.long()
            out[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = feat
        if channels_first:
            ndim_c = len(c_shape)
            perm = [0] + list(range(4, 4 + ndim_c)) + [1, 2, 3]
            out = out.permute(*perm).contiguous()
        return out


class SparseModule(nn.Module):
    """Base class for modules that operate directly on SparseConvTensor."""


class SparseSequential(nn.Sequential):
    """Sequential container supporting mixed SparseModule and standard nn.Module layers."""

    def forward(self, input: Any) -> Any:
        for module in self:
            if isinstance(module, (SparseModule, SparseSequential)):
                input = module(input)
            elif isinstance(input, SparseConvTensor):
                input = input.replace_feature(module(input.features))
            else:
                input = module(input)
        return input


class _SparseConv3dBase(SparseModule):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        bias: bool = True,
        subm: bool = False,
        transposed: bool = False,
        indice_key: Optional[str] = None,
        algo: Any = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        if groups != 1:
            raise NotImplementedError("Grouped sparse convolutions (groups != 1) are not supported by spconv-mps")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _to_3tuple(kernel_size)
        self.stride = _to_3tuple(stride)
        self.padding = _to_3tuple(padding)
        self.dilation = _to_3tuple(dilation)
        self.groups = 1
        self.subm = subm
        self.transposed = transposed
        self.indice_key = indice_key
        self.algo = algo
        self.name = name

        # spconv v2.x KRSC weight layout: (C_out, kD, kH, kW, C_in)
        self.weight = nn.Parameter(
            torch.empty((self.out_channels, *self.kernel_size, self.in_channels))
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        n = self.in_channels * math.prod(self.kernel_size)
        stdv = 1.0 / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def extra_repr(self) -> str:
        s = (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, dilation={self.dilation}, "
            f"bias={self.bias is not None}"
        )
        if self.indice_key is not None:
            s += f", indice_key={self.indice_key!r}"
        return s


class SubMConv3d(_SparseConv3dBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        bias: bool = True,
        indice_key: Optional[str] = None,
        algo: Any = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            subm=True,
            transposed=False,
            indice_key=indice_key,
            algo=algo,
            name=name,
        )

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        feats = x.features
        device = feats.device
        cache_key = (
            None
            if self.indice_key is None
            else f"subm::{self.indice_key}::{self.kernel_size}::{self.dilation}::{device}"
        )
        if cache_key is not None and cache_key in x.indice_dict:
            pairs = x.indice_dict[cache_key]
        else:
            pairs = _build_subm_rulebook(x.indices, self.kernel_size, self.dilation, device)
            if cache_key is not None:
                x.indice_dict[cache_key] = pairs

        out = torch.zeros((feats.shape[0], self.out_channels), dtype=feats.dtype, device=device)
        w = self.weight.to(dtype=feats.dtype)
        out = _scatter_matmul_accumulate(out, feats, w, pairs, swap_src_dst=False)

        if self.bias is not None:
            out = out + self.bias.to(dtype=feats.dtype)
        return x.replace_feature(out)


class SparseConv3d(_SparseConv3dBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0,
        dilation: int | Sequence[int] = 1,
        groups: int = 1,
        bias: bool = True,
        indice_key: Optional[str] = None,
        algo: Any = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            subm=False,
            transposed=False,
            indice_key=indice_key,
            algo=algo,
            name=name,
        )

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        feats = x.features
        device = feats.device
        out_coords, out_spatial, pairs = _build_strided_rulebook(
            x.indices,
            x.spatial_shape,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            device,
        )
        out = torch.zeros((out_coords.shape[0], self.out_channels), dtype=feats.dtype, device=device)
        w = self.weight.to(dtype=feats.dtype)
        out = _scatter_matmul_accumulate(out, feats, w, pairs, swap_src_dst=False)

        if self.bias is not None:
            out = out + self.bias.to(dtype=feats.dtype)

        new_indice_dict = dict(x.indice_dict)
        if self.indice_key is not None:
            new_indice_dict[f"inv::{self.indice_key}"] = {
                "in_indices": x.indices,
                "in_spatial_shape": list(x.spatial_shape),
                "in_count": int(x.indices.shape[0]),
                "pairs": pairs,
                "device": device,
            }
        return SparseConvTensor(
            out, out_coords, out_spatial, x.batch_size, indice_dict=new_indice_dict
        )


class SparseInverseConv3d(_SparseConv3dBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int],
        bias: bool = True,
        indice_key: Optional[str] = None,
        algo: Any = None,
        name: Optional[str] = None,
    ) -> None:
        if indice_key is None:
            raise ValueError("SparseInverseConv3d requires indice_key matching a prior SparseConv3d")
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=bias,
            subm=False,
            transposed=True,
            indice_key=indice_key,
            algo=algo,
            name=name,
        )

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        key = f"inv::{self.indice_key}"
        if key not in x.indice_dict:
            raise KeyError(
                f"SparseInverseConv3d could not find rulebook '{self.indice_key}' in indice_dict"
            )
        rec = x.indice_dict[key]
        feats = x.features
        device = feats.device
        pairs = rec["pairs"]
        if rec.get("device") != device:
            pairs = [
                (kd, kh, kw, a.to(device), b.to(device))
                for kd, kh, kw, a, b in pairs
            ]
        out = torch.zeros((rec["in_count"], self.out_channels), dtype=feats.dtype, device=device)
        w = self.weight.to(dtype=feats.dtype)
        # Swap src <-> dst from forward strided conv
        out = _scatter_matmul_accumulate(out, feats, w, pairs, swap_src_dst=True)

        if self.bias is not None:
            out = out + self.bias.to(dtype=feats.dtype)

        return SparseConvTensor(
            out,
            rec["in_indices"].to(device),
            rec["in_spatial_shape"],
            x.batch_size,
            indice_dict=dict(x.indice_dict),
        )


__all__ = [
    "ConvAlgo",
    "SparseConvTensor",
    "SubMConv3d",
    "SparseConv3d",
    "SparseInverseConv3d",
    "SparseModule",
    "SparseSequential",
]
