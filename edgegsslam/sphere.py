"""Spherical geometry helpers.

Camera convention is stella_vslam's equirectangular model:
x right, y down, z forward (image centre), and

    lon = (u / W - 0.5) * 2*pi,  lat = -(v / H - 0.5) * pi
    bearing = (cos(lat) sin(lon), -sin(lat), cos(lat) cos(lon))

The Gaussian rasterizer (gsplat) only knows pinhole cameras, so every
equirectangular keyframe is represented by a 90 degree cubemap: six pinhole
views that share the keyframe's optical centre.
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

# Face -> camera rotations (columns are the face x, y, z axes in camera coordinates).
_FACE_AXES = {
    "front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "right": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "back": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "left": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "up": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "down": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
}
FACE_NAMES = tuple(_FACE_AXES.keys())


def face_rotations(device=None, dtype=torch.float32) -> torch.Tensor:
    """R_cf for all six faces, [6,3,3] (maps face coordinates to camera coordinates)."""
    mats = [torch.tensor(ax, dtype=dtype).T for ax in _FACE_AXES.values()]
    return torch.stack(mats).to(device)


def face_intrinsics(size: int, device=None, dtype=torch.float32) -> torch.Tensor:
    f = size / 2.0  # 90 degree field of view
    K = torch.tensor([[f, 0, size / 2.0], [0, f, size / 2.0], [0, 0, 1.0]], dtype=dtype)
    return K.to(device)


@lru_cache(maxsize=8)
def _face_rays_cached(size: int, device_str: str):
    device = torch.device(device_str)
    f = size / 2.0
    c = (torch.arange(size, device=device, dtype=torch.float32) + 0.5 - size / 2.0) / f
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    rays_f = torch.stack([xx, yy, torch.ones_like(xx)], -1)  # [S,S,3] in face coords, z = 1
    R = face_rotations(device)
    rays_c = torch.einsum("fij,hwj->fhwi", R, rays_f)  # [6,S,S,3] camera coords, unnormalised
    norm = rays_c.norm(dim=-1, keepdim=True)
    unit_c = rays_c / norm
    zdot = 1.0 / norm[..., 0]  # cos(angle to face axis) = z-depth / range
    return unit_c, zdot


def face_rays(size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit bearing (camera frame) of every cubemap pixel [6,S,S,3] and z/range ratio [6,S,S]."""
    return _face_rays_cached(size, str(torch.device(device)))


def bearing_to_equirect_grid(bearing: torch.Tensor) -> torch.Tensor:
    """Bearing [...,3] -> normalised grid_sample coordinates [...,2] for an equirect image."""
    lon = torch.atan2(bearing[..., 0], bearing[..., 2])
    lat = -torch.asin(bearing[..., 1].clamp(-1.0, 1.0))
    gx = lon / math.pi  # [-1,1]
    gy = -lat / (math.pi / 2)  # [-1,1], top = -1
    return torch.stack([gx, gy], -1)


@lru_cache(maxsize=8)
def _cube_grid_cached(size: int, device_str: str):
    unit_c, _ = _face_rays_cached(size, device_str)
    return bearing_to_equirect_grid(unit_c)  # [6,S,S,2]


def _wrap_pad(img: torch.Tensor, pad: int):
    """Circular horizontal padding of [B,C,H,W]; returns padded image and grid x-scale."""
    W = img.shape[-1]
    padded = torch.cat([img[..., -pad:], img, img[..., :pad]], dim=-1)
    return padded, W / (W + 2 * pad)


def equirect_to_cubemap(img: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    """Resample equirect [C,H,W] (any float dtype) to cubemap [6,C,S,S]."""
    grid = _cube_grid_cached(size, str(img.device)).to(img.dtype)
    padded, sx = _wrap_pad(img[None], 2)
    grid = torch.stack([grid[..., 0] * sx, grid[..., 1]], -1)
    out = F.grid_sample(
        padded.expand(6, -1, -1, -1), grid, mode=mode, padding_mode="border", align_corners=False
    )
    return out


@lru_cache(maxsize=8)
def _equirect_lookup_cached(height: int, width: int, size: int, device_str: str):
    device = torch.device(device_str)
    v = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    u = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    lat = -(v - 0.5) * math.pi
    lon = (u - 0.5) * 2 * math.pi
    lat, lon = torch.meshgrid(lat, lon, indexing="ij")
    b = torch.stack([torch.cos(lat) * torch.sin(lon), -torch.sin(lat), torch.cos(lat) * torch.cos(lon)], -1)
    R = face_rotations(device)
    bf = torch.einsum("fji,hwj->fhwi", R, b)  # face coordinates (R^T b), [6,H,W,3]
    z = bf[..., 2]
    face = z.argmax(0)  # dominant face
    zf = torch.gather(z, 0, face[None])[0]
    xf = torch.gather(bf[..., 0], 0, face[None])[0] / zf
    yf = torch.gather(bf[..., 1], 0, face[None])[0] / zf
    # normalised coordinates inside the chosen face (align_corners=False convention)
    grid = torch.stack([xf, yf], -1).clamp(-1, 1)
    return face, grid


def cubemap_to_equirect(faces: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Cubemap [6,C,S,S] -> equirect [C,H,W] (for previews / evaluation)."""
    S = faces.shape[-1]
    face, grid = _equirect_lookup_cached(height, width, S, str(faces.device))
    C = faces.shape[1]
    out = torch.zeros(C, height, width, device=faces.device, dtype=faces.dtype)
    for f in range(6):
        sel = face == f
        if not sel.any():
            continue
        g = grid[sel][None, None]  # [1,1,M,2]
        vals = F.grid_sample(faces[f : f + 1], g.to(faces.dtype), mode="bilinear", padding_mode="border", align_corners=False)
        out[:, sel] = vals[0, :, 0]
    return out


def sample_equirect(img: torch.Tensor, uv: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Bilinear sample [C,h,w] at pixel coordinates uv [N,2] given in a (width x height) image."""
    gx = uv[:, 0] / width * 2 - 1
    gy = uv[:, 1] / height * 2 - 1
    g = torch.stack([gx, gy], -1)[None, None].to(img.dtype)
    return F.grid_sample(img[None], g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]
