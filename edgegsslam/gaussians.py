"""Gaussian scene model, cubemap rendering and optimiser bookkeeping."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

SH_C0 = 0.28209479177387814


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """[...,3,3] -> [...,4] (wxyz)."""
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    w = torch.sqrt(torch.clamp(1 + t, min=1e-8)) / 2
    x = torch.sqrt(torch.clamp(1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], min=0)) / 2
    y = torch.sqrt(torch.clamp(1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], min=0)) / 2
    z = torch.sqrt(torch.clamp(1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], min=0)) / 2
    x = torch.copysign(x, m[..., 2, 1] - m[..., 1, 2])
    y = torch.copysign(y, m[..., 0, 2] - m[..., 2, 0])
    z = torch.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    return F.normalize(torch.stack([w, x, y, z], -1), dim=-1)


class GaussianModel:
    PARAMS = ("means", "log_scales", "quats", "opacity_logit", "sh0")

    def __init__(self, device, lrs: dict):
        self.device = torch.device(device)
        self.lrs = lrs
        z = lambda *s: torch.zeros(*s, device=self.device)
        self.p = {
            "means": z(0, 3),
            "log_scales": z(0, 3),
            "quats": z(0, 4),
            "opacity_logit": z(0),
            "sh0": z(0, 3),
        }
        for v in self.p.values():
            v.requires_grad_(True)
        self.anchor = torch.zeros(0, dtype=torch.long, device=self.device)  # anchor keyframe slot
        self.opt = self._make_opt()

    def _make_opt(self):
        groups = [{"params": [self.p[k]], "lr": self.lrs[k], "name": k} for k in self.PARAMS]
        return torch.optim.Adam(groups, eps=1e-15, fused=True)

    def __len__(self):
        return self.p["means"].shape[0]

    # ------------------------------------------------------------------ edits
    def _replace(self, new_tensors: dict, state_fn):
        """Swap parameter tensors and remap Adam moments via state_fn(old_state_tensor, name)."""
        for g in self.opt.param_groups:
            name = g["name"]
            old = g["params"][0]
            new = new_tensors[name].detach().requires_grad_(True)
            st = self.opt.state.pop(old, None)
            if st:
                st = {k: (state_fn(v, name) if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in st.items()}
                self.opt.state[new] = st
            g["params"][0] = new
            self.p[name] = new

    @torch.no_grad()
    def add(self, means, log_scales, quats, opacity_logit, sh0, anchor):
        n_new = means.shape[0]
        if n_new == 0:
            return
        new = {
            "means": torch.cat([self.p["means"], means]),
            "log_scales": torch.cat([self.p["log_scales"], log_scales]),
            "quats": torch.cat([self.p["quats"], quats]),
            "opacity_logit": torch.cat([self.p["opacity_logit"], opacity_logit]),
            "sh0": torch.cat([self.p["sh0"], sh0]),
        }

        def ext(v, name):
            pad = torch.zeros((n_new,) + v.shape[1:], device=v.device, dtype=v.dtype)
            return torch.cat([v, pad])

        self._replace(new, ext)
        self.anchor = torch.cat([self.anchor, anchor])

    @torch.no_grad()
    def keep(self, mask: torch.Tensor):
        if bool(mask.all()):
            return
        new = {k: v[mask] for k, v in self.p.items()}
        self._replace(new, lambda v, name: v[mask])
        self.anchor = self.anchor[mask]

    @torch.no_grad()
    def apply_anchor_motion(self, delta: torch.Tensor, moved: torch.Tensor):
        """Rigidly move Gaussians whose anchor keyframe moved.  delta: [K,4,4] world->world, moved: [K] bool."""
        sel = moved[self.anchor]
        if not bool(sel.any()):
            return
        D = delta[self.anchor[sel]]  # [M,4,4]
        m = self.p["means"]
        m[sel] = torch.einsum("nij,nj->ni", D[:, :3, :3], m[sel]) + D[:, :3, 3]
        q = self.p["quats"]
        q[sel] = quat_mul(rotmat_to_quat(D[:, :3, :3]), F.normalize(q[sel], dim=-1))

    # ---------------------------------------------------------------- render
    def render(self, viewmats: torch.Tensor, Ks: torch.Tensor, size: int, with_depth: bool = True):
        """viewmats [C,4,4] world->camera, returns rgb [C,S,S,3], depth [C,S,S,1] | None, alpha [C,S,S,1], info."""
        p = self.p
        out, alpha, info = rasterization(
            means=p["means"],
            quats=p["quats"],
            scales=torch.exp(p["log_scales"]),
            opacities=torch.sigmoid(p["opacity_logit"]),
            colors=p["sh0"][:, None, :],
            viewmats=viewmats,
            Ks=Ks,
            width=size,
            height=size,
            sh_degree=0,
            near_plane=1e-3,
            render_mode="RGB+ED" if with_depth else "RGB",
            packed=True,
        )
        rgb = out[..., :3]
        depth = out[..., 3:4] if with_depth else None
        return rgb, depth, alpha, info

    # ---------------------------------------------------------------- export
    @torch.no_grad()
    def save_ply(self, path: str):
        """Standard 3DGS .ply (loadable by common splat viewers)."""
        from plyfile import PlyData, PlyElement

        p = {k: v.detach().float().cpu().numpy() for k, v in self.p.items()}
        n = p["means"].shape[0]
        attrs = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                 "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        quats = p["quats"] / np.linalg.norm(p["quats"], axis=1, keepdims=True)
        data = np.concatenate([
            p["means"], np.zeros((n, 3), np.float32), p["sh0"], p["opacity_logit"][:, None],
            p["log_scales"], quats,
        ], axis=1).astype(np.float32)
        el = np.empty(n, dtype=[(a, "f4") for a in attrs])
        for i, a in enumerate(attrs):
            el[a] = data[:, i]
        PlyData([PlyElement.describe(el, "vertex")]).write(path)


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / SH_C0


def inverse_sigmoid(x: float) -> float:
    return math.log(x / (1 - x))
