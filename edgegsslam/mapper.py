"""Dense back-end: keyframe depth worker and Gaussian-splatting mapper threads."""
from __future__ import annotations

import math
import queue
import random
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .depth import DA360Depth, fit_range_scale
from .frames import FrameCache
from .gaussians import GaussianModel, inverse_sigmoid, rgb_to_sh0
from .sphere import cubemap_to_equirect, equirect_to_cubemap, face_intrinsics, face_rays, face_rotations


@dataclass
class MapperConfig:
    face_size: int = 320  # cubemap face resolution used for splatting
    batch_kfs: int = 2  # keyframes (x6 faces) per optimisation step
    recent_window: int = 8
    seed_stride: int = 2  # pixel stride for seeding Gaussians from depth
    max_new_per_kf: int = 60000
    max_gaussians: int = 2_500_000
    sync_every: int = 20  # iterations between keyframe pose syncs with stella_vslam
    prune_every: int = 250
    final_iters: int = 3000
    lambda_dssim: float = 0.2
    lambda_depth: float = 0.05
    lambda_alpha: float = 0.01
    lambda_aniso: float = 1.0
    max_aniso: float = 8.0
    init_opacity: float = 0.6
    lr_means: float = 2e-4  # multiplied by scene extent
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacity: float = 3e-2
    lr_sh0: float = 5e-3
    lr_exposure: float = 1e-3
    max_keyframes: int = 4096


@dataclass
class KeyframeData:
    stella_id: int
    frame_index: int
    T_cw: np.ndarray  # pose at insertion
    rgb: torch.Tensor  # [6,3,S,S] uint8 (RGB)
    valid: torch.Tensor  # [6,1,S,S] bool
    zdepth: torch.Tensor  # [6,1,S,S] float16 (z-depth per face, metric-aligned to the SLAM map)
    seedable: torch.Tensor  # [6,1,S,S] bool (valid & not on a depth edge)
    scale: float
    eq_rgb: torch.Tensor  # [3,h,w] uint8 low-res equirect for evaluation
    eq_valid: torch.Tensor  # [1,h,w] bool


class DepthWorker(threading.Thread):
    """Polls stella_vslam for new keyframes, runs DA360 on them, aligns the scale and
    prepares cubemap training targets. Runs on its own CUDA stream."""

    def __init__(self, slam, cache: FrameCache, depth: DA360Depth, cfg: MapperConfig, fps: float,
                 out: queue.Queue, img_size: tuple[int, int], device="cuda", log=print, loader=None):
        super().__init__(name="depth-worker", daemon=True)
        self.slam, self.cache, self.depth, self.cfg = slam, cache, depth, cfg
        self.fps, self.out, self.device, self.log = fps, out, torch.device(device), log
        self.W, self.H = img_size
        self.seen: set[int] = set()
        self.retries: dict[int, int] = {}
        self.stop_evt = threading.Event()
        self.idle = threading.Event()
        self.last_scale = None
        self.stream = torch.cuda.Stream(self.device)
        self.n_done = 0
        self.n_skipped = 0
        self.scales: list[float] = []
        self.loader = loader  # idx -> Frame, used when a keyframe already left the cache
        self.wait_ms = 0.0  # time blocked on stella's map lock
        self.n_redecoded = 0

    def run(self):
        with torch.cuda.stream(self.stream):
            while True:
                pending = self._poll()
                if not pending:
                    self.idle.set()
                    if self.stop_evt.is_set():
                        break
                    time.sleep(0.01)
                    continue
                self.idle.clear()
                for kf_id, ts, T_cw in pending:
                    self._process(kf_id, ts, T_cw)

    def _poll(self):
        t0 = time.perf_counter()
        ids, ts, poses = self.slam.keyframes()
        self.wait_ms += (time.perf_counter() - t0) * 1e3
        new = [(int(i), float(t), p) for i, t, p in zip(ids, ts, poses) if int(i) not in self.seen]
        new.sort(key=lambda x: x[0])
        return new

    @torch.no_grad()
    def _process(self, kf_id: int, ts: float, T_cw: np.ndarray):
        idx = int(round(ts * self.fps))
        frame = self.cache.get(idx)
        if frame is None and self.loader is not None:
            frame = self.loader(idx)
            self.n_redecoded += 1
        if frame is None:
            self.seen.add(kf_id)
            self.n_skipped += 1
            self.log(f"[depth] keyframe {kf_id}: frame {idx} no longer cached, skipped")
            return
        obs = self.slam.keyframe_observations(kf_id)
        if obs is None:  # erased meanwhile
            self.seen.add(kf_id)
            return
        uv, pts_w = obs
        dev = self.device
        bgr = torch.from_numpy(frame.bgr).to(dev, non_blocking=True)
        mask = torch.from_numpy(frame.mask).to(dev, non_blocking=True)
        disp = self.depth(bgr)  # [h,w]
        h, w = disp.shape
        valid_lr = F.interpolate(mask[None, None].float(), size=(h, w), mode="area")[0, 0] > 0.99
        scale, n = fit_range_scale(disp, valid_lr, uv, pts_w, T_cw, self.W, self.H)
        if scale is None:
            tries = self.retries.get(kf_id, 0) + 1
            self.retries[kf_id] = tries
            if self.last_scale is None or tries < 3:
                if tries >= 20:
                    self.seen.add(kf_id)
                return  # retry later: the mapping module may add observations
            scale = self.last_scale
        else:
            # temporally smooth scale estimates (median of recent fits)
            self.scales.append(scale)
            scale = float(np.median(self.scales[-5:]))
        self.last_scale = scale
        self.seen.add(kf_id)

        rng = (scale / disp.clamp_min(1e-4))  # range map [h,w]
        # depth edges (flying pixels) are not used to seed Gaussians
        lr = torch.log(rng)[None, None]
        gx = (lr[..., :, 1:] - lr[..., :, :-1]).abs()
        gy = (lr[..., 1:, :] - lr[..., :-1, :]).abs()
        edge = torch.zeros_like(lr, dtype=torch.bool)
        edge[..., :, 1:] |= gx > 0.06
        edge[..., :, :-1] |= gx > 0.06
        edge[..., 1:, :] |= gy > 0.06
        edge[..., :-1, :] |= gy > 0.06
        edge = F.max_pool2d(edge.float(), 3, 1, 1) > 0

        S = self.cfg.face_size
        rgb = bgr.permute(2, 0, 1).flip(0).float() / 255.0  # [3,H,W] RGB
        rgb_ds = F.interpolate(rgb[None], size=(2 * S, 4 * S), mode="bilinear", antialias=True, align_corners=False)[0]
        faces_rgb = equirect_to_cubemap(rgb_ds, S).clamp(0, 1)
        maskf = mask.float()[None] / 255.0
        maskf = F.interpolate(maskf[None], size=(2 * S, 4 * S), mode="area")[0]
        faces_valid = equirect_to_cubemap(maskf, S) > 0.99
        faces_rng = equirect_to_cubemap(rng[None], S, mode="bilinear")
        faces_edge = equirect_to_cubemap(edge[0].float(), S) > 0
        _, zdot = face_rays(S, dev)
        faces_z = faces_rng * zdot[:, None]
        eq_h, eq_w = 480, 960
        eq_rgb = F.interpolate(rgb[None], size=(eq_h, eq_w), mode="bilinear", antialias=True)[0]
        eq_valid = F.interpolate(mask.float()[None, None] / 255.0, size=(eq_h, eq_w), mode="area")[0] > 0.99

        kf = KeyframeData(
            stella_id=kf_id, frame_index=idx, T_cw=T_cw.copy(),
            rgb=(faces_rgb * 255).round().to(torch.uint8),
            valid=faces_valid, zdepth=faces_z.half(), seedable=faces_valid & ~faces_edge,
            scale=scale, eq_rgb=(eq_rgb * 255).round().to(torch.uint8), eq_valid=eq_valid,
        )
        self.stream.synchronize()
        self.n_done += 1
        self.out.put(kf)


class GaussianMapper(threading.Thread):
    def __init__(self, slam, cfg: MapperConfig, inbox: queue.Queue, device="cuda", log=print):
        super().__init__(name="gs-mapper", daemon=True)
        self.slam, self.cfg, self.inbox, self.log = slam, cfg, inbox, log
        self.device = torch.device(device)
        self.S = cfg.face_size
        self.R_cf = face_rotations(self.device)
        R_fc = self.R_cf.transpose(1, 2)
        self.face_T = torch.eye(4, device=self.device).repeat(6, 1, 1)
        self.face_T[:, :3, :3] = R_fc  # camera -> face
        self.K = face_intrinsics(self.S, self.device)
        self.kfs: list[KeyframeData] = []
        self.slot_of: dict[int, int] = {}
        self.active: list[bool] = []
        self.visits: list[int] = []
        Kmax = cfg.max_keyframes
        self.T_cw = torch.eye(4, device=self.device).repeat(Kmax, 1, 1)
        self.exposure = torch.zeros(Kmax, 2, 3, device=self.device, requires_grad=True)
        self.exp_opt = torch.optim.Adam([self.exposure], lr=cfg.lr_exposure)
        self.model: GaussianModel | None = None
        self.extent = None
        self.iters = 0
        self.stop_evt = threading.Event()  # tracking finished -> final refinement, then exit
        self.final_done = threading.Event()
        self.lock = threading.Lock()
        self.stats = {"iters": 0, "seeded": 0, "pruned": 0, "step_ms": 0.0, "pose_syncs": 0, "anchor_moves": 0}
        self.on_final_start = None
        self.viz = None  # optional LiveView, called from this thread

    # ------------------------------------------------------------------ main loop
    def run(self):
        try:
            self._loop()
        except Exception as e:  # surface errors instead of dying silently
            import traceback
            traceback.print_exc()
            self.log(f"[mapper] crashed: {e}")
        finally:
            self.final_done.set()

    def _loop(self):
        while not self.stop_evt.is_set():
            got = self._ingest()
            if not self.kfs:
                time.sleep(0.005)
                continue
            if self.iters % self.cfg.sync_every == 0 or got:
                self.sync_poses()
            self.step(final=False)
            if self.viz is not None:
                self.viz.update_map(self)
        # tracking done: absorb the remaining keyframes, then global refinement
        if self.on_final_start:
            self.on_final_start()
        self._ingest()
        if not self.kfs:
            return
        self.sync_poses()
        t0 = time.perf_counter()
        n_final = 0
        for i in range(self.cfg.final_iters):
            if i % self.cfg.sync_every == 0:
                self._ingest()
            self.step(final=True)
            n_final += 1
            self.stats["final_progress"] = n_final
            if self.viz is not None:
                self.viz.update_map(self)
        self.stats["final_iters"] = n_final
        if self.viz is not None:
            self.viz.update_map(self, force=True)
        self.sync_poses()
        self._prune()
        self.stats["final_s"] = time.perf_counter() - t0

    def _ingest(self) -> bool:
        got = False
        while True:
            try:
                kf = self.inbox.get_nowait()
            except queue.Empty:
                break
            self._add_keyframe(kf)
            got = True
        return got

    # ------------------------------------------------------------------ keyframes
    def _add_keyframe(self, kf: KeyframeData):
        slot = len(self.kfs)
        if slot >= self.cfg.max_keyframes:
            self.log("[mapper] keyframe capacity reached, ignoring new keyframes")
            return
        self.kfs.append(kf)
        self.slot_of[kf.stella_id] = slot
        self.active.append(True)
        self.visits.append(0)
        self.T_cw[slot] = torch.from_numpy(kf.T_cw).to(self.device, torch.float32)
        if self.model is None:
            valid_z = kf.zdepth[kf.valid].float()
            self.extent = float(valid_z.median()) * 2.0
            c = self.cfg
            lrs = {"means": c.lr_means * self.extent, "log_scales": c.lr_scales, "quats": c.lr_quats,
                   "opacity_logit": c.lr_opacity, "sh0": c.lr_sh0}
            self.model = GaussianModel(self.device, lrs)
            self.log(f"[mapper] scene extent {self.extent:.3f} (SLAM units)")
        self._seed(slot)

    def views(self, slots) -> tuple[torch.Tensor, torch.Tensor]:
        T = self.T_cw[torch.as_tensor(slots, device=self.device)]  # [B,4,4]
        V = torch.einsum("fij,bjk->bfik", self.face_T, T).reshape(-1, 4, 4)
        Ks = self.K.expand(V.shape[0], 3, 3)
        return V, Ks

    @torch.no_grad()
    def _seed(self, slot: int):
        kf = self.kfs[slot]
        S, st = self.S, self.cfg.seed_stride
        cand = kf.seedable[:, 0].clone()  # [6,S,S]
        if len(self.model) > 0:
            V, Ks = self.views([slot])
            _, depth, alpha, _ = self.model.render(V, Ks, S, with_depth=True)
            alpha = alpha[..., 0]
            depth = depth[..., 0]
            z = kf.zdepth[:, 0].float()
            empty = alpha < 0.5
            occluding = (alpha >= 0.5) & (z < 0.75 * depth)  # new geometry in front of the map
            cand &= empty | occluding
        grid = torch.zeros(S, S, dtype=torch.bool, device=self.device)
        off = random.randrange(st)
        grid[off::st, off::st] = True
        cand &= grid[None]
        f_idx, yy, xx = torch.nonzero(cand, as_tuple=True)
        n = f_idx.numel()
        if n == 0:
            return
        if n > self.cfg.max_new_per_kf:
            keep = torch.randperm(n, device=self.device)[: self.cfg.max_new_per_kf]
            f_idx, yy, xx = f_idx[keep], yy[keep], xx[keep]
            n = keep.numel()
        unit_c, zdot = face_rays(S, self.device)
        b = unit_c[f_idx, yy, xx]  # [n,3] bearing (camera)
        z = kf.zdepth[f_idx, 0, yy, xx].float()
        rng = z / zdot[f_idx, yy, xx]
        p_c = b * rng[:, None]
        T_wc = torch.linalg.inv(self.T_cw[slot])
        p_w = p_c @ T_wc[:3, :3].T + T_wc[:3, 3]
        f = S / 2.0
        sigma = (z / f) * st * 0.6 / zdot[f_idx, yy, xx]
        log_s = torch.log(sigma.clamp_min(1e-6))[:, None].expand(-1, 3).contiguous()
        quats = torch.zeros(n, 4, device=self.device)
        quats[:, 0] = 1
        rgb = kf.rgb[f_idx, :, yy, xx].float() / 255.0
        op = torch.full((n,), inverse_sigmoid(self.cfg.init_opacity), device=self.device)
        anchor = torch.full((n,), slot, dtype=torch.long, device=self.device)
        self.model.add(p_w, log_s, quats, op, rgb_to_sh0(rgb), anchor)
        self.stats["seeded"] += n
        if len(self.model) > self.cfg.max_gaussians:
            self._prune(force_cap=True)

    # ------------------------------------------------------------------ poses
    @torch.no_grad()
    def sync_poses(self):
        """Pull the latest (BA / loop-closure refined) keyframe poses from stella_vslam and
        move the Gaussians anchored to keyframes that changed."""
        t0 = time.perf_counter()
        ids, _, poses = self.slam.keyframes()
        self.stats["sync_wait_ms"] = self.stats.get("sync_wait_ms", 0.0) + (time.perf_counter() - t0) * 1e3
        if len(self.kfs) == 0:
            return
        new_T = self.T_cw[: len(self.kfs)].clone()
        alive = set()
        for i, P in zip(ids, poses):
            slot = self.slot_of.get(int(i))
            if slot is not None:
                new_T[slot] = torch.from_numpy(P).to(self.device, torch.float32)
                alive.add(slot)
        for slot in range(len(self.kfs)):
            self.active[slot] = slot in alive
        old_T = self.T_cw[: len(self.kfs)]
        delta = torch.linalg.inv(new_T) @ old_T  # T_wc_new @ T_cw_old
        eye = torch.eye(4, device=self.device)
        moved = (delta - eye).abs().amax(dim=(1, 2)) > 1e-5
        if bool(moved.any()):
            self.model.apply_anchor_motion(delta, moved)
            self.stats["anchor_moves"] += int(moved.sum())
        self.T_cw[: len(self.kfs)] = new_T
        self.stats["pose_syncs"] += 1

    # ------------------------------------------------------------------ optimisation
    def _choose(self, final: bool):
        live = [i for i, a in enumerate(self.active) if a] or list(range(len(self.kfs)))
        B = min(self.cfg.batch_kfs, len(live))
        if final:
            return random.sample(live, B)
        recent = live[-self.cfg.recent_window:]
        # least-visited recent keyframe first, the rest random over the whole map
        first = min(recent, key=lambda s: self.visits[s])
        rest = [s for s in live if s != first]
        out = [first] + random.sample(rest, min(B - 1, len(rest)))
        return out

    def step(self, final: bool):
        t0 = time.perf_counter()
        c = self.cfg
        slots = self._choose(final)
        for s in slots:
            self.visits[s] += 1
        model = self.model
        if len(model) == 0:
            return
        V, Ks = self.views(slots)
        rgb, depth, alpha, info = model.render(V, Ks, self.S, with_depth=c.lambda_depth > 0)
        B = len(slots)
        idx = torch.as_tensor(slots, device=self.device)
        gt = torch.stack([self.kfs[s].rgb for s in slots]).float().div_(255.0)  # [B,6,3,S,S]
        gt = gt.reshape(B * 6, 3, self.S, self.S).permute(0, 2, 3, 1)
        valid = torch.stack([self.kfs[s].valid for s in slots]).reshape(B * 6, 1, self.S, self.S).permute(0, 2, 3, 1)
        vf = valid.float()
        npx = vf.sum().clamp_min(1.0)
        ex = self.exposure[idx]  # [B,2,3]
        gain = torch.exp(ex[:, 0]).repeat_interleave(6, 0)[:, None, None, :]
        bias = ex[:, 1].repeat_interleave(6, 0)[:, None, None, :]
        pred = rgb * gain + bias
        l1 = ((pred - gt).abs() * vf).sum() / (npx * 3)
        loss = (1 - c.lambda_dssim) * l1
        if c.lambda_dssim > 0:
            ssim_map = _ssim(pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
            loss = loss + c.lambda_dssim * (1 - (ssim_map.mean(1, keepdim=True) * vf.permute(0, 3, 1, 2)).sum() / npx)
        if c.lambda_depth > 0:
            zt = torch.stack([self.kfs[s].zdepth for s in slots]).reshape(B * 6, 1, self.S, self.S).permute(0, 2, 3, 1).float()
            dm = vf * (alpha.detach() > 0.5).float()
            ld = ((torch.log(depth.clamp_min(1e-4)) - torch.log(zt.clamp_min(1e-4))).abs() * dm).sum() / dm.sum().clamp_min(1.0)
            loss = loss + c.lambda_depth * ld
        if c.lambda_alpha > 0:
            loss = loss + c.lambda_alpha * ((1 - alpha) * vf).sum() / npx
        if c.lambda_aniso > 0:
            vis = info["gaussian_ids"] if "gaussian_ids" in info else None
            ls = model.p["log_scales"] if vis is None else model.p["log_scales"][vis]
            ratio = ls.max(-1).values - ls.min(-1).values
            loss = loss + c.lambda_aniso * F.relu(ratio - math.log(c.max_aniso)).mean()
        loss.backward()
        model.opt.step()
        model.opt.zero_grad(set_to_none=True)
        self.exp_opt.step()
        self.exp_opt.zero_grad(set_to_none=True)
        self.iters += 1
        self.stats["iters"] = self.iters
        self.stats["last_l1"] = float(l1.detach()) if self.iters % 50 == 0 else self.stats.get("last_l1", 0.0)
        if self.iters % c.prune_every == 0:
            self._prune()
        self.stats["step_ms"] += (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def _prune(self, force_cap: bool = False):
        m = self.model
        if m is None or len(m) == 0:
            return
        op = torch.sigmoid(m.p["opacity_logit"])
        keep = op > 0.01
        keep &= m.p["log_scales"].max(-1).values < math.log(0.25 * self.extent)
        keep &= torch.isfinite(m.p["means"]).all(-1)
        if force_cap or int(keep.sum()) > self.cfg.max_gaussians:
            k = int(self.cfg.max_gaussians * 0.9)
            score = torch.where(keep, op, torch.zeros_like(op))
            thr = torch.topk(score, k).values[-1]
            keep &= score >= thr
        n0 = len(m)
        m.keep(keep)
        self.stats["pruned"] += n0 - len(m)

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def render_equirect(self, slot: int, height: int = 480, width: int = 960, T_cw=None) -> torch.Tensor:
        """Equirect render at keyframe `slot` (or at pose T_cw using that keyframe's exposure)."""
        if T_cw is None:
            V, Ks = self.views([slot])
        else:
            V = torch.einsum("fij,jk->fik", self.face_T, T_cw)
            Ks = self.K.expand(6, 3, 3)
        rgb, _, _, _ = self.model.render(V, Ks, self.S, with_depth=False)
        ex = self.exposure[slot]
        rgb = rgb * torch.exp(ex[0]) + ex[1]
        eq = cubemap_to_equirect(rgb.permute(0, 3, 1, 2), height, width)
        return eq.clamp(0, 1)


def _ssim(x: torch.Tensor, y: torch.Tensor, win: int = 7) -> torch.Tensor:
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = win // 2
    mu_x = F.avg_pool2d(x, win, 1, pad, count_include_pad=False)
    mu_y = F.avg_pool2d(y, win, 1, pad, count_include_pad=False)
    sxx = F.avg_pool2d(x * x, win, 1, pad, count_include_pad=False) - mu_x ** 2
    syy = F.avg_pool2d(y * y, win, 1, pad, count_include_pad=False) - mu_y ** 2
    sxy = F.avg_pool2d(x * y, win, 1, pad, count_include_pad=False) - mu_x * mu_y
    return ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
