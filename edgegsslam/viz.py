"""Live view of the SLAM run, shown by the Tkinter GUI (edgegsslam/gui.py).

The pipeline threads write images here, the GUI polls them:
  * tracking thread : original frame + masked frame every `image_every` frames, camera pose every frame
  * gs-mapper       : the Gaussian map seen from a free orbit camera, and the splat rendered at the
                      current camera pose. Rendering happens inside the mapper thread, where the model
                      is consistent; after the run, `serve()` keeps the orbit view interactive.
"""
from __future__ import annotations

import math
import threading
import time

import cv2
import numpy as np
import torch
from gsplat import rasterization

_BG = torch.tensor([0.11, 0.12, 0.14])  # background of the 3D view


class OrbitCamera:
    """Orbit camera around a target in stella's world frame (x right, y down, z forward).

    The first camera defines the world, so -y is "up" when the 360 camera is held upright."""

    def __init__(self):
        self.yaw, self.pitch = 0.0, 0.6
        self.dist = 3.0
        self.target = np.zeros(3)
        self.fov_deg = 60.0
        self.initialised = False
        self.ceiling_cut: float | None = None  # world y above which splats are hidden (dollhouse view)

    def eye(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        offs = np.array([-cp * math.sin(self.yaw), -math.sin(self.pitch), -cp * math.cos(self.yaw)])
        return self.target + self.dist * offs

    def view_matrix(self) -> np.ndarray:
        """world -> camera (x right, y down, z forward)."""
        eye = self.eye()
        f = self.target - eye
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array([0.0, -1.0, 0.0]))
        if np.linalg.norm(r) < 1e-6:
            r = np.array([1.0, 0.0, 0.0])
        r /= np.linalg.norm(r)
        d = np.cross(f, r)
        T = np.eye(4)
        T[:3, :3] = np.stack([r, d, f])
        T[:3, 3] = -T[:3, :3] @ eye
        return T

    def intrinsics(self, w: int, h: int) -> np.ndarray:
        fx = 0.5 * w / math.tan(math.radians(self.fov_deg) / 2)
        return np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]])


class LiveView:
    def __init__(self, image_every: int = 3, map_period: float = 1.0, max_view_fps: float = 25.0):
        self.image_every = image_every
        self.map_period = map_period
        self.min_view_dt = 1.0 / max_view_fps
        self._lock = threading.Lock()
        self._images: dict[str, tuple[int, np.ndarray]] = {}  # name -> (version, RGB uint8)
        self.latest = None  # (frame index, T_cw) of the most recent tracked frame
        self.traj: list[np.ndarray] = []  # camera centres (world)
        self.orbit = OrbitCamera()
        self.view_size = (960, 600)
        self._view_dirty = True
        self._next_map = 0.0
        self._last_view = 0.0

    # ---------------------------------------------------------------- shared
    def _put(self, name: str, rgb: np.ndarray):
        with self._lock:
            v = self._images.get(name, (0, None))[0] + 1
            self._images[name] = (v, rgb)

    def get(self, name: str) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._images.get(name, (0, None))

    # ---------------------------------------------------------------- GUI thread
    def set_view_size(self, w: int, h: int, max_pixels: int = 2_400_000):
        """Render size of the 3D view: the panel size, scaled down (aspect kept) to at most
        `max_pixels`; the GUI scales the image up to the panel."""
        f = min(1.0, (max_pixels / max(w * h, 1)) ** 0.5)
        w, h = max(64, int(w * f)), max(64, int(h * f))
        if (w, h) != self.view_size:
            self.view_size = (w, h)
            self._view_dirty = True

    def orbit_rotate(self, dx: float, dy: float):
        o = self.orbit
        o.yaw += dx * 0.008
        o.pitch = float(np.clip(o.pitch + dy * 0.008, -1.5, 1.5))
        self._view_dirty = True

    def orbit_pan(self, dx: float, dy: float):
        o = self.orbit
        R = o.view_matrix()[:3, :3]  # rows: right, down, forward
        s = o.dist * 0.0015
        o.target = o.target - R[0] * dx * s - R[1] * dy * s
        self._view_dirty = True

    def orbit_zoom(self, steps: float):
        self.orbit.dist = float(np.clip(self.orbit.dist * (0.9 ** steps), 1e-3, 1e4))
        self._view_dirty = True

    def orbit_reset(self):
        self.orbit.initialised = False
        self._view_dirty = True

    # ---------------------------------------------------------------- tracking thread
    def log_frame(self, index: int, bgr: np.ndarray, T_cw: np.ndarray | None, mask: np.ndarray | None = None):
        if T_cw is not None:
            T_wc = np.linalg.inv(T_cw)
            with self._lock:
                self.latest = (index, T_cw.copy())
                if not self.traj or index % 3 == 0:
                    self.traj.append(T_wc[:3, 3].copy())
        if index % self.image_every == 0:
            small = cv2.resize(bgr, (960, 480), interpolation=cv2.INTER_AREA)
            self._put("input", small[..., ::-1].copy())
            if mask is not None:
                # masked-out pixels (operator, nadir strip, black regions) shown tinted red
                m = cv2.resize(mask, (960, 480), interpolation=cv2.INTER_NEAREST) < 128
                shown = small.copy()
                shown[m] = (shown[m] * 0.35 + np.array([0, 0, 166], np.float32)).astype(np.uint8)
                self._put("masked", shown[..., ::-1].copy())

    # ---------------------------------------------------------------- mapper thread
    @torch.no_grad()
    def update_map(self, mapper, force: bool = False):
        """Called by the gs-mapper thread after every optimisation step."""
        now = time.perf_counter()
        model = mapper.model
        if model is None or len(model) == 0:
            return
        periodic = force or now >= self._next_map
        if periodic:
            self._next_map = now + self.map_period
            self._render_pose(mapper)
            self._update_ceiling_cut(mapper)
        if periodic or (self._view_dirty and now - self._last_view >= self.min_view_dt):
            self._last_view = now
            self._view_dirty = False
            self._render_orbit(mapper)

    def serve(self, mapper, stop_evt: threading.Event):
        """After the run: keep the orbit view responsive until `stop_evt` is set."""
        self.update_map(mapper, force=True)
        while not stop_evt.is_set():
            if self._view_dirty:
                self.update_map(mapper)
            time.sleep(0.02)

    def _render_pose(self, mapper):
        with self._lock:
            latest = self.latest
        if latest is None or not mapper.kfs:
            return
        T_cw = torch.from_numpy(latest[1]).to(mapper.device, torch.float32)
        eq = mapper.render_equirect(len(mapper.kfs) - 1, T_cw=T_cw)
        self._put("render", (eq.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))

    def _init_orbit(self, mapper):
        o = self.orbit
        n = len(mapper.kfs)
        centres = torch.linalg.inv(mapper.T_cw[:n])[:, :3, 3].cpu().numpy() if n else np.zeros((1, 3))
        means = mapper.model.p["means"]
        sub = means[torch.randint(len(means), (min(len(means), 20000),), device=means.device)].float().cpu().numpy()
        o.target = centres.mean(0)
        r = np.percentile(np.linalg.norm(sub - o.target, axis=1), 70) if len(sub) else 1.0
        o.dist = float(max(r, 1e-2)) * 2.2
        T_wc0 = np.linalg.inv(mapper.T_cw[0].cpu().numpy())
        fwd = T_wc0[:3, 2]  # look the same way the camera started, from behind and above
        o.yaw = math.atan2(fwd[0], fwd[2])
        o.pitch = 0.85
        o.initialised = True

    def _update_ceiling_cut(self, mapper):
        """Indoors the ceiling hides everything when looking from above: hide splats in the upper
        half between the camera height and the highest structure (y points down)."""
        with self._lock:
            traj = np.array(self.traj[-300:]) if self.traj else None
        means = mapper.model.p["means"]
        sub = means[torch.randint(len(means), (min(len(means), 50000),), device=means.device), 1].float()
        cam_y = float(np.median(traj[:, 1])) if traj is not None else float(sub.median())
        top_y = float(torch.quantile(sub, 0.03))
        self.orbit.ceiling_cut = cam_y + 0.4 * (top_y - cam_y) if top_y < cam_y else None

    def _render_orbit(self, mapper):
        model = mapper.model
        if not self.orbit.initialised:
            self._init_orbit(mapper)
        w, h = self.view_size
        V = self.orbit.view_matrix()
        K = self.orbit.intrinsics(w, h)
        dev = mapper.device
        p = model.p
        sel = None
        if self.orbit.ceiling_cut is not None and self.orbit.pitch > 0.15:
            sel = p["means"][:, 1] > self.orbit.ceiling_cut
        pick = (lambda t: t) if sel is None else (lambda t: t[sel])
        out, alpha, _ = rasterization(
            means=pick(p["means"]), quats=pick(p["quats"]), scales=torch.exp(pick(p["log_scales"])),
            opacities=torch.sigmoid(pick(p["opacity_logit"])), colors=pick(p["sh0"])[:, None, :],
            viewmats=torch.from_numpy(V).to(dev, torch.float32)[None],
            Ks=torch.from_numpy(K).to(dev, torch.float32)[None],
            width=w, height=h, sh_degree=0, near_plane=1e-3, packed=True)
        img = out[0] + (1 - alpha[0]) * _BG.to(dev)
        img = (img.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        img = np.ascontiguousarray(img)
        # overlays: trajectory (orange), keyframes (cyan), current camera (red)
        with self._lock:
            traj = np.array(self.traj) if self.traj else None
            latest = self.latest
        n = len(mapper.kfs)
        kfc = torch.linalg.inv(mapper.T_cw[:n])[:, :3, 3].cpu().numpy() if n else None
        if traj is not None and len(traj) > 1:
            uv, ok = _project(traj, V, K)
            for a, b, oa, ob in zip(uv[:-1], uv[1:], ok[:-1], ok[1:]):
                if oa and ob:
                    cv2.line(img, a, b, (255, 140, 0), 1, cv2.LINE_AA)
        if kfc is not None:
            uv, ok = _project(kfc, V, K)
            for p, o in zip(uv, ok):
                if o:
                    cv2.circle(img, p, 2, (40, 200, 255), -1, cv2.LINE_AA)
        if latest is not None:
            uv, ok = _project(np.linalg.inv(latest[1])[:3, 3][None], V, K)
            if ok[0]:
                cv2.circle(img, uv[0], 6, (255, 60, 60), 2, cv2.LINE_AA)
        self._put("map", img)


def _project(pts: np.ndarray, V: np.ndarray, K: np.ndarray):
    pc = pts @ V[:3, :3].T + V[:3, 3]
    ok = pc[:, 2] > 1e-3
    z = np.where(ok, pc[:, 2], 1.0)
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]
    v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    ok &= (np.abs(u) < 1e5) & (np.abs(v) < 1e5)
    uv = [(int(a), int(b)) if o else (0, 0) for a, b, o in zip(u, v, ok)]
    return uv, ok
