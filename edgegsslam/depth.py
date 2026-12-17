"""DA360 panoramic depth (fp16 weights, SDPA attention) + metric alignment to the SLAM map."""
from __future__ import annotations

import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from .da360 import DA360
from .sphere import sample_equirect

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DA360Depth:
    def __init__(self, checkpoint: str, device="cuda", compile: bool = False, cuda_graph: bool = True):
        sd = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.h = int(sd.get("height", 518))
        self.w = int(sd.get("width", 1036))
        encoder = sd.get("dinov2_encoder", "vits")
        model = DA360(self.h, self.w, dinov2_encoder=encoder)
        own = model.state_dict()
        weights = {k: v for k, v in sd.items() if k in own}
        missing = [k for k in own if k not in weights]
        if missing:
            raise RuntimeError(f"DA360 checkpoint misses {len(missing)} tensors, e.g. {missing[:3]}")
        model.load_state_dict(weights, strict=True)
        self.device = torch.device(device)
        # full fp16 weights (no autocast), channels_last for the DPT convolutions
        self.model = model.half().eval().to(self.device).to(memory_format=torch.channels_last)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = _MEAN.to(self.device, torch.float16)
        self.std = _STD.to(self.device, torch.float16)
        self._fwd = self._forward
        if compile:
            self._fwd = torch.compile(self._forward, mode="max-autotune-no-cudagraphs", dynamic=False)
        self.total_ms = 0.0
        self.calls = 0
        self.use_graph = cuda_graph
        self.graph = None
        self._lock = threading.Lock()  # one CUDA graph / static buffer: one caller at a time

    def _capture(self):
        """Capture the whole DA360 forward in one CUDA graph: a single launch per panorama,
        so the depth thread barely needs the GIL while the other threads are busy."""
        self.static_in = torch.zeros(1, 3, self.h, self.w, device=self.device, dtype=torch.float16
                                     ).contiguous(memory_format=torch.channels_last)
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                self._fwd(self.static_in)
        torch.cuda.current_stream(self.device).wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.static_out = self._fwd(self.static_in)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["pred_disp"]

    @torch.inference_mode()
    def __call__(self, bgr: torch.Tensor) -> torch.Tensor:
        """bgr: [H,W,3] uint8 CUDA tensor -> scale-invariant disparity [h,w] float32 (h,w = model input)."""
        with self._lock:
            return self._call(bgr)

    def _call(self, bgr: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        x = bgr.permute(2, 0, 1)[None].flip(1).half().div_(255.0)
        x = F.interpolate(x, size=(self.h, self.w), mode="bilinear", align_corners=False, antialias=True)
        x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        if self.graph is not None:
            self.static_in.copy_(x)
            self.graph.replay()
            disp = self.static_out[0, 0].float()  # .float() makes a copy
        else:
            disp = self._fwd(x)[0, 0].float()
        self.total_ms += (time.perf_counter() - t0) * 1e3
        self.calls += 1
        return disp

    def warmup(self, n: int = 3):
        from .frames import FRAME_SIZE

        dummy = torch.zeros(FRAME_SIZE[1], FRAME_SIZE[0], 3, dtype=torch.uint8, device=self.device)
        for _ in range(n):
            self(dummy)
        torch.cuda.synchronize()
        if self.use_graph and self.graph is None:
            self._capture()
            for _ in range(n):
                self(dummy)
            torch.cuda.synchronize()
        self.total_ms, self.calls = 0.0, 0


def fit_range_scale(disp: torch.Tensor, valid: torch.Tensor, uv: np.ndarray, pts_w: np.ndarray,
                    T_cw: np.ndarray, img_w: int, img_h: int, min_pts: int = 20):
    """Scale s so that range = s / disp matches the SLAM landmarks observed in this keyframe.

    disp/valid: [h,w] at model resolution; uv: landmark pixels in the tracking image.
    Returns (s, n_inliers) or (None, n) if too few observations.
    """
    if uv is None or len(uv) < min_pts:
        return None, 0 if uv is None else len(uv)
    p_c = pts_w @ T_cw[:3, :3].T + T_cw[:3, 3]
    rng = np.linalg.norm(p_c, axis=1)
    dev = disp.device
    uv_t = torch.from_numpy(np.ascontiguousarray(uv)).to(dev)
    d = sample_equirect(disp[None], uv_t, img_w, img_h)[0]
    ok = sample_equirect(valid[None].float(), uv_t, img_w, img_h)[0] > 0.99
    ratio = (torch.from_numpy(rng).to(dev).float() * d)
    ok &= (d > 1e-4) & torch.isfinite(ratio)
    ratio = ratio[ok]
    if ratio.numel() < min_pts:
        return None, int(ratio.numel())
    # robust: median, then median of inliers within 30 %
    med = ratio.median()
    inl = ratio[(ratio / med - 1).abs() < 0.3]
    if inl.numel() >= min_pts // 2:
        med = inl.median()
    return float(med), int(inl.numel())
