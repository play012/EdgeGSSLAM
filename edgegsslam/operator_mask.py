"""Camera-operator removal with EdgeTAM (streaming SAM2-style video tracking).

For handheld 360 footage: the person holding the camera is found automatically
(see depth_operator_candidate), prompted once and then tracked frame by frame. The
result feeds the per-frame validity mask (ORB extraction, depth scale fit, splat loss).
When nobody is holding the camera, frames pass through unmasked (apart from the nadir
strip) and the automatic search is simply repeated now and then.

Equirect specifics
  * The operator wanders in longitude and can straddle the 0/360 degree seam. Each
    frame is therefore rolled horizontally so the operator sits near the image
    centre. When the operator drifts towards the seam, the roll is updated and the
    tracker is re-seeded with the current mask (EdgeTAM memories are tied to image
    positions, so they cannot simply be rolled along).
  * EdgeTAM's memory bank only looks back a few frames, so old per-frame state is
    dropped to keep memory flat over long videos.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class OperatorMasker:
    def __init__(self, model_dir: str, device="cuda", work_size=(1920, 960), dilate_px: int = 15,
                 recenter_frac: float = 0.3, keep_frames: int = 24, priority: int = -1, log=print):
        from transformers import EdgeTamVideoModel, Sam2VideoProcessor

        self.device = torch.device(device)
        self.dtype = torch.float16
        self.model = EdgeTamVideoModel.from_pretrained(model_dir, torch_dtype=self.dtype, attn_implementation="sdpa")
        self.model = self.model.to(self.device).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(model_dir)
        self.size = int(self.model.config.image_size if isinstance(self.model.config.image_size, int)
                        else self.model.config.image_size[0])
        self.W, self.H = work_size
        self.dilate_px = dilate_px
        self.recenter_px = recenter_frac * self.W
        self.keep_frames = keep_frames
        self.mean = _MEAN.to(self.device, self.dtype)
        self.std = _STD.to(self.device, self.dtype)
        # high priority stream: the masker sits on the tracking critical path, the splat
        # optimiser (default stream) can wait
        self.stream = torch.cuda.Stream(self.device, priority=priority)
        self.log = log
        self.session = None
        self.shift = 0  # current horizontal roll in pixels (operator column -> centre)
        self.local_idx = 0
        self.lost = 0
        self.last_mask: torch.Tensor | None = None  # [H,W] bool, unrolled
        self.total_ms = 0.0
        self.frames = 0
        self.reseeds = 0

    # ------------------------------------------------------------------ helpers
    def _new_session(self):
        self.session = self.processor.init_video_session(
            inference_device=self.device, video_storage_device=self.device, dtype=self.dtype)
        self.local_idx = 0

    def _prep(self, rolled: torch.Tensor) -> torch.Tensor:
        """[3,H,W] uint8 RGB (rolled) -> normalised [3,S,S]."""
        x = rolled.to(self.dtype).div_(255.0)[None]
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)[0]
        return (x - self.mean) / self.std

    def _trim(self):
        s, keep = self.session, self.local_idx - self.keep_frames
        for d in s.output_dict_per_obj.values():
            for k in [k for k in d["non_cond_frame_outputs"] if k < keep]:
                del d["non_cond_frame_outputs"][k]
        for d in s.frames_tracked_per_obj.values():
            for k in [k for k in d if k < keep]:
                del d[k]
        if s.processed_frames:
            for k in [k for k in s.processed_frames if k < self.local_idx - 1]:
                del s.processed_frames[k]

    @staticmethod
    def _circular_centroid(mask: torch.Tensor) -> float | None:
        """Column of the mask's circular mean longitude, or None if empty."""
        cols = mask.any(0).float() * mask.sum(0).float()
        if float(cols.sum()) == 0:
            return None
        W = mask.shape[1]
        ang = torch.arange(W, device=mask.device, dtype=torch.float32) / W * 2 * math.pi
        c, s = float((cols * torch.cos(ang)).sum()), float((cols * torch.sin(ang)).sum())
        return (math.atan2(s, c) % (2 * math.pi)) / (2 * math.pi) * W

    def _roll(self, img: torch.Tensor, shift: int) -> torch.Tensor:
        return torch.roll(img, shifts=-shift, dims=-1)

    def _shift_for(self, col: float) -> int:
        return int(round(col - self.W / 2)) % self.W

    # ------------------------------------------------------------------ prompting
    def prompt_point(self, rgb: torch.Tensor, x: float, y: float) -> torch.Tensor:
        """Seed the tracker with a positive click (x, y in work-size pixels) on this frame."""
        self.shift = self._shift_for(x)
        xr = (x - self.shift) % self.W
        self._new_session()
        self.processor.add_inputs_to_inference_session(
            self.session, frame_idx=0, obj_ids=1, input_points=[[[[xr, y]]]], input_labels=[[[1]]],
            original_size=(self.H, self.W))
        return self._run(rgb)

    def prompt(self, rgb: torch.Tensor, points=None, box=None) -> torch.Tensor:
        """Seed with positive points [(x,y),...] and/or a box (x0,y0,x1,y1) in work-size pixels.
        A box may wrap around the seam (x1 < x0). The roll centres the prompt."""
        if box is not None:
            x0, y0, x1, y1 = box
            width = (x1 - x0) % self.W
            centre = (x0 + width / 2) % self.W
        else:
            cols = np.array([p[0] for p in points], np.float64) / self.W * 2 * np.pi
            centre = (math.atan2(np.sin(cols).sum(), np.cos(cols).sum()) % (2 * np.pi)) / (2 * np.pi) * self.W
        self.shift = self._shift_for(centre)
        rx = lambda x: (x - self.shift) % self.W
        kw = {}
        if points:
            kw["input_points"] = [[[[rx(x), y] for x, y in points]]]
            kw["input_labels"] = [[[1] * len(points)]]
        if box is not None:
            bx0 = rx(x0)
            kw["input_boxes"] = [[[bx0, y0, bx0 + width, y1]]]
        self._new_session()
        self.processor.add_inputs_to_inference_session(
            self.session, frame_idx=0, obj_ids=1, original_size=(self.H, self.W), **kw)
        return self._run(rgb)

    def prompt_mask(self, rgb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Seed the tracker with a mask (unrolled [H,W] bool) on this frame."""
        col = self._circular_centroid(mask)
        self.shift = self._shift_for(col if col is not None else self.W / 2)
        self._new_session()
        m = self._roll(mask, self.shift)
        self.processor.add_inputs_to_inference_session(self.session, frame_idx=0, obj_ids=1, input_masks=m.cpu())
        self.reseeds += 1
        return self._run(rgb)

    # ------------------------------------------------------------------ tracking
    @torch.inference_mode()
    def _run(self, rgb: torch.Tensor) -> torch.Tensor:
        px = self._prep(self._roll(rgb, self.shift))
        out = self.model(inference_session=self.session, frame_idx=self.local_idx, frame=px)
        logits = out.pred_masks[0:1].float()  # [1,1,h,w]
        logits = F.interpolate(logits, size=(self.H, self.W), mode="bilinear", align_corners=False)[0, 0]
        present = float(out.object_score_logits.reshape(-1)[0]) > 0
        mask = (logits > 0) & present
        mask = torch.roll(mask, shifts=self.shift, dims=-1)  # back to the original longitude
        self.local_idx += 1
        self._trim()
        self.lost = 0 if bool(mask.any()) else self.lost + 1
        self.last_mask = mask
        return mask

    @torch.no_grad()
    def __call__(self, rgb: torch.Tensor) -> torch.Tensor:
        """rgb: [3,H,W] uint8 CUDA (work size). Returns operator mask [H,W] bool (True = operator)."""
        t0 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            if self.session is None:
                raise RuntimeError("OperatorMasker needs a prompt first")
            # recentre before the operator reaches the seam
            if self.last_mask is not None and bool(self.last_mask.any()):
                col = self._circular_centroid(self.last_mask)
                centre = (self.shift + self.W / 2) % self.W
                d = abs((col - centre + self.W / 2) % self.W - self.W / 2)
                if d > self.recenter_px:
                    mask = self.prompt_mask(rgb, self.last_mask)
                    self._account(t0)
                    return mask
            mask = self._run(rgb)
            self._account(t0)
            return mask

    def _account(self, t0):
        self.stream.synchronize()
        self.total_ms += (time.perf_counter() - t0) * 1e3
        self.frames += 1

    def validity(self, mask: torch.Tensor) -> torch.Tensor:
        """Operator mask -> uint8 validity mask (255 = usable), dilated (wrap-aware)."""
        m = mask[None, None].float()
        k = 2 * self.dilate_px + 1
        if self.dilate_px > 0:
            p = self.dilate_px
            m = torch.cat([m[..., -p:], m, m[..., :p]], -1)
            m = F.max_pool2d(m, k, 1, p)[..., p:-p]
        return ((1 - m[0, 0]) * 255).to(torch.uint8)


def _longitude_span_deg(m: np.ndarray, lat: np.ndarray, lo: float, hi: float) -> float:
    """Longest run of occupied columns (wrap-aware) within the latitude band (lo, hi), in degrees."""
    cols = m[(lat > lo) & (lat < hi)].any(0)
    W = cols.size
    if cols.all():
        return 360.0
    if not cols.any():
        return 0.0
    c = np.roll(cols, -int(np.argmin(cols)))  # start at an empty column: no run crosses the seam
    edges = np.diff(np.concatenate([[0], c.astype(np.int8), [0]]))
    runs = np.nonzero(edges == -1)[0] - np.nonzero(edges == 1)[0]
    return float(runs.max()) / W * 360.0


def depth_operator_candidate(range_map: np.ndarray, grow: float = 1.3, tries: int = 6,
                             max_width_deg: float = 90.0) -> np.ndarray | None:
    """Operator seed from a DA360 range map [h,w] (no detector needed).

    Assumes the usual handheld 360 setup: a level (horizon-stabilised) camera on a stick
    or held in the hand, so the operator is below the camera.
    1. The camera operator is usually the closest thing to the camera 15-55 degrees below
       the horizon (torso / arms). Seeds are taken nearest-first (local mean of the range,
       wrap-aware).
    2. From a seed, grow the connected region whose range stays within `grow` x the seed
       range: the operator's body, not the furniture behind them.
    3. Accept the first region that spans from the stick / hands (< -60 deg) up to the
       shoulders (> -20 deg); a chair or desk next to the camera does not. A person is also
       narrow: 25-45 deg below the horizon they cover at most ~60 deg of longitude, a table or
       floor right under the camera well over 120 deg, so wider regions (> `max_width_deg`)
       are rejected.
    4. Otherwise the first region that at least reaches down to the stick (< -60 deg), or
       None: no operator (tripod, vehicle, helmet mount, ...)."""
    import cv2

    r = range_map.astype(np.float32)
    H, W = r.shape
    lat = (0.5 - (np.arange(H) + 0.5) / H) * 180
    rs = cv2.blur(np.hstack([r, r, r]), (15, 15))[:, W:2 * W]
    band = ((lat < -15) & (lat > -55))[:, None] & np.ones((1, W), bool)
    rb = np.where(band, rs, np.inf)
    rows_ok = ((lat > -86) & (lat < 40))[:, None]
    fallback = None
    for _ in range(tries):
        y, x = np.unravel_index(np.argmin(rb), rb.shape)
        r0 = rs[y, x]
        if not np.isfinite(r0):
            break
        near = ((r < grow * r0) & rows_ok).astype(np.uint8)
        near = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab = cv2.connectedComponents(np.hstack([near, near, near]), connectivity=8)
        seed_lab = lab[y, x + W]
        m = lab == seed_lab
        m = m[:, :W] | m[:, W:2 * W] | m[:, 2 * W:]
        if seed_lab != 0 and _longitude_span_deg(m, lat, -45, -25) <= max_width_deg:
            rows = np.nonzero(m.any(1))[0]
            if lat[rows.max()] < -60 and lat[rows.min()] > -90 and lat[rows.min()] > lat[rows.max()] + 40:
                return m
            if fallback is None and lat[rows.max()] < -60:
                fallback = m
        rb[m] = np.inf  # try the next-nearest object
        yy, xx = np.ogrid[:H, :W]
        rb[((yy - y) ** 2 + np.minimum(np.abs(xx - x), W - np.abs(xx - x)) ** 2) < 30 ** 2] = np.inf
    return fallback


def points_from_candidate(cand: np.ndarray, work_size, n: int = 3) -> list[tuple[float, float]]:
    """Up to n well-separated interior points of a candidate mask (upper body preferred),
    returned in work-size pixel coordinates."""
    import cv2

    H, W = cand.shape
    lat = (0.5 - (np.arange(H) + 0.5) / H) * 180
    upper = cand & ((lat < -15) & (lat > -55))[:, None]  # torso / arms: walls are rarely this close
    src = upper if upper.sum() > 200 else cand
    # distance transform on a tiled image so the seam does not cut the interior
    dt = cv2.distanceTransform(np.hstack([src, src, src]).astype(np.uint8), cv2.DIST_L2, 5)[:, W:2 * W]
    pts = []
    for _ in range(n):
        y, x = np.unravel_index(np.argmax(dt), dt.shape)
        if dt[y, x] < 3:
            break
        pts.append((x * work_size[0] / W, y * work_size[1] / H))
        rr = max(int(dt[y, x] * 2.5), 10)
        yy, xx = np.ogrid[:H, :W]
        dx = np.minimum(np.abs(xx - x), W - np.abs(xx - x))
        dt[(yy - y) ** 2 + dx ** 2 < rr * rr] = 0
    return pts


class OperatorMaskStage:
    """Pipeline stage: decoded frames in -> frames with the operator masked out.

    Runs in its own thread between the video decoder and the tracker."""

    def __init__(self, masker: OperatorMasker, in_queue, out_size: int = 16, depth=None, nadir_deg: float = 0.0,
                 log=print):
        import queue as _q
        import threading

        self.masker, self.inq = masker, in_queue
        self.queue = _q.Queue(maxsize=out_size)
        self.depth = depth  # DA360Depth, for the automatic prompt
        self.log = log
        # fixed strip around the nadir (stick, hand, stitching seam): rows more than
        # (90 - nadir_deg) degrees below the horizon
        self.nadir_rows = int(round(masker.H * nadir_deg / 180.0))
        self.reacquire_after = 30  # frames without an operator mask before searching again
        self.search_every = 15  # frames between automatic searches while no operator is known
        self.reacquired = 0
        self.found = False  # an operator was found at least once
        self.thread = threading.Thread(target=self._run, name="edgetam-masker", daemon=True)
        self.error = None

    def start(self):
        self.thread.start()

    def _auto_points(self, bgr_gpu: torch.Tensor):
        disp = self.depth(bgr_gpu)
        cand = depth_operator_candidate((1.0 / disp.clamp_min(1e-4)).cpu().numpy())
        if cand is None:
            return None
        return points_from_candidate(cand, (self.masker.W, self.masker.H))

    def _run(self):
        import cv2

        try:
            seeded = False
            next_search = 0  # frame counter at which the automatic search may run again
            n = 0
            while True:
                frame = self.inq.get()
                if frame is None:
                    break
                n += 1
                with torch.cuda.stream(self.masker.stream):
                    bgr = torch.from_numpy(frame.bgr).to(self.masker.device, non_blocking=True)
                    rgb = bgr.permute(2, 0, 1).flip(0)
                    valid = None
                    if not seeded:
                        pts = self._auto_points(bgr) if n >= next_search else None
                        if pts:
                            self.log(f"[edgetam] camera operator found in frame {frame.index}, prompting with "
                                     f"points {[(round(x), round(y)) for x, y in pts]}")
                            op = self.masker.prompt(rgb, points=pts)
                            seeded = self.found = True
                        else:
                            if n == 1:
                                self.log("[edgetam] no camera operator in the first frame; frames stay unmasked "
                                         f"and the search repeats every {self.search_every} frames")
                            if n >= next_search:
                                next_search = n + self.search_every
                            valid = np.full((self.masker.H, self.masker.W), 255, np.uint8)
                    elif self.masker.lost >= self.reacquire_after and n >= next_search:
                        next_search = n + self.search_every
                        pts = self._auto_points(bgr)
                        if pts:
                            self.log(f"[edgetam] operator lost for {self.masker.lost} frames, re-prompting "
                                     f"frame {frame.index}")
                            self.reacquired += 1
                            op = self.masker.prompt(rgb, points=pts)
                        else:
                            op = self.masker(rgb)
                    else:
                        op = self.masker(rgb)
                    if valid is None:
                        valid = self.masker.validity(op).cpu().numpy()
                if self.nadir_rows > 0:
                    valid[-self.nadir_rows:] = 0
                # combine with any mask from the decoder (pre-blackened regions)
                frame.mask = cv2.bitwise_and(frame.mask, valid) if frame.mask is not None else valid
                self.queue.put(frame)
        except Exception as e:  # surface instead of hanging the tracker
            import traceback

            traceback.print_exc()
            self.error = e
        finally:
            self.queue.put(None)
