"""EdgeGSSLAM: stella_vslam tracking + DA360 depth + Gaussian splatting mapping.

Threads
  video-decoder : ffmpeg decode + scale (video file or RTMP stream), black-region mask   (CPU)
  edgetam       : optional camera-operator tracking with EdgeTAM                           (CUDA)
  tracking      : stella_vslam monocular equirect tracking (C++, GIL released; stella's own
                  mapping / loop-closure threads run inside the library)
  depth-worker  : new keyframes -> DA360 fp16 depth -> scale fit -> cubemap targets         (CUDA stream A)
  gs-mapper     : Gaussian seeding + optimisation, pose sync with stella                    (CUDA stream B)

A `Session` is driven by the GUI: load() the models, start() tracking, stop() it, and the
session then refines the map and writes the outputs.
"""
from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .depth import DA360Depth
from .frames import FRAME_SIZE, FrameArchive, FrameCache, MaskBuilder, VideoReader
from .mapper import DepthWorker, GaussianMapper, MapperConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "configs/equirect.yaml")
# model files, fetched by scripts/download_models.sh
VOCAB = os.path.join(ROOT, "checkpoints/orb_vocab.fbow")
DEPTH_CKPT = os.path.join(ROOT, "checkpoints/DA360_small.pth")
EDGETAM_MODEL = os.path.join(ROOT, "checkpoints/EdgeTAM-hf")
OUTPUT_ROOT = os.path.join(ROOT, "output")


@dataclass
class RunSettings:
    """Fixed run parameters. Video files get the quality settings (every frame is processed);
    live streams get the real-time tuning (fewer Gaussians per keyframe, higher learning rates,
    so the map converges in fewer steps while frames keep arriving). See README."""
    face_size: int = 320  # cubemap face resolution for splatting
    batch_kfs: int = 2
    final_iters: int = 3000  # global refinement after recording stops
    seed_stride: int = 1
    max_new_per_kf: int = 200_000
    lr_boost: float = 1.0
    max_gaussians: int = 2_500_000
    cache: int = 150  # raw frames kept for asynchronous keyframe lookup
    eval_every: int = 15  # held-out evaluation frame spacing
    n_previews: int = 8
    operator_dilate: int = 15  # EdgeTAM mask dilation [px]
    nadir_deg: float = 12.0  # EdgeTAM: also mask a strip around the nadir (selfie stick, hand, stitching seam)
    switch_interval: float = 0.0005  # Python GIL switch interval [s]
    log_level: str = "warn"  # stella_vslam spdlog level

    @classmethod
    def for_source(cls, live: bool) -> "RunSettings":
        if live:
            return cls(max_new_per_kf=80_000, lr_boost=2.0)
        return cls()


def default_output_dir(source: str, live: bool) -> str:
    stem = "rtmp" if live else os.path.splitext(os.path.basename(source))[0]
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "run"
    return os.path.join(OUTPUT_ROOT, f"{stem}_{time.strftime('%Y%m%d-%H%M%S')}")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Session:
    """One SLAM + splatting run. All methods except load()/run() return immediately."""

    PHASES = ("idle", "loading", "ready", "waiting", "running", "finishing", "saving", "done", "error")

    def __init__(self, source: str, live: bool, use_edgetam: bool, viz=None, out_dir: str | None = None,
                 log_fn=log):
        self.source, self.live, self.use_edgetam = source, live, use_edgetam
        self.viz = viz
        self.out = out_dir or default_output_dir(source, live)
        self.settings = RunSettings.for_source(live)
        self._log_fn = log_fn
        self.phase = "idle"
        self.error: str | None = None
        self.last_msg = ""
        self.progress: dict = {}
        self.summary: dict | None = None
        self.reader: VideoReader | None = None
        self.mapper: GaussianMapper | None = None
        self._stop = threading.Event()
        self._closed = threading.Event()  # GUI closed: end the interactive view loop

    def log(self, msg: str):
        self.last_msg = msg
        self._log_fn(msg)

    # ------------------------------------------------------------------ control (GUI thread)
    def load_async(self, done=None):
        def work():
            try:
                self.load()
            except Exception as e:
                self._fail(e)
            if done:
                done()
        threading.Thread(target=work, name="session-load", daemon=True).start()

    def start(self):
        self.phase = "waiting"
        threading.Thread(target=self._run_guarded, name="tracking", daemon=True).start()

    def stop(self):
        """Stop recording; the session then refines the map and saves the results."""
        self._stop.set()
        if self.reader is not None:
            self.reader.stop()

    def close(self):
        self.stop()
        self._closed.set()

    # ------------------------------------------------------------------ loading
    def load(self):
        st = self.settings
        self.phase = "loading"
        for path, what in ((CONFIG, "stella_vslam config"), (VOCAB, "ORB vocabulary"),
                           (DEPTH_CKPT, "DA360 checkpoint")) + (
                ((EDGETAM_MODEL, "EdgeTAM model"),) if self.use_edgetam else ()):
            if not os.path.exists(path):
                hint = " (run scripts/download_models.sh)" if path != CONFIG else ""
                raise FileNotFoundError(f"{what} not found: {path}{hint}")
        # several busy Python threads: hand the GIL over quickly so CUDA launches are not delayed
        sys.setswitchinterval(st.switch_interval)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.device = torch.device("cuda")

        try:
            from . import stella_py
        except ImportError as e:
            raise ImportError(f"the stella_vslam bridge is not built (run scripts/build.sh): {e}") from e

        self.log("loading stella_vslam")
        self.slam = stella_py.System(CONFIG, VOCAB, st.log_level)
        self.slam.startup()
        self.log("loading DA360 depth")
        self.depth = DA360Depth(DEPTH_CKPT, device=self.device)
        self.depth.warmup()
        self.log(f"DA360 loaded ({self.depth.w}x{self.depth.h}, fp16, SDPA)")
        self.masker = None
        if self.use_edgetam:
            from .operator_mask import OperatorMasker

            self.log("loading EdgeTAM")
            self.masker = OperatorMasker(EDGETAM_MODEL, device=self.device, work_size=FRAME_SIZE,
                                         dilate_px=st.operator_dilate, log=self.log)
        self.phase = "ready"
        self.log("ready")

    def _fail(self, e: Exception):
        traceback.print_exc()
        self.error = str(e) or repr(e)
        self.phase = "error"
        self.log(f"error: {self.error}")

    # ------------------------------------------------------------------ run (worker thread)
    def _run_guarded(self):
        try:
            self._run()
        except Exception as e:
            self._fail(e)
            return
        if self.viz is not None and self.mapper is not None and self.mapper.model is not None:
            try:
                self.viz.serve(self.mapper, self._closed)  # keep the 3D view interactive
            except Exception:
                traceback.print_exc()

    def _run(self):
        st = self.settings
        W, H = FRAME_SIZE
        device = self.device
        os.makedirs(self.out, exist_ok=True)
        slam, depth = self.slam, self.depth

        cfg = MapperConfig(face_size=st.face_size, batch_kfs=st.batch_kfs, final_iters=st.final_iters,
                           max_gaussians=st.max_gaussians, seed_stride=st.seed_stride,
                           max_new_per_kf=st.max_new_per_kf)
        cfg.lr_sh0 *= st.lr_boost
        cfg.lr_scales *= st.lr_boost
        cfg.lr_means *= st.lr_boost
        # EdgeTAM off: frames are used as they are; large pure-black regions (footage where the
        # operator was already blacked out by another tool) are treated as masked
        mask_builder = MaskBuilder(enabled=not self.use_edgetam)
        reader = VideoReader(self.source, self.live, mask_builder=mask_builder, log=self.log)
        self.reader = reader
        if self._stop.is_set():
            reader.stop()
        self.phase = "waiting"
        self.log("waiting for the camera to connect" if self.live else f"opening {os.path.basename(self.source)}")
        reader.start()
        reader.ready.wait()
        if reader.error:
            raise RuntimeError(reader.error)
        if reader.n_read == 0 and reader.queue.qsize() == 0 and reader.stopped:
            self.log("stopped before the first frame, nothing recorded")
            slam.shutdown()
            self.phase = "done"
            return
        fps = reader.fps

        cache = FrameCache(capacity=st.cache)
        archive = FrameArchive(fps, keep_every=st.eval_every)
        kf_queue: queue.Queue = queue.Queue()
        depth_worker = DepthWorker(slam, cache, depth, cfg, fps, kf_queue, (W, H), device, self.log,
                                   loader=archive.load)
        mapper = GaussianMapper(slam, cfg, kf_queue, device, self.log)
        mapper.viz = self.viz
        self.mapper = mapper

        src_queue = reader.queue
        op_stage = None
        if self.masker is not None:
            from .operator_mask import OperatorMaskStage

            op_stage = OperatorMaskStage(self.masker, reader.queue, depth=depth, nadir_deg=st.nadir_deg,
                                         log=self.log)
            self.log(f"EdgeTAM operator masking (automatic prompt, nadir strip {st.nadir_deg:g} deg)")
            src_queue = op_stage.queue
            op_stage.start()
        depth_worker.start()
        mapper.start()

        self.phase = "running"
        tracked = lost = 0
        track_ms = 0.0
        t_start = time.perf_counter()
        t_last_log = t_start
        poses = {}
        loop_running = False
        loop_events = []
        i = 0
        while True:
            frame = src_queue.get()
            if frame is None:
                break
            i += 1
            cache.put(frame)
            archive.put(frame)
            t0 = time.perf_counter()
            pose_wc = slam.track(frame.bgr, frame.timestamp, frame.mask)  # stella returns T_wc
            pose = None if pose_wc is None else np.linalg.inv(pose_wc)  # T_cw
            track_ms += (time.perf_counter() - t0) * 1e3
            if self.viz is not None:
                self.viz.log_frame(frame.index, frame.bgr, pose, frame.mask)
            lr = slam.loop_BA_is_running()
            if lr and not loop_running:
                loop_events.append(frame.index)
                self.log(f"[slam] loop closure: global BA started at frame {frame.index}")
            loop_running = lr
            if pose is None:
                lost += 1
            else:
                tracked += 1
                poses[frame.index] = pose
            now = time.perf_counter()
            if now - t_last_log > 0.5:
                el = now - t_start
                ms = mapper.stats
                self.progress = {
                    "frames": i, "total": len(reader) or None, "fps": i / el, "elapsed": el,
                    "state": slam.tracking_state(), "keyframes": depth_worker.n_done,
                    "gaussians": len(mapper.model) if mapper.model else 0, "gs_iters": ms.get("iters", 0),
                    "dropped": reader.n_dropped,
                }
                if now - t_last_log > 5.0 or i < 2:
                    p = self.progress
                    self._log_fn(f"frame {i}{'/' + str(p['total']) if p['total'] else ''}  {p['fps']:5.1f} fps  "
                                 f"state={p['state']}  kf(depth)={p['keyframes']}  gauss={p['gaussians']}  "
                                 f"gs_iters={p['gs_iters']}  l1={ms.get('last_l1', 0):.4f}")
                t_last_log = now
        reader.stop()
        t_track_end = time.perf_counter()
        track_wall = t_track_end - t_start
        self.phase = "finishing"
        self.log(f"recording finished: {i} frames in {track_wall:.1f}s ({i / max(track_wall, 1e-6):.1f} fps), "
                 f"tracked {tracked}, not tracked {lost}, dropped {reader.n_dropped}")
        if op_stage is not None and op_stage.error is not None:
            self.log(f"[edgetam] stopped early: {op_stage.error}")

        # let a running loop closure finish before the final pose sync
        t0 = time.perf_counter()
        while slam.loop_BA_is_running() and time.perf_counter() - t0 < 120:
            time.sleep(0.1)
        # flush the keyframe -> depth pipeline
        archive.flush()
        time.sleep(0.2)
        depth_worker.stop_evt.set()
        depth_worker.join()
        self.log(f"depth: {depth_worker.n_done} keyframes, {depth.total_ms / max(depth.calls, 1):.1f} ms/DA360 call, "
                 f"re-decoded {depth_worker.n_redecoded}, skipped {depth_worker.n_skipped}")

        t0 = time.perf_counter()
        self.log(f"refining the map ({cfg.final_iters} iterations)")
        mapper.stop_evt.set()
        mapper.final_done.wait()
        mapper.join()
        t_map_end = time.perf_counter()
        st_m = mapper.stats
        self.log(f"mapping: {st_m['iters']} iterations total, {st_m['step_ms'] / max(st_m['iters'], 1):.1f} ms/iter, "
                 f"{len(mapper.model) if mapper.model else 0} Gaussians, final refinement {t_map_end - t0:.1f}s")

        # ------------------------------------------------------------------ outputs
        self.phase = "saving"
        out = self.out
        self.log(f"saving results to {out}")
        slam.save_keyframe_trajectory(os.path.join(out, "keyframe_trajectory.txt"), "TUM")
        slam.save_frame_trajectory(os.path.join(out, "frame_trajectory.txt"), "TUM")
        # raw tracking poses (as estimated live, before later BA / loop corrections), TUM format
        with open(os.path.join(out, "raw_tracking_poses.txt"), "w") as f:
            for idx in sorted(poses):
                T_wc = np.linalg.inv(poses[idx])
                q = _rot_to_quat(T_wc[:3, :3])
                f.write(f"{idx / fps:.6f} {T_wc[0, 3]:.6f} {T_wc[1, 3]:.6f} {T_wc[2, 3]:.6f} "
                        f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
        summary = {
            "source": self.source, "live": self.live, "fps": fps,
            "mask_mode": "edgetam" if self.use_edgetam else "black",
            "loop_closures_at_frames": loop_events,
            "frames_in": i, "frames_tracked": tracked, "frames_lost": lost, "frames_dropped": reader.n_dropped,
            "tracking_wall_s": track_wall, "tracking_fps": i / max(track_wall, 1e-6),
            "stella_track_ms_per_frame": track_ms / max(tracked + lost, 1),
            "decode_ms_per_frame": reader.decode_ms / max(reader.n_read, 1),
            "keyframes": depth_worker.n_done,
            "da360_ms": depth.total_ms / max(depth.calls, 1),
            "total_wall_s": t_map_end - t_start,
            "final_iters_done": mapper.stats.get("final_iters", 0),
            "settings": asdict(st),
            "config": asdict(cfg),
        }
        if op_stage is not None:
            mk = op_stage.masker
            summary["edgetam_ms_per_frame"] = mk.total_ms / max(mk.frames, 1)
            summary["edgetam_reseeds"] = mk.reseeds
            summary["edgetam_reacquired"] = op_stage.reacquired
            summary["edgetam_operator_found"] = op_stage.found
            if op_stage.error is not None:
                summary["edgetam_error"] = repr(op_stage.error)
            self.log(f"edgetam: {mk.total_ms / max(mk.frames, 1):.1f} ms/frame, {mk.reseeds} seam re-seeds")
        if mapper.model is not None:
            mapper.model.save_ply(os.path.join(out, "gaussians.ply"))
            summary.update({"gaussians": len(mapper.model), "gs_iterations": mapper.stats["iters"],
                            "gs_ms_per_iter": mapper.stats["step_ms"] / max(mapper.stats["iters"], 1)})
            self.log("evaluating")
            summary["eval"] = evaluate(mapper, out, n_save=st.n_previews)
            self.log(f"eval (training keyframes): PSNR {summary['eval']['psnr_mean']:.2f} dB over "
                     f"{summary['eval']['n']} keyframes (masked)")
            summary["eval_novel"] = evaluate_novel(mapper, os.path.join(out, "frame_trajectory.txt"), archive.load,
                                                   fps, out, every=archive.keep_every)
            self.log(f"eval (held-out frames): PSNR {summary['eval_novel']['psnr_mean']:.2f} dB over "
                     f"{summary['eval_novel']['n']} non-keyframe frames (masked)")
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        slam.shutdown()
        self.summary = summary
        self.phase = "done"
        self.log(f"done. outputs in {out}")


@torch.no_grad()
def evaluate(mapper: GaussianMapper, out_dir: str, n_save: int = 8):
    """Masked PSNR of the splat rendering at every keyframe (equirect, 960x480)."""
    prev_dir = os.path.join(out_dir, "previews")
    if os.path.isdir(prev_dir):
        for f in os.listdir(prev_dir):
            if f.endswith(".jpg"):
                os.remove(os.path.join(prev_dir, f))
    os.makedirs(prev_dir, exist_ok=True)
    psnrs = []
    n = len(mapper.kfs)
    save_slots = set(np.linspace(0, n - 1, min(n_save, n)).round().astype(int).tolist()) if n else set()
    for slot, kf in enumerate(mapper.kfs):
        eq = mapper.render_equirect(slot)
        gt = kf.eq_rgb.float() / 255.0
        m = kf.eq_valid.float()
        mse = (((eq - gt) ** 2) * m).sum() / (m.sum() * 3).clamp_min(1)
        psnrs.append(float(-10 * torch.log10(mse)))
        if slot in save_slots:
            both = torch.cat([gt, eq], dim=1)  # GT on top, render below
            img = (both.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
            cv2.imwrite(os.path.join(prev_dir, f"kf{slot:04d}_frame{kf.frame_index:05d}.jpg"), img)
    return {"n": len(psnrs), "psnr_mean": float(np.mean(psnrs)) if psnrs else 0.0,
            "psnr_min": float(np.min(psnrs)) if psnrs else 0.0}


def _load_tum(path: str):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        v = line.split()
        if len(v) != 8:
            continue
        t, tx, ty, tz, qx, qy, qz, qw = map(float, v)
        x, y, z, w = qx, qy, qz, qw
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        T_wc = np.eye(4)
        T_wc[:3, :3] = R
        T_wc[:3, 3] = [tx, ty, tz]
        out.append((t, np.linalg.inv(T_wc)))
    return out


@torch.no_grad()
def evaluate_novel(mapper: GaussianMapper, traj_path: str, load_frame, fps: float, out_dir: str, every: int = 15):
    """Masked PSNR at frames that are NOT keyframes (novel views), using stella's refined
    frame trajectory. Exposure is borrowed from the nearest keyframe."""
    traj = _load_tum(traj_path)
    kf_frames = np.array([kf.frame_index for kf in mapper.kfs])
    if not traj or len(kf_frames) == 0:
        return {"n": 0, "psnr_mean": 0.0}
    psnrs = []
    dev = mapper.device
    prev_dir = os.path.join(out_dir, "previews")
    saved = 0
    for k, (t, T_cw) in enumerate(traj):
        idx = int(round(t * fps))
        if idx % every or np.min(np.abs(kf_frames - idx)) < 3:
            continue
        frame = load_frame(idx)
        if frame is None:
            continue
        slot = int(np.argmin(np.abs(kf_frames - idx)))
        eq = mapper.render_equirect(slot, T_cw=torch.from_numpy(T_cw).to(dev, torch.float32))
        bgr = torch.from_numpy(frame.bgr).to(dev)
        gt = F.interpolate(bgr.permute(2, 0, 1)[None].flip(1).float() / 255, size=eq.shape[1:],
                           mode="bilinear", antialias=True)[0]
        m = (F.interpolate(torch.from_numpy(frame.mask).to(dev)[None, None].float() / 255, size=eq.shape[1:],
                           mode="area")[0] > 0.99).float()
        mse = (((eq - gt) ** 2) * m).sum() / (m.sum() * 3).clamp_min(1)
        psnrs.append(float(-10 * torch.log10(mse)))
        if saved < 4 and len(psnrs) % 10 == 1:
            img = (torch.cat([gt, eq], 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
            cv2.imwrite(os.path.join(prev_dir, f"novel_frame{idx:05d}.jpg"), img)
            saved += 1
    return {"n": len(psnrs), "psnr_mean": float(np.mean(psnrs)) if psnrs else 0.0,
            "psnr_min": float(np.min(psnrs)) if psnrs else 0.0}


def _rot_to_quat(R: np.ndarray):
    """3x3 rotation -> (qx, qy, qz, qw)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w
