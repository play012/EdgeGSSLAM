"""Frame sources: an ffmpeg decoder thread for video files and RTMP live streams.

ffmpeg decodes (on the GPU when it can), scales to the 1920x960 tracking resolution and
pipes raw BGR frames. Reading the pipe and cv2.morphologyEx release the GIL, so decoding
runs in parallel with tracking (C++, GIL released) and the CUDA workers.
"""
from __future__ import annotations

import queue
import re
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import urlparse

import cv2
import numpy as np

FRAME_SIZE = (1920, 960)  # tracking resolution (W, H), must match configs/equirect.yaml


@dataclass
class Frame:
    index: int  # frame number in the source (live streams count dropped frames too)
    timestamp: float
    bgr: np.ndarray  # HxWx3 uint8
    mask: np.ndarray  # HxW uint8, 255 = usable, 0 = masked (operator / nadir)


class MaskBuilder:
    """Valid-pixel mask for footage where parts of the image were blacked out beforehand
    (e.g. the camera operator removed with a segmentation tool).

    Only large (near-)black regions count: small dark specks and dark objects of the
    scene are removed by a morphological opening and a minimum area. The remaining invalid
    region is dilated so ORB patches and splatting targets do not touch the compression halo.
    On ordinary footage nothing is masked.
    """

    def __init__(self, black_thr: int = 10, open_px: int = 7, dilate_px: int = 9, min_area: float = 0.01,
                 enabled: bool = True):
        self.thr = black_thr
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
        self.k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        self.min_area = min_area  # fraction of the image
        self.enabled = enabled

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return np.full(bgr.shape[:2], 255, np.uint8)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, invalid = cv2.threshold(gray, self.thr, 255, cv2.THRESH_BINARY_INV)
        invalid = cv2.morphologyEx(invalid, cv2.MORPH_OPEN, self.k_open)
        if invalid.any():
            n, lab, stats, _ = cv2.connectedComponentsWithStats(invalid, connectivity=8)
            small = stats[:, cv2.CC_STAT_AREA] < self.min_area * invalid.size
            small[0] = True  # background label
            invalid = np.where(small[lab], 0, 255).astype(np.uint8)
            invalid = cv2.dilate(invalid, self.k_dil)
        return cv2.bitwise_not(invalid)


def rtmp_listens(url: str) -> bool:
    """rtmp://0.0.0.0:... means: run our own RTMP server and let the camera push to it."""
    return urlparse(url).hostname in ("0.0.0.0", "::")


class VideoReader(threading.Thread):
    """Decodes a video file or an RTMP stream into a bounded queue.

    Video files: every frame is used; a full queue blocks the decoder (back-pressure).
    Live streams: frames that arrive while the queue is full are dropped, so the pipeline
    always works on recent frames, like a real-time system has to.
    """

    def __init__(self, source: str, live: bool, mask_builder: MaskBuilder | None = None,
                 size: tuple[int, int] = FRAME_SIZE, queue_size: int = 16, log=print):
        super().__init__(name="video-decoder", daemon=True)
        self.source, self.live = source, live
        self.W, self.H = size
        self.queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self.mask_builder = mask_builder or MaskBuilder()
        self.log = log
        self.fps = 30000 / 1001
        self.src_size: tuple[int, int] | None = None
        self.n_frames: int | None = None  # total frames of a video file (None for streams)
        self.decode_ms = 0.0
        self.n_read = 0
        self.n_dropped = 0
        self.error: str | None = None
        self.ready = threading.Event()  # set at the first frame, or when the source failed / was stopped
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._stderr: list[str] = []

    def __len__(self):
        return self.n_frames or 0

    def stop(self):
        self._stop.set()
        p = self._proc
        if p is not None and p.poll() is None:
            p.kill()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    # ------------------------------------------------------------------ ffmpeg
    def _cmd(self) -> list[str]:
        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info"]
        if self.live:
            cmd += ["-fflags", "nobuffer", "-flags", "low_delay"]
            if rtmp_listens(self.source):
                cmd += ["-listen", "1"]
            else:
                cmd += ["-rw_timeout", "15000000"]  # 15 s without data -> give up
        else:
            cmd += ["-hwaccel", "cuda"]  # falls back to CPU decoding when unavailable
        cmd += ["-i", self.source, "-an", "-sn", "-dn",
                "-vf", f"scale={self.W}:{self.H}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
        return cmd

    def _read_stderr(self):
        stream_re = re.compile(r"Stream #\d+:\d+.*Video:.*?(\d{3,5})x(\d{3,5})")
        fps_re = re.compile(r"(\d+(?:\.\d+)?) (?:fps|tbr)")
        for raw in self._proc.stderr:
            line = raw.decode(errors="replace").rstrip()
            self._stderr.append(line)
            del self._stderr[:-40]
            if self.src_size is None and "Video:" in line and "Input" not in line:
                m = stream_re.search(line)
                if m:
                    self.src_size = (int(m.group(1)), int(m.group(2)))
                    f = fps_re.search(line)
                    if f and float(f.group(1)) > 0:
                        self.fps = float(f.group(1))
                        if abs(self.fps - 29.97) < 0.01:
                            self.fps = 30000 / 1001

    def _probe_frames(self):
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                  "-show_entries", "stream=nb_frames", "-of", "csv=p=0", self.source],
                                 capture_output=True, text=True, timeout=30).stdout.strip().strip(",")
            self.n_frames = int(out) if out.isdigit() else None
        except Exception:
            self.n_frames = None

    # ------------------------------------------------------------------ thread
    def run(self):
        try:
            self._run()
        except Exception as e:
            self.error = str(e)
        finally:
            self.ready.set()
            self.queue.put(None)
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill()

    def _run(self):
        if not self.live:
            self._probe_frames()
        self._proc = subprocess.Popen(self._cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      bufsize=0)
        threading.Thread(target=self._read_stderr, name="ffmpeg-log", daemon=True).start()
        nbytes = self.W * self.H * 3
        idx = 0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            buf = bytearray(nbytes)
            view = memoryview(buf)
            got = 0
            while got < nbytes:
                n = self._proc.stdout.readinto(view[got:])
                if not n:
                    break
                got += n
            if got < nbytes:  # end of file / stream closed / ffmpeg killed
                break
            if idx == 0:
                t_wait = time.perf_counter()  # let the log thread parse size and frame rate first
                while self.src_size is None and time.perf_counter() - t_wait < 1.0:
                    time.sleep(0.01)
                aspect = self.src_size[0] / self.src_size[1] if self.src_size else 2.0
                if abs(aspect - 2.0) > 0.02:
                    self.error = (f"the video is {self.src_size[0]}x{self.src_size[1]}; an equirectangular "
                                  "360° video has a 2:1 aspect ratio (e.g. 3840x1920)")
                    break
                self.log(f"[input] {self.src_size[0] if self.src_size else '?'}x"
                         f"{self.src_size[1] if self.src_size else '?'} @ {self.fps:.2f} fps"
                         + (f", {self.n_frames} frames" if self.n_frames else ""))
                self.ready.set()
            bgr = np.frombuffer(buf, np.uint8).reshape(self.H, self.W, 3)
            if self.live and self.queue.full():
                self.n_dropped += 1  # behind the camera clock: skip this frame
                idx += 1
                continue
            mask = self.mask_builder(bgr)
            self.decode_ms += (time.perf_counter() - t0) * 1e3
            frame = Frame(idx, idx / self.fps, bgr, mask)
            idx += 1
            self.n_read += 1
            while not self._stop.is_set():
                try:
                    self.queue.put(frame, timeout=0.1)
                    break
                except queue.Full:
                    continue
        if idx == 0 and not self._stop.is_set() and self.error is None:
            self._proc.wait(timeout=5)
            msg = next((l for l in reversed(self._stderr) if l.strip()), "no frames decoded")
            self.error = f"could not read {self.source}: {msg}"


class FrameCache:
    """Thread-safe ring buffer of recent frames, so keyframes chosen asynchronously by
    stella_vslam's mapping thread can still be fetched by the depth worker."""

    def __init__(self, capacity: int = 150):
        self.capacity = capacity
        self._d: OrderedDict[int, Frame] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, frame: Frame):
        with self._lock:
            self._d[frame.index] = frame
            while len(self._d) > self.capacity:
                self._d.popitem(last=False)

    def get(self, index: int) -> Frame | None:
        with self._lock:
            return self._d.get(index)


class FrameArchive:
    """JPEG copies of processed frames (a stream cannot be re-read like a folder of JPEGs).

    Keeps the last `keep_recent` frames, for keyframes that already left the raw FrameCache,
    and every `keep_every`-th frame for the held-out evaluation. When more than `max_kept`
    evaluation frames pile up (long live streams), the spacing doubles.
    """

    def __init__(self, fps: float, keep_recent: int = 600, keep_every: int = 15, max_kept: int = 400):
        self.fps = fps
        self.keep_recent, self.keep_every, self.max_kept = keep_recent, keep_every, max_kept
        self._recent: OrderedDict[int, tuple[bytes, bytes]] = OrderedDict()
        self._kept: dict[int, tuple[bytes, bytes]] = {}
        self._lock = threading.Lock()
        self._q: queue.Queue = queue.Queue(maxsize=64)
        threading.Thread(target=self._run, name="frame-archive", daemon=True).start()

    def put(self, frame: Frame):
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            pass  # never stall tracking for the archive

    def flush(self, timeout: float = 5.0):
        t0 = time.perf_counter()
        while self._q.unfinished_tasks and time.perf_counter() - t0 < timeout:
            time.sleep(0.01)

    def _run(self):
        while True:
            f = self._q.get()
            try:
                _, jpg = cv2.imencode(".jpg", f.bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                _, png = cv2.imencode(".png", f.mask)
                item = (jpg.tobytes(), png.tobytes())
                with self._lock:
                    self._recent[f.index] = item
                    while len(self._recent) > self.keep_recent:
                        self._recent.popitem(last=False)
                    if f.index % self.keep_every == 0:
                        self._kept[f.index] = item
                        if len(self._kept) > self.max_kept:
                            self.keep_every *= 2
                            self._kept = {k: v for k, v in self._kept.items() if k % self.keep_every == 0}
            finally:
                self._q.task_done()

    def load(self, index: int) -> Frame | None:
        with self._lock:
            item = self._recent.get(index) or self._kept.get(index)
        if item is None:
            return None
        bgr = cv2.imdecode(np.frombuffer(item[0], np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.frombuffer(item[1], np.uint8), cv2.IMREAD_GRAYSCALE)
        return Frame(index, index / self.fps, bgr, mask)
