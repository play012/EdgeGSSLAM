"""Tkinter GUI: a startup window to pick the input, then the live viewer window.

Viewer layout (same as the former Rerun blueprint):
    +----------------------------+-----------------+
    |                            | original frame  |
    |  Gaussian map (3D, orbit)  +-----------------+
    |                            | masked frame    |
    |                            +-----------------+
    |                            | splat @ pose    |
    +----------------------------+-----------------+
    [ Start splatting ]  status ...
"""
from __future__ import annotations

import os
import socket
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
from PIL import Image, ImageTk

from .frames import rtmp_listens

BG = "#1e1f22"
PANEL_BG = "#2b2d31"
FG = "#e6e6e6"
GREEN = "#90ee90"  # light green
GREEN_ACTIVE = "#a8f5a8"
RED = "#ff9999"  # light red
RED_ACTIVE = "#ffb3b3"
GREY = "#c8c8c8"

VIDEO_TYPES = [("Video files", "*.mp4 *.mov *.mkv *.avi *.insv *.MP4 *.MOV *.MKV *.AVI *.INSV"),
               ("All files", "*")]


# ---------------------------------------------------------------------- scaling
# X11 often reports 96 dpi even on high-resolution screens, so the UI is scaled by the screen
# size instead: 1.0 on a 1920x1080 screen, 2.0 on 3840x2160, never below 1.
UI_SCALE = 1.0
UI_FAMILY = "TkDefaultFont"
_FAMILIES = ("Noto Sans", "DejaVu Sans", "Cantarell", "Liberation Sans", "Helvetica")


def setup_scaling(root: tk.Tk) -> float:
    global UI_SCALE, UI_FAMILY
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    UI_SCALE = max(1.0, min(sw / 1920, sh / 1080, 4.0))
    root.tk.call("tk", "scaling", 96 / 72 * UI_SCALE)  # point sizes follow the scale
    available = set(tkfont.families(root))
    UI_FAMILY = next((f for f in _FAMILIES if f in available), UI_FAMILY)
    for name, size in (("TkDefaultFont", 10), ("TkTextFont", 10), ("TkMenuFont", 10), ("TkHeadingFont", 10),
                       ("TkCaptionFont", 11), ("TkSmallCaptionFont", 9), ("TkIconFont", 10),
                       ("TkTooltipFont", 9)):
        tkfont.nametofont(name).configure(family=UI_FAMILY, size=size)
    tkfont.nametofont("TkFixedFont").configure(size=10)
    return UI_SCALE


def F(size: int, bold: bool = False):
    """Font of `size` points (scaled through `tk scaling`)."""
    return (UI_FAMILY, size, "bold") if bold else (UI_FAMILY, size)


def P(px: float) -> int:
    """Distance in pixels, scaled."""
    return int(round(px * UI_SCALE))


def _lan_ip() -> str:
    """Address of this machine on the local network (nothing is sent: UDP connect only picks a route)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


# ====================================================================== startup window
class StartupWindow:
    def __init__(self, root: tk.Tk, on_start):
        self.root, self.on_start = root, on_start
        root.title("EdgeGSSLAM")
        root.configure(bg=BG)
        root.resizable(False, False)
        setup_scaling(root)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, fieldbackground=PANEL_BG)
        style.configure("TLabelframe", background=BG, foreground=FG)
        style.configure("TLabelframe.Label", background=BG, foreground=FG, font=F(10, bold=True))
        style.configure("TRadiobutton", background=BG, foreground=FG)
        style.configure("TCheckbutton", background=BG, foreground=FG)
        style.configure("TRadiobutton", indicatorsize=P(12))
        style.configure("TCheckbutton", indicatorsize=P(12))
        style.configure("TEntry", padding=P(3))
        style.configure("TButton", padding=(P(8), P(3)))
        style.map("TRadiobutton", background=[("active", BG)])
        style.map("TCheckbutton", background=[("active", BG)])
        style.configure("TEntry", fieldbackground=PANEL_BG, foreground=FG, insertcolor=FG)
        style.map("TEntry", fieldbackground=[("disabled", BG)], foreground=[("disabled", "#777")])
        style.configure("Hint.TLabel", foreground="#9a9a9a", background=BG)
        style.configure("TButton", background=PANEL_BG, foreground=FG)

        self.frame = ttk.Frame(root, padding=P(20))
        self.frame.pack(fill="both", expand=True)
        f = self.frame
        ttk.Label(f, text="EdgeGSSLAM", font=F(18, bold=True)).grid(row=0, column=0, sticky="w")
        ttk.Label(f, text="Gaussian-splatting SLAM for handheld equirectangular 360° video",
                  style="Hint.TLabel").grid(row=1, column=0, sticky="w", pady=(P(0), P(14)))

        box = ttk.LabelFrame(f, text="Input", padding=P(12))
        box.grid(row=2, column=0, sticky="ew")
        box.columnconfigure(1, weight=1)
        self.kind = tk.StringVar(value="file")
        ttk.Radiobutton(box, text="Video file", variable=self.kind, value="file",
                        command=self._update_state).grid(row=0, column=0, sticky="w")
        self.file_var = tk.StringVar()
        self.file_entry = ttk.Entry(box, textvariable=self.file_var, width=48)
        self.file_entry.grid(row=0, column=1, sticky="ew", padx=(P(8), P(4)))
        self.browse_btn = ttk.Button(box, text="Browse...", command=self._browse)
        self.browse_btn.grid(row=0, column=2)

        ttk.Radiobutton(box, text="RTMP stream", variable=self.kind, value="rtmp",
                        command=self._update_state).grid(row=1, column=0, sticky="w", pady=(P(10), P(0)))
        self.url_var = tk.StringVar(value="rtmp://0.0.0.0:1935/live/stream")
        self.url_entry = ttk.Entry(box, textvariable=self.url_var, width=48)
        self.url_entry.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(P(8), P(0)), pady=(P(10), P(0)))
        self.url_hint = ttk.Label(box, style="Hint.TLabel", justify="left")
        self.url_hint.grid(row=2, column=1, columnspan=2, sticky="w", padx=(P(8), P(0)), pady=(P(4), P(0)))
        self.url_var.trace_add("write", lambda *_: self._update_state())

        opts = ttk.LabelFrame(f, text="Options", padding=P(12))
        opts.grid(row=3, column=0, sticky="ew", pady=(P(12), P(0)))
        self.edgetam = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Cut out the camera operator with EdgeTAM",
                        variable=self.edgetam).grid(row=0, column=0, sticky="w")
        ttk.Label(opts, style="Hint.TLabel", justify="left",
                  text="Leave ticked for handheld footage. Untick only if the operator was already\n"
                       "blacked out by another tool: large black regions are then masked instead.").grid(row=1, column=0, sticky="w", pady=(P(4), P(0)))

        self.start_btn = tk.Button(f, text="Start", command=self._start, bg=GREEN, activebackground=GREEN_ACTIVE,
                                   fg="black", relief="flat", font=F(12, bold=True), padx=P(24), pady=P(6),
                                   cursor="hand2")
        self.start_btn.grid(row=4, column=0, sticky="e", pady=(P(16), P(0)))
        root.bind("<Return>", lambda _e: self._start())
        self._update_state()

    def _browse(self):
        start = os.path.dirname(self.file_var.get()) or os.path.expanduser("~")
        path = filedialog.askopenfilename(parent=self.root, title="Equirectangular 360° video",
                                          initialdir=start, filetypes=VIDEO_TYPES)
        if path:
            self.file_var.set(path)
            self.kind.set("file")
            self._update_state()

    def _update_state(self):
        is_file = self.kind.get() == "file"
        self.file_entry.state(["!disabled"] if is_file else ["disabled"])
        self.browse_btn.state(["!disabled"] if is_file else ["disabled"])
        self.url_entry.state(["disabled"] if is_file else ["!disabled"])
        url = self.url_var.get().strip()
        if rtmp_listens(url):
            path = url.split("://", 1)[-1].split("/", 1)[1] if "/" in url.split("://", 1)[-1] else ""
            port = url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)
            port = port[1] if len(port) == 2 else "1935"
            hint = (f"EdgeGSSLAM receives the stream itself. Set the camera to stream to\n"
                    f"rtmp://{_lan_ip()}:{port}/{path}")
        else:
            hint = "The stream is pulled from this RTMP server (start the camera stream first)."
        self.url_hint.configure(text=hint)

    def _start(self):
        edgetam = self.edgetam.get()
        if self.kind.get() == "file":
            path = os.path.expanduser(self.file_var.get().strip())
            if not path:
                messagebox.showwarning("EdgeGSSLAM", "Choose a video file first.", parent=self.root)
                return
            if not os.path.isfile(path):
                messagebox.showerror("EdgeGSSLAM", f"File not found:\n{path}", parent=self.root)
                return
            self.on_start(path, False, edgetam)
        else:
            url = self.url_var.get().strip()
            if not url.lower().startswith(("rtmp://", "rtmps://")):
                messagebox.showwarning("EdgeGSSLAM", "Enter an rtmp:// URL.", parent=self.root)
                return
            self.on_start(url, True, edgetam)


# ====================================================================== viewer window
class ImagePanel:
    """A titled panel that shows an RGB numpy image scaled to fit (aspect kept)."""

    def __init__(self, parent, title: str, hint: str = ""):
        self.frame = tk.Frame(parent, bg=PANEL_BG, highlightthickness=0)
        self.frame.pack_propagate(False)  # the shown image must not resize the panel
        head = tk.Frame(self.frame, bg=PANEL_BG)
        head.pack(fill="x")
        tk.Label(head, text=title, bg=PANEL_BG, fg=FG, anchor="w",
                 font=F(10, bold=True)).pack(side="left", padx=P(6), pady=(P(3), P(2)))
        if hint:
            tk.Label(head, text=hint, bg=PANEL_BG, fg="#8a8a8a", anchor="e",
                     font=F(8)).pack(side="right", padx=P(6))
        self.label = tk.Label(self.frame, bg="black", text="waiting...", fg="#666")
        self.label.pack(fill="both", expand=True)
        self._photo = None
        self._img = None
        self.version = -1
        self.label.bind("<Configure>", lambda _e: self._redraw())

    def size(self) -> tuple[int, int]:
        return max(self.label.winfo_width(), 1), max(self.label.winfo_height(), 1)

    def show(self, rgb: np.ndarray, version: int):
        self.version = version
        self._img = rgb
        self._redraw()

    def _redraw(self):
        if self._img is None:
            return
        w, h = self.size()
        if w < 4 or h < 4:
            return
        ih, iw = self._img.shape[:2]
        s = min(w / iw, h / ih)
        nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
        im = Image.fromarray(self._img)
        if (nw, nh) != (iw, ih):
            im = im.resize((nw, nh), Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(im)
        self.label.configure(image=self._photo, text="")


class ViewerWindow:
    POLL_MS = 40

    def __init__(self, root: tk.Tk, session, viz):
        self.root, self.session, self.viz = root, session, viz
        win = self.win = tk.Toplevel(root, bg=BG)
        name = "RTMP stream" if session.live else os.path.basename(session.source)
        win.title(f"EdgeGSSLAM - {name}")
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        win.geometry(f"{int(sw * 0.85)}x{int(sh * 0.85)}+{int(sw * 0.075)}+{int(sh * 0.05)}")
        win.minsize(P(900), P(560))
        win.protocol("WM_DELETE_WINDOW", self._on_close)

        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True, padx=P(8), pady=(P(8), P(4)))
        body.columnconfigure(0, weight=3, uniform="col")
        body.columnconfigure(1, weight=2, uniform="col")
        body.rowconfigure(0, weight=1)

        self.map_panel = ImagePanel(body, "Gaussian map",
                                    "drag: orbit · right-drag: pan · wheel: zoom · double-click: reset view")
        self.map_panel.frame.grid(row=0, column=0, sticky="nsew", padx=(P(0), P(6)))
        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        self.side = {}
        for r, (key, title) in enumerate((("input", "Original frame"),
                                          ("masked", "Mask (removed pixels in red)"),
                                          ("render", "Splat at the current pose"))):
            right.rowconfigure(r, weight=1, uniform="row")
            p = ImagePanel(right, title)
            p.frame.grid(row=r, column=0, sticky="nsew", pady=(P(0 if r == 0 else 6), P(0)))
            self.side[key] = p

        bar = tk.Frame(win, bg=BG)
        bar.pack(fill="x", padx=P(8), pady=(P(4), P(8)))
        self.button = tk.Button(bar, text="Loading models...", state="disabled", width=18, bg=GREY,
                                disabledforeground="#555", fg="black", relief="flat", cursor="hand2",
                                font=F(12, bold=True), pady=P(6), command=self._toggle)
        self.button.pack(side="left")
        info = tk.Frame(bar, bg=BG)
        info.pack(side="left", fill="x", expand=True, padx=P(12))
        self.status = tk.Label(info, text="", bg=BG, fg=FG, anchor="w", font=F(10, bold=True))
        self.status.pack(fill="x")
        self.detail = tk.Label(info, text="", bg=BG, fg="#9a9a9a", anchor="w", font=F(9))
        self.detail.pack(fill="x")

        lbl = self.map_panel.label
        lbl.bind("<ButtonPress-1>", self._press)
        lbl.bind("<B1-Motion>", lambda e: self._drag(e, self.viz.orbit_rotate))
        lbl.bind("<ButtonPress-3>", self._press)
        lbl.bind("<B3-Motion>", lambda e: self._drag(e, self.viz.orbit_pan))
        lbl.bind("<ButtonPress-2>", self._press)
        lbl.bind("<B2-Motion>", lambda e: self._drag(e, self.viz.orbit_pan))
        lbl.bind("<MouseWheel>", lambda e: self.viz.orbit_zoom(1 if e.delta > 0 else -1))
        lbl.bind("<Button-4>", lambda _e: self.viz.orbit_zoom(1))
        lbl.bind("<Button-5>", lambda _e: self.viz.orbit_zoom(-1))
        lbl.bind("<Double-Button-1>", lambda _e: self.viz.orbit_reset())
        self._last_xy = None
        self._error_shown = False

        session.load_async()
        self._poll()

    # ---------------------------------------------------------------- interaction
    def _press(self, e):
        self._last_xy = (e.x, e.y)

    def _drag(self, e, fn):
        if self._last_xy is not None:
            fn((e.x - self._last_xy[0]) / UI_SCALE, (e.y - self._last_xy[1]) / UI_SCALE)
        self._last_xy = (e.x, e.y)

    def _toggle(self):
        ph = self.session.phase
        if ph == "ready":
            self.session.start()
        elif ph in ("waiting", "running"):
            self.session.stop()
        self._update_button()

    def _on_close(self):
        ph = self.session.phase
        if ph in ("waiting", "running", "finishing", "saving"):
            if not messagebox.askyesno(
                    "Quit EdgeGSSLAM?",
                    "A run is still in progress. Quit anyway?\nThe map of this run will not be saved.",
                    parent=self.win):
                return
        self.session.close()
        self.root.destroy()

    # ---------------------------------------------------------------- polling
    def _update_button(self):
        ph = self.session.phase
        b = self.button
        if ph in ("idle", "loading"):
            b.configure(text="Loading models...", state="disabled", bg=GREY)
        elif ph == "ready":
            b.configure(text="Start splatting", state="normal", bg=GREEN, activebackground=GREEN_ACTIVE)
        elif ph in ("waiting", "running"):
            if self.session._stop.is_set():
                b.configure(text="Stopping...", state="disabled", bg=GREY)
            else:
                b.configure(text="Stop recording", state="normal", bg=RED, activebackground=RED_ACTIVE)
        elif ph in ("finishing", "saving"):
            b.configure(text="Finishing...", state="disabled", bg=GREY)
        elif ph == "done":
            b.configure(text="Finished", state="disabled", bg=GREY)
        else:
            b.configure(text="Error", state="disabled", bg=GREY)

    def _status_text(self) -> tuple[str, str]:
        s = self.session
        ph = s.phase
        p = s.progress
        if ph in ("idle", "loading"):
            return "Loading models...", s.last_msg
        if ph == "ready":
            src = "the RTMP stream" if s.live else os.path.basename(s.source)
            return f"Ready. Press 'Start splatting' to process {src}.", f"Results will be saved to {s.out}"
        if ph == "waiting":
            if s.live:
                return "Waiting for the camera stream...", s.last_msg
            return "Opening the video...", s.last_msg
        if ph == "running":
            if not p:
                return "Recording...", s.last_msg
            frames = f"{p['frames']}/{p['total']}" if p.get("total") else str(p["frames"])
            main = (f"Recording · frame {frames} · {p['fps']:.1f} fps · tracking: {p['state']} · "
                    f"{p['keyframes']} keyframes · {p['gaussians']:,} Gaussians")
            if s.live and p.get("dropped"):
                main += f" · {p['dropped']} frames dropped"
            if p.get("keyframes", 0) == 0 and p.get("elapsed", 0) > 8:
                return main, ("Tracking has not started yet: the camera has to move through the scene "
                              "(walk a few steps). A camera that stays in place cannot be tracked.")
            return main, s.last_msg
        if ph == "finishing":
            m = s.mapper
            done = m.stats.get("final_progress", 0) if m is not None else 0
            total = s.settings.final_iters
            return f"Refining the map... {done}/{total} iterations", s.last_msg
        if ph == "saving":
            return "Saving and evaluating...", s.last_msg
        if ph == "done":
            sm = s.summary or {}
            ev = sm.get("eval_novel", {})
            extra = f" · held-out PSNR {ev['psnr_mean']:.2f} dB" if ev.get("n") else ""
            if sm and not sm.get("gaussians"):
                return ("Finished, but no map was built: tracking never started",
                        "The camera has to move through the scene (walk a few steps); footage from a camera "
                        "that stays in place cannot be tracked.")
            if sm:
                return (f"Finished · {sm.get('gaussians', 0):,} Gaussians · {sm.get('keyframes', 0)} keyframes{extra}",
                        f"Saved to {s.out}  (gaussians.ply, trajectories, summary.json, previews/)")
            return "Finished", s.last_msg
        return "Error", s.error or ""

    def _poll(self):
        try:
            w, h = self.map_panel.size()
            if w > 4 and h > 4:
                self.viz.set_view_size(w, h)
            v, img = self.viz.get("map")
            if img is not None and v != self.map_panel.version:
                self.map_panel.show(img, v)
            for key, panel in self.side.items():
                v, img = self.viz.get(key)
                if img is not None and v != panel.version:
                    panel.show(img, v)
            self._update_button()
            main, detail = self._status_text()
            self.status.configure(text=main, fg="#ff8080" if self.session.phase == "error" else FG)
            self.detail.configure(text=detail)
            if self.session.phase == "error" and not self._error_shown:
                self._error_shown = True
                messagebox.showerror("EdgeGSSLAM", self.session.error or "unknown error", parent=self.win)
        finally:
            self.win.after(self.POLL_MS, self._poll)


# ====================================================================== app
def main():
    from .pipeline import Session
    from .viz import LiveView

    root = tk.Tk()
    state = {}

    def on_start(source: str, live: bool, edgetam: bool):
        viz = LiveView()
        session = Session(source, live, edgetam, viz=viz)
        for w in root.winfo_children():
            w.destroy()
        root.withdraw()
        state["viewer"] = ViewerWindow(root, session, viz)

    StartupWindow(root, on_start)
    root.mainloop()
    s = state.get("viewer")
    if s is not None:
        s.session.close()
