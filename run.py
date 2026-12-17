#!/usr/bin/env python
"""EdgeGSSLAM: Gaussian-splatting SLAM for equirectangular 360° footage.

Starts the GUI: pick a video file or an RTMP stream, then watch the map being built."""
import os
import sys


def _check_env():
    missing = []
    for mod in ("cv2", "torch", "gsplat", "PIL", "tkinter"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise SystemExit(
            f"{sys.executable} lacks {', '.join(missing)}. Activate the EdgeGSSLAM environment first:\n"
            "  conda activate EdgeGSSLAM   (or: source /opt/miniconda3/etc/profile.d/conda.sh && conda activate EdgeGSSLAM)")


def main():
    _check_env()
    from edgegsslam.gui import main as gui_main

    gui_main()
    # stella_vslam / CUDA worker threads may still be running when the window closes
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
