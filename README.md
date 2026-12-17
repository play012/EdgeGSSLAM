# Handheld EdgeGSSLAM

Gaussian Splatting SLAM for **handheld** equirectangular 360° video: you walk through a space
holding a 360 camera on a stick or in your hand, and EdgeGSSLAM tracks the camera and builds a
3D Gaussian splat of the scene while the video plays or the stream comes in. It uses
**stella_vslam** for tracking, **DA360-Small** for keyframe depth and **EdgeTAM** to cut the
person holding the camera out of every frame.

> [!IMPORTANT]
> **Handheld footage only.** EdgeGSSLAM is designed for and tested on 360 video recorded while
> walking with the camera held on a stick or in the hand, with the camera's horizon levelling on.
> Other footage is not supported:
>
> * **Static cameras** (tripod, desk): monocular SLAM needs the camera to move through the scene
>   and never starts tracking; no map is built.
> * **Vehicle, drone, helmet or body mounts**: the camera-operator detection assumes a person
>   below the camera holding it. Such footage may still track, but results are not tested and
>   rig parts may end up in the map.
> * **Unlevelled footage** (horizon levelling off, camera held at an angle): operator detection
>   and the 3D view assume the horizon is horizontal in the panorama.
> * **Non-equirectangular formats** (dual-fisheye `.insv` originals, cubemaps, stereo top-bottom)
>   are rejected; export a stitched 2:1 equirectangular video first.
>
> Results depend on the footage. The map is a reconstruction from a single moving camera, so its
> scale is arbitrary (SLAM units, not metres), and fast motion, motion blur, large textureless
> areas or moving people can make tracking fail.

## Recording tips

* Hold the camera above your head on a stick and walk slowly and steadily; avoid fast turns.
* Start by walking a few steps: tracking only begins once the camera has moved.
* Keep the horizon levelling (stabilisation) of the camera on.
* Good light helps: dark scenes give few features to track and noisy depth.
* Revisiting places (walking a loop) lets the SLAM close the loop and correct drift.

## Installation

Requirements: Linux, an NVIDIA GPU with a recent driver, the CUDA toolkit 13.x (`nvcc`, used
by gsplat to compile its kernels on the first run), conda, git and curl.

```bash
git clone https://github.com/play012/EdgeGSSLAM.git && cd EdgeGSSLAM
conda env create -f environment.yml
conda activate EdgeGSSLAM
scripts/build.sh            # builds g2o, FBoW, stella_vslam (pinned) and the Python bridge, ~10 min
scripts/download_models.sh  # ORB vocabulary, DA360-Small and EdgeTAM weights into checkpoints/, ~190 MB
```

`scripts/build.sh` puts the third-party sources and libraries in `third_party/`. To reuse a
stella_vslam you already built, pass its install prefix: `STELLA_INSTALL=/path/to/install scripts/build.sh`.

## Usage

```bash
conda activate EdgeGSSLAM
python run.py
```

The first run takes a few extra minutes while gsplat compiles its CUDA kernels.
The GUI scales its text and spacing to the screen size (1× on a 1920×1080 screen, 2× on 4K).

`run.py` opens the start window:

1. **Input**: pick a *video file* (stitched equirectangular 2:1 export, any resolution) or an
   *RTMP stream* from the camera's live-stream mode.
   * `rtmp://0.0.0.0:1935/live/stream` (default): EdgeGSSLAM runs the RTMP server itself.
     Point the camera's live stream at the address shown under the field
     (`rtmp://<this computer's IP>:1935/live/stream`).
   * any other `rtmp://host/...` URL: the stream is pulled from that server (e.g. MediaMTX, nginx-rtmp).
2. **Cut out the camera operator with EdgeTAM**: leave it ticked for normal handheld footage.
   Untick it only if the operator was already blacked out by another tool; large black regions
   are then masked instead.
3. **Start** opens the viewer and loads the models.

The viewer shows the Gaussian map being built on the left (drag: orbit, right-drag: pan,
wheel: zoom, double-click: reset). Looking from above, the upper part of the room is cut away
so the ceiling does not hide the floor plan. The orange line is the camera path, cyan dots are
keyframes and the red ring is the current camera. On the right, top to bottom: the original frame,
the mask (removed pixels tinted red: operator, nadir strip or black regions) and the splat rendered
at the current pose.

The green **Start splatting** button starts the run and turns light red (**Stop recording**).
Clicking it stops the recording; a video file also stops by itself at its end, and a stream
when the camera stops sending. The map then gets a global refinement (3000 iterations,
about 70 s), and the results are saved to `output/<video name>_<date-time>/` (or `output/rtmp_<date-time>/`).
The 3D view stays interactive after the run.

Settings: video files are processed with the quality settings (dense seeding). Live streams use
the real-time tuning: at most 80k new Gaussians per keyframe and doubled colour, scale and position
learning rates, so the map converges in fewer steps while frames keep arriving.

Outputs: `gaussians.ply` (standard 3DGS format), `frame_trajectory.txt` / `keyframe_trajectory.txt` (TUM),
`summary.json` (timings and PSNR), and `previews/` (top: ground truth, bottom: render).

## Pipeline

* **Input**: an equirectangular (2:1) video file or RTMP live stream, any resolution. ffmpeg decodes it
  (on the GPU for files) and scales it to 1920×960. Video files use every frame; live streams drop
  frames when the pipeline falls behind.
* **Operator masking**: **EdgeTAM** (fp16, SDPA, streaming video tracking via `transformers`) finds the
  person holding the camera and tracks them frame by frame, in its own thread on a high-priority CUDA
  stream. The mask feeds the ORB extractor, the depth scale fit and the splatting loss, so the operator
  never ends up in the map. See *Operator removal* below.
* **Tracking**: monocular equirectangular stella_vslam via a small pybind11 bridge
  (`bridge/stella_py.cc`). Frames are handed over zero-copy, and stella runs without the GIL.
* **Depth**: DA360 predicts scale-invariant disparity. Each keyframe gets one scale
  (robust median over its landmarks), which turns the disparity into a range map in SLAM units.
  The whole network runs as one CUDA graph: about 8 ms per 1036×518 panorama.
* **Splatting**: gsplat has no equirect camera, so every keyframe becomes a 90° cubemap
  (6 pinhole views, rendered in one batched call). Each keyframe also gets a learned exposure
  (gain and bias), because 360 cameras adjust their exposure automatically.
* **Pose consistency**: every Gaussian is anchored to the keyframe that seeded it. When stella's
  local BA or loop closure moves that keyframe, its Gaussians move with it.

## Operator removal

The operator is found automatically; no clicking or prompting is needed.

* **Prompt**: from DA360 depth. The operator is the nearest thing 15–55° below the horizon.
  The region grown from that seed must span from the stick (< −60°) up to the shoulders and be
  narrow (at most 90° of longitude 25–45° below the horizon), which rules out chairs, desks and
  tables next to or under the camera. Three spread-out points inside it prompt EdgeTAM: one point
  gives only the shirt, three give the whole person.
* **Not found**: if the operator is not visible yet, frames pass through unmasked (apart from the
  nadir strip) and the search repeats every 15 frames.
* **Seam**: frames are rolled so the operator sits at the image centre. When they drift more than
  30 % of the width away, the tracker is re-seeded with its last mask at a new roll.
* **Re-acquisition**: after 30 frames without a mask, the automatic search runs again (every 15 frames
  until it finds the operator).
* **Nadir strip** (12°): everything more than 78° below the horizon is masked too: the stick,
  the hand holding it, and the stitching seam at the bottom of the panorama. Without it, the
  stick leaves artifacts in the map.
* **Memory**: per-frame tracker state older than 24 frames is dropped, so long videos stay at ~300 MB of GPU memory.
* **Weights**: `checkpoints/EdgeTAM-hf`, the transformers conversion
  [yonigozlan/EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf). Every tensor was verified to be
  identical to the official [facebook/EdgeTAM](https://github.com/facebookresearch/EdgeTAM) checkpoint,
  apart from the fused `to_kv` and point-embedding tensors, which are split/stacked but identical in value.

## Performance notes

Measured on an RTX PRO 4000 Blackwell laptop GPU with a Core Ultra 9 285HX:

* Tracking runs at about 30 fps with EdgeTAM and the live view on. EdgeTAM costs ~20 ms per frame,
  DA360 ~8 ms per keyframe.
* One optimisation step (2 keyframes = 12 cube faces at 320², ~400k Gaussians) takes about 24 ms:
  5.5 ms render, ~9 ms rasterizer backward + Adam, ~5–7 ms SSIM.
* Under a fixed time budget, what decides quality is how many optimisation steps fit, not how
  densely Gaussians are seeded. This is why live streams seed fewer Gaussians and use higher
  learning rates. Every frame is kept, because skipping frames makes tracking less robust to
  fast motion.

PSNR (in `summary.json` and the viewer) is computed only over unmasked pixels, on 960×480 equirect
renders. Held-out frames are non-keyframes, rendered at stella's refined frame poses with the
nearest keyframe's exposure.

## Project layout

```
run.py                  starts the GUI
edgegsslam/             Python package
  gui.py                start window and viewer (Tkinter)
  pipeline.py           run session: threads, outputs, evaluation
  frames.py             ffmpeg video / RTMP reader, black-region mask, frame caches
  operator_mask.py      EdgeTAM operator detection and tracking
  depth.py              DA360 depth (CUDA graph)
  mapper.py             keyframe depth worker and Gaussian mapper
  gaussians.py          Gaussian model, rendering, .ply export
  sphere.py             equirect <-> cubemap
  viz.py                live views and 3D orbit camera
  da360/                vendored DA360 network code (MIT)
bridge/stella_py.cc     pybind11 bridge to stella_vslam
configs/equirect.yaml   stella_vslam configuration
scripts/                build and model download
```

## Third-party code and models

* [stella_vslam](https://github.com/stella-cv/stella_vslam) (BSD-2-Clause), with
  [g2o](https://github.com/RainerKuemmerle/g2o) and [FBoW](https://github.com/stella-cv/FBoW);
  built from source by `scripts/build.sh`, not included. ORB vocabulary from
  [FBoW_orb_vocab](https://github.com/stella-cv/FBoW_orb_vocab).
* [DA360](https://github.com/antigravity-tech/DA360) (MIT, see `edgegsslam/da360/LICENSE`): network
  code vendored in `edgegsslam/da360/`, based on
  [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). Weights from
  [hljiang/DA360](https://huggingface.co/hljiang/DA360).
* [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) (Apache-2.0), run through Hugging Face
  `transformers`.
* [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0) for rasterization.

## License

EdgeGSSLAM is released under the [MIT License](LICENSE). The third-party code and models listed
above keep their own licenses.
