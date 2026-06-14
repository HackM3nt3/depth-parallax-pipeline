# Depth Parallax Pipeline

> Generate a "camera moving around a static object" video from **N real photos** (anchors), **without any generative video model**. The object you place on the pivot plane is **locked** — they're real pixels, nothing is re-synthesized, so it can't deform.

![Stack](https://img.shields.io/badge/stack-Python%20%C2%B7%20OpenCV%20%C2%B7%20Depth%20Anything%20V2-4f46e5)
![License](https://img.shields.io/badge/license-MIT-blue)

Designed to run on a single 8 GB GPU (e.g. RTX 4060). The only VRAM load is depth estimation, which is freed before rendering.

## How it works

1. **Optical-flow morph** (OpenCV DIS, on CPU) between adjacent anchors: gives the real perspective change of the arc and keeps the subject sharp through the transition (no ghosting).
2. **Depth-map parallax** (Depth Anything V2, on GPU) anchored to a pivot plane: foreground (near) and sky (far) move with parallax; the subject, on the pivot, has zero net displacement.
3. **Subtle handheld sway** for a shot-by-hand feel.

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      (Linux/Mac: source .venv/bin/activate)

# PyTorch with CUDA (match your GPU):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
# Optional: ffmpeg for the final clean H.264 re-encode
```

## Usage

1. Put your **real photos** in `anchors/`, named in camera-move order: `a0.jpg` (left), `a1.jpg` (three-quarter), `a2.jpg` (front). Use REAL photos, not frames from a generated video.
2. Edit `config.py` (see below).
3. Run: `python pipeline.py`
4. Output: `output/parallax_move.mp4`.

## Key settings (`config.py`)

| Parameter | Purpose | If something looks off |
|---|---|---|
| `IMAGES` | Your anchors in camera order | — |
| `PIVOT_CENTER_BOX` | Region of the subject to lock | If the subject drifts, tighten the box around it |
| `DEPTH_SIGN` | Depth direction | If the foreground moves the wrong way, set `-1` |
| `PARALLAX_STRENGTH` | Amount of 3D | Edge halos → lower it (6). Too flat → raise it (12–16) |
| `DEPTH_MODEL` | Depth model | Out of VRAM → use the `-Base-hf` version |
| `DURATION`, `FPS` | Clip length | — |
| `TARGET_W/H` | Resolution | 1080×1920 vertical, or swap for landscape |

## Notes

- Supports **2 or more anchors**. If the morph between two photos ghosts, the angle change between them is too large — move them closer or add another anchor.
- Every frame uses real pixels from your photos; the subject is never re-synthesized, so it can't deform.
- This replaces a generative video model only for "static object + moving camera" shots. For real motion (water, people, an installation) you still need a generative model.

## License

MIT © Leonardo Ramirez Toro
