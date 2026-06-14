# -*- coding: utf-8 -*-
"""
config.py — Tune EVERYTHING here. You don't need to touch pipeline.py.
"""

# --- Input / output ---------------------------------------------------------
# Put your REAL photos in anchors/ and list them IN ORDER of the camera move:
# left -> three-quarter -> front.
# (Use real photos, NOT frames extracted from a generated video.)
IMAGES = [
    "anchors/a0.jpg",
    "anchors/a1.jpg",
    "anchors/a2.jpg",
]
OUT = "output/parallax_move.mp4"

# --- Video ------------------------------------------------------------------
FPS = 24
DURATION = 6.0                    # seconds
TARGET_W, TARGET_H = 1080, 1920   # vertical reel; switch to 1920x1080 for landscape

# --- Depth ------------------------------------------------------------------
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Large-hf"
# If your GPU runs out of VRAM, use the Base model:
# DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Base-hf"
DEPTH_SIGN = 1                    # +1 = higher values are closer; -1 to invert

# --- Parallax (in pixels) ---------------------------------------------------
PARALLAX_STRENGTH = 10            # higher = more 3D (and more halo risk)
PIVOT = "auto_center"             # "auto_center" or a float 0..1
# Region of the OBJECT TO LOCK (the static subject), normalized (x0,y0,x1,y1).
# The script averages the depth here and locks that plane = static subject.
PIVOT_CENTER_BOX = (0.30, 0.30, 0.70, 0.95)

# --- Handheld sway ----------------------------------------------------------
SWAY_AMP_X = 4.0                  # px
SWAY_AMP_Y = 3.0                  # px
SWAY_FREQ = 0.45                  # cycles per second
BREATH_SCALE = 0.004              # zoom breathing (0 = off)

# --- Finishing --------------------------------------------------------------
SAFE_ZOOM = 1.04                  # center crop to hide warp edges
REENCODE_H264 = True              # re-encode to clean H.264 at the end (needs ffmpeg)
