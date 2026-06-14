#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline.py — 2.5D parallax from N real photos (no generative video).
================================================================================
The subject (object on the pivot plane) is LOCKED: they are real pixels,
nothing is re-synthesized -> it cannot deform.

  1. Optical-flow morph (OpenCV DIS, CPU) between adjacent anchors:
     delivers the real perspective change and keeps the subject sharp.
  2. Depth parallax (Depth Anything V2, GPU) anchored to the pivot:
     foreground (near) and sky (far) move; the subject does not.
  3. Subtle handheld sway for a shot-by-hand feel.

Edit config.py, not this file. Run:  python pipeline.py
"""

import os
import math
import subprocess
import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn.functional as F
from transformers import pipeline as hf_pipeline

import config as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# UTILITIES
# ----------------------------------------------------------------------------
def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_resize(path):
    img = Image.open(path).convert("RGB").resize((C.TARGET_W, C.TARGET_H), Image.LANCZOS)
    return np.asarray(img)


def compute_depth(pipe, img_uint8):
    """Normalized disparity 0..1 (1 = closer, after DEPTH_SIGN)."""
    out = pipe(Image.fromarray(img_uint8))
    pd = out["predicted_depth"]
    if pd.dim() == 2:
        pd = pd[None, None]
    elif pd.dim() == 3:
        pd = pd[None]
    pd = F.interpolate(pd.float(), size=(C.TARGET_H, C.TARGET_W),
                       mode="bicubic", align_corners=False)[0, 0]
    d = pd.detach().cpu().numpy().astype(np.float32)
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)
    if C.DEPTH_SIGN < 0:
        d = 1.0 - d
    return d


def get_pivot(disp):
    if C.PIVOT != "auto_center":
        return float(C.PIVOT)
    x0, y0, x1, y1 = C.PIVOT_CENTER_BOX
    h, w = disp.shape
    crop = disp[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return float(np.median(crop))


_YX = None
def grids():
    global _YX
    if _YX is None:
        ys, xs = np.mgrid[0:C.TARGET_H, 0:C.TARGET_W].astype(np.float32)
        _YX = (xs, ys)
    return _YX


def parallax_warp(img, disp, pivot, off_x, off_y, strength):
    xs, ys = grids()
    delta = (disp - pivot) * strength
    map_x = xs - off_x * delta
    map_y = ys - off_y * delta
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def warp_by_flow(img, flow, scale):
    xs, ys = grids()
    map_x = xs - scale * flow[..., 0]
    map_y = ys - scale * flow[..., 1]
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def dis_flow(a_rgb, b_rgb):
    ga = cv2.cvtColor(a_rgb, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(ga, gb, None)


def center_zoom(img, z):
    if z <= 1.0:
        return img
    h, w = img.shape[:2]
    nw, nh = int(w / z), int(h / z)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    return cv2.resize(img[y0:y0 + nh, x0:x0 + nw], (w, h), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------------------
# PIPELINE
# ----------------------------------------------------------------------------
def main():
    assert len(C.IMAGES) >= 2, "You need at least 2 anchors in config.IMAGES"
    for p in C.IMAGES:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Not found: {p}  (put it in anchors/)")
    os.makedirs(os.path.dirname(C.OUT) or ".", exist_ok=True)

    print(f"[1/4] Loading {len(C.IMAGES)} anchors...")
    anchors = [load_resize(p) for p in C.IMAGES]

    print(f"[2/4] Depth ({C.DEPTH_MODEL}) on {DEVICE}...")
    pipe = hf_pipeline("depth-estimation", model=C.DEPTH_MODEL,
                       device=0 if DEVICE == "cuda" else -1)
    disps = [compute_depth(pipe, a) for a in anchors]
    pivots = [get_pivot(d) for d in disps]
    del pipe
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    print("[3/4] Optical flow between adjacent anchors...")
    n_seg = len(anchors) - 1
    flows_fwd, flows_bwd = [], []
    for i in range(n_seg):
        flows_fwd.append(dis_flow(anchors[i], anchors[i + 1]))
        flows_bwd.append(dis_flow(anchors[i + 1], anchors[i]))

    print("[4/4] Rendering frames...")
    total = int(round(C.FPS * C.DURATION))
    raw_out = C.OUT if not C.REENCODE_H264 else C.OUT.replace(".mp4", "_raw.mp4")
    writer = cv2.VideoWriter(raw_out, cv2.VideoWriter_fourcc(*"mp4v"),
                             C.FPS, (C.TARGET_W, C.TARGET_H))

    px = max(C.PARALLAX_STRENGTH, 1e-6)
    for f in range(total):
        s = f / (total - 1)
        seg_pos = s * n_seg
        i = min(int(seg_pos), n_seg - 1)
        w = smoothstep(seg_pos - i)

        a_warp = warp_by_flow(anchors[i], flows_fwd[i], w)
        b_warp = warp_by_flow(anchors[i + 1], flows_bwd[i], 1.0 - w)
        base = ((1.0 - w) * a_warp.astype(np.float32) +
                w * b_warp.astype(np.float32)).astype(np.uint8)

        da = warp_by_flow(disps[i][..., None], flows_fwd[i], w)[..., 0]
        db = warp_by_flow(disps[i + 1][..., None], flows_bwd[i], 1.0 - w)[..., 0]
        disp = (1.0 - w) * da + w * db
        pivot = (1.0 - w) * pivots[i] + w * pivots[i + 1]

        t = f / C.FPS
        off_x = math.sin(2 * math.pi * C.SWAY_FREQ * t)
        off_y = math.sin(2 * math.pi * C.SWAY_FREQ * t + math.pi / 3) * (C.SWAY_AMP_Y / max(C.SWAY_AMP_X, 1e-6))
        frame = parallax_warp(base, disp, pivot,
                              off_x * (C.SWAY_AMP_X / px),
                              off_y * (C.SWAY_AMP_X / px),
                              C.PARALLAX_STRENGTH)

        if C.BREATH_SCALE > 0:
            frame = center_zoom(frame, 1.0 + C.BREATH_SCALE * (0.5 + 0.5 * math.sin(2 * math.pi * 0.2 * t)))
        frame = center_zoom(frame, C.SAFE_ZOOM)

        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if f % 12 == 0:
            print(f"   frame {f+1}/{total}")

    writer.release()

    if C.REENCODE_H264:
        print("Re-encoding to clean H.264...")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", raw_out, "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "18", C.OUT],
                check=True, capture_output=True)
            os.remove(raw_out)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"  (ffmpeg unavailable, keeping raw: {raw_out})  {e}")

    print(f"\nDone -> {C.OUT}  ({total} frames @ {C.FPS}fps)")


if __name__ == "__main__":
    main()
