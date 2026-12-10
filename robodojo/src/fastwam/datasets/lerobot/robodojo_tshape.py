"""RoboDojo T-shape camera layout shared by training and online evaluation.

Layout:
  head 640x480 on the left, left wrist (top) and right wrist (bottom) each
  center-cropped to 4:3 and resized to 240x240 in a right-hand column, giving
  a 480x880 canvas that is resized (no aspect preservation) to 256x416.
256x416 keeps H and W divisible by 32 (VAE /16 then DiT patch 2).

The same function must be used offline and online so the model sees
identical pixels; it operates on float tensors in [0, 1].
"""
from __future__ import annotations

import torch
import torchvision.transforms.functional as TF

TSHAPE_HW = (256, 416)
_CANVAS_HEAD_HW = (480, 640)
_CANVAS_WRIST_HW = (240, 240)


def _resize(x, hw):
    if tuple(x.shape[-2:]) == tuple(hw):
        return x
    return TF.resize(x, size=list(hw), interpolation=TF.InterpolationMode.BILINEAR, antialias=True)


def _center_crop_4_3(x):
    h, w = x.shape[-2:]
    crop_w, crop_h = min(w, h * 4 // 3), min(h, w * 3 // 4)
    top, left = (h - crop_h) // 2, (w - crop_w) // 2
    return x[..., top:top + crop_h, left:left + crop_w]


def compose_tshape(head, left_wrist, right_wrist, output_hw=TSHAPE_HW):
    """head/left/right: float tensors [..., 3, H, W] in [0,1] -> [..., 3, 256, 416]."""
    for name, x in (("head", head), ("left_wrist", left_wrist), ("right_wrist", right_wrist)):
        if not torch.is_floating_point(x) or x.shape[-3] != 3:
            raise ValueError(f"{name}: expected float [...,3,H,W], got {x.dtype} {tuple(x.shape)}")
    head = _resize(head, _CANVAS_HEAD_HW)
    left = _resize(_center_crop_4_3(left_wrist), _CANVAS_WRIST_HW)
    right = _resize(_center_crop_4_3(right_wrist), _CANVAS_WRIST_HW)
    canvas = torch.cat([head, torch.cat([left, right], dim=-2)], dim=-1)  # [..., 3, 480, 880]
    return _resize(canvas, output_hw)
