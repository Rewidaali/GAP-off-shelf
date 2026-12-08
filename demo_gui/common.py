"""Shared helpers for the demo renderers (both Python envs import this; numpy / cv2 / imageio only)."""
import os
import numpy as np, cv2, imageio


def _even(img):
    h, w = img.shape[:2]
    return img[:h - h % 2, :w - w % 2]


def save_mp4(frames, path, fps=15):
    """Browser-safe H.264 (yuv420p), holding the last frame ~1 s."""
    frames = [_even(np.ascontiguousarray(f[..., :3])) for f in frames]
    frames += [frames[-1]] * fps
    imageio.mimsave(path, frames, fps=fps, codec='libx264', pixelformat='yuv420p', quality=7, macro_block_size=1)


def save_jpg(img, path, q=88):
    cv2.imwrite(path, cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


def dashed_poly(img, pts, color, thickness=2, dash=12):
    """Closed dashed polygon; pts in pixel coordinates."""
    pts = [np.asarray(p, float) for p in pts] + [np.asarray(pts[0], float)]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.linalg.norm(b - a) // dash))
        for k in range(0, n, 2):
            p0 = a + (b - a) * k / n
            p1 = a + (b - a) * min(k + 1, n) / n
            cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), color, thickness, cv2.LINE_AA)
