"""Nạp ảnh thật từ thư mục images/ và sinh ảnh tổng hợp (để chạy được ngay không cần dữ liệu)."""
import os
import numpy as np


def load_images(folder, max_width=160):
    from PIL import Image
    out = {}
    if not os.path.isdir(folder):
        return out
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            im = Image.open(os.path.join(folder, fn)).convert("RGB")
            w, h = im.size
            if w > max_width:
                im = im.resize((max_width, max(1, round(h * max_width / w))))
            out[os.path.splitext(fn)[0]] = np.asarray(im, dtype=np.float64)
    return out


def _smooth_noise(H, W, rng, scale=8):
    small = rng.random((H // scale + 2, W // scale + 2))
    ys = np.linspace(0, small.shape[0] - 1.001, H)
    xs = np.linspace(0, small.shape[1] - 1.001, W)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    a = small[y0][:, x0]; b = small[y0][:, x0 + 1]
    c = small[y0 + 1][:, x0]; d = small[y0 + 1][:, x0 + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def synthetic_images(H=60, W=90, seed=0):
    """5 loại ảnh: smooth, noisy, objects, lines, texture (ảnh xám nhân ra 3 kênh)."""
    rng = np.random.default_rng(seed)
    imgs = {}
    imgs["smooth"] = 255 * _smooth_noise(H, W, rng, 12)
    imgs["noisy"] = 255 * rng.random((H, W))
    obj = 60 + 40 * _smooth_noise(H, W, rng, 15)
    yy, xx = np.mgrid[0:H, 0:W]
    obj[(yy - H * 0.5) ** 2 + (xx - W * 0.3) ** 2 < (H * 0.25) ** 2] = 230
    obj[int(H * 0.2):int(H * 0.8), int(W * 0.62):int(W * 0.78)] = 20
    imgs["objects"] = obj
    lines = 128 + 0 * xx
    lines[(xx // 9) % 2 == 0] = 40
    lines[(xx // 9) % 2 == 1] = 200
    lines = lines + 20 * np.sin(yy / 5.0)
    imgs["lines"] = lines
    tex = 128 + 60 * np.sin(xx / 3.0) * np.cos(yy / 4.0) + 25 * rng.standard_normal((H, W))
    imgs["texture"] = tex
    return {k: np.repeat(np.clip(v, 0, 255)[..., None], 3, axis=2) for k, v in imgs.items()}
