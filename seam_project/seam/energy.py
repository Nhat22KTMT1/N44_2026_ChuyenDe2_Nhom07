"""Bản đồ năng lượng cho seam carving.

- sobel_energy   : năng lượng "backward" (bản gốc Avidan & Shamir 2007), e = |Gx| + |Gy|
- forward_costs  : chi phí cho "forward energy" (Rubinstein, Shamir, Avidan 2008)
"""
import numpy as np


def to_gray(img):
    """Ảnh (H,W) hoặc (H,W,3) -> ảnh xám float64 (H,W)."""
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 2:
        return a
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def sobel_energy(img):
    """e(i,j) = |Gx| + |Gy| với toán tử Sobel (biên được nhân đôi ra ngoài)."""
    g = to_gray(img)
    p = np.pad(g, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.abs(gx) + np.abs(gy)


def forward_costs(gray):
    """Trả về (CU, CL, CR) cho forward energy.

    CU(i,j) = |I(i,j+1) - I(i,j-1)|                     (đi thẳng từ trên xuống)
    CL(i,j) = CU + |I(i-1,j) - I(i,j-1)|                (đi từ ô trên-trái)
    CR(i,j) = CU + |I(i-1,j) - I(i,j+1)|                (đi từ ô trên-phải)
    """
    g = np.asarray(gray, dtype=np.float64)
    left = np.roll(g, 1, axis=1)
    left[:, 0] = g[:, 0]
    right = np.roll(g, -1, axis=1)
    right[:, -1] = g[:, -1]
    up = np.roll(g, 1, axis=0)
    up[0] = g[0]
    cu = np.abs(right - left)
    cl = cu + np.abs(up - left)
    cr = cu + np.abs(up - right)
    return cu, cl, cr
