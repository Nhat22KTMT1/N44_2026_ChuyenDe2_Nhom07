"""Xóa seam khỏi ảnh và các chiến lược chọn k seam.

Hai khái niệm "greedy" cần phân biệt (xem báo cáo, mục 'ba điểm tinh tế'):
  greedy_disjoint : lặp DP trên ảnh GỐC, pixel đã chọn bị cấm (+inf).
                    Cùng tập nghiệm khả thi với min-cost flow => gap >= 0 chắc chắn.
                    Có thể "bị kẹt" (trả về tổng = inf) khi các seam đầu chặn hết đường.
  greedy_compact  : seam carving chuẩn, xóa seam rồi dồn cột lại, tìm tiếp trên ảnh đã dồn.
                    Tập nghiệm khả thi RỘNG hơn (seam sau có thể nhảy qua cột đã xóa),
                    nên có thể thấp hơn cả tối ưu của flow.
"""
import numpy as np
from .energy import sobel_energy, to_gray
from .seam_dp import find_seam, find_seam_forward
from .seam_flow import min_cost_k_seams


def remove_seam(img, seam):
    H, W = img.shape[:2]
    keep = np.ones((H, W), dtype=bool)
    keep[np.arange(H), seam] = False
    return img[keep].reshape((H, W - 1) + img.shape[2:])


def remove_mask(img, mask):
    """Xóa các pixel True trong mask (mỗi hàng đúng k pixel)."""
    H, W = img.shape[:2]
    k = int(mask[0].sum())
    return img[~mask].reshape((H, W - k) + img.shape[2:])


# ---------- làm việc trên ma trận năng lượng cố định (so sánh thuần thuật toán) ----------
def greedy_disjoint(e, k):
    e = np.asarray(e, dtype=np.float64)
    H, W = e.shape
    cur = e.copy()
    removed = np.zeros((H, W), dtype=bool)
    r = np.arange(H)
    total = 0.0
    for _ in range(k):
        seam, c = find_seam(cur)
        if not np.isfinite(c):
            # greedy tự chặn đường của chính mình: không còn seam hợp lệ dù tồn tại k seam rời nhau
            return removed, float("inf")
        total += float(e[r, seam].sum())
        removed[r, seam] = True
        cur[r, seam] = np.inf
    return removed, total


def greedy_compact(e, k):
    """Seam carving chuẩn trên năng lượng CỐ ĐỊNH; trả về (mask trong toạ độ gốc, tổng năng lượng)."""
    e = np.asarray(e, dtype=np.float64)
    H, W = e.shape
    cur = e.copy()
    cols = np.tile(np.arange(W), (H, 1))
    removed = np.zeros((H, W), dtype=bool)
    r = np.arange(H)
    total = 0.0
    for _ in range(k):
        seam, c = find_seam(cur)
        total += c
        removed[r, cols[r, seam]] = True
        keep = np.ones(cur.shape, dtype=bool)
        keep[r, seam] = False
        cur = cur[keep].reshape(H, -1)
        cols = cols[keep].reshape(H, -1)
    return removed, total


# ---------- làm việc trên ảnh thật ----------
def carve_image(img, k, method="backward"):
    """method: 'backward' (tính lại năng lượng mỗi lần), 'forward', 'fixed'
    (năng lượng tính 1 lần), 'flow' (k seam tối ưu bằng min-cost flow, năng lượng cố định)."""
    img = np.asarray(img)
    if method == "fixed":
        mask, _ = greedy_compact(sobel_energy(img), k)
        return remove_mask(img, mask)
    if method == "flow":
        mask, _ = min_cost_k_seams(sobel_energy(img), k)
        return remove_mask(img, mask)
    out = img.copy()
    for _ in range(k):
        if method == "forward":
            seam, _ = find_seam_forward(to_gray(out))
        elif method == "backward":
            seam, _ = find_seam(sobel_energy(out))
        else:
            raise ValueError(method)
        out = remove_seam(out, seam)
    return out
