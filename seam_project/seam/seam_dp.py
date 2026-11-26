"""Quy hoạch động tìm 1 seam dọc, O(W*H).

M(i,j) = e(i,j) + min(M(i-1,j-1), M(i-1,j), M(i-1,j+1))
Có 2 bản: vector hoá bằng NumPy (nhanh) và vòng lặp Python thuần
(để so sánh công bằng với Dijkstra cũng viết bằng Python thuần).
"""
import numpy as np
from .energy import forward_costs


def find_seam(energy):
    """DP (NumPy). Trả về (seam, cost); seam[i] là cột được chọn ở hàng i.
    Ô có năng lượng +inf bị coi là bị cấm. Nếu không có seam hợp lệ: cost = inf."""
    e = np.asarray(energy, dtype=np.float64)
    H, W = e.shape
    M = e.copy()
    back = np.zeros((H, W), dtype=np.int8)
    cols = np.arange(W)
    for i in range(1, H):
        prev = M[i - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        right = np.concatenate((prev[1:], [np.inf]))
        stack = np.vstack((left, prev, right))
        idx = np.argmin(stack, axis=0)          # 0:trái 1:giữa 2:phải
        M[i] += stack[idx, cols]
        back[i] = idx - 1
    j = int(np.argmin(M[-1]))
    cost = float(M[-1, j])
    seam = np.empty(H, dtype=np.int64)
    seam[-1] = j
    for i in range(H - 1, 0, -1):
        j += int(back[i, j])
        seam[i - 1] = j
    return seam, cost


def find_seam_python(energy):
    """Cùng thuật toán nhưng vòng lặp Python thuần, O(WH) từng phép tính."""
    e = np.asarray(energy, dtype=np.float64).tolist()
    H, W = len(e), len(e[0])
    INF = float("inf")
    M = [row[:] for row in e]
    back = [[0] * W for _ in range(H)]
    for i in range(1, H):
        Mp, Mi = M[i - 1], M[i]
        for j in range(W):
            best, b = Mp[j], 0
            if j > 0 and Mp[j - 1] < best:
                best, b = Mp[j - 1], -1
            if j < W - 1 and Mp[j + 1] < best:
                best, b = Mp[j + 1], 1
            Mi[j] += best
            back[i][j] = b
    j = min(range(W), key=lambda x: M[H - 1][x])
    cost = M[H - 1][j]
    seam = [0] * H
    seam[-1] = j
    for i in range(H - 1, 0, -1):
        j += back[i][j]
        seam[i - 1] = j
    return np.array(seam), cost


def find_seam_forward(gray):
    """DP với forward energy. Trả về (seam, cost)."""
    cu, cl, cr = forward_costs(gray)
    H, W = cu.shape
    M = np.zeros((H, W))
    M[0] = cu[0]
    back = np.zeros((H, W), dtype=np.int8)
    cols = np.arange(W)
    for i in range(1, H):
        prev = M[i - 1]
        left = np.concatenate(([np.inf], prev[:-1])) + cl[i]
        mid = prev + cu[i]
        right = np.concatenate((prev[1:], [np.inf])) + cr[i]
        stack = np.vstack((left, mid, right))
        idx = np.argmin(stack, axis=0)
        M[i] = stack[idx, cols]
        back[i] = idx - 1
    j = int(np.argmin(M[-1]))
    cost = float(M[-1, j])
    seam = np.empty(H, dtype=np.int64)
    seam[-1] = j
    for i in range(H - 1, 0, -1):
        j += int(back[i, j])
        seam[i - 1] = j
    return seam, cost
