"""Chương trình giải theo kiểu bài thầy cho: đọc stdin, in stdout.

ĐỊNH DẠNG VÀO
  Dòng 1      : H W k      (H hàng, W cột, k = số seam cần xóa)
  H dòng tiếp : mỗi dòng W số, là năng lượng e(i,j) của từng pixel

ĐỊNH DẠNG RA
  Nếu không có k seam rời nhau: in "NO"
  Ngược lại:
    Dòng 1       : T = tổng năng lượng nhỏ nhất của k seam đôi một không chung pixel
    k dòng tiếp  : mỗi dòng H số = cột (đánh số từ 1) của seam ở hàng 1..H

Chọn thuật toán:  python solve.py [--algo flow|greedy|disjoint] < input.in
  flow     : min-cost flow, nghiệm TỐI ƯU (mặc định)
  greedy   : seam carving chuẩn (xóa tuần tự, dồn cột)
  disjoint : greedy trên ảnh gốc, pixel đã chọn bị cấm
"""
import sys
import argparse
import numpy as np
from seam.seam_flow import min_cost_k_seams
from seam.carve import greedy_compact, greedy_disjoint


def mask_to_seams(mask):
    """Tách mask (mỗi hàng k pixel) thành k seam: ghép pixel cùng thứ hạng (trái->phải) giữa các hàng.
    Dùng được vì có thể 'gỡ giao nhau' hai seam mà không đổi tập pixel."""
    H = mask.shape[0]
    cols = [np.flatnonzero(mask[i]) for i in range(H)]
    k = len(cols[0])
    seams = [[int(cols[i][r]) for i in range(H)] for r in range(k)]
    for s in seams:
        if any(abs(s[i] - s[i - 1]) > 1 for i in range(1, H)):
            raise RuntimeError("Không tách được thành seam hợp lệ")
    return seams


def fmt(x, as_int):
    return str(int(round(x))) if as_int else f"{x:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="flow", choices=["flow", "greedy", "disjoint"])
    algo = ap.parse_args().algo
    tok = sys.stdin.read().split()
    H, W, k = int(tok[0]), int(tok[1]), int(tok[2])
    vals = tok[3:3 + H * W]
    as_int = all(v.lstrip("+-").isdigit() for v in vals)
    e = np.array([float(v) for v in vals]).reshape(H, W)

    if k < 1 or k > W:
        print("NO"); return
    try:
        if algo == "flow":
            mask, total = min_cost_k_seams(e, k)
        elif algo == "greedy":
            mask, total = greedy_compact(e, k)
        else:
            mask, total = greedy_disjoint(e, k)
            if not np.isfinite(total):
                print("NO"); return
    except ValueError:
        print("NO"); return

    print(fmt(total, as_int))
    for s in mask_to_seams(mask):
        print(" ".join(str(c + 1) for c in s))


if __name__ == "__main__":
    main()
