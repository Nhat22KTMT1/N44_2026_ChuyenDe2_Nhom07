"""Kiểm tra giả thuyết ở mục 2.7: seam carving chuẩn (G2) có bao giờ cho tổng năng lượng
NHỎ HƠN nghiệm tối ưu của min-cost flow không?  Chạy: python check_conjecture.py
Cấu hình trùng với báo cáo: 3000 ma trận ngẫu nhiên, 4-8 hàng, 5-9 cột, k từ 2 đến 4, seed 5."""
import numpy as np
from seam.seam_flow import min_cost_k_seams
from seam.carve import greedy_compact


def main(trials=3000, seed=5):
    rng = np.random.default_rng(seed)
    better = worse = equal = 0
    example = None
    for _ in range(trials):
        H, W = int(rng.integers(4, 9)), int(rng.integers(5, 10))
        e = rng.integers(0, 20, (H, W)).astype(float)
        k = int(rng.integers(2, min(5, W - 1)))
        _, c_opt = min_cost_k_seams(e, k)
        _, c_g2 = greedy_compact(e, k)
        if c_g2 < c_opt - 1e-9:
            better += 1
            if example is None:
                example = (e, k, c_opt, c_g2)
        elif c_g2 > c_opt + 1e-9:
            worse += 1
        else:
            equal += 1
    print(f"{trials} ma trận: G2 < tối ưu: {better}, G2 > tối ưu: {worse}, G2 = tối ưu: {equal}")
    if example:
        print("PHẢN VÍ DỤ cho giả thuyết:", example)
    else:
        print("Không tìm thấy trường hợp G2 tốt hơn tối ưu (giả thuyết chưa bị bác bỏ).")


if __name__ == "__main__":
    main()
