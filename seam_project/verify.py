"""Kiểm tra tính đúng + tìm phản ví dụ cho greedy.   Chạy: python verify.py"""
import numpy as np
from seam.seam_dp import find_seam, find_seam_python
from seam.seam_dijkstra import find_seam_dijkstra
from seam.seam_flow import min_cost_k_seams
from seam.carve import greedy_disjoint, greedy_compact
from seam.bruteforce import brute_force_k


def main(trials=400, seed=1):
    rng = np.random.default_rng(seed)
    n_checked = n_dis_worse = n_comp_worse = n_comp_better = n_stuck = 0
    first_cex = None
    first_comp_better = None
    for _ in range(trials):
        H, W = int(rng.integers(3, 6)), int(rng.integers(4, 7))
        e = rng.integers(0, 10, (H, W)).astype(float)
        # (1) 1 seam: 4 cách phải cho cùng chi phí
        costs = [find_seam(e)[1], find_seam_python(e)[1], find_seam_dijkstra(e)[1], brute_force_k(e, 1)]
        assert max(costs) - min(costs) < 1e-9, "DP/Dijkstra/vét cạn lệch nhau"
        # (2) k seam: flow == vét cạn
        for k in (2, 3):
            if k > W - 1:
                continue
            try:
                _, cf = min_cost_k_seams(e, k)
            except ValueError:
                continue
            assert abs(cf - brute_force_k(e, k)) < 1e-9, "flow khác vét cạn"
            _, cd = greedy_disjoint(e, k)
            _, cc = greedy_compact(e, k)
            n_checked += 1
            assert cd >= cf - 1e-9, "greedy_disjoint không thể tốt hơn tối ưu"
            if not np.isfinite(cd):
                n_stuck += 1
            if cd > cf + 1e-9 and np.isfinite(cd):
                n_dis_worse += 1
                if first_cex is None or e.size < first_cex[0].size:
                    first_cex = (e.copy(), k, cf, cd, cc)
            if cc > cf + 1e-9:
                n_comp_worse += 1
            if cc < cf - 1e-9:
                n_comp_better += 1
                if first_comp_better is None:
                    first_comp_better = (e.copy(), k, cf, cd, cc)
    print(f"Đã kiểm tra {n_checked} (ma trận, k). DP = Dijkstra = vét cạn, flow = vét cạn: ĐÚNG.")
    print(f"greedy_disjoint tệ hơn tối ưu (có nghiệm): {n_dis_worse}/{n_checked},  bị kẹt (không đủ k seam): {n_stuck}/{n_checked}")
    print(f"greedy_compact  tệ hơn tối ưu: {n_comp_worse}/{n_checked},  TỐT hơn flow: {n_comp_better}/{n_checked}")
    if first_cex:
        e, k, cf, cd, cc = first_cex
        print(f"\nPHẢN VÍ DỤ nhỏ nhất ({e.shape[0]}x{e.shape[1]}, k={k}): tối ưu={cf:g}, greedy_disjoint={cd:g}, greedy_compact={cc:g}")
        print(e.astype(int))
    if first_comp_better:
        e, k, cf, cd, cc = first_comp_better
        print(f"\nVí dụ greedy_compact < flow ({e.shape[0]}x{e.shape[1]}, k={k}): flow={cf:g}, compact={cc:g}")
        print(e.astype(int))


if __name__ == "__main__":
    main()
