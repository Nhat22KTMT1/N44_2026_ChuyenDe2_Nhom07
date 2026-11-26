"""Thí nghiệm A (độ phức tạp) và B (greedy vs tối ưu).  Kết quả lưu vào results/*.csv
Chạy: python bench.py            (đầy đủ, vài phút)
      python bench.py --quick    (nhanh, để thử)"""
import sys, time, csv, os
import numpy as np
from seam.energy import sobel_energy, to_gray
from seam.seam_dp import find_seam, find_seam_python
from seam.seam_dijkstra import find_seam_dijkstra
from seam.seam_flow import min_cost_k_seams
from seam.carve import greedy_disjoint, greedy_compact
from seam.images import load_images, synthetic_images

QUICK = "--quick" in sys.argv
os.makedirs("results", exist_ok=True)


def timeit(fn, *a, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); fn(*a); best = min(best, time.perf_counter() - t)
    return best


def exp_a():
    """A1: thời gian 1 seam theo kích thước. A2: thời gian k seam theo k."""
    rng = np.random.default_rng(0)
    sizes = [(30, 40), (60, 80), (90, 120)] if QUICK else [(25, 25), (50, 50), (100, 100), (150, 150), (200, 200), (300, 300)]
    rows = []
    for H, W in sizes:
        e = rng.random((H, W)) * 100
        rows.append(dict(H=H, W=W, N=H * W,
                         dp_numpy=timeit(find_seam, e), dp_python=timeit(find_seam_python, e),
                         dijkstra=timeit(find_seam_dijkstra, e)))
        print("A1", rows[-1])
    _write("results/exp_a1_size.csv", rows)

    H, W = (40, 60) if QUICK else (60, 90)
    e = rng.random((H, W)) * 100
    ks = [1, 3, 6, 10] if QUICK else [1, 2, 4, 8, 12, 16, 24]
    rows = []
    for k in ks:
        rows.append(dict(H=H, W=W, k=k,
                         greedy_disjoint=timeit(greedy_disjoint, e, k, repeat=2),
                         greedy_compact=timeit(greedy_compact, e, k, repeat=2),
                         flow=timeit(min_cost_k_seams, e, k, repeat=1)))
        print("A2", rows[-1])
    _write("results/exp_a2_k.csv", rows)


def exp_b():
    """Với mỗi ảnh và mỗi k: gap của greedy so với min-cost flow (năng lượng Sobel cố định)."""
    folder = "images"
    imgs = load_images(folder, max_width=70 if QUICK else 90)
    src = "ảnh thật"
    if not imgs:
        H, W = (36, 54) if QUICK else (50, 75)
        imgs = synthetic_images(H, W); src = "ảnh tổng hợp (thêm ảnh vào images/ để dùng ảnh thật)"
    print("B: dùng", src, "->", list(imgs))
    rows = []
    for name, img in imgs.items():
        e = sobel_energy(img)
        W = e.shape[1]
        for pct in (5, 10, 20, 30):
            k = max(1, int(W * pct / 100))
            t = time.perf_counter(); m, c_opt = min_cost_k_seams(e, k); t_flow = time.perf_counter() - t
            t = time.perf_counter(); _, c_dis = greedy_disjoint(e, k); t_dis = time.perf_counter() - t
            t = time.perf_counter(); _, c_com = greedy_compact(e, k); t_com = time.perf_counter() - t
            gap = lambda c: (c - c_opt) / c_opt * 100 if c_opt > 0 and np.isfinite(c) else float("nan")
            rows.append(dict(image=name, H=e.shape[0], W=W, pct=pct, k=k, E_opt=c_opt,
                             E_greedy_disjoint=c_dis, disjoint_stuck=int(not np.isfinite(c_dis)), E_greedy_compact=c_com,
                             gap_disjoint_pct=gap(c_dis), gap_compact_pct=gap(c_com),
                             t_flow=t_flow, t_disjoint=t_dis, t_compact=t_com,
                             time_ratio=t_flow / t_com if t_com > 0 else float("nan")))
            print("B", {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rows[-1].items()})
    _write("results/exp_b_gap.csv", rows)


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    exp_a()
    exp_b()
    print("Xong. Chạy tiếp: python plots.py")







