"""Vẽ biểu đồ từ results/*.csv.   Chạy: python plots.py"""
import csv
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib.pyplot as plt


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


def read(path):
    with open(path) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def fit_slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def plot_a1():
    r = read("results/exp_a1_size.csv")
    N = np.array([x["N"] for x in r])
    plt.figure(figsize=(6, 4.2))
    for key, lab in (("dp_numpy", "DP (NumPy)"), ("dp_python", "DP (Python thuần)"), ("dijkstra", "Dijkstra")):
        y = np.array([x[key] for x in r])
        plt.loglog(N, y, "o-", label=f"{lab}, độ dốc ≈ {fit_slope(N, y):.2f}")
    plt.xlabel("N = W·H (số pixel)"); plt.ylabel("Thời gian 1 seam (giây)")
    plt.title("Thí nghiệm A1: thời gian tìm 1 seam theo kích thước (log-log)")
    plt.legend(); plt.grid(True, which="both", alpha=.3); plt.tight_layout()
    plt.savefig("results/fig_a1_size.png", dpi=160); plt.close()


def plot_a2():
    r = read("results/exp_a2_k.csv")
    k = np.array([x["k"] for x in r])
    plt.figure(figsize=(6, 4.2))
    for key, lab in (("greedy_compact", "Greedy (compact)"), ("greedy_disjoint", "Greedy (disjoint)"), ("flow", "Min-cost flow")):
        plt.plot(k, [x[key] for x in r], "o-", label=lab)
    plt.xlabel("k (số seam)"); plt.ylabel("Thời gian (giây)")
    plt.title("Thí nghiệm A2: thời gian theo k"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("results/fig_a2_k.png", dpi=160); plt.close()


def plot_b():
    """Mỗi chấm là một ảnh (không cần chú giải tên ảnh). Hai ô vì G1 và G2 khác thang rất xa."""
    r = read("results/exp_b_gap.csv")
    pcts = sorted(set(int(x["pct"]) for x in r))
    rng = np.random.default_rng(0)

    def col(key, p):
        v = np.array([x[key] for x in r if int(x["pct"]) == p], dtype=float)
        return v[np.isfinite(v)]          # bỏ nan (cấu hình G1 bị kẹt)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    specs = [("gap_disjoint_pct", "G1 (greedy trên ảnh gốc)", "#C44E52"),
             ("gap_compact_pct", "G2 (seam carving chuẩn)", "#4C78A8")]
    for ax, (key, title, color) in zip(axes, specs):
        data = [col(key, p) for p in pcts]
        ax.boxplot(data, positions=range(len(pcts)), widths=0.5, showfliers=False,
                   medianprops=dict(color="black", lw=1.6), boxprops=dict(color="#555"),
                   whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
        for i, d in enumerate(data):
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(d)), d, s=16, color=color, alpha=.65, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [d.mean()] * 2, "--", color="black", lw=1)
        ax.set_xticks(range(len(pcts))); ax.set_xticklabels([f"{p}%" for p in pcts])
        ax.set_xlabel("Tỉ lệ thu hẹp chiều rộng p"); ax.set_ylabel("gap so với tối ưu (%)")
        ax.set_title(title, fontsize=11.5); ax.grid(axis="y", alpha=.3); ax.set_ylim(bottom=0)
    stuck = int(sum(x["disjoint_stuck"] for x in r))
    axes[0].text(0.02, 0.97, f"Bị kẹt (không có gap): {stuck}/{len(r)} cấu hình",
                 transform=axes[0].transAxes, va="top", fontsize=9, color="#555")
    fig.suptitle("Thí nghiệm B: mỗi chấm là một ảnh; vạch đen = trung vị, nét đứt = trung bình", fontsize=10.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("results/fig_b_gap.png", dpi=170); plt.close(fig)

    ratios = [x["time_ratio"] for x in r]
    print(f"Số lần greedy_disjoint bị kẹt: {stuck}/{len(r)}")
    print(f"Tỉ lệ thời gian flow/greedy: trung bình {np.nanmean(ratios):.1f}x, lớn nhất {np.nanmax(ratios):.1f}x")
    print(f"Gap greedy_disjoint: trung bình {np.nanmean([x['gap_disjoint_pct'] for x in r]):.3f}%, lớn nhất {np.nanmax([x['gap_disjoint_pct'] for x in r]):.3f}%")
    print(f"Gap greedy_compact : trung bình {np.nanmean([x['gap_compact_pct'] for x in r]):.3f}%, lớn nhất {np.nanmax([x['gap_compact_pct'] for x in r]):.3f}%")


if __name__ == "__main__":
    plot_a1(); plot_a2(); plot_b()
    print("Đã lưu results/fig_a1_size.png, fig_a2_k.png, fig_b_gap.png")