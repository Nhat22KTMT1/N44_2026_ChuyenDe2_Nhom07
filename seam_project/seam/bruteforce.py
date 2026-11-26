"""Vét cạn trên ma trận rất nhỏ, dùng để kiểm tra DP, Dijkstra, flow và tìm phản ví dụ."""
import numpy as np


def all_seams(H, W):
    out = []

    def rec(path):
        i = len(path)
        if i == H:
            out.append(tuple(path))
            return
        for dj in (-1, 0, 1):
            nj = path[-1] + dj
            if 0 <= nj < W:
                rec(path + [nj])

    for j in range(W):
        rec([j])
    return out


def seam_cost(e, s):
    return float(sum(e[i, s[i]] for i in range(len(s))))


def brute_force_k(e, k):
    """Tổng năng lượng nhỏ nhất của k seam đôi một không chung pixel."""
    e = np.asarray(e, dtype=np.float64)
    H, W = e.shape
    seams = all_seams(H, W)
    costs = [seam_cost(e, s) for s in seams]
    best = [float("inf")]

    def dfs(start, chosen, used_rows, total):
        if total >= best[0]:
            return
        if len(chosen) == k:
            best[0] = total
            return
        for a in range(start, len(seams)):
            s = seams[a]
            if all(s[i] not in used_rows[i] for i in range(H)):
                for i in range(H):
                    used_rows[i].add(s[i])
                dfs(a + 1, chosen + [a], used_rows, total + costs[a])
                for i in range(H):
                    used_rows[i].discard(s[i])

    dfs(0, [], [set() for _ in range(H)], 0.0)
    return best[0]
