"""Tìm 1 seam bằng Dijkstra trên đồ thị lưới, O(WH log WH).

Nguồn ảo nối tới mọi pixel hàng đầu, mọi pixel hàng cuối nối tới đích ảo.
Cùng nghiệm tối ưu với DP nhưng chậm hơn vì không khai thác thứ tự tô-pô của lưới.
"""
import heapq
import numpy as np


def find_seam_dijkstra(energy):
    e = np.asarray(energy, dtype=np.float64).tolist()
    H, W = len(e), len(e[0])
    INF = float("inf")
    dist = [[INF] * W for _ in range(H)]
    parent = [[-1] * W for _ in range(H)]
    pq = []
    for j in range(W):
        if e[0][j] < INF:
            dist[0][j] = e[0][j]
            pq.append((e[0][j], 0, j))
    heapq.heapify(pq)
    end = None
    while pq:
        d, i, j = heapq.heappop(pq)
        if d > dist[i][j]:
            continue
        if i == H - 1:
            end = j
            break
        for dj in (-1, 0, 1):
            nj = j + dj
            if 0 <= nj < W:
                nd = d + e[i + 1][nj]
                if nd < dist[i + 1][nj]:
                    dist[i + 1][nj] = nd
                    parent[i + 1][nj] = j
                    heapq.heappush(pq, (nd, i + 1, nj))
    if end is None:
        return np.zeros(H, dtype=np.int64), INF
    seam = [0] * H
    j = end
    cost = dist[H - 1][end]
    for i in range(H - 1, -1, -1):
        seam[i] = j
        j = parent[i][j]
    return np.array(seam), cost
