"""Chọn k seam đôi một không chung pixel với tổng năng lượng NHỎ NHẤT
bằng luồng chi phí cực tiểu (min-cost flow), thuật toán successive shortest path
với thế năng (potential) + Dijkstra.

Đồ thị:
  S -> in(0,j)                      cap 1, cost 0
  in(i,j) -> out(i,j)               cap 1, cost e(i,j)   (cap 1 => mỗi pixel dùng tối đa 1 lần)
  out(i,j) -> in(i+1,j+d), d=-1,0,1 cap 1, cost 0
  out(H-1,j) -> T                   cap 1, cost 0
Vì mọi chi phí >= 0 nên Dijkstra chạy được ngay vòng đầu (không cần Bellman-Ford).
Độ phức tạp: k lần Dijkstra trên đồ thị ~2WH đỉnh => O(k * WH log WH).
"""
import heapq
import numpy as np


class MinCostFlow:
    def __init__(self, n):
        self.n = n
        self.g = [[] for _ in range(n)]
        self.to, self.cap, self.cost = [], [], []

    def add_edge(self, u, v, cap, cost):
        self.g[u].append(len(self.to)); self.to.append(v); self.cap.append(cap); self.cost.append(cost)
        self.g[v].append(len(self.to)); self.to.append(u); self.cap.append(0); self.cost.append(-cost)

    def run(self, s, t, max_flow):
        n, g, to, cap, cost = self.n, self.g, self.to, self.cap, self.cost
        INF = float("inf")
        h = [0.0] * n
        flow, total = 0, 0.0
        while flow < max_flow:
            dist = [INF] * n
            prev_e = [-1] * n
            dist[s] = 0.0
            pq = [(0.0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u] + 1e-12:
                    continue
                hu = h[u]
                for e in g[u]:
                    if cap[e] > 0:
                        v = to[e]
                        nd = d + cost[e] + hu - h[v]
                        if nd < dist[v] - 1e-12:
                            dist[v] = nd
                            prev_e[v] = e
                            heapq.heappush(pq, (nd, v))
            if dist[t] == INF:
                break
            for v in range(n):
                if dist[v] < INF:
                    h[v] += dist[v]
            v = t
            while v != s:
                e = prev_e[v]
                cap[e] -= 1
                cap[e ^ 1] += 1
                v = to[e ^ 1]
            flow += 1
            total += h[t] - h[s]
        return flow, total


def min_cost_k_seams(energy, k):
    """Trả về (mask, cost): mask[i,j]=True nếu pixel nằm trong một trong k seam tối ưu.
    Mỗi hàng của mask có đúng k pixel. cost = tổng năng lượng nhỏ nhất.
    Nếu không đủ k seam rời nhau thì ném ValueError."""
    e = np.asarray(energy, dtype=np.float64)
    H, W = e.shape
    S, T = 2 * H * W, 2 * H * W + 1
    f = MinCostFlow(2 * H * W + 2)
    nid = lambda i, j: i * W + j
    pix_edge = {}
    for i in range(H):
        for j in range(W):
            u = nid(i, j)
            pix_edge[(i, j)] = len(f.to)
            f.add_edge(2 * u, 2 * u + 1, 1, float(e[i, j]))
            if i == 0:
                f.add_edge(S, 2 * u, 1, 0.0)
            if i == H - 1:
                f.add_edge(2 * u + 1, T, 1, 0.0)
            else:
                for dj in (-1, 0, 1):
                    nj = j + dj
                    if 0 <= nj < W:
                        f.add_edge(2 * u + 1, 2 * nid(i + 1, nj), 1, 0.0)
    flow, total = f.run(S, T, k)
    if flow < k:
        raise ValueError(f"Chỉ tìm được {flow} < {k} seam rời nhau")
    mask = np.zeros((H, W), dtype=bool)
    for (i, j), eid in pix_edge.items():
        if f.cap[eid] == 0:        # cạnh in->out đã bão hoà => pixel được dùng
            mask[i, j] = True
    return mask, total
