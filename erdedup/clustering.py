"""Transitive clustering with union-find."""
from __future__ import annotations

from collections import defaultdict


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def cluster(n: int, edges) -> list[int]:
    """Return a cluster label (0..k-1, ordered by first appearance) for each of n records."""
    uf = UnionFind(n)
    for a, b in edges:
        uf.union(a, b)
    labels, remap = [], {}
    for i in range(n):
        r = uf.find(i)
        labels.append(remap.setdefault(r, len(remap)))
    return labels


def clusters_as_groups(labels: list[int]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        groups[lab].append(i)
    return dict(groups)
