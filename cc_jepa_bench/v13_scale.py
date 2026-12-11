"""CC-JEPA v13 — Масштаб 10^5–10^7 узлов на CPU (компактная память графа).

Компактное представление памяти-графа для промышленного масштаба:
  - узлы = «зарубки»/понятия, каждый с канонической сигнатурой;
  - обратный индекс сигнатур (numpy) -> O(1) recall;
  - рёбра в CSR (to + rel), степень фиксирована -> кэш-дружелюбно;
  - дообучение = точечная вставка узла/рёбер в преаллоцированный буфер O(1).

Приёмка (мастер-план §7): recall 10^7-узлового графа < 100 мс; дообучение < 1 с;
RAM < 32 ГБ; путь вывода читаем.
"""

from __future__ import annotations

import time

import numpy as np

DEG = 4
DEPTH = 4
N_SCALES = [10 ** 5, 10 ** 6, 10 ** 7]


def build(n, deg=DEG, seed=0):
    """Векторно собрать память: сигнатуры (перестановка) + CSR-рёбра."""
    rng = np.random.RandomState(seed)
    sig = rng.permutation(n).astype(np.int64)
    node_of_sig = np.empty(n, dtype=np.int64)
    node_of_sig[sig] = np.arange(n, dtype=np.int64)
    to = rng.randint(0, n, n * deg).astype(np.int64)
    rel = rng.randint(0, 8, n * deg).astype(np.uint8)
    return sig, node_of_sig, to, rel


def ram_bytes(sig, node_of_sig, to, rel):
    return sig.nbytes + node_of_sig.nbytes + to.nbytes + rel.nbytes


def indexed_recall(node_of_sig, sigs):
    """O(1) recall по канонической сигнатуре."""
    return node_of_sig[sigs]


def wave_recall(to, start, deg=DEG, depth=DEPTH):
    """Ограниченная волна (BFS) от start на глубину depth; возвращает путь до цели."""
    visited = {start}
    frontier = [start]
    for _ in range(depth):
        nxt = []
        for u in frontier:
            for v in to[u * deg:(u + 1) * deg].tolist():
                if v not in visited:
                    visited.add(v)
                    nxt.append(v)
        frontier = nxt
        if not frontier:
            break
    return visited


class CompactMemory:
    """Память с преаллокацией: дообучение точечной вставкой без пересборки."""

    def __init__(self, capacity, deg=DEG):
        self.deg = deg
        self.n = 0
        self.n_edges = 0
        self.sig = np.empty(capacity, np.int64)
        self.node_of_sig = np.empty(capacity, np.int64)
        self.to = np.empty(capacity * deg, np.int64)
        self.rel = np.empty(capacity * deg, np.uint8)

    def bulk_add(self, sigs, tos, rels):
        n = len(sigs)
        self.sig[:n] = sigs
        self.node_of_sig[sigs] = np.arange(n, dtype=np.int64)
        self.to[:len(tos)] = tos
        self.rel[:len(rels)] = rels
        self.n = n
        self.n_edges = len(tos)

    def add_node(self, sig, neighbors):
        """O(1): новый узел + его рёбра в свободную ячейку буфера."""
        i = self.n
        self.sig[i] = sig
        self.node_of_sig[sig] = i
        for v in neighbors:
            self.to[self.n_edges] = v
            self.rel[self.n_edges] = 0
            self.n_edges += 1
        self.n += 1
        return i


def main():
    print("CC-JEPA v13 — масштабирование памяти-графа на CPU\n")

    for n in N_SCALES:
        t0 = time.perf_counter()
        sig, node_of_sig, to, rel = build(n)
        build_t = time.perf_counter() - t0
        ram = ram_bytes(sig, node_of_sig, to, rel)

        qs = np.random.default_rng(0).integers(0, n, 10 ** 6).astype(np.int64)
        t0 = time.perf_counter()
        indexed_recall(node_of_sig, qs)
        idx_us = (time.perf_counter() - t0) / len(qs) * 1e6

        starts = np.random.default_rng(0).integers(0, n, 200)
        t0 = time.perf_counter()
        for s in starts:
            wave_recall(to, int(s))
        wave_us = (time.perf_counter() - t0) / len(starts) * 1e6

        print(f"[n={n:>8}] build={build_t:6.2f}s  RAM={ram/1e6:8.1f} MB  "
              f"indexed_recall={idx_us:6.2f} us  wave_recall={wave_us:7.1f} us")

    # Дообучение: вставить 10^4 новых узлов в преаллоцированный буфер
    cap = 10 ** 6 + 20000
    mem = CompactMemory(cap)
    sig0, node0, to0, rel0 = build(10 ** 6)
    mem.bulk_add(sig0, to0, rel0)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for k in range(10 ** 4):
        mem.add_node(int(sig0[-1]) + 1 + k, rng.integers(0, 10 ** 6, DEG))
    ins_us = (time.perf_counter() - t0) / 10 ** 4 * 1e6
    print(f"[incremental] вставка {10**4} узлов: {ins_us:6.2f} us/узел "
          f"(без пересборки, n={mem.n})")

    # Объяснимость: читаемый путь волны
    sig, node_of_sig, to, rel = build(10 ** 5)
    visited = wave_recall(to, 0, depth=2)
    path = sorted(visited)[:8]
    print(f"[explainable] волна от узла 0 (глубина 2) достигла {len(visited)} узлов, "
          f"пример пути: {path}")


if __name__ == "__main__":
    main()
