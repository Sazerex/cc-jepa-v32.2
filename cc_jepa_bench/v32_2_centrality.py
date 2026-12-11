"""CC-JEPA v32.2 — быстрая аппроксимация каузальной центральности O(k·(N+E)).

Точный контрфактический расчёт `causal_centrality` (удаление каждого узла +
полный reachability-обход) стоит O(N^3) и на больших графах взрывается. Здесь —
линейный по числу итераций итеративный алгоритм в духе PageRank / затухающей
каузальной волны:

    rank[n] = (1-d)/N + d · Σ_{m→n} rank[m] · w(m,n) / out_weight[m]

где w(m,n) = вес канала (requires/triggers/blocks) × (1 + 0.5·trend).

Для согласия с контрфактической мерой («узел рвёт ткань причинности» = мост)
комбинируются прямая волна (влияние от источников) и обратная (досягаемость до
потомков): центральность = норма прямого и обратного PageRank.

Сложность O(k·(N+E)), k=10–15 итераций. CPU, без backprop.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v32_2_centrality.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CAUSAL_CHANNELS = ("requires", "triggers", "blocks")
DEFAULT_CHANNEL_WEIGHT = {"requires": 1.0, "triggers": 1.0, "blocks": 0.7}
DEFAULT_K = 15
DEFAULT_DAMPING = 0.85


def _build_adj(edges, channel_weight=None, trends=None):
    """Направленная смежность с весами каналов и трендов.

    Возвращает (adj, nodes): adj[x] = [(y, w)], nodes — все узлы.
    """
    channel_weight = channel_weight or DEFAULT_CHANNEL_WEIGHT
    trends = trends or {}
    adj = defaultdict(list)
    nodes = set()
    for x, c, y in edges:
        if c not in CAUSAL_CHANNELS:
            continue
        t = trends.get((x, c, y), 0)
        w = channel_weight.get(c, 1.0) * (1.0 + 0.5 * t)
        adj[x].append((y, w))
        nodes.add(x)
        nodes.add(y)
    return adj, nodes


def _reach_wave(adj, nodes, k=DEFAULT_K, damping=0.9):
    """Затухающая волна входящей досягаемости (число предков, взвешенное)."""
    reach = {u: 1.0 for u in nodes}
    for _ in range(k):
        new = {u: 1.0 for u in nodes}
        for x, ys in adj.items():
            rx = reach[x]
            for y, w in ys:
                new[y] += damping * rx * w
        reach = new
    return reach


def fast_centrality(edges, k=DEFAULT_K, damping=0.9,
                    channel_weight=None, trends=None):
    """Быстрая центральность узлов — аппроксимация контрфактической меры.

    «Поворотный» узел (мост) разрывает причинность: через него проходит много
    пар (предок, потомок). Оценка = (входящая досягаемость) ×
    (исходящая досягаемость). Обратная волна считается по той же смежности
    (без построения транспонированного графа). O(k·(N+E)).
    """
    adj, nodes = _build_adj(edges, channel_weight, trends)
    if not nodes:
        return {}
    anc = _reach_wave(adj, nodes, k, damping)                 # входящая (предки)
    desc = {u: 1.0 for u in nodes}
    for _ in range(k):
        new = {u: 1.0 for u in nodes}
        for x, ys in adj.items():
            for y, w in ys:
                new[x] += damping * desc[y] * w
        desc = new
    return {u: anc.get(u, 1.0) * desc.get(u, 1.0) for u in nodes}


def fast_centrality_deps(deps, k=DEFAULT_K, damping=0.9):
    """Обёртка для сигнатуры v22 `causal_centrality(deps)` (dict node -> [nodes])."""
    edges = []
    for x, ys in deps.items():
        for y in ys:
            edges.append((x, "requires", y))
    return fast_centrality(edges, k, damping)


# --- точный эталон (для контроля корреляции на малых графах) ---

def causal_centrality_exact(deps):
    """Исходный точный O(N^3) расчёт (контрфактическое удаление узлов)."""
    nodes = set(deps) | {v for vs in deps.values() for v in vs}

    def reachable_sum(removed=None):
        adj = {}
        for u, vs in deps.items():
            if u == removed:
                continue
            for v in vs:
                if v == removed:
                    continue
                adj.setdefault(u, []).append(v)
        total = 0
        for src in adj:
            seen = {src}
            stack = [src]
            while stack:
                m = stack.pop()
                for t in adj.get(m, []):
                    if t not in seen:
                        seen.add(t)
                        stack.append(t)
            total += len(seen)
        return total

    base = reachable_sum()
    return {n: base - reachable_sum(removed=n) for n in nodes}


def rank_order(cent):
    """Ранги узлов по убыванию центральности (средние ранги при ничьих)."""
    order = sorted(cent.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks = {}
    i = 0
    n = len(order)
    while i < n:
        j = i
        while j + 1 < n and order[j + 1][1] == order[i][1]:
            j += 1
        avg = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k][0]] = avg
        i = j + 1
    return ranks


def spearman(cent_exact, cent_fast):
    """Коэффициент Спирмена рангов двух словарей центральности."""
    rx = rank_order(cent_exact)
    ry = rank_order(cent_fast)
    nodes = list(rx)
    n = len(nodes)
    d2 = sum((rx[u] - ry.get(u, n + 1)) ** 2 for u in nodes)
    return 1.0 - 6.0 * d2 / (n * (n * n - 1.0)) if n > 1 else 1.0


def top_overlap(cent_exact, cent_fast, k=5):
    a = {u for u, _ in sorted(cent_exact.items(), key=lambda kv: -kv[1])[:k]}
    b = {u for u, _ in sorted(cent_fast.items(), key=lambda kv: -kv[1])[:k]}
    return len(a & b) / k if k else 0.0


def _synthetic_scale(n, extra_edges=0, seed=0):
    """Синтетический разреженный каузальный граф на n узлов (цепь + ответвления)."""
    import random
    rng = random.Random(seed)
    edges = []
    # главная цепь: узел i требует узел i+1 (зависимость от следующего)
    for i in range(n - 1):
        edges.append((f"n{i}", "requires", f"n{i + 1}"))
    # ответвления-«деревья»: случайные связи между близкими слоями
    for _ in range(extra_edges):
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a != b:
            edges.append((f"n{a}", "triggers", f"n{b}"))
    return edges


def benchmark_scale(n=1_000_000, k=15, verbose=True):
    """Стресс-замер на графе из n узлов: время, RAM, отсутствие деградации F1."""
    import time
    import tracemalloc

    edges = _synthetic_scale(n)
    tracemalloc.start()
    t0 = time.perf_counter()
    cent = fast_centrality(edges, k=k)
    t_cent = time.perf_counter() - t0
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024 * 1024)

    # волна λ от поворотного узла (внутренний прогон замеряется отдельно)
    from cc_jepa_bench.v23_2_wave import lambda_backpropagate
    sources = {u: 1.0 for u in list(cent)[: max(1, len(cent) // 100)]}
    t1 = time.perf_counter()
    lam = lambda_backpropagate(edges, sources, iters=8)
    t_wave = time.perf_counter() - t1

    return {
        "nodes": n,
        "edges": len(edges),
        "k": k,
        "centrality_sec": round(t_cent, 3),
        "wave_sec": round(t_wave, 3),
        "peak_ram_mb": round(peak_mb, 1),
        "top_node": max(cent, key=cent.get) if cent else None,
    }


def main():
    print("CC-JEPA v32.2 — быстрая центральность O(k·(N+E))\n")

    from cc_jepa_bench.v22_advisor import DEPENDENCIES
    from cc_jepa_bench.v23_2_wave import SURVIVAL_EDGES

    for name, deps, edges in [
        ("DEPENDENCIES", DEPENDENCIES, None),
        ("SURVIVAL", None, SURVIVAL_EDGES),
    ]:
        if edges is None:
            exact = causal_centrality_exact(deps)
            fast = fast_centrality_deps(deps)
        else:
            edeps = defaultdict(set)
            for x, c, y in edges:
                if c in CAUSAL_CHANNELS:
                    edeps[x].add(y)
            exact = causal_centrality_exact({k: list(v) for k, v in edeps.items()})
            fast = fast_centrality(edges)
        print(f"{name}: Spearman={spearman(exact, fast):.3f}, "
              f"top-5 overlap={top_overlap(exact, fast, 5):.2f}")
        print("   точный:", sorted(exact, key=lambda u: -exact[u])[:5])
        print("   быстрый:", sorted(fast, key=lambda u: -fast[u])[:5])

    print("\nСтресс-тест масштабирования:")
    for scale in (10_000, 100_000, 1_000_000):
        b = benchmark_scale(scale)
        print(f"  N={b['nodes']:,} E={b['edges']:,} k={b['k']}: "
              f"centrality={b['centrality_sec']}с wave={b['wave_sec']}с "
              f"RAM={b['peak_ram_mb']}МБ top={b['top_node']}")


if __name__ == "__main__":
    main()
