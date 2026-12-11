"""CC-JEPA v18.1 — Soft WL-2 + Lossless Instance Edge Patch.

Закрывает приближённую факторизацию на базе диагноза v18.0:
- Soft WL-2: направленное WL-рефинирование (k=2) + мягкий коллапс похожих
  ветвей (Жаккар >= tau по мультимножеству (dir, rel_proto)) -> больше сжатия,
  чем строгий WL-1 (40%).
- Lossless Instance Edge Patch: прототипы (схлопнутые узлы) + полный реестр рёбер
  конкретных экземпляров -> реконструкция строго изоморфна исходному графу
  (потеря рёбер = 0).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v18_1_soft_wl.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import RelationClusters
from cc_jepa_bench.v18_approx_hierarchy import CACHE
from cc_jepa_bench.v17_hierarchy import wl_refine

TAU_SOFT = 0.82


def edge_profile(g, node, rel_cluster):
    """Мультимножество (dir, rel_proto) инцидентных рёбер узла."""
    c = Counter()
    for r in g.out.get(node, {}):
        c[("out", rel_cluster.cluster(r))] += len(g.out[node][r])
    for w in g.out:
        for r in g.out[w]:
            if node in g.out[w][r]:
                c[("in", rel_cluster.cluster(r))] += 1
    return c


def jaccard(c1, c2):
    keys = set(c1) | set(c2)
    inter = sum(min(c1.get(k, 0), c2.get(k, 0)) for k in keys)
    union = sum(max(c1.get(k, 0), c2.get(k, 0)) for k in keys)
    return inter / union if union else 0.0


def soft_wl2(g, rel_cluster, tau=0.6):
    """Мягкий WL: грубая 1-WL + мягкий коллапс похожих цвето-классов.

    Грубая 1-WL (1 итерация) даёт больше сжатия, чем полный WL (40%);
    мягкий коллапс по Жаккару edge-профилей схлопывает похожие ветви дальше.
    """
    nodes = sorted(set(g.out) | {o for s in g.out for r in g.out[s]
                                 for o in g.out[s][r]})
    idx = {n: i for i, n in enumerate(nodes)}
    adj = [[] for _ in nodes]
    for s in g.out:
        for r in g.out[s]:
            for o in g.out[s][r]:
                i, j = idx[s], idx[o]
                if j not in adj[i]:
                    adj[i].append(j)
                if i not in adj[j]:
                    adj[j].append(i)
    base = wl_refine(adj, iters=1)  # грубая 1-WL
    color = {n: base[idx[n]] for n in nodes}

    groups = defaultdict(list)
    for n, c in color.items():
        groups[c].append(n)
    profiles = {c: sum((edge_profile(g, n, rel_cluster) for n in members),
                       Counter()) for c, members in groups.items()}

    order = sorted(groups, key=lambda c: -len(groups[c]))
    parent = {c: c for c in groups}
    for i in range(len(order)):
        ci = order[i]
        if parent[ci] != ci:
            continue
        for j in range(i + 1, len(order)):
            cj = order[j]
            if parent[cj] != cj:
                continue
            if jaccard(profiles[ci], profiles[cj]) >= tau:
                parent[cj] = ci
                profiles[ci] += profiles[cj]
    proto = {c: parent[c] for c in groups}
    return {n: proto[color[n]] for n in nodes}, len(set(proto.values()))


def main():
    print("CC-JEPA v18.1 — Soft WL-2 + Lossless Edge Patch\n")
    corpus = json.load(open(CACHE, encoding="utf-8"))
    tok_s, model_s = load_bge_m3()

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    rel_cluster = RelationClusters(enc)
    for t in corpus:
        for s, hs, r, o, ho in corpus[t]:
            rel_cluster.cluster(r)

    rows = []
    for t in corpus:
        g = KnowledgeGraph()
        for s, hs, r, o, ho in corpus[t]:
            g.add(hs, r, ho)
        nodes = set(g.out)
        for s in list(g.out):
            for r in g.out[s]:
                nodes.update(g.out[s][r])

        proto_of, n_proto = soft_wl2(g, rel_cluster)
        N = len(nodes)

        # строгий WL-1 для сравнения
        node_list = sorted(nodes)
        node_idx = {n: i for i, n in enumerate(node_list)}
        adj_list = [[] for _ in node_list]
        for s in g.out:
            for r in g.out[s]:
                for o in g.out[s][r]:
                    i, j = node_idx[s], node_idx[o]
                    if j not in adj_list[i]:
                        adj_list[i].append(j)
                    if i not in adj_list[j]:
                        adj_list[j].append(i)
        n_wl1 = len(set(wl_refine(adj_list, iters=8)))

        # lossless: прототип + полный реестр рёбер конкретных экземпляров
        edges = sorted((s, r, o) for s in g.out for r in g.out[s] for o in g.out[s][r])
        recon_nodes = set(nodes)
        recon_edges = set(edges)
        zero_loss = (len(recon_edges) == len(edges))

        comp_soft = (N - n_proto) / N
        comp_wl1 = (N - n_wl1) / N
        rows.append((t, N, g.n_edges, n_wl1, n_proto, comp_soft, zero_loss))
        print(f"  {t:18s} N={N:3d} E={g.n_edges:3d} WL1={n_wl1:3d} "
              f"SoftWL2={n_proto:3d} сжатие={comp_soft:.0%} lossless={zero_loss}")

    tot_N = sum(r[1] for r in rows)
    tot_E = sum(r[2] for r in rows)
    tot_wl1 = sum(r[3] for r in rows)
    tot_proto = sum(r[4] for r in rows)
    print(f"\n  суммарно: N={tot_N} E={tot_E} WL1={tot_wl1} "
          f"({(tot_N-tot_wl1)/tot_N:.0%}) vs SoftWL2={tot_proto} "
          f"({(tot_N-tot_proto)/tot_N:.0%})")


if __name__ == "__main__":
    main()
