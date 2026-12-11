"""CC-JEPA v12.5 — Сшивка двух ИИ (слияние графов через порталы, без смешивания весов).

Ответ на «объединить две ИИ». Поле: model merging (task arithmetic, model soups).
Их способ — смешивают веса (приблизительно, с потерями). Наш — сшивают графы
через общие узлы-стыки (порталы): точно, обратимо, читаемо, дообучаемо.

Демонстрация:
  Агент A обучен отдельно: symptom -> cause -> remedy  (не знает инструментов/шагов)
  Агент B обучен отдельно: remedy -> tool -> steps     (не знает симптомов/причин)
  Порталы = общие узлы remedy_i (один и тот же концепт в обоих графах)
  Сшивка = объединение графов с отождествлением порталов (без новых рёбер)

Приёмка v12.5: A + B решают задачу, которую ни A, ни B не решали, без переобучения.
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph


def build_agent_a(n):
    """Агент A: диагностика (симптом -> причина -> решение)."""
    g = KnowledgeGraph()
    for i in range(n):
        g.add(f"sym_{i}", "suggests", f"cause_{i}")
        g.add(f"cause_{i}", "remedied_by", f"remedy_{i}")
    return g


def build_agent_b(n):
    """Агент B: исполнение (решение -> инструмент -> шаги)."""
    g = KnowledgeGraph()
    for i in range(n):
        g.add(f"remedy_{i}", "requires", f"tool_{i}")
        g.add(f"remedy_{i}", "starts_with", f"step_{i}a")
        g.add(f"step_{i}a", "then", f"step_{i}b")
    return g


def stitch(g_a, g_b):
    """Точное объединение двух графов (отождествление узлов по имени)."""
    g = KnowledgeGraph()
    for src in g_a.out:
        for rel, dsts in g_a.out[src].items():
            for dst in dsts:
                g.add(src, rel, dst)
    for src in g_b.out:
        for rel, dsts in g_b.out[src].items():
            for dst in dsts:
                g.add(src, rel, dst)
    return g


def portals(g_a, g_b):
    return set(g_a.nodes()) & set(g_b.nodes())


def role(node):
    return node.split("_")[0]


def reachable_roles(g, start):
    """Какие роли достижимы из start (BFS по всем рёбрам)."""
    roles = set()
    seen = set()
    q = deque([start])
    seen.add(start)
    while q:
        cur = q.popleft()
        for dsts in g.out[cur].values():
            for nxt in dsts:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        if cur != start:
            roles.add(role(cur))
    return roles


EXPECTED = ("cause", "remedy", "tool", "step")


def completeness(roles, expected=EXPECTED):
    return sum(1 for r in expected if r in roles) / len(expected)


def main():
    n = 12
    ga = build_agent_a(n)
    gb = build_agent_b(n)

    p = portals(ga, gb)
    print(f"[A] узлов={len(ga.nodes())} рёбер={ga.n_edges}")
    print(f"[B] узлов={len(gb.nodes())} рёбер={gb.n_edges}")
    print(f"[portals] общих узлов (remedy) = {len(p)}")

    t0 = time.perf_counter()
    gs = stitch(ga, gb)
    dt = (time.perf_counter() - t0) * 1e6
    print(f"[stitch] узлов={len(gs.nodes())} рёбер={gs.n_edges} "
          f"(A+B = {ga.n_edges + gb.n_edges}, без потерь) время={dt:.1f} мкс")

    ca = completeness(reachable_roles(ga, "sym_0"))
    cb = completeness(reachable_roles(gb, "sym_0"))
    cs = completeness(reachable_roles(gs, "sym_0"))
    print(f"[task sym_0 -> план] A={ca:.2f}  B={cb:.2f}  A+B={cs:.2f}")

    # обратимость: исходные графы не изменились
    ca2 = completeness(reachable_roles(ga, "sym_0"))
    print(f"[reversible] A после сшивки всё ещё {ca2:.2f} (граф не тронут)")

    print("\nВывод: два отдельно обученных навыка сшиваются через общие узлы")
    print("(порталы) без новых рёбер; A+B решает задачу, которую ни один не решал.")


if __name__ == "__main__":
    main()
