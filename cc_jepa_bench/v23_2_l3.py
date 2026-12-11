"""CC-JEPA v23.2 — L3/L4-обобщение принципов: сжатие эпизодов в инвариантные прототипы.

Итерация 4 (часть 2): подключает факторизацию (наследник v17 `wl_refine` и v18
Soft-WL) к реальным 3-канальным каузальным графам (requires / triggers / blocks).
Топологически изоморфные мотивы из разных глав/книг (например, «дефицит ресурса
-> крафт инструмента -> снятие блокировки») схлопываются в общий абстрактный
L3-прототип БЕЗ привязки к конкретным сущностям.

Формат рёбер (x, c, y) совпадает с выходом `extract_causality` / `extract_causality_llm`
(v23.0), поэтому реальные извлечённые графы подаются в `l3_factorize` напрямую.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v23_2_l3.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v17_hierarchy import wl_refine  # канонический 1-WL (v17)

CAUSAL_CHANNELS = ("requires", "triggers", "blocks")
CHANNEL_IDX = {c: i for i, c in enumerate(CAUSAL_CHANNELS)}

# Два эпизода с ОДИНАКОВОЙ 3-канальной топологией (мотив «дефицит ресурса ->
# крафт инструмента -> снятие блокировки»), но РАЗНЫМИ сущностями.
MOTIF_EPISODE_A = [  # «выживание в пустыне»: survive -> water -> pump -> drought
    ("survive", "requires", "water"),
    ("water", "requires", "pump"),
    ("pump", "blocks", "drought"),
    ("drought", "blocks", "survive"),
]

MOTIF_EPISODE_B = [  # «зимовка»: live -> fire -> flint -> cold
    ("live", "requires", "fire"),
    ("fire", "requires", "flint"),
    ("flint", "blocks", "cold"),
    ("cold", "blocks", "live"),
]


def channel_wl_colors(edges, iters=16):
    """Канально-осознанный 1-WL: каноническая сигнатура узла, независимая от имён.

    Начальный цвет = per-channel in/out-степени; рефайнмент = хэш (свой цвет,
    мультимножество (направление, канал, цвет соседа)). Каналы кодируются целыми
    числами, поэтому цвет детерминирован и не зависит от строковых имён сущностей.
    """
    nodes = sorted({x for x, _, _ in edges} | {y for _, _, y in edges})
    idx = {n: i for i, n in enumerate(nodes)}
    out_deg = [Counter() for _ in nodes]
    in_deg = [Counter() for _ in nodes]
    for x, c, y in edges:
        out_deg[idx[x]][c] += 1
        in_deg[idx[y]][c] += 1

    color = []
    for i in range(len(nodes)):
        sig = tuple(out_deg[i][c] for c in CAUSAL_CHANNELS) + \
              tuple(in_deg[i][c] for c in CAUSAL_CHANNELS)
        color.append(hash(sig) & 0x7fffffff)

    for _ in range(iters):
        new = []
        for i in range(len(nodes)):
            neigh = []
            for x, c, y in edges:
                if x == nodes[i]:
                    neigh.append((0, CHANNEL_IDX[c], color[idx[y]]))  # out
                if y == nodes[i]:
                    neigh.append((1, CHANNEL_IDX[c], color[idx[x]]))  # in
            new.append(hash((color[i], tuple(sorted(neigh)))) & 0x7fffffff)
        remap = {c: k for k, c in enumerate(sorted(set(new)))}
        color = [remap[c] for c in new]
    return {n: c for n, c in zip(nodes, color)}


def l3_factorize(edges, iters=16):
    """Свернуть эпизод в L3-прототипы: (proto_of, n_proto, quotient_edges)."""
    col = channel_wl_colors(edges, iters)
    n_proto = len(set(col.values()))
    quotient = {(col[x], CHANNEL_IDX[c], col[y]) for x, c, y in edges}
    return col, n_proto, quotient


def episode_l3_id(edges, iters=16):
    """Канонический L3-идентификатор эпизода (для сравнения двух эпизодов).

    Изоморфные по 3-канальной топологии эпизоды дают ОДИНАКОВЫЙ id.
    """
    col, _, quotient = l3_factorize(edges, iters)
    profile = tuple(sorted(Counter(col.values()).items()))
    return (frozenset(quotient), profile)


def collapse_episodes(episodes, iters=16):
    """Объединить эпизоды и сжать до общих L3-прототипов: (n_concrete, n_l3, proto_map)."""
    edges = []
    for e in episodes:
        edges.extend(e)
    proto_map, n_l3, _ = l3_factorize(edges, iters)
    return len(proto_map), n_l3, proto_map


def main():
    print("CC-JEPA v23.2 — L3/L4-обобщение принципов (канально-осознанная факторизация)\n")

    col_a, n_a, q_a = l3_factorize(MOTIF_EPISODE_A)
    col_b, n_b, q_b = l3_factorize(MOTIF_EPISODE_B)

    print(f"Эпизод A (пустыня): узлов={len(col_a)}, L3-прототипов={n_a}")
    print(f"Эпизод B (зимовка): узлов={len(col_b)}, L3-прототипов={n_b}")
    print(f"Один и тот же L3-идентификатор: {episode_l3_id(MOTIF_EPISODE_A) == episode_l3_id(MOTIF_EPISODE_B)}")

    n_concrete, n_l3, proto_map = collapse_episodes([MOTIF_EPISODE_A, MOTIF_EPISODE_B])
    print(f"\nСовместная факторизация: {n_concrete} конкретных узлов -> {n_l3} общих L3-прототипов")
    print("  (survive, live) -> один прототип:",
          proto_map["survive"] == proto_map["live"])
    print("  (water, fire)   -> один прототип:",
          proto_map["water"] == proto_map["fire"])

    print("\nМотив «дефицит ресурса -> крафт инструмента -> снятие блокировки»")
    print("  схлопывается в один абстрактный L3-прототип без привязки к сущностям.")


if __name__ == "__main__":
    main()
