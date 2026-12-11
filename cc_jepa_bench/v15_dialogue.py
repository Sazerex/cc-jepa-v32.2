"""CC-JEPA v15 — активный диалог с разрешением неоднозначности.

Когда Query-Indexed Wave Recall выживает >1 гипотезы смысла (аналог D₄-симметрии
в языке: полисемия), агент сам формулирует уточняющий вопрос по узлу максимального
Information Gain, отсекает ложные ветки и отвечает по оставшейся траектории.

Без backprop, без генератора. CPU.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_dialogue.py
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v15_text_graph import (
    ENTITIES, RELATIONS, FACTS, build_graph, traverse, render,
)

# полисемия: поверхностная форма -> несколько смыслов (узлов)
SENSES_ENTITIES = {
    "mouse_animal": ("mouse", "мышь", "鼠标"),
    "mouse_device": ("mouse", "мышь", "鼠标"),
    "gray": ("gray", "серый", "灰色"),
    "grain": ("grain", "зерно", "谷物"),
    "device": ("device", "устройство", "设备"),
}

SENSES_FACTS = [
    ("mouse_animal", "is_a", "animal"),
    ("mouse_animal", "has_color", "gray"),
    ("mouse_animal", "eats", "grain"),
    ("mouse_device", "is_a", "device"),
    ("mouse_device", "has_color", "gray"),
]

SURFACE = {"mouse": ["mouse_animal", "mouse_device"]}


def discriminators(senses, graph):
    """Все кандидаты-различители (отношение, объект) из рёбер гипотез."""
    cands = set()
    for s in senses:
        for r, os in graph.out.get(s, {}).items():
            for o in os:
                cands.add((r, o))
    return cands


def information_gain(senses, graph, cands):
    """Выбрать (r, o) с максимальным Information Gain по гипотезам."""
    k = len(senses)
    if k <= 1:
        return 0.0, None
    H = math.log2(k)
    best_ig, best = -1.0, None
    for (r, o) in cands:
        has = sum(1 for s in senses if o in graph.out.get(s, {}).get(r, []))
        if has == 0 or has == k:
            continue
        # IG = H(гипотез) - E[H(гипотез | ответ)] ; при «да» остаётся `has`, при «нет» — k-has
        ig = H - ((has / k) * math.log2(has) + ((k - has) / k) * math.log2(k - has))
        if ig > best_ig:
            best_ig, best = ig, (r, o)
    return best_ig, best


def clarify(surface, senses, graph, entities):
    """Вернуть (вопрос, IG, различитель)."""
    cands = discriminators(senses, graph)
    ig, (r, o) = information_gain(senses, graph, cands)
    question = f"«{entities[senses[0]][1]}» — {RELATIONS[r][1]} {entities[o][1]}?"
    return question, ig, (r, o)


def main():
    print("CC-JEPA v15 — активный диалог (разрешение неоднозначности)\n")
    ent = dict(ENTITIES)
    ent.update(SENSES_ENTITIES)
    g = build_graph()
    for s, r, o in SENSES_FACTS:
        g.add(s, r, o)

    surface = "mouse"
    senses = SURFACE[surface]
    print(f"  запрос «{surface}» неоднозначен: смыслов {len(senses)} "
          f"({', '.join(senses)})")

    q, ig, (r, o) = clarify(surface, senses, g, ent)
    print(f"  агент задаёт вопрос (IG={ig:.3f} бит): {q}")

    # имитация: пользователь имеет в виду «животное-мышь»
    target_sense = "mouse_animal"
    answer = "yes" if o in g.out.get(target_sense, {}).get(r, []) else "no"
    keep = [s for s in senses
            if (o in g.out.get(s, {}).get(r, [])) == (answer == "yes")]
    print(f"  ответ «{'да' if answer == 'yes' else 'нет'}» -> остались: {keep}")

    steps, ans = traverse(g, keep[0], ["eats"])
    print(f"  итог: {render(steps, ans, 'ru', entities=ent)}")


if __name__ == "__main__":
    main()
