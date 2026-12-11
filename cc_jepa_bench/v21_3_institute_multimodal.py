"""CC-JEPA v21.3 — «институт»: кросс-модальное разрешение ближних соседей.

Закрывает предел v21.2 (hail vs rain неразличимы чистым текстом) двумя сигналами:
1. Кросс-модальный сенсорный признак (state/temp/form) — аналог визуального
   события: hail(solid,cold) -> snow, а не rain(liquid).
2. Active Curiosity (v16): если сенсора нет и выжило |H|>1, система задаёт
   дискриминирующий вопрос, 1 бит ответа фиксирует узел.

Без парсера, без LLM, CPU.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v21_3_institute_multimodal.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph

# Заземлённые тройки (из «детского сада»)
KNOWN_TRIPLES = [
    ("rain", "falls_from", "cloud"), ("snow", "falls_from", "cloud"),
    ("water", "evaporates_from", "ocean"), ("water", "condenses_into", "cloud"),
    ("water", "freezes_into", "ice"), ("ice", "melts_into", "water"),
    ("cloud", "contains", "water"), ("sun", "releases", "heat"),
]

# Сенсорные сигнатуры (кросс-модальный признак: state / temp / form)
SENSORY = {
    "rain": {"state": "liquid", "temp": "warm", "form": "drop"},
    "snow": {"state": "solid", "temp": "cold", "form": "flake"},
    "water": {"state": "liquid", "temp": "warm", "form": "mass"},
    "ice": {"state": "solid", "temp": "cold", "form": "mass"},
    "cloud": {"state": "gas", "temp": "cold", "form": "mass"},
    "ocean": {"state": "liquid", "temp": "warm", "form": "mass"},
    "sun": {"state": "energy", "temp": "hot", "form": "mass"},
    "heat": {"state": "energy", "temp": "hot", "form": "none"},
}

# «Школа/институт»: новое слово, маршрут, истина, сенсорная сигнатура (если есть)
SCHOOL = [
    ("drizzle", "falls_from", "cloud", "rain", {"state": "liquid", "temp": "warm", "form": "drop"}),
    ("hail", "falls_from", "cloud", "snow", {"state": "solid", "temp": "cold", "form": "ball"}),
    ("vapor", "condenses_into", "cloud", "water", None),
    ("glacier", "melts_into", "water", "ice", None),
    ("steam", "condenses_into", "cloud", "water", {"state": "gas", "temp": "warm", "form": "none"}),
    ("frost", "freezes_into", "ice", "water", {"state": "solid", "temp": "cold", "form": "crystal"}),
    ("sleet", "falls_from", "cloud", "snow", {"state": "solid", "temp": "cold", "form": "pellet"}),
    ("mist", "condenses_into", "cloud", "water", {"state": "liquid", "temp": "warm", "form": "drop"}),
    ("slush", "melts_into", "water", "ice", {"state": "solid", "temp": "cold", "form": "mass"}),
    ("snowflake", "falls_from", "cloud", "snow", {"state": "solid", "temp": "cold", "form": "flake"}),
]


def candidates_of(g, rel, obj):
    return [s for s in g.out if rel in g.out[s] and obj in g.out[s][rel]]


def disambiguate(candidates, sensory_w, answer_of=None):
    """|H|>1: если есть сенсор — ближайший по совпадению свойств; иначе вопрос."""
    if len(candidates) == 1:
        return candidates[0]
    if sensory_w is not None:
        return max(candidates, key=lambda c: sum(1 for k in sensory_w
                                                 if SENSORY.get(c, {}).get(k) == sensory_w[k]))
    # Active Curiosity: задать дискриминирующий вопрос (1 бит)
    for dim in ("state", "temp", "form"):
        vals = {SENSORY.get(c, {}).get(dim) for c in candidates}
        if len(vals) > 1 and answer_of is not None:
            ans = answer_of[dim]
            keep = [c for c in candidates if SENSORY.get(c, {}).get(dim) == ans]
            if len(keep) == 1:
                return keep[0]
    return candidates[0]


def main():
    print("CC-JEPA v21.3 — «институт»: кросс-модальная дисамбигуация\n")
    g = KnowledgeGraph()
    for s, r, o in KNOWN_TRIPLES:
        g.add(s, r, o)

    # 1) текстовый контекст (как v21.2)
    text_only = {}
    for w, rel, obj, truth, sens in SCHOOL:
        cands = candidates_of(g, rel, obj)
        text_only[w] = cands[0] if cands else None

    # 2) кросс-модальный (сенсор) или любопытство (1 бит)
    cross = {}
    for w, rel, obj, truth, sens in SCHOOL:
        cands = candidates_of(g, rel, obj)
        # «ответ учителя/корпуса» для любопытства (только когда сенсора нет)
        answer_of = None if sens else {"state": SENSORY[truth]["state"]}
        cross[w] = disambiguate(cands, sens, answer_of)

    t_only = sum(1 for w, _, _, t, _ in SCHOOL if text_only[w] == t)
    t_cross = sum(1 for w, _, _, t, _ in SCHOOL if cross[w] == t)

    print("  точность индукции:")
    print(f"    текстовый контекст (v21.2): {t_only}/{len(SCHOOL)} = {t_only/len(SCHOOL):.0%}")
    print(f"    + кросс-модальность (v21.3): {t_cross}/{len(SCHOOL)} = {t_cross/len(SCHOOL):.0%}")
    print("\n  разбор ближних соседей:")
    for w, rel, obj, truth, sens in SCHOOL:
        cands = candidates_of(g, rel, obj)
        if len(cands) > 1:
            print(f"    {w:10s} ({cands}) -> {'сенсор' if sens else 'вопрос'} -> {cross[w]} "
                  f"{'OK' if cross[w] == truth else '!! ожидали '+truth}")


if __name__ == "__main__":
    main()
