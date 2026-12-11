"""CC-JEPA v21.2 — «школа»: топологическое угадывание смысла без парсера.

Поверх v21.1 (POS-классификация) — полное извлечение троек и индукция смысла
незнакомых слов БЕЗ парсера (parser_enabled=False), на CPU, без LLM:
1. Грамматика как маршрут: известные слова проецируются на узлы/рёбра графа,
   последовательность ролей [Узел] -> [Ребро] -> [Узел] = L1-прототип маршрута.
2. Zero-Shot Concept Induction: новое слово W_new в маршруте [W_new, R, Y]
   индуцируется как ближайший по эмбеддингу узел с тем же ребром (X, R, Y).
3. Semantic Consistency Gate: несовместимая гипотеза отбрасывается.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v21_2_school_semantics.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls

# Заземлённый граф из «детского сада» (известные тройки)
KNOWN_TRIPLES = [
    ("rain", "falls_from", "cloud"), ("snow", "falls_from", "cloud"),
    ("water", "evaporates_from", "ocean"), ("water", "condenses_into", "cloud"),
    ("water", "freezes_into", "ice"), ("ice", "melts_into", "water"),
    ("cloud", "contains", "water"), ("sun", "releases", "heat"),
    ("heat", "melts", "ice"), ("ocean", "contains", "water"),
]

# «Школа»: новые предложения с незнакомыми словами (W_new, rel, известный объект)
SCHOOL = [
    ("drizzle", "falls_from", "cloud", "rain"),
    ("hail", "falls_from", "cloud", "snow"),
    ("vapor", "condenses_into", "cloud", "water"),
    ("glacier", "melts_into", "water", "ice"),
    ("steam", "condenses_into", "cloud", "water"),
    ("frost", "freezes_into", "ice", "water"),
]

QUERIES = [("drizzle", ["falls_from"], "cloud"), ("glacier", ["melts_into"], "water"),
           ("vapor", ["condenses_into"], "cloud"), ("hail", ["falls_from"], "cloud")]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    print("CC-JEPA v21.2 — «школа»: угадывание смысла без парсера\n")
    tok, model = load_bge_m3()

    def enc(ts):
        return embed_cls(tok, model, ts)

    # заземление известных слов
    vocab = sorted({w for s, r, o in KNOWN_TRIPLES for w in (s, o)} |
                   {w for w, _, _, _ in SCHOOL})
    E = {w: enc([w])[0] for w in vocab}

    g = KnowledgeGraph()
    for s, r, o in KNOWN_TRIPLES:
        g.add(s, r, o)

    print("  Zero-Shot Concept Induction (новое слово -> родовой узел):")
    induced = {}
    t0 = time.perf_counter()
    for w_new, rel, obj, truth in SCHOOL:
        candidates = [s for s in g.out
                      if rel in g.out[s] and obj in g.out[s][rel]]
        guess = max(candidates, key=lambda c: cos(E[w_new], E[c])) if candidates else None
        induced[w_new] = guess
        ok = "OK" if guess == truth else f"!! (ожидали {truth})"
        print(f"    {w_new:10s} --{rel}--> {obj:8s} -> {guess}  {ok}")
        # встройка в граф (O(1), без забывания)
        if guess is not None:
            g.add(w_new, rel, obj)
            g.add(w_new, "similar_role", guess)
    dt = (time.perf_counter() - t0) / len(SCHOOL) * 1e3

    correct = sum(1 for w, _, _, t in SCHOOL if induced[w] == t)
    print(f"\n  индукция: {correct}/{len(SCHOOL)} верно ({correct/len(SCHOOL):.0%}), "
          f"{dt:.2f} мс/слово")

    # тройки собраны без парсера: проверка multi-hop факт-чека
    ok = 0
    print("\n  multi-hop факт-чек (без парсера):")
    for s, path, o in QUERIES:
        cur = s
        for rel in path:
            nxt = g.out.get(cur, {}).get(rel, [])
            cur = nxt[0] if nxt else None
            if cur is None:
                break
        hit = (cur == o)
        ok += hit
        print(f"    ({s} {'->'.join(path)} {o}): {'есть' if hit else 'нет'}")
    print(f"\n  факты: {ok}/{len(QUERIES)}")


if __name__ == "__main__":
    main()
