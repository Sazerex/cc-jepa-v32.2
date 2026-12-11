"""CC-JEPA — сквозной пайплайн на НАСТОЯЩЕМ тексте (Wikipedia).

Читаем реальную статью (не учебный текст): Wikipedia -> LLM-экстрактор (чанками)
-> граф -> проверка фактов/покрытия сущностей. Честные числа на реальной прозе.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\e2e_read3.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, extract_from_text

TITLE = "Water cycle"
MAX_CHARS = 4500

# ключевые понятия, которые обязаны появиться в графе
KEY_ENTITIES = ["water", "ocean", "evaporation", "condensation", "precipitation",
                "vapor", "ice", "heat", "energy", "liquid"]

# факты, которые должны быть в графе (ребро между парой, любое отношение)
FACTS_TO_CHECK = [
    ("ocean", "evaporation"),
    ("evaporation", "heat"),
    ("condensation", "energy"),
    ("water", "vapor"),
]


def fetch_wikipedia(title, max_chars=MAX_CHARS):
    if os.environ.get("CCJEPA_OFFLINE") == "1":
        raise RuntimeError("CCJEPA_OFFLINE=1: сеть отключена")
    url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
           f"&explaintext=1&titles={urllib.request.quote(title)}&format=json")
    req = urllib.request.Request(url, headers={"User-Agent": "ccjepa/0.1"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.load(r)
    text = list(d["query"]["pages"].values())[0]["extract"]
    return text[:max_chars]


def has_edge(g, s, o):
    return o in set(v for rel in g.out.get(s, {}) for v in g.out[s][rel])


def main():
    print(f"CC-JEPA — чтение реальной статьи: «{TITLE}» (Wikipedia)\n")
    text = fetch_wikipedia(TITLE)
    n_sent = len(re.split(r"(?<=[.!?])\s+", text.strip()))
    print(f"  текст: {len(text)} символов, ~{n_sent} предложений")

    tok, model = load_teacher()
    triples = extract_from_text(tok, model, text)
    print(f"  LLM извлёк {len(triples)} троек")

    g = KnowledgeGraph()
    for s, r, o in triples:
        g.add(s, r, o)
    nodes = set(g.out)
    for s in list(g.out):
        for r in g.out[s]:
            nodes.update(g.out[s][r])
    print(f"  граф: узлов={len(nodes)} рёбер={g.n_edges}")

    print("\n  примеры извлечённых троек:")
    seen = set()
    for s, r, o in triples:
        if (s, r, o) not in seen and len(seen) < 12:
            seen.add((s, r, o))
            print(f"    ({s}, {r}, {o})")

    print("\n  покрытие ключевых понятий:")
    cov = sum(1 for e in KEY_ENTITIES if e in nodes)
    print(f"    {cov}/{len(KEY_ENTITIES)} понятий в графе: "
          f"{[e for e in KEY_ENTITIES if e in nodes]}")

    print("\n  проверка фактов (ребро есть?):")
    ok = 0
    for s, o in FACTS_TO_CHECK:
        h = has_edge(g, s, o)
        ok += h
        print(f"    ({s} -> {o}): {'есть' if h else 'нет'}")

    print(f"\n  факты: {ok}/{len(FACTS_TO_CHECK)} найдено в графе")


if __name__ == "__main__":
    main()
