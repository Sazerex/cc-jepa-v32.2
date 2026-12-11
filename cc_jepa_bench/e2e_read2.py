"""CC-JEPA — сквозной пайплайн на более длинном тексте (масштабирование чтения).

Тот же пайплайн, но текст ~20 фактов (пищевая цепь/экосистема) и расширенный
словарь отношений. Смотрим, как масштабируются извлечение и multi-hop QA.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\e2e_read2.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, extract_from_text, REL_VOCAB
from cc_jepa_bench.v15_text_graph import traverse

TEXT = (
    "The lion is a mammal. Mammals are animals. The lion eats zebras. "
    "Zebras are mammals. Zebras eat grass. Grass is a plant. Plants need sunlight. "
    "Plants need water. The eagle is a bird. Birds are animals. The eagle eats fish. "
    "Fish live in rivers. Rivers contain water. The rabbit is a mammal. "
    "Rabbits eat carrots. Carrots are plants. The snake is a reptile. "
    "Reptiles are animals. The snake eats rabbits. Snakes live on land."
)

GROUND_TRUTH = {
    ("lion", "is_a", "mammal"), ("mammal", "is_a", "animal"),
    ("lion", "eats", "zebra"), ("zebra", "is_a", "mammal"),
    ("zebra", "eats", "grass"), ("grass", "is_a", "plant"),
    ("plant", "needs", "sunlight"), ("plant", "needs", "water"),
    ("eagle", "is_a", "bird"), ("bird", "is_a", "animal"),
    ("eagle", "eats", "fish"), ("fish", "lives_in", "river"),
    ("river", "contains", "water"), ("rabbit", "is_a", "mammal"),
    ("rabbit", "eats", "carrot"), ("carrot", "is_a", "plant"),
    ("snake", "is_a", "reptile"), ("reptile", "is_a", "animal"),
    ("snake", "eats", "rabbit"), ("snake", "lives_on", "land"),
}

QUERIES = [
    ("lion", ["eats", "eats"], "grass"),
    ("eagle", ["eats", "lives_in"], "river"),
    ("snake", ["eats", "eats"], "carrot"),
    ("rabbit", ["is_a", "is_a"], "animal"),
    ("snake", ["is_a", "is_a"], "animal"),
    ("zebra", ["eats"], "grass"),
]


def main():
    print("CC-JEPA — сквозной пайплайн, текст ~20 фактов\n")
    tok, model = load_teacher()
    triples = extract_from_text(tok, model, TEXT)

    print(f"  LLM извлёк {len(triples)} троек")
    got = set((s, r, o) for s, r, o in triples if r in REL_VOCAB)
    tp = len(got & GROUND_TRUTH)
    precision = tp / max(len(got), 1)
    recall = tp / len(GROUND_TRUTH)
    print(f"  извлечение: точность={precision:.2f} полнота={recall:.2f} "
          f"(совпало {tp}/{len(GROUND_TRUTH)})")
    missing = GROUND_TRUTH - got
    if missing:
        print(f"  не извлечено: {sorted(missing)[:8]}")

    g = KnowledgeGraph()
    for s, r, o in triples:
        g.add(s, r, o)

    correct = 0
    print("\n  multi-hop QA:")
    for start, path, expected in QUERIES:
        steps, ans = traverse(g, start, path)
        ok = (ans == expected)
        correct += ok
        print(f"    Q({start},{path}) -> {ans}  (ожидали {expected}) {'OK' if ok else 'X'}")
    print(f"\n  QA: {correct}/{len(QUERIES)} верно")


if __name__ == "__main__":
    main()
