"""CC-JEPA — сквозной пайплайн «читает текст и отвечает».

Текст -> LLM-экстрактор (Qwen3.5-4B) -> чистые тройки -> граф CC-JEPA ->
multi-hop QA. Первые честные числа «прочитал и отвечает» на реальном тексте.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\e2e_read.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, extract_triples, REL_VOCAB
from cc_jepa_bench.v15_text_graph import traverse

TEXT = (
    "The cat is a mammal. Mammals are animals. The cat eats fish. "
    "Fish live in water. The dog is a mammal. Dogs eat meat. "
    "The bird is an animal. Birds eat seeds. Seeds grow into plants. "
    "Plants need water."
)

# истина для проверки извлечения: (s, rel, o)
GROUND_TRUTH = {
    ("cat", "is_a", "mammal"), ("mammal", "is_a", "animal"),
    ("cat", "eats", "fish"), ("fish", "lives_in", "water"),
    ("dog", "is_a", "mammal"), ("dog", "eats", "meat"),
    ("bird", "is_a", "animal"), ("bird", "eats", "seed"),
    ("seed", "grows_into", "plant"), ("plant", "needs", "water"),
}

QUERIES = [
    ("cat", ["is_a"], "mammal"),
    ("cat", ["is_a", "is_a"], "animal"),
    ("fish", ["lives_in"], "water"),
    ("bird", ["eats"], "seed"),
    ("seed", ["grows_into"], "plant"),
]


def main():
    print("CC-JEPA — сквозной пайплайн «читает текст и отвечает»\n")
    tok, model = load_teacher()
    triples, _ = extract_triples(tok, model, TEXT)

    print(f"  LLM извлёк {len(triples)} троек:")
    for s, r, o in triples:
        print(f"    ({s}, {r}, {o})")

    # точность извлечения против истины
    got = set((s, r, o) for s, r, o in triples if r in REL_VOCAB)
    tp = len(got & GROUND_TRUTH)
    precision = tp / max(len(got), 1)
    recall = tp / len(GROUND_TRUTH)
    print(f"\n  извлечение: точность={precision:.2f} полнота={recall:.2f} "
          f"(совпало {tp}/{len(GROUND_TRUTH)})")

    # граф + multi-hop QA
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
