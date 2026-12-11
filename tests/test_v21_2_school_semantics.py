"""Смоук-тест v21.2 — «школа»: угадывание смысла без парсера.

Требует BGE-M3. Если нет — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v21_2_school_semantics.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v21_2_school_semantics import KNOWN_TRIPLES, SCHOOL, cos

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        tok, model = load_bge_m3()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: BGE-M3 недоступна ({e})")
        return

    def enc(ts):
        return embed_cls(tok, model, ts)

    vocab = sorted({w for s, r, o in KNOWN_TRIPLES for w in (s, o)} |
                   {w for w, _, _, _ in SCHOOL})
    E = {w: enc([w])[0] for w in vocab}

    g = KnowledgeGraph()
    for s, r, o in KNOWN_TRIPLES:
        g.add(s, r, o)

    correct = 0
    for w_new, rel, obj, truth in SCHOOL:
        cands = [s for s in g.out if rel in g.out[s] and obj in g.out[s][rel]]
        guess = max(cands, key=lambda c: cos(E[w_new], E[c]))
        correct += (guess == truth)
        g.add(w_new, rel, obj)

    def test_induction():
        assert correct >= 4, f"индукция {correct}/6"

    def test_fact_check():
        nxt = g.out.get("drizzle", {}).get("falls_from", [])
        assert "cloud" in nxt

    for name, fn in [
        ("Индукция >= 4/6 (0.67)", test_induction),
        ("Тройка собрана (drizzle falls_from cloud)", test_fact_check),
    ]:
        check(name, fn)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 60)
    for name, ok, msg in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {msg}" if not ok else ""))
    print("=" * 60)
    print(f"ИТОГО: {passed}/{len(RESULTS)} пройдено")
    if passed != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
