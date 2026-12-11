"""Смоук-тест v21.1 — «детский сад»: отмирание парсера.

Требует BGE-M3. Если нет — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v21_1_infant_grounding.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v21_1_infant_grounding import NOUNS, VERBS, cos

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

    words = NOUNS + VERBS
    label = {w: 0 for w in NOUNS} | {w: 1 for w in VERBS}
    E = {w: enc([w])[0] for w in words}

    def acc_at(N):
        rng = np.random.RandomState(0)
        order = rng.permutation(len(words))
        known = [words[i] for i in set(order[:N])]
        unknown = [words[i] for i in range(len(words)) if words[i] not in set(known)]
        return sum(1 for w in unknown
                   if label[w] == label[max(known, key=lambda k: cos(E[w], E[k]))]) / len(unknown)

    a10, a70 = acc_at(10), acc_at(70)

    def test_fading():
        assert a70 > a10, f"кривая не растёт: {a10:.2f} -> {a70:.2f}"

    def test_accuracy_reasonable():
        assert a70 > 0.7, f"accuracy {a70:.2f}"

    for name, fn in [
        ("Кривая отмирания растёт (N=70 > N=10)", test_fading),
        ("Parser-free accuracy > 0.7", test_accuracy_reasonable),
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
