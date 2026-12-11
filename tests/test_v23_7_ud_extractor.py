"""Смоук-тест v23.7 — UD-парсер зависимостей + изоляция doc_id + фильтр глаголов речи.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_7_ud_extractor.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_6_smart_extractor import (
    SmartReader, extract_causality_ud, load_ru_nlp, SPEECH_VERBS,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    nlp = load_ru_nlp()

    # --- 1. UD: субъект по nsubj, объект по obj (без мусора) ---
    def test_ud_roles():
        if not nlp:
            print("  (ru_core_news_sm недоступен — SKIP UD)")
            return
        events = extract_causality_ud("Ветер разрушил оболочку воздушного шара. "
                                      "Инженер добыл огонь.", nlp)
        assert any(e["x"] == "ветер" and e["y"] == "оболочку" for e in events)
        assert any(e["x"] == "инженер" and e["y"] == "огонь" for e in events)

    # --- 2. глаголы речи -> communication, не creation/destruction ---
    def test_speech_filter():
        assert "сказать" in SPEECH_VERBS and "говорить" in SPEECH_VERBS
        reader = SmartReader()
        reader.read("Колобок сказал лисе песенку.")
        assert reader.boot.verb_classes.get("сказал") == "communication", \
            reader.boot.verb_classes

    # --- 3. изоляция doc_id ---
    def test_doc_id():
        reader = SmartReader()
        ev1 = reader.read("Инженер добыл огонь.", doc_id="сказка_А")
        ev2 = reader.read("Старуха испекла колобок.", doc_id="сказка_Б")
        assert all(e["doc_id"] == "сказка_А" for e in ev1)
        assert all(e["doc_id"] == "сказка_Б" for e in ev2)

    for name, fn in [
        ("UD: субъект/объект по синтаксическим ролям", test_ud_roles),
        ("Глаголы речи -> communication", test_speech_filter),
        ("Изоляция doc_id", test_doc_id),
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
