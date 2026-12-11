"""Смоук-тест v23.6 — структурно-умный самообучающийся экстрактор (0-LLM).

Приёмка: case-frame извлекает канал по падежам (без словаря глаголов); кореференция
связывает местоимения; распределённый bootstrap классифицирует незнакомые глаголы
(разрушение vs созидание); state-tracker фиксирует смену состояний.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_6_smart_extractor.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_6_smart_extractor import (
    SmartReader, extract_causality_caseframe, CoreferenceResolver,
    SemanticBootstrapper, EntityStateTracker,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- 1. case-frame: канал по падежам (без словаря) ---
    def test_caseframe():
        events = extract_causality_caseframe("Ветер разрушил оболочку воздушного шара. "
                                             "Огонь защитил от холода. Без воды нет жизни.")
        assert events, "нет событий"
        # «разрушил оболочку» — винительный -> triggers
        assert any(e["surface"].startswith("разрушил") for e in events)
        # «защитил от холода» — от+родительный -> blocks
        assert any(e["c"] == "blocks" and "холод" in e["y"] for e in events)
        # «без воды» -> requires
        assert any(e["c"] == "requires" and "вод" in e["x"] for e in events)

    # --- 2. кореференция ---
    def test_coreference():
        r = CoreferenceResolver()
        r.remember("колобок")     # masc, sing
        r.remember("лиса")        # femn, sing
        assert r.resolve("он") == "колобок", r.resolve("он")
        assert r.resolve("она") == "лиса", r.resolve("она")

    # --- 3. bootstrap: seed + распределение ---
    def test_bootstrap():
        b = SemanticBootstrapper()
        assert b.classify("разрушил") == "destruction"
        assert b.classify("добыл") == "creation"
        assert b.classify("загадочный_глагол") is None  # незнакомый
        b.learn_from_outcome("загадочный_глагол", "destroyed")
        assert b.verb_classes["загадочный_глагол"] == "destruction"

    # --- 4. state-tracker ---
    def test_state_tracker():
        t = EntityStateTracker()
        assert t.set("огонь", "exists") == (None, "exists")
        assert t.set("огонь", "destroyed") == ("exists", "destroyed")

    # --- 5. интеграция на реальном отрывке ---
    def test_smart_reader():
        reader = SmartReader()
        events = reader.read("Ветер разрушил оболочку воздушного шара. "
                             "Инженер добыл огонь, чтобы согреться от холода. "
                             "Огонь согрел путников.")
        assert len(events) >= 3, f"событий {len(events)}"
        assert reader.boot.verb_classes.get("разрушил") == "destruction"
        assert reader.boot.verb_classes.get("добыл") == "creation"

    for name, fn in [
        ("Case-frame: канал по падежам (без словаря)", test_caseframe),
        ("Кореференция местоимений", test_coreference),
        ("Bootstrap: seed + распределение", test_bootstrap),
        ("State-tracker: смена состояний", test_state_tracker),
        ("SmartReader на реальном отрывке", test_smart_reader),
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
