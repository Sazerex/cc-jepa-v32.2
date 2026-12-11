"""Смоук-тест — потоковый воспитатель + супервизор.

Запуск:  .venv\\Scripts\\python.exe tests\\test_curriculum_feeder.py
"""

from __future__ import annotations

import os
import sys
import tempfile

# изолировать состояние теста от реального мозга (чтобы не затереть прогресс)
_tmp = tempfile.mkdtemp(prefix="ccjepa_test_")
os.environ["CCJEPA_DATA_DIR"] = _tmp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.curriculum_feeder import (
    Brain, STREAM_DIR, STATE, BRAIN, DATA_DIR, run_curriculum,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        import spacy
        spacy.load("en_core_web_sm")
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: spaCy недоступен ({e})")
        return

    # сброс состояния для чистого прогона
    for p in (STATE, BRAIN):
        if os.path.exists(p):
            os.remove(p)
    os.makedirs(STREAM_DIR, exist_ok=True)

    results, audit, brain = run_curriculum()

    def test_items_processed():
        assert len(results) == 5, f"обработано {len(results)}"

    def test_exam_passed():
        assert all(r[4] for r in results), "не все экзамены пройдены"

    def test_auto_delete():
        assert not os.listdir(STREAM_DIR), "tmp_stream не пуст"

    def test_brain_saved():
        assert os.path.exists(BRAIN) and os.path.getsize(BRAIN) > 0

    def test_no_forgetting():
        assert audit["no_forgetting"] is True

    for name, fn in [
        ("5 пунктов обработано", test_items_processed),
        ("Все экзамены пройдены", test_exam_passed),
        ("Автоудаление (tmp_stream пуст)", test_auto_delete),
        ("Мозг сохранён", test_brain_saved),
        ("Без забывания", test_no_forgetting),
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
