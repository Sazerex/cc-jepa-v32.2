"""Смоук-тест v12-code — код как AST-граф идиом: проверка приёмки.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v12_code.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_code_ast import (
    IDIOMS, make_tasks, validate, assemble, reference, ast_nodes,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def test_all_tasks_pass():
    tasks = make_tasks()
    assert all(validate(seq)[0] for _, seq in tasks)


def test_novel_composition_matches_oracle():
    seq = ["evens", "squares", "sum"]
    source, _ = assemble(seq)
    ns = {}
    exec(source, ns)
    xs = [1, 2, 3, 4, 5, 6]
    assert ns["f"](xs) == reference(seq, xs) == 56


def test_compression():
    tasks = make_tasks()
    assert len(tasks) / len(IDIOMS) > 30


def test_idioms_are_valid_ast():
    for name, (tpl, _) in IDIOMS.items():
        ast_nodes("f=" + tpl.format(xs="xs"))


def test_assembled_code_compiles():
    for seq in [["squares", "sum"], ["evens", "count"], ["doubles", "doubles", "sum"]]:
        source, _ = assemble(seq)
        compile(source, "<assemble>", "exec")


def main() -> None:
    for name, fn in [
        ("Все 319 задач компилируются и проходят", test_all_tasks_pass),
        ("Новая композиция совпадает с оракулом", test_novel_composition_matches_oracle),
        ("Сжатие > 30x", test_compression),
        ("Идиомы — валидные AST-подграфы", test_idioms_are_valid_ast),
        ("Собранный код компилируется", test_assembled_code_compiles),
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
