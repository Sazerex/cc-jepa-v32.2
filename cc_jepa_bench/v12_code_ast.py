"""CC-JEPA v12-code — Код как AST-граф идиом (альтернатива токен-модели).

Программа — дерево (AST), а не последовательность токенов. Узлы = конструкции,
рёбра = связи (вызов/поток данных). Навыки (L1) = идиомы (AST-подграфы).
Кодинг = ансамблевая сборка идиом в целый AST. action_succeeded = «компилируется
и тесты прошли».

Пайплайн:
  мини-задача -> операция(и) -> идиомы (шаблоны AST) -> сборка функции -> compile+exec
Без корпуса и без генерации токенов: программа собирается из факторизованных
подграфов, валидируется компилятором и независимым оракулом.

Честная граница (по мастер-плану): структурированный код по ТЗ — да;
изобретение новых алгоритмов — труднее.
"""

from __future__ import annotations

import ast
import itertools
import time


# Идиомы = L1-навыки. name -> (шаблон-выражение, тип результата: list | value)
IDIOMS = {
    "evens":     ("[x for x in {xs} if x % 2 == 0]", "list"),
    "odds":      ("[x for x in {xs} if x % 2 == 1]", "list"),
    "squares":   ("[x * x for x in {xs}]", "list"),
    "doubles":   ("[2 * x for x in {xs}]", "list"),
    "negatives": ("[-x for x in {xs}]", "list"),
    "sum":       ("sum({xs})", "value"),
    "count":     ("len({xs})", "value"),
    "maximum":   ("max({xs})", "value"),
    "minimum":   ("min({xs})", "value"),
}

LIST_IDIOMS = [n for n, (_, k) in IDIOMS.items() if k == "list"]
VALUE_IDIOMS = [n for n, (_, k) in IDIOMS.items() if k == "value"]
# Тотальные терминальные идиомы (безопасны на пустом списке) — для автокомпозиций.
SAFE_VALUES = ["sum", "count"]

# Независимый оракул (эталонная семантика), НЕ строки-шаблоны.
REF = {
    "evens": lambda xs: [x for x in xs if x % 2 == 0],
    "odds": lambda xs: [x for x in xs if x % 2 == 1],
    "squares": lambda xs: [x * x for x in xs],
    "doubles": lambda xs: [2 * x for x in xs],
    "negatives": lambda xs: [-x for x in xs],
    "sum": lambda xs: sum(xs),
    "count": lambda xs: len(xs),
    "maximum": lambda xs: max(xs),
    "minimum": lambda xs: min(xs),
}

TEST_LISTS = [[1, 2, 3, 4, 5], [0, -2, 7, 3]]


def reference(seq, xs):
    val = xs
    for name in seq:
        val = REF[name](val)
    return val


def assemble(seq):
    """Ансамблевая сборка: нанизать идиомы-подграфы в одно выражение функции."""
    expr = "xs"
    for name in seq:
        expr = IDIOMS[name][0].format(xs=expr)
    return f"def f(xs):\n    return {expr}\n", expr


def validate(seq):
    """Собрать, скомпилировать, выполнить и сверить с оракулом."""
    source, _ = assemble(seq)
    try:
        compile(source, "<assemble>", "exec")
    except SyntaxError as e:
        return False, f"compile: {e}", None, source
    ns = {}
    exec(source, ns)
    f = ns["f"]
    for xs in TEST_LISTS:
        if f(xs) != reference(seq, xs):
            return False, "test mismatch", None, source
    return True, "ok", None, source


def ast_nodes(source):
    return len(list(ast.walk(ast.parse(source))))


def make_tasks():
    """Все задачи: 9 одиночных + 10 двух- + 50 трёх- + 250 четырёх-идиомных."""
    tasks = []
    for name in IDIOMS:
        tasks.append((name, [name]))
    for l, v in itertools.product(LIST_IDIOMS, SAFE_VALUES):
        tasks.append((f"{l}_then_{v}", [l, v]))
    for l1, l2, v in itertools.product(LIST_IDIOMS, LIST_IDIOMS, SAFE_VALUES):
        tasks.append((f"{l1}_{l2}_then_{v}", [l1, l2, v]))
    for l1, l2, l3, v in itertools.product(LIST_IDIOMS, LIST_IDIOMS, LIST_IDIOMS,
                                           SAFE_VALUES):
        tasks.append((f"{l1}_{l2}_{l3}_then_{v}", [l1, l2, l3, v]))
    return tasks


def main():
    tasks = make_tasks()
    t0 = time.perf_counter()
    ok = 0
    fail = 0
    for _, seq in tasks:
        passed, msg, _, _ = validate(seq)
        ok += passed
        fail += not passed
    wall = time.perf_counter() - t0

    print(f"[idioms] {len(IDIOMS)} идиом ({len(LIST_IDIOMS)} list + "
          f"{len(VALUE_IDIOMS)} value)")
    print(f"[tasks] собрано и проверено {len(tasks)} задач: "
          f"{ok} pass, {fail} fail, {wall:.3f}s")
    print(f"[compression] {len(tasks)} программ / {len(IDIOMS)} идиом = "
          f"{len(tasks)/len(IDIOMS):.1f}x")

    ex_seq = ["evens", "squares", "sum"]
    src, expr = assemble(ex_seq)
    print(f"[example] {ex_seq} -> return {expr}")
    print(f"          AST узлов: программа={ast_nodes(src)} "
          f"идиомы={ {n: ast_nodes('f=' + IDIOMS[n][0].format(xs='xs')) for n in ex_seq} }")

    print("\nВывод: рабочий код собирается из факторизованных идиом-подграфов,")
    print("без корпуса и без генерации токенов; каждая сборка компилируется и")
    print("проходит тесты (action_succeeded).")


if __name__ == "__main__":
    main()
