"""CC-JEPA v12-code — код как AST-граф идиом: бенчмарк.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\run_v12_code.py
Пишет результаты в results/v12-code/RESULTS.md
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_code_ast import (
    IDIOMS, LIST_IDIOMS, VALUE_IDIOMS, SAFE_VALUES, make_tasks, validate,
    assemble, ast_nodes,
)


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v12-code")
    os.makedirs(out_dir, exist_ok=True)

    tasks = make_tasks()
    t0 = time.perf_counter()
    results = [validate(seq)[0] for _, seq in tasks]
    wall = time.perf_counter() - t0

    n_single = len(IDIOMS)
    n_2 = len(LIST_IDIOMS) * len(SAFE_VALUES)
    n_3 = len(LIST_IDIOMS) ** 2 * len(SAFE_VALUES)
    n_4 = len(LIST_IDIOMS) ** 3 * len(SAFE_VALUES)

    lines = [
        "# CC-JEPA v12-code — код как AST-граф идиом",
        "",
        "Программа — дерево (AST), не последовательность токенов. Навыки (L1) = идиомы",
        "(AST-подграфы). Кодинг = ансамблевая сборка идиом в целый AST; валидация —",
        "компилятор + независимый оракул. Без корпуса и без генерации токенов.",
        "",
        f"- Идиом: **{len(IDIOMS)}** ({len(LIST_IDIOMS)} list + {len(VALUE_IDIOMS)} value).",
        f"- Задач собрано: {n_single} одиночных + {n_2} двух- + {n_3} трёх- + "
        f"{n_4} четырёх-идиомных = **{len(tasks)}**.",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Собрано и проверено программ | {len(tasks)} |",
        f"| Компилируются и проходят тесты | {sum(results)}/{len(tasks)} |",
        f"| Время сборки+валидации | {wall * 1000:.0f} мс |",
        f"| Сжатие (программ / идиом) | **{len(tasks) / len(IDIOMS):.1f}x** |",
    ]

    src, expr = assemble(["evens", "squares", "sum"])
    prog_nodes = ast_nodes(src)
    idiom_nodes = {n: ast_nodes("f=" + IDIOMS[n][0].format(xs="xs"))
                   for n in ["evens", "squares", "sum"]}
    lines += [
        "",
        "## Пример ансамблевой сборки",
        "",
        f"```python\n{src}```",
        "",
        f"AST: программа={prog_nodes} узлов; идиомы-подграфы={idiom_nodes}.",
        "",
        "## Приёмка v12-code",
        "",
        "- Рабочий код собирается из факторизованных идиом **без корпуса и без токенов**.",
        f"- Каждая сборка компилируется и проходит тесты ({sum(results)}/{len(tasks)}).",
        "- `action_succeeded` = «компилируется + тесты прошли».",
        "- Честная граница: структурированный код по ТЗ — да; новые алгоритмы — труднее.",
    ]

    out = os.path.join(out_dir, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
