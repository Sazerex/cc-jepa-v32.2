"""Смоук-тест v23.5 — эпизодная сегментация чтения (Scene Boundary Detector, 0-LLM).

Приёмка: длинный текст разбивается на >=3 эпизода, каждый даёт локальные
каузальные рёбра с surface_span, эпизоды сшиваются мостами (итог N -> старт N+1),
и события идут по episode_id + step_id (сквозная хронология).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_5_episodes.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_5_episodes import (
    read_text_to_graph, segment_episodes, extract_causality_ru_cpu,
)
from cc_jepa_bench.v23_3_integration import CognitiveCortex, answer_v23
from cc_jepa_bench.curriculum_feeder import Brain

RESULTS: list[tuple[str, bool, str]] = []

TEXT = ("Шар попал в шторм. Ветер разрушил оболочку, и шар рухнул в океан.\n\n"
        "На следующий день путники высадились на берег. Остров был необитаем. "
        "Для выживания путникам нужна была вода.\n\n"
        "Вскоре инженер добыл огонь. Огонь согрел путников и защитил их от холода.\n\n"
        "Затем путники построили укрытие. Укрытие защитило их от дождя. "
        "Теперь выживание было обеспечено.")


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    def test_segmentation():
        eps = segment_episodes(TEXT)
        assert len(eps) >= 3, f"эпизодов {len(eps)}"

    def test_local_causality():
        causal = extract_causality_ru_cpu(TEXT)
        assert len(causal) >= 5, f"рёбер {len(causal)}"
        assert any(s for x, c, y, s in causal if s), "нет surface_span"

    def test_chain_and_bridges():
        events, eps = read_text_to_graph(TEXT)
        assert len(eps) >= 3 and len(events) >= 6
        assert any(e.get("bridge") for e in events), "нет inter-episode мостов"
        # хронология: episode_id/step возрастают
        seq = [(e["episode_id"], e["step"]) for e in events]
        assert seq == sorted(seq), "события не по порядку"

    def test_verbalize_plot():
        events, _ = read_text_to_graph(TEXT)
        brain = Brain()
        ctx = CognitiveCortex()
        ctx.set_book("Таинственный остров")
        for e in events:
            ctx.add_world(e["x"], e["c"], e["y"], surface=e["surface"],
                          bridge=e.get("bridge", False))
            brain.add(e["x"], e["c"], e["y"])
        ctx.consolidate()
        ans = answer_v23(brain, ctx.summary(), "В чём суть?")
        assert "В центре истории" in ans, ans
        # мосты не озвучиваются как «X приводит к Y»
        assert "приводит к" not in ans, ans
        # пересказ покрывает несколько эпизодов (не 1-2 узла)
        assert len(ctx.causal_edges) >= 6, f"граф сжат до {len(ctx.causal_edges)} рёбер"

    for name, fn in [
        ("Сегментация на >=3 эпизода", test_segmentation),
        ("Локальная каузальность + surface_span", test_local_causality),
        ("Цепочка эпизодов + inter-episode мосты", test_chain_and_bridges),
        ("Пересказ покрывает сюжет (не 2-3 узла)", test_verbalize_plot),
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
