"""Смоук-тест v23.2 (Итерация 4, часть 1) — волновая λ-пропагация.

Приёмка:
  * сигнал критического провала распространяется назад по triggers/requires
    с затуханием (встреча с лисой в Колобке, отсутствие воды в выживании);
  * WaveAdvisor отклоняет план без базового ресурса, опираясь на волновой градиент.

Чисто графовый, без LLM/сети.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_2_wave.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_tom import KOLOBOK_WORLD
from cc_jepa_bench.v23_2_wave import (
    SURVIVAL_EDGES, WaveAdvisor, base_resources, lambda_backpropagate, wave_risk,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- 1. Волна назад по triggers: встреча с лисой — опасный ранний шаг ---
    def test_kolobok_backward_wave():
        lam = lambda_backpropagate(KOLOBOK_WORLD, {"eat_kolobok": 1.0})
        # риск дошёл до встречи с лисой (ранний шаг ловушки)
        assert lam.get("meet_fox", 0.0) > 0.0, "meet_fox не помечен риском"
        # безопасная ветка (побег от зайца) не лежит на пути к гибели
        assert lam.get("meet_fox", 0.0) > lam.get("escape_hare", 0.0)
        # затухание: чем дальше от гибели, тем слабее сигнал
        assert lam["eat_kolobok"] > lam["fox_deceives"] > lam["meet_fox"]

    # --- 2. Волна назад по requires: вода — критичный ранний ресурс ---
    def test_survival_backward_wave():
        lam = lambda_backpropagate(SURVIVAL_EDGES, {"survive": 1.0})
        assert lam["water"] > 0.5, f"water λ={lam.get('water')}"
        # глубокий базовый ресурс (furnace) тоже на критическом пути, но дальше
        assert 0.0 < lam["furnace"] < lam["water"]

    # --- 3. Базовые ресурсы находятся структурно (без словаря) ---
    def test_base_resources():
        base = base_resources(SURVIVAL_EDGES)
        assert "water" in base and "furnace" in base
        assert "wood" not in base and "axe" not in base

    # --- 4. Отказ плана без базового ресурса (вода) ---
    def test_reject_no_water():
        adv = WaveAdvisor(SURVIVAL_EDGES)
        plan = {"wood", "axe", "iron", "furnace", "fire", "food", "shelter"}
        valid, backtrace, lam = adv.rollout("survive", plan)
        assert valid is False, "план без воды не отклонён"
        assert "water" in backtrace, f"backtrace={backtrace}"
        # волновой градиент действительно пометил воду как критичную
        assert lam["water"] > 0.5

    # --- 5. Принятие полного плана ---
    def test_accept_full_plan():
        adv = WaveAdvisor(SURVIVAL_EDGES)
        plan = {"water", "wood", "axe", "iron", "furnace", "fire", "food", "shelter"}
        valid, backtrace, _ = adv.rollout("survive", plan)
        assert valid is True and backtrace == []

    # --- 6. Полный волновой градиент помечает ранние шаги, а не следствия ---
    def test_wave_risk_marks_causes():
        lam = wave_risk(SURVIVAL_EDGES)
        assert lam, "волновое поле пусто"
        assert lam.get("water", 0.0) > lam.get("dehydration", 0.0)

    for name, fn in [
        ("Волна назад: встреча с лисой — ранний риск", test_kolobok_backward_wave),
        ("Волна назад: вода — критичный ранний ресурс", test_survival_backward_wave),
        ("Базовые ресурсы находятся структурно", test_base_resources),
        ("Отказ плана без воды (волновой градиент)", test_reject_no_water),
        ("Принятие полного плана", test_accept_full_plan),
        ("Волновой градиент помечает причины, не следствия", test_wave_risk_marks_causes),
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
