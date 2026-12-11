"""Смоук-тест v23.1 — Theory of Mind (belief-подграфы vs world_graph).

Приёмка Итерации 3:
  * субъектность без онтологии (агент = узел с эпистемическими связями);
  * заблуждение = ребро в belief, отсутствующее/заблокированное в world;
  * слепая зона = критичное ребро world, отсутствующее в belief;
  * расхождение из текста без подсказок (LLM-путь, пропуск при недоступном Ollama).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_tom.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_tom import (
    TheoryOfMind,
    build_tom,
    edge_causal_centrality,
    KOLOBOK_WORLD,
    KOLOBOK_BELIEF,
    KOLOBOK_TEXT,
    EPISTEMIC,
    CAUSAL_CHANNELS,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- Тест 1: субъектность без онтологии ---
    def test_agent_is_plain_node():
        # агент — обычный узел, не особый тип: он просто накапливает эпистемические
        # связи. Проверяем, что механизм не требует никакого «типа агента».
        tom = TheoryOfMind()
        tom.add_belief("arbitrary_node", "x", "triggers", "y")
        assert tom.agents() == ["arbitrary_node"]
        assert "believes" in EPISTEMIC and "triggers" in CAUSAL_CHANNELS

    # --- Тест 2: заблуждение (delusion) ---
    def test_delusion_detected():
        tom = build_tom(KOLOBOK_WORLD, KOLOBOK_BELIEF)
        delusions, _ = tom.divergence("kolobok")
        # Колобок верит, что уйдёт от лисы, но в мире такого ребра нет.
        assert any(x == "kolobok" and y == "escape_fox" for x, _c, y, _k in delusions)

    # --- Тест 3: слепая зона (blind spot) ---
    def test_blind_spot_detected():
        tom = build_tom(KOLOBOK_WORLD, KOLOBOK_BELIEF)
        _, blind = tom.divergence("kolobok")
        # Критичное ребро мира «лиса обманывает -> колобок съеден» вне веры.
        assert any(y == "eat_kolobok" for _x, _c, y, _crit in blind)

    # --- Тест 4: заблокированная вера (blocks) ---
    def test_blocked_belief():
        tom = TheoryOfMind()
        tom.add_world("fox", "blocks", "escape_kolobok")
        tom.add_belief("kolobok", "kolobok", "triggers", "escape_kolobok")
        delusions, _ = tom.divergence("kolobok")
        assert any(k == "blocked" for _x, _c, _y, k in delusions)

    # --- Тест 5: реализованная вера не считается заблуждением ---
    def test_realized_belief_not_delusion():
        tom = build_tom(KOLOBOK_WORLD, KOLOBOK_BELIEF)
        delusions, _ = tom.divergence("kolobok")
        assert not any(y == "escape_hare" for _x, _c, y, _k in delusions)

    # --- Тест 6: Causal Centrality ребра ---
    def test_edge_centrality_orders_pivotal():
        cent = edge_causal_centrality(set(KOLOBOK_WORLD))
        # ребро «встреча с лисой» — поворотное (рвёт всю ловушку лисы), важнее
        # отдельного побега от зайца.
        assert cent[("kolobok", "meet_fox")] > cent[("kolobok", "escape_hare")]

    for name, fn in [
        ("агент = обычный узел (без онтологии)", test_agent_is_plain_node),
        ("заблуждение: вера без реализации в мире", test_delusion_detected),
        ("слепая зона: критичное ребро мира вне веры", test_blind_spot_detected),
        ("заблокированная вера (blocks)", test_blocked_belief),
        ("реализованная вера не заблуждение", test_realized_belief_not_delusion),
        ("Causal Centrality рёбер: поворотный узел", test_edge_centrality_orders_pivotal),
    ]:
        check(name, fn)

    # --- Тест 7: из текста без подсказок (LLM, пропуск при недоступном Ollama) ---
    try:
        from cc_jepa_bench.ollama_teacher import ollama_generate
        ollama_generate("OK", num_predict=5)
        ollama_ok = True
    except Exception:
        ollama_ok = False

    if ollama_ok:
        def test_tom_from_text():
            from cc_jepa_bench.v23_tom import extract_tom_llm
            world, belief = extract_tom_llm(KOLOBOK_TEXT)
            assert world, "мир не извлечён"
            tom = build_tom(world, belief)
            agent = "kolobok"
            if agent not in tom.agents():
                agent = tom.agents()[0]
            delusions, blind = tom.divergence(agent)
            # Приёмка: система фиксирует расхождение веры и реальности.
            assert delusions or blind, "расхождение не зафиксировано"

        check("из текста: вера vs мир расходятся (LLM)", test_tom_from_text)
    else:
        print("  (LLM-тест пропущен: Ollama недоступен)")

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
