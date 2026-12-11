"""Смоук-тест v23.3 (Итерация 5) — боевая интеграция ядра рассуждений.

Приёмка:
  * полный стек v23 на главе: 3 канала + TheoryOfMind + λ-волна + L3-принципы;
  * живой диалог (answer_v23): суть главы (centrality), ошибки героев (ToM),
    отказ опасного плана (λ-волна + WaveAdvisor).

Главы: «Таинственный остров» (крафт-отрывок, офлайн) + «Колобок» (world/belief).
CPU, без сети/LLM.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_3_integration.py
"""

from __future__ import annotations

import os
import sys
import tempfile

_tmp = tempfile.mkdtemp(prefix="ccjepa_v233_")
os.environ["CCJEPA_DATA_DIR"] = _tmp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.curriculum_feeder import Brain
from cc_jepa_bench.v23_3_integration import (
    CognitiveCortex, MYSTERIOUS_ISLAND_EXCERPT, answer_v23,
)
from cc_jepa_bench.v23_tom import KOLOBOK_WORLD, KOLOBOK_BELIEF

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
        nlp = spacy.load("en_core_web_sm")
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: spaCy недоступен ({e})")
        return

    brain = Brain()
    ctx = CognitiveCortex()

    # --- Глава 1: «Колобок» (world + belief персонажа) ---
    for x, c, y in KOLOBOK_WORLD:
        ctx.add_world(x, c, y)
        brain.add(x, c, y)
    for agent, epi, x, c, y in KOLOBOK_BELIEF:
        ctx.add_belief(agent, x, c, y)
    ctx.consolidate()

    # --- Глава 2: «Таинственный остров» (крафт) ---
    triples, causal = ctx.ingest_text(nlp, MYSTERIOUS_ISLAND_EXCERPT, brain)
    summary = ctx.summary()

    # --- 1. Три канала извлечены ---
    def test_three_channels():
        ch = summary["channels"]
        assert {"requires", "triggers", "blocks"} <= set(ch), ch

    # --- 2. Causal Centrality выделяет поворотный ресурс ---
    def test_centrality_pivotal():
        top = {c["node"] for c in summary["centrality"][:6]}
        assert top & {"wood", "shelter", "fire"}, top

    # --- 3. λ-волна не пуста (риск ранних шагов) ---
    def test_lambda_field():
        assert summary["lambda"], "λ-поле пусто"

    # --- 4. TheoryOfMind: заблуждение + слепая зона Колобка ---
    def test_tom_divergence():
        d = [x for x in summary["tom"]["delusions"] if x["agent"] == "kolobok"]
        b = [x for x in summary["tom"]["blind_spots"] if x["agent"] == "kolobok"]
        assert any(x["y"] == "escape_fox" for x in d), "нет заблуждения escape_fox"
        assert any(x["y"] == "eat_kolobok" for x in b), "нет слепой зоны eat_kolobok"

    # --- 5. L3-консолидация: прототипы и принципы сформированы ---
    def test_l3_principles():
        assert summary["l3"]["n_protos"] > 0
        assert summary["l3"]["principles"]

    # --- 6. Диалог: суть главы через centrality/L3 ---
    def test_answer_essence():
        ans = answer_v23(brain, summary, "суть главы")
        assert "В центре истории" in ans, ans

    # --- 7. Диалог: ошибки героя через ToM ---
    def test_answer_tom():
        ans = answer_v23(brain, summary, "ошибки колобка")
        assert ("рассчитывал" in ans or "не учёл" in ans or "полагал" in ans), ans

    # --- 8. Диалог: отказ плана без воды (λ-волна + WaveAdvisor) ---
    def test_answer_plan_reject():
        ans = answer_v23(brain, summary, "plan survive shelter wood axe iron furnace fire")
        assert ("требует" in ans or "невыполним" in ans), ans

    def test_answer_plan_accept():
        ans = answer_v23(brain, summary,
                         "plan survive water shelter wood axe iron furnace fire")
        assert "выполним" in ans, ans

    for name, fn in [
        ("Три канала извлечены (requires/triggers/blocks)", test_three_channels),
        ("Centrality выделяет поворотный ресурс", test_centrality_pivotal),
        ("λ-волна не пуста", test_lambda_field),
        ("ToM: заблуждение + слепая зона Колобка", test_tom_divergence),
        ("L3-принципы сформированы", test_l3_principles),
        ("Диалог: суть главы (centrality + L3)", test_answer_essence),
        ("Диалог: ошибки героя (ToM)", test_answer_tom),
        ("Диалог: отказ плана без воды (λ)", test_answer_plan_reject),
        ("Диалог: принятие полного плана", test_answer_plan_accept),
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
