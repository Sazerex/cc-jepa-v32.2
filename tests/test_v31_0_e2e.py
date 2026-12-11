"""Смоук-тест v31.0 — финальный сквозной прогон (книга + видео + аудио -> 12-канальный граф -> диалог).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v31_0_e2e.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.curriculum_feeder import fetch_real_text
from cc_jepa_bench.v23_6_smart_extractor import SmartReader, clean_text, extract_ontology
from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.curriculum_feeder import Brain
from cc_jepa_bench.v29_0_multimodal import AnalogyMiner, RecursiveTheoryOfMind
from cc_jepa_bench.v30_0_multimodal_bridge import (
    MultimodalSceneBridge, make_scene, explain_analogy,
)
from cc_jepa_bench.v27_4_avatar_dialog import answer_avatar
from cc_jepa_bench.v27_2_affect import AssociativeAffectEngine
from cc_jepa_bench.v27_5_inference import ActiveInference

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- текст (книга) ---
    text = fetch_real_text("wikisource", "Колобок")
    reader = SmartReader()
    ctx_text = CognitiveCortex()
    ctx_text.set_book("Колобок")
    if text:
        for e in reader.read(clean_text(text), doc_id="Колобок"):
            if e.get("y"):
                ctx_text.add_world(e["x"], e["c"], e["y"], surface=e.get("surface"))
        for x, c, y in extract_ontology(clean_text(text)):
            ctx_text.add_ontology_edge(x, c, y)
    ctx_text.consolidate()

    def test_book_ontology():
        assert text and len(ctx_text.causal_edges) > 0, "текст не прочитан"

    # --- мультимодальная сцена ---
    bridge = MultimodalSceneBridge()
    vid = bridge.ingest_video(make_scene(n_frames=6))
    bridge.ingest_audio([(0, 2, "мяч движется к стене")])

    def test_scene_lambda():
        assert vid["collision"]["collision"] is True
        assert vid["collision"]["lambda"] > 0.5

    def test_dinov2_encoder():
        # DINOv2 используется (или корректный fallback)
        assert bridge.encoder is not None or bridge.frame_feats is None
        assert bridge.n_keyframes >= 1

    # --- аналогия ---
    graphs = {
        "физика": [("тепло", "triggers", "поток", {"trend": 1}),
                   ("поток", "triggers", "передача", {"trend": 1})],
        "биология": [("кровь", "triggers", "поток", {"trend": 1}),
                     ("поток", "triggers", "циркуляция", {"trend": 1})],
        "экономика": [("деньги", "triggers", "поток", {"trend": 1}),
                      ("поток", "triggers", "оборот", {"trend": 1})],
    }
    analogies = AnalogyMiner().find_analogies(graphs)

    def test_natural_analogy():
        phrase = explain_analogy(analogies, graphs)
        assert "По принципу работы это похоже" in phrase
        assert "запускает" in phrase and "в итоге приводит к" in phrase, phrase
        assert "ведёт к ведёт к" not in phrase  # нет повтора связок

    # --- рекурсивный ToM ---
    tom = RecursiveTheoryOfMind()
    tom.second_order("Анна", "Борис", "мяч в корзине")
    tom.third_order("Вера", "Анна", "Борис", "мяч в корзине")

    def test_recursive_tom():
        assert tom.max_order() == 3

    # --- живой диалог (L1-L4) + Active Inference ---
    brain = Brain()
    for x, c, y in ctx_text.causal_edges:
        brain.add(x, c, y)

    def test_dialogue():
        affect = AssociativeAffectEngine()
        a1 = answer_avatar(ctx_text, brain, "В чём суть прочитанного?", affect)
        assert "В центре истории" in a1, a1  # L1
        qs = ActiveInference().questions(ctx_text)
        assert isinstance(qs, list)  # система задаёт вопросы

    for name, fn in [
        ("Книга: чтение + онтология", test_book_ontology),
        ("Сцена: столкновение -> λ", test_scene_lambda),
        ("DINOv2-энкодер / fallback", test_dinov2_encoder),
        ("Естественная аналогия", test_natural_analogy),
        ("Рекурсивный ToM 3-го порядка", test_recursive_tom),
        ("Живой диалог L1 + Active Inference", test_dialogue),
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
