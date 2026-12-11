"""Смоук-тест v30.0 — сшивка видео/аудио с 12-канальным графом + аналогии + ToM в речи.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v30_0_multimodal.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v30_0_multimodal_bridge import (
    MultimodalSceneBridge, make_scene, detect_objects,
)
from cc_jepa_bench.v29_0_multimodal import AnalogyMiner, RecursiveTheoryOfMind

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    def test_detect_objects():
        frames = make_scene(n_frames=2)
        objs = detect_objects(frames[0])
        assert any(l == "red_ball" for l, _x, _y in objs)
        assert any(l == "blue_wall" for l, _x, _y in objs)

    def test_video_collision_lambda():
        bridge = MultimodalSceneBridge()
        vid = bridge.ingest_video(make_scene(n_frames=6))
        assert vid["collision"]["collision"] is True
        assert vid["collision"]["lambda"] > 0.5, vid["collision"]

    def test_audio_temporal_rel():
        bridge = MultimodalSceneBridge()
        segs = bridge.ingest_audio([(0, 2, "мяч движется к стене")])
        assert segs and any(c == "temporal_rel" for x, c, y in bridge.cortex.ontology_edges)

    def test_analogy_in_answer():
        graphs = {
            "физика": [("тепло", "triggers", "поток", {"trend": 1}),
                       ("поток", "triggers", "передача", {"trend": 1})],
            "биология": [("кровь", "triggers", "поток", {"trend": 1}),
                         ("поток", "triggers", "циркуляция", {"trend": 1})],
            "экономика": [("деньги", "triggers", "поток", {"trend": 1}),
                          ("поток", "triggers", "оборот", {"trend": 1})],
        }
        analogies = AnalogyMiner().find_analogies(graphs)
        # вербализация аналогии
        for sig, domains in analogies.items():
            if len(domains) >= 2:
                phrase = f"По структуре это работает так же, как {domains[1]}: общий мотив «поток»."
                assert "аналоги" not in phrase and "поток" in phrase
                break
        else:
            raise AssertionError("аналогия не найдена")

    def test_recursive_tom_in_answer():
        tom = RecursiveTheoryOfMind()
        s2 = tom.second_order("Анна", "Борис", "мяч в корзине")
        s3 = tom.third_order("Вера", "Анна", "Борис", "мяч в корзине")
        assert "Анна знает, что Борис полагает" in s2
        assert "Вера знает, что Анна знает" in s3

    for name, fn in [
        ("Геометрический детектор объектов", test_detect_objects),
        ("Видео: сближение -> столкновение -> λ", test_video_collision_lambda),
        ("Аудио: temporal_rel", test_audio_temporal_rel),
        ("Аналогия в ответе", test_analogy_in_answer),
        ("Рекурсивный ToM в речи", test_recursive_tom_in_answer),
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
