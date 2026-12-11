"""Смоук-тест v20.0 — мультимодальный вход (Key-Frame + сшивка).

Запуск:  .venv\\Scripts\\python.exe tests\\test_multimodal_ingestor.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.multimodal_ingestor import make_video, key_frame_trigger, ground

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    frames = make_video()
    keys = key_frame_trigger(frames)
    transcript = [("apple", 6), ("appears", 5), ("rises", 10), ("disappears", 15)]
    nouns, verbs = ground(transcript, keys)

    def test_keyframe_compression():
        assert len(keys) < len(frames), f"ключевых {len(keys)}"

    def test_events_detected():
        assert keys == [0, 5, 10, 15], f"keys {keys}"

    def test_noun_verb_split():
        assert any(w == "apple" for w, _ in nouns)
        assert all(w != "apple" for w, _ in verbs)

    for name, fn in [
        ("Key-Frame сжимает кадры", test_keyframe_compression),
        ("События (0,5,10,15) обнаружены", test_events_detected),
        ("Объект (noun) отделён от действий (verb)", test_noun_verb_split),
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
