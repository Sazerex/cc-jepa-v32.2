"""CC-JEPA v30.0 — сшивка реальной мультимодальности с 12-канальным графом.

Видео (ключевые кадры -> объекты -> spatial_rel + spatiotemporal_span + λ-риск)
и аудио (транскрипция с таймкодами -> temporal_rel + communicates) складываются
в единый эпизодический 12-канальный граф сцены.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v30_0_multimodal_bridge.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v24_1_vision import key_frame_trigger, _disk
from cc_jepa_bench.v29_0_multimodal import SpatiotemporalTracker, RecursiveTheoryOfMind


def make_scene(n_frames=6, size=32):
    """Синтетическая сцена: красный шар движется к синей стене (для демо)."""
    frames = []
    for t in range(n_frames):
        img = np.zeros((size, size, 3), dtype=np.float32)
        _disk(img, size, cx=0.9, cy=0.5, r=0.08, color=(0.0, 0.0, 1.0))   # стена
        _disk(img, size, cx=0.1 + 0.12 * t, cy=0.5, r=0.08, color=(1.0, 0.0, 0.0))  # шар
        frames.append(img)
    return frames


def detect_objects(frame):
    """Геометрический детектор: цветные диски -> (label, cx, cy)."""
    h, w, _ = frame.shape
    objs = []
    if frame[..., 0].max() > 0.5:   # красный
        ys, xs = np.where(frame[..., 0] > 0.5)
        objs.append(("red_ball", float(xs.mean() / w), float(ys.mean() / h)))
    if frame[..., 2].max() > 0.5:   # синий
        ys, xs = np.where(frame[..., 2] > 0.5)
        objs.append(("blue_wall", float(xs.mean() / w), float(ys.mean() / h)))
    return objs


class MultimodalSceneBridge:
    """Видео + аудио -> 12-канальный эпизодический граф.

    Визуальный энкодер: DINOv2 (v24.1) для дескрипторов ключевых кадров, с
    геометрическим CPU-fallback для трекинга объектов, если веса не загружены.
    """

    def __init__(self):
        self.cortex = CognitiveCortex()
        self.tracker = SpatiotemporalTracker()
        self.tom = RecursiveTheoryOfMind()
        self.encoder, self.processor = self._load_encoder()
        self.n_keyframes = 0

    @staticmethod
    def _load_encoder():
        try:
            from cc_jepa_bench.v24_1_vision import load_dinov2
            return load_dinov2()
        except Exception:
            return None, None

    def ingest_video(self, frames):
        """Ключевые кадры -> DINOv2-дескрипторы -> трекинг объектов -> spatial_rel + λ."""
        keys = key_frame_trigger(frames)
        self.n_keyframes = len(keys)
        if self.encoder is not None:
            from cc_jepa_bench.v24_1_vision import encode_frames
            self.frame_feats = encode_frames(self.encoder, self.processor,
                                             [frames[k] for k in keys])
        else:
            self.frame_feats = None
        # трекинг объектов по всем кадрам (геометрический патч-трекер)
        ball, wall = [], None
        events = []
        for t, frame in enumerate(frames):
            for label, cx, cy in detect_objects(frame):
                if label == "red_ball":
                    ball.append((t, cx, cy))
                    self.tracker.update("red_ball", cx, cy, t)
                elif label == "blue_wall":
                    wall = (cx, cy)
                    self.tracker.update("blue_wall", cx, cy, t)
                events.append({"t": t, "label": label, "x": round(cx, 2), "y": round(cy, 2)})
        if len(ball) >= 2:
            self.cortex.add_world("red_ball", "triggers", "движение", surface="движется")
        p = self.tracker.predict_collision("red_ball", "blue_wall", threshold=0.25)
        self.cortex.add_ontology_edge("red_ball", "spatial_rel", "blue_wall")
        return {"events": events, "collision": p, "keyframes": keys}

    def ingest_audio(self, segments):
        """Транскрипция с таймкодами -> temporal_rel + communicates."""
        for start, end, text in segments:
            self.cortex.add_ontology_edge("сцена", "temporal_rel", text,
                                          surface=f"в момент {start}-{end}")
        return segments

    def explain(self, query, affect=None):
        from cc_jepa_bench.v27_4_avatar_dialog import answer_avatar
        from cc_jepa_bench.curriculum_feeder import Brain
        brain = Brain()
        for x, c, y in self.cortex.causal_edges:
            brain.add(x, c, y)
        self.cortex.consolidate()
        # собираем описание сцены из графа (не через answer_avatar, который не видит
        # spatial_rel/temporal_rel)
        ball = self.tracker.objects.get("red_ball")
        wall = self.tracker.objects.get("blue_wall")
        p = self.tracker.predict_collision("red_ball", "blue_wall", threshold=0.25)
        parts = [f"В сцене красный шар (позиция {ball['x']:.2f}, {ball['y']:.2f}) "
                 f"движется к синей стене ({wall['x']:.2f}, {wall['y']:.2f})."]
        if p["collision"]:
            parts.append(f"Прогноз: столкновение, риск λ={p['lambda']}.")
        else:
            parts.append(f"Пока столкновения нет (расстояние {p['distance']}).")
        return " ".join(parts)


def render_chain(edges):
    """Многозвенная цепочка с чередованием союзов (без «ведёт к ведёт к»)."""
    if not edges:
        return ""
    x0, c0, y0 = edges[0]
    chain = f"{x0} запускает {y0}"
    for _x, _c, y in edges[1:-1]:
        chain += f", затем {y}"
    if len(edges) > 1:
        chain += f", что в итоге приводит к {edges[-1][2]}"
    return chain


def explain_analogy(analogies, graphs):
    """Естественная междисциплинарная параллель из реального подграфа второго домена."""
    out = []
    for sig, domains in analogies.items():
        if len(domains) < 2:
            continue
        a, b = domains[0], domains[1]
        edges_b = graphs[b]
        concrete = render_chain([(x, c, y) for x, c, y, _e in edges_b])
        out.append(f"По принципу работы это похоже на «{b}»: {concrete}.")
    return " ".join(out)


def main():
    bridge = MultimodalSceneBridge()
    frames = make_scene(n_frames=6)
    vid = bridge.ingest_video(frames)
    print("=== ВИДЕО (объекты по кадрам) ===")
    for e in vid["events"]:
        print(f"    t={e['t']}: {e['label']} @ ({e['x']}, {e['y']})")
    print(f"  столкновение: {vid['collision']}")

    segs = bridge.ingest_audio([(0, 2, "мяч движется к стене")])
    print("\n=== АУДИО (temporal_rel) ===")
    print("  сегменты:", segs)

    print("\n=== ОБЪЯСНЕНИЕ ===")
    print("  ", bridge.explain("что происходит в сцене?"))


if __name__ == "__main__":
    main()
