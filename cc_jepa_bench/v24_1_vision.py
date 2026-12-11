"""CC-JEPA v24.1 — визуальный поток на CPU (Key-Frame Trigger + замороженный DINOv2).

Итерация 9 (этап «Институт», v24.0): мультимодальное сенсорное заземление без
backprop. Механизмы:

1. Декодер видеопотока: реальный (cv2/av, если доступен) или детерминированный
   синтетический генератор кадров (`make_video`) — для офлайн/CPU-тестов.
2. Key-Frame Trigger (v20.0): кадр уходит в энкодер ТОЛЬКО при значимом изменении
   сцены (разница с предыдущим ключевым кадром > порога). Статика пропускается.
3. Замороженный DINOv2 (`facebook/dinov2-small`, ViT-S/14) на CPU в eval()/no_grad:
   компактные 384-мерные визуальные дескрипторы ключевых кадров.
4. Сшивка с CognitiveCortex: визуальные прототипы заземляют текстовые узлы
   (λ -> 0), а последовательность state_A -> действие -> state_B порождает
   наблюдаемое ребро `triggers` и сверяется с книжными гипотезами.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v24_1_vision.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

DINO_SMALL = "facebook/dinov2-small"
DINO_BASE = "facebook/dinov2-base"


# ------------------------------------------------------------------ источник кадров
def _disk(img, size, cx, cy, r, color):
    for y in range(size):
        for x in range(size):
            ny, nx = y / (size - 1), x / (size - 1)
            if (nx - cx) ** 2 + (ny - cy) ** 2 <= r ** 2:
                img[y, x] = color


def make_video(n_frames=40, size=64):
    """Детерминированный синтетический поток: пусто -> объект A -> A сдвинут ->
    объект B -> пусто (дискретные скачки сцены). Возвращает список HxWx3 float32."""
    frames = []
    for t in range(n_frames):
        img = np.zeros((size, size, 3), dtype=np.float32)
        if 8 <= t < 16:
            _disk(img, size, cx=0.35, cy=0.6, r=0.28, color=(1.0, 0.0, 0.0))   # A
        elif 16 <= t < 24:
            _disk(img, size, cx=0.65, cy=0.4, r=0.28, color=(1.0, 0.0, 0.0))   # A сдвинут
        elif 24 <= t < 32:
            _disk(img, size, cx=0.5, cy=0.5, r=0.28, color=(0.0, 0.0, 1.0))    # B
        frames.append(img)
    return frames


def read_video_frames(path, max_frames=60):
    """Реальный декодер .mp4/камеры (cv2 или av); None, если библиотек нет."""
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame.astype(np.float32) / 255.0)
        cap.release()
        return frames if frames else None
    except Exception:
        pass
    try:
        import av
        frames = []
        with av.open(path) as c:
            for frame in c.decode(video=0):
                if len(frames) >= max_frames:
                    break
                frames.append(frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
        return frames if frames else None
    except Exception:
        return None


# ---------------------------------------------------------------- Key-Frame Trigger
def key_frame_trigger(frames, thr=0.05):
    """Индексы ключевых кадров (событий). Статичные кадры пропускаются: порог —
    по средней абсолютной разнице с последним принятым ключевым кадром."""
    if not frames:
        return []
    keys = [0]
    prev = frames[0].astype(np.float32)
    for t in range(1, len(frames)):
        diff = np.abs(frames[t] - prev).mean()
        if diff > thr:
            keys.append(t)
            prev = frames[t].astype(np.float32)
    return keys


# ------------------------------------------------------------------ замороженный DINOv2
def load_dinov2(model_id=DINO_SMALL):
    """Замороженный DINOv2 на CPU в eval(). Возвращает (model, processor) или
    (None, None) при отсутствии сети/весов (fallback — pixel_features)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    for mid in (model_id, DINO_BASE):
        try:
            model = AutoModel.from_pretrained(mid)
            model.eval()
            for p in model.parameters():
                p.requires_grad = False
            processor = AutoImageProcessor.from_pretrained(mid)
            return model, processor
        except Exception:
            continue
    return None, None


def encode_frames(model, processor, frames, batch_size=8):
    """CLS-дескрипторы ключевых кадров (no_grad, CPU). frames: список HxWx3."""
    import torch
    from PIL import Image
    imgs = [Image.fromarray((f * 255).astype(np.uint8)) for f in frames]
    feats = []
    for i in range(0, len(imgs), batch_size):
        batch = imgs[i:i + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs).last_hidden_state[:, 0, :]  # CLS
        feats.append(out.detach().cpu().numpy())
    if not feats:
        return np.zeros((0, 384), dtype=np.float32)
    return np.concatenate(feats, axis=0)


def pixel_features(frames):
    """Офлайн-fallback (без DINOv2): детерминированный дескриптор из статистики
    пикселей (яркость + цветоканалы по сетке 4x4)."""
    feats = []
    for f in frames:
        h, w, c = f.shape
        gh, gw = max(1, h // 4), max(1, w // 4)
        vec = []
        for gy in range(0, h, gh):
            for gx in range(0, w, gw):
                cell = f[gy:gy + gh, gx:gx + gw]
                vec.append(cell.mean(axis=(0, 1)))
        vec.append(f.mean(axis=(0, 1)))
        feats.append(np.concatenate(vec))
    return np.array(feats, dtype=np.float32)


def cosine(a, b):
    a, b = a.reshape(-1), b.reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(a @ b / (na * nb))


# ---------------------------------------------------------------- кросс-модальная сшивка
def ground_sequence(cortex, frame_labels, transitions):
    """Заземлить визуальные прототипы на узлы и наблюдать переходы.

    frame_labels: dict {индекс_кадра: имя_узла}; transitions: [(state_a, state_b)].
    Возвращает список исходов observe_transition.
    """
    for k, node in frame_labels.items():
        cortex.ground_visual(node, proto_id=k)
    outcomes = [cortex.observe_transition(a, b) for a, b in transitions]
    return outcomes


class VisualStream:
    """Key-Frame Trigger + DINOv2 + заземление — одной обёрткой."""

    def __init__(self, model_id=DINO_SMALL):
        self.model, self.processor = load_dinov2(model_id)
        self.n_keyframes = 0
        self.n_processed = 0

    def process(self, frames):
        """(keys, feats): отфильтровать статику и закодировать ключевые кадры."""
        keys = key_frame_trigger(frames)
        self.n_keyframes = len(keys)
        self.n_processed = len(frames)
        key_frames = [frames[k] for k in keys]
        if self.model is not None:
            feats = encode_frames(self.model, self.processor, key_frames)
        else:
            feats = pixel_features(key_frames)
        return keys, feats


def main():
    print("CC-JEPA v24.1 — визуальный поток на CPU (Key-Frame + DINOv2 + сшивка)\n")

    frames = make_video(n_frames=40)
    keys = key_frame_trigger(frames)
    skip = 1.0 - len(keys) / len(frames)
    print(f"  кадров {len(frames)} -> ключевых {len(keys)} "
          f"(пропущено статики {skip:.0%})")

    t0 = time.perf_counter()
    stream = VisualStream()
    keys2, feats = stream.process(frames)
    dt = time.perf_counter() - t0
    print(f"  DINOv2 {'(CPU, frozen)' if stream.model else '(fallback: пиксельные признаки)'}: "
          f"{len(feats)} дескрипторов {feats.shape[1]}-мерных за {dt:.2f} с")

    # заземление + переход
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    cortex = CognitiveCortex()
    # книга: «красный объект порождает синий» (гипотеза)
    cortex.add_world("red_object", "triggers", "blue_object")
    frame_labels = {keys[1]: "red_object", keys[-2]: "blue_object"}
    outcomes = ground_sequence(cortex, frame_labels, [("red_object", "blue_object")])
    print(f"  заземлено узлов: {len(cortex.visual_grounded)}, "
          f"переход: {outcomes}")
    print(f"  visual_lambda: {cortex.visual_lambda}")


if __name__ == "__main__":
    main()
