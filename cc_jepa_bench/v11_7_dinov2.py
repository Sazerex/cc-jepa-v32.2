"""CC-JEPA v11.7 — сравнение энкодеров (CLIP vs DINOv2) на заземлении.

Тот же механизм (признаки -> k-means -> прототипы -> слово), только другой
энкодер. Показывает, как качество энкодера влияет на точность заземления.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v11_7_dinov2.py
Первый запуск скачивает DINOv2 (~330 МБ), затем кэширует признаки.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v11_6_real_encoder import (
    CACHE, load_cifar10, _subsample, CIFAR_CLASSES, kmeans, nearest,
)

DINO_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "cifar10_dinov2.npz")
DINO_ID = "facebook/dinov2-base"


def extract_dinov2(model, processor, images, batch_size=32):
    import torch
    from PIL import Image
    feats = []
    for i in range(0, len(images), batch_size):
        batch = [Image.fromarray(x.astype(np.uint8)) for x in images[i:i + batch_size]]
        pix = processor(images=batch, return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            out = model(pix)
        feats.append(out.last_hidden_state[:, 0].numpy().astype(np.float32))
    return np.concatenate(feats)


def evaluate(train_f, test_f, train_y, test_y, k):
    cent = kmeans(train_f, k, np.random.RandomState(0))
    cl = nearest(cent, train_f)
    cl2cls = {}
    for p in range(k):
        idx = np.where(cl == p)[0]
        if len(idx):
            cl2cls[p] = np.bincount(train_y[idx]).argmax()
    tcl = nearest(cent, test_f)
    ok = sum(1 for i in range(len(test_f)) if cl2cls.get(tcl[i]) == test_y[i])
    cat_idx = np.where(test_y == 3)[0]
    cat_ok = sum(1 for i in cat_idx if cl2cls.get(tcl[i]) == 3)
    return ok / len(test_f), cat_ok / max(len(cat_idx), 1)


def main():
    train_x, train_y, test_x, test_y = load_cifar10()
    tr_idx = _subsample(train_y, 250, 0)
    te_idx = _subsample(test_y, 100, 0)

    if os.path.exists(DINO_CACHE):
        d = np.load(DINO_CACHE)
        din_f = d["train_f"]; din_t = d["test_f"]
        print("  DINOv2-признаки из кэша")
    else:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        print(f"  загрузка {DINO_ID} ...", flush=True)
        processor = AutoImageProcessor.from_pretrained(DINO_ID)
        model = AutoModel.from_pretrained(DINO_ID).eval()
        print("  извлечение признаков ...", flush=True)
        din_f = extract_dinov2(model, processor, train_x[tr_idx])
        din_t = extract_dinov2(model, processor, test_x[te_idx])
        np.savez(DINO_CACHE, train_f=din_f, test_f=din_t)

    # CLIP (из кэша) для сравнения
    d = np.load(CACHE)
    clip_f, clip_t = d["train_f"], d["test_f"]

    tr_y = train_y[tr_idx]; te_y = test_y[te_idx]

    print("\n| энкодер | k | точность | cat |")
    print("|---|---|---|---|")
    for k in (10, 20):
        a, c = evaluate(clip_f, clip_t, tr_y, te_y, k)
        print(f"| CLIP-B/32 | {k} | {a:.3f} | {c:.2f} |")
    for k in (10, 20):
        a, c = evaluate(din_f, din_t, tr_y, te_y, k)
        print(f"| DINOv2-B/14 | {k} | {a:.3f} | {c:.2f} |")


if __name__ == "__main__":
    main()
