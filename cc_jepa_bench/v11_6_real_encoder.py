"""CC-JEPA v11.6 — Реальный энкодер + реальные картинки (CIFAR-10 + DINOv2).

Апгрейд v11.5: вместо рукописного структурного энкодера и синтетических фигур —
готовый self-supervised vision-энкодер DINOv2 (ViT-B/14) и реальный датасет
CIFAR-10 (10 классов). Механизм тот же: признаки -> кластеризация -> визуальные
прототипы -> заземление слов (3 языка).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v11_6_real_encoder.py
Первый запуск скачивает CIFAR-10 (~170 МБ) и DINOv2 (~330 МБ), затем кэширует.

Сравнение энкодеров — cc_jepa_bench/v11_7_dinov2.py.
"""

from __future__ import annotations

import os
import pickle
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v11_5_grounded import kmeans, nearest

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data")
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
ENCODER_ID = "facebook/dinov2-base"
CACHE = os.path.join(DATA_DIR, "cifar10_dinov2.npz")

CIFAR_CLASSES = [
    ("airplane", "самолёт", "飞机"),
    ("automobile", "автомобиль", "汽车"),
    ("bird", "птица", "鸟"),
    ("cat", "кот", "猫"),
    ("deer", "олень", "鹿"),
    ("dog", "собака", "狗"),
    ("frog", "лягушка", "青蛙"),
    ("horse", "лошадь", "马"),
    ("ship", "корабль", "船"),
    ("truck", "грузовик", "卡车"),
]


# ---------------------------------------------------------------- CIFAR-10
def _download_cifar10():
    os.makedirs(DATA_DIR, exist_ok=True)
    tgz = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
    if not os.path.exists(tgz):
        print(f"  скачивание CIFAR-10 ...", flush=True)
        urllib.request.urlretrieve(CIFAR_URL, tgz)
    batch_dir = os.path.join(DATA_DIR, "cifar-10-batches-py")
    if not os.path.exists(batch_dir):
        with tarfile.open(tgz, "r:gz") as t:
            t.extractall(DATA_DIR, filter="data")
    return batch_dir


def load_cifar10():
    batch_dir = _download_cifar10()
    xs, ys = [], []
    for i in range(1, 6):
        with open(os.path.join(batch_dir, f"data_batch_{i}"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"])
        ys.append(d[b"labels"])
    train_x = np.concatenate(xs).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    train_y = np.concatenate(ys).astype(np.int64)
    with open(os.path.join(batch_dir, "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    test_x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_y = np.array(d[b"labels"], dtype=np.int64)
    return train_x, train_y, test_x, test_y


# ---------------------------------------------------------------- энкодер
def load_encoder():
    import torch
    from transformers import AutoImageProcessor, AutoModel
    print(f"  загрузка энкодера ({ENCODER_ID}) ...", flush=True)
    processor = AutoImageProcessor.from_pretrained(ENCODER_ID)
    model = AutoModel.from_pretrained(ENCODER_ID).eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return model, processor


def extract_features(model, processor, images, batch_size=32):
    import torch
    from PIL import Image
    dev = next(model.parameters()).device
    feats = []
    for i in range(0, len(images), batch_size):
        batch = [Image.fromarray(img.astype(np.uint8)) for img in images[i:i + batch_size]]
        pix = processor(images=batch, return_tensors="pt")["pixel_values"].to(dev)
        with torch.no_grad():
            out = model(pix)
        feats.append(out.last_hidden_state[:, 0].cpu().numpy().astype(np.float32))
    return np.concatenate(feats)


def _subsample(labels, n_per, seed):
    rng = np.random.RandomState(seed)
    idx = []
    for c in range(10):
        ci = np.where(labels == c)[0]
        idx.append(rng.choice(ci, n_per, replace=False))
    return np.concatenate(idx)


# ---------------------------------------------------------------- заземление
class Grounding:
    def __init__(self, classes):
        self.classes = classes
        self.word_vis = {l: {} for l in range(3)}
        self.vis_word = {l: {} for l in range(3)}
        self.centroids = None

    def learn(self, features, labels, k):
        self.centroids = kmeans(features, k, np.random.RandomState(0))
        cl = nearest(self.centroids, features)
        for c, (en, ru, zh) in enumerate(self.classes):
            idx = np.where(labels == c)[0]
            proto = int(np.bincount(cl[idx]).argmax())
            for lang, w in enumerate((en, ru, zh)):
                self.word_vis[lang][w] = proto
                self.vis_word[lang][proto] = w

    def query(self, feat, lang):
        proto = int(nearest(self.centroids, feat[None, :])[0])
        return proto, self.vis_word[lang].get(proto)


def run(n_train_per=250, n_test_per=100, seed=0):
    train_x, train_y, test_x, test_y = load_cifar10()
    tr_idx = _subsample(train_y, n_train_per, seed)
    te_idx = _subsample(test_y, n_test_per, seed)

    if os.path.exists(CACHE):
        d = np.load(CACHE)
        train_f, test_f = d["train_f"], d["test_f"]
    else:
        model, processor = load_encoder()
        print(f"  признаки: train {len(tr_idx)} + test {len(te_idx)} картинок ...", flush=True)
        t0 = time.perf_counter()
        train_f = extract_features(model, processor, train_x[tr_idx])
        test_f = extract_features(model, processor, test_x[te_idx])
        feat_t = time.perf_counter() - t0
        np.savez(CACHE, train_f=train_f, test_f=test_f)
        print(f"  признаки за {feat_t:.1f} с (кэшировано)")

    g = Grounding(CIFAR_CLASSES)
    g.learn(train_f, train_y[tr_idx], k=10)

    cl = nearest(g.centroids, train_f)
    purity = 0.0
    for proto in range(10):
        idx = np.where(cl == proto)[0]
        dom = np.bincount(train_y[tr_idx][idx]).max()
        purity += dom
    purity /= len(tr_idx)

    acc = {l: 0 for l in range(3)}
    for i in range(len(test_f)):
        c = test_y[te_idx][i]
        for l in range(3):
            _, w = g.query(test_f[i], l)
            if w == CIFAR_CLASSES[c][l]:
                acc[l] += 1
    for l in acc:
        acc[l] /= len(test_f)

    return {
        "n_train": len(tr_idx), "n_test": len(te_idx),
        "purity": purity, "acc": acc, "n_protos": 10,
    }


def main():
    print("CC-JEPA v11.6 — реальный энкодер (CIFAR-10 + DINOv2)\n")
    r = run()
    print(f"[data] train={r['n_train']} test={r['n_test']}")
    print(f"[factorize] прототипов={r['n_protos']} чистота={r['purity']:.3f} "
          f"(сжатие {r['n_train'] / r['n_protos']:.0f}x)")
    print(f"[ground] картинка->слово: en={r['acc'][0]:.3f} ru={r['acc'][1]:.3f} "
          f"zh={r['acc'][2]:.3f}")


if __name__ == "__main__":
    main()
