"""CC-JEPA v11.5 — «Пробная заземлённая среда» (слово = узел, заземлённый в опыт).

Символическое заземление (symbol grounding) без backprop, без корпуса, CPU-only:

  Картинка          -> структурный энкодер (цвет+форма+раскладка) -> вектор
  Векторы           -> кластеризация -> визуальные прототипы (L1-факторизация)
  Слово-подпись     -> узел-ярлык, привязанный к прототипу (трёхъязычно)
  Понимание         -> картинка активирует прототип -> слово (любой язык)
  Новый язык        -> O(1) ярлык на тот же прототип, без переобучения

«Учебник» (не корпус): ~50 понятий, каждое — параметрическая визуальная
сигнатура (форма+цвет) либо нарисованная композиция, с подписью на трёх языках.
Инварианты: без backprop, без координат/сетки, без хардкода «слово -> признак».
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np


# -------------------------------------------------------------------- лексика
SHAPES = [
    ("disk", "диск", "圆盘"),
    ("square", "квадрат", "正方形"),
    ("triangle", "треугольник", "三角形"),
    ("star", "звезда", "星形"),
    ("ring", "кольцо", "圆环"),
    ("hexagon", "шестиугольник", "六边形"),
    ("cross", "крест", "十字形"),
    ("diamond", "ромб", "菱形"),
    ("bar", "полоса", "横条"),
    ("pillar", "столб", "竖条"),
]

COLORS = [
    ("red", "красный", "红色"),
    ("green", "зелёный", "绿色"),
    ("blue", "синий", "蓝色"),
    ("yellow", "жёлтый", "黄色"),
    ("cyan", "голубой", "青色"),
    ("magenta", "пурпурный", "品红色"),
    ("orange", "оранжевый", "橙色"),
    ("purple", "фиолетовый", "紫色"),
]

# Нарисованные «естественные» понятия: (ключ, en, ru, zh)
NATURAL = [
    ("apple", "apple", "яблоко", "苹果"),
    ("sun", "sun", "солнце", "太阳"),
    ("moon", "moon", "луна", "月亮"),
    ("banana", "banana", "банан", "香蕉"),
    ("tree", "tree", "дерево", "树"),
]

LANGS = ("en", "ru", "zh")

# Четвёртый язык (демонстрация O(1)-добавления): немецкий
SHAPES_DE = {
    "disk": "Scheibe", "square": "Quadrat", "triangle": "Dreieck",
    "star": "Stern", "ring": "Ring", "hexagon": "Sechseck",
    "cross": "Kreuz", "diamond": "Raute", "bar": "Balken", "pillar": "Säule",
}
COLORS_DE = {
    "red": "rot", "green": "grün", "blue": "blau", "yellow": "gelb",
    "cyan": "cyan", "magenta": "magenta", "orange": "orange", "purple": "violett",
}
NATURAL_DE = {
    "apple": "Apfel", "sun": "Sonne", "moon": "Mond",
    "banana": "Banane", "tree": "Baum",
}

RGB = {
    "red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0), "cyan": (0.0, 1.0, 1.0), "magenta": (1.0, 0.0, 1.0),
    "orange": (1.0, 0.5, 0.0), "purple": (0.5, 0.0, 1.0),
    "brown": (0.55, 0.27, 0.07), "white": (1.0, 1.0, 1.0),
}


@dataclass(frozen=True)
class Concept:
    idx: int
    key: str
    words: tuple[str, str, str]  # (en, ru, zh)


def build_concepts(n_geo: int = 45) -> list[Concept]:
    """Собрать «учебник»: n_geo геометрических + 5 естественных понятий."""
    concepts: list[Concept] = []
    geo = []
    for sh in SHAPES:
        for col in COLORS:
            geo.append((sh, col))
    geo = geo[:n_geo]
    idx = 0
    for (sh_en, sh_ru, sh_zh), (col_en, col_ru, col_zh) in geo:
        words = (f"{col_en} {sh_en}", f"{col_ru} {sh_ru}", f"{col_zh}{sh_zh}")
        concepts.append(Concept(idx, f"{col_en}:{sh_en}", words))
        idx += 1
    for key, en, ru, zh in NATURAL:
        concepts.append(Concept(idx, key, (en, ru, zh)))
        idx += 1
    return concepts


# ------------------------------------------------------------ отрисовка форм
def _point_in_polygon(xx, yy, verts):
    inside = np.zeros_like(xx, dtype=bool)
    xj, yj = verts[-1]
    for xi, yi in verts:
        cond = ((yi > yy) != (yj > yy)) & (
            xx < (xj - xi) * (yy - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        xj, yj = xi, yi
    return inside


def _disk(xx, yy, r=0.7):
    return (xx * xx + yy * yy) <= r * r


def _square(xx, yy, s=0.6):
    return (np.abs(xx) <= s) & (np.abs(yy) <= s)


def _triangle(xx, yy):
    y1, y2, halfw = 0.7, -0.6, 0.7
    t = (yy - y1) / (y2 - y1)
    w = halfw * t
    return (yy >= y2) & (yy <= y1) & (np.abs(xx) <= w)


def _star(xx, yy):
    n = 5
    verts = []
    for i in range(n):
        a_out = -math.pi / 2 + i * 2 * math.pi / n
        a_in = a_out + math.pi / n
        verts.append((0.75 * math.cos(a_out), 0.75 * math.sin(a_out)))
        verts.append((0.36 * math.cos(a_in), 0.36 * math.sin(a_in)))
    return _point_in_polygon(xx, yy, verts)


def _ring(xx, yy):
    r = np.sqrt(xx * xx + yy * yy)
    return (r <= 0.75) & (r >= 0.4)


def _hexagon(xx, yy):
    verts = [(0.65 * math.cos(a), 0.65 * math.sin(a)) for a in
             [0, math.pi / 3, 2 * math.pi / 3, math.pi, 4 * math.pi / 3, 5 * math.pi / 3]]
    return _point_in_polygon(xx, yy, verts)


def _crescent(xx, yy):
    r = np.sqrt(xx * xx + yy * yy)
    rs = np.sqrt((xx + 0.35) ** 2 + yy * yy)
    return (r <= 0.7) & (rs >= 0.7)


def _cross(xx, yy):
    return ((np.abs(xx) <= 0.25) | (np.abs(yy) <= 0.25)) & \
        (np.abs(xx) <= 0.7) & (np.abs(yy) <= 0.7)


def _diamond(xx, yy):
    return np.abs(xx) + np.abs(yy) <= 0.7


def _bar(xx, yy):
    return (np.abs(yy) <= 0.25) & (np.abs(xx) <= 0.75)


def _pillar(xx, yy):
    return (np.abs(xx) <= 0.25) & (np.abs(yy) <= 0.75)


SHAPE_MASKS = {
    "disk": _disk, "square": _square, "triangle": _triangle, "star": _star,
    "ring": _ring, "hexagon": _hexagon, "cross": _cross, "diamond": _diamond,
    "bar": _bar, "pillar": _pillar,
}


def _fill(img, mask, rgb):
    img[mask] = rgb


def _render_natural(key, xx, yy, img):
    if key == "apple":
        _fill(img, (xx / 0.52) ** 2 + (yy / 0.65) ** 2 <= 1.0, RGB["red"])
        _fill(img, (np.abs(xx) <= 0.09) & (yy >= 0.5) & (yy <= 0.85), RGB["brown"])
        _fill(img, _disk(xx - 0.32, yy - 0.55, 0.22), RGB["green"])
    elif key == "sun":
        _fill(img, _disk(xx, yy, 0.35), RGB["yellow"])
        r = np.sqrt(xx * xx + yy * yy)
        _fill(img, (r >= 0.45) & (r <= 0.62), RGB["orange"])
    elif key == "moon":
        _fill(img, _crescent(xx, yy), RGB["white"])
    elif key == "banana":
        r = np.sqrt(xx * xx + yy * yy)
        rs = np.sqrt((xx + 0.35) ** 2 + yy * yy)
        mask = (r <= 0.7) & (rs >= 0.7)
        _fill(img, mask, RGB["yellow"])
        _fill(img, _disk(xx - 0.55, yy + 0.45, 0.14) & mask, RGB["brown"])
        _fill(img, _disk(xx - 0.55, yy - 0.45, 0.14) & mask, RGB["brown"])
    elif key == "tree":
        _fill(img, (np.abs(xx) <= 0.18) & (yy >= -0.8) & (yy <= 0.0), RGB["brown"])
        _fill(img, _disk(xx, yy - 0.05, 0.5), RGB["green"])


def render(key, xx, yy):
    img = np.zeros((xx.shape[0], xx.shape[1], 3), dtype=np.float32)
    if ":" in key:
        col_key, sh_key = key.split(":", 1)
        _fill(img, SHAPE_MASKS[sh_key](xx, yy), RGB[col_key])
    else:
        _render_natural(key, xx, yy, img)
    return img


def draw_concept(key, size=32, rng=None, jitter=0.05):
    """Нарисовать экземпляр понятия с лёгким сдвигом/масштабом/шумом."""
    rng = rng or np.random
    ax = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(ax, ax)
    dx = rng.uniform(-jitter, jitter)
    dy = rng.uniform(-jitter, jitter)
    sc = rng.uniform(1 - 0.5 * jitter, 1 + 0.5 * jitter)
    img = render(key, xx * sc + dx, yy * sc + dy)
    img = img + rng.normal(0.0, 0.01, img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


# ------------------------------------------------------------------- энкодер
def extract_features(img):
    """Структурный энкодер «глаза»: цвет (24) + форма-граница (12) +
    раскладка (144) + Hu-моменты (7).

    Форма считается по бинарной маске переднего плана — инвариантна к цвету,
    поэтому «красный диск» и «синий диск» различаются цветом, а «красный диск»
    и «красный квадрат» — формой.
    """
    h, w = img.shape[:2]

    color = np.concatenate([
        np.histogram(img[..., c], bins=8, range=(0, 1))[0] / (h * w)
        for c in range(3)
    ])  # 24

    mask = (img.max(axis=2) > 0.1).astype(np.float32)
    gy, gx = np.gradient(mask)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    edge = np.histogram(ang, bins=12, range=(-math.pi, math.pi), weights=mag)[0]
    edge = edge / (edge.sum() + 1e-9)  # 12

    spatial = _block_down(mask, 12).flatten()  # 144
    spatial = spatial / (spatial.sum() + 1e-9)

    hu = _hu_moments(mask)  # 7

    return np.concatenate([color, edge, spatial, hu]).astype(np.float32)


def _hu_moments(mask):
    """7 Hu-инвариантов формы (перенос/масштаб/поворот) по бинарной маске.

    Различает «звезду» (вогнутая) от «шестиугольника» (выпуклый) по моментам
    высших порядков; устойчив к джиттеру позиции/масштаба.
    """
    m00 = mask.sum()
    if m00 == 0:
        return np.zeros(7, dtype=np.float32)
    h, w = mask.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = (x * mask).sum() / m00
    cy = (y * mask).sum() / m00
    xc = x - cx
    yc = y - cy

    def mu(p, q):
        return (xc ** p * yc ** q * mask).sum()

    mu20, mu02, mu11 = mu(2, 0), mu(0, 2), mu(1, 1)
    mu30, mu03 = mu(3, 0), mu(0, 3)
    mu21, mu12 = mu(2, 1), mu(1, 2)

    n2 = m00 ** 2.0
    n25 = m00 ** 2.5
    e20, e02, e11 = mu20 / n2, mu02 / n2, mu11 / n2
    e30, e03 = mu30 / n25, mu03 / n25
    e21, e12 = mu21 / n25, mu12 / n25

    h1 = e20 + e02
    h2 = (e20 - e02) ** 2 + 4 * e11 ** 2
    h3 = (e30 - 3 * e12) ** 2 + (3 * e21 - e03) ** 2
    h4 = (e30 + e12) ** 2 + (e21 + e03) ** 2
    h5 = (e30 - 3 * e12) * (e30 + e12) * ((e30 + e12) ** 2 - 3 * (e21 + e03) ** 2) \
        + (3 * e21 - e03) * (e21 + e03) * (3 * (e30 + e12) ** 2 - (e21 + e03) ** 2)
    h6 = (e20 - e02) * ((e30 + e12) ** 2 - (e21 + e03) ** 2) \
        + 4 * e11 * (e30 + e12) * (e21 + e03)
    h7 = (3 * e21 - e03) * (e30 + e12) * ((e30 + e12) ** 2 - 3 * (e21 + e03) ** 2) \
        - (e30 - 3 * e12) * (e21 + e03) * (3 * (e30 + e12) ** 2 - (e21 + e03) ** 2)

    vals = np.array([h1, h2, h3, h4, h5, h6, h7], dtype=np.float32)
    return np.sign(vals) * np.log1p(np.abs(vals))


def _block_down(a, n):
    h, w = a.shape
    bh, bw = h // n, w // n
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            out[i, j] = a[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw].mean()
    return out


# ------------------------------------------------------------------- кластер
class PrototypeMemory:
    """Визуальные прототипы (L1) + трёхъязычное заземление слов."""

    def __init__(self):
        self.centroids = None       # (k, d)
        self.word_index = {}        # lang -> {word: proto_id}
        self.proto_words = {}       # proto_id -> {lang: word}
        self.key_proto = {}         # ключ понятия -> proto_id
        self.representative = {}    # proto_id -> изображение-эталон

    def factorize(self, features, k, rng, iters=30):
        self.centroids = kmeans(features, k, rng, iters)

    def assign(self, features):
        return nearest(self.centroids, features)

    def ground(self, concepts, n_per, labels, images):
        """Привязать каждое слово-подпись к прототипу (по большинству образцов)."""
        for lang in LANGS:
            self.word_index[lang] = {}
        for c in concepts:
            lo, hi = c.idx * n_per, (c.idx + 1) * n_per
            proto = int(np.bincount(labels[lo:hi]).argmax())
            self.key_proto[c.key] = proto
            for i, lang in enumerate(LANGS):
                self.word_index[lang][c.words[i]] = proto
                self.proto_words.setdefault(proto, {})[lang] = c.words[i]
            self.representative.setdefault(proto, images[c.idx])

    def query_image(self, img, lang="en"):
        f = extract_features(img)[None, :]
        proto = int(nearest(self.centroids, f)[0])
        word = self.proto_words.get(proto, {}).get(lang)
        return proto, word

    def query_word(self, word, lang):
        proto = self.word_index[lang].get(word)
        if proto is None:
            return None, None
        return proto, self.representative.get(proto)

    def add_language(self, words_by_key, lang):
        """O(1) добавление языка: новые ярлыки на существующие прототипы."""
        t0 = time.perf_counter()
        self.word_index[lang] = {}
        n = 0
        for key, word in words_by_key.items():
            proto = self.key_proto.get(key)
            if proto is not None:
                self.word_index[lang][word] = proto
                self.proto_words[proto][lang] = word
                n += 1
        return time.perf_counter() - t0, n


def nearest(centroids, X):
    d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1)


def kmeans(X, k, rng, iters=30, restarts=5):
    best_centers, best_cost = None, float("inf")
    for _ in range(restarts):
        centers = _kmeans_once(X, k, rng, iters)
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        cost = d2.min(axis=1).sum()
        if cost < best_cost:
            best_cost = cost
            best_centers = centers
    return best_centers


def _kmeans_once(X, k, rng, iters=30):
    n = X.shape[0]
    idx = int(rng.randint(n))
    centers = [X[idx].copy()]
    for _ in range(k - 1):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(axis=2),
                    axis=1)
        p = d2 / (d2.sum() + 1e-9)
        cum = np.cumsum(p)
        r = rng.random()
        centers.append(X[int(np.searchsorted(cum, r))].copy())
    centers = np.array(centers)
    for _ in range(iters):
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        new = np.array([X[labels == c].mean(axis=0) if (labels == c).any()
                        else X[int(rng.randint(n))].copy() for c in range(k)])
        if np.allclose(new, centers):
            centers = new
            break
        centers = new
    return centers


def generate_dataset(concepts, n_per, size=32, seed=0):
    """Нарисовать «учебник»: n_per образцов на понятие + эталон-картинку."""
    rng = np.random.RandomState(seed)
    images = {}
    all_imgs = []
    for c in concepts:
        for i in range(n_per):
            img = draw_concept(c.key, size=size, rng=rng)
            all_imgs.append(img)
            if i == 0:
                images[c.idx] = img
    features = np.stack([extract_features(img) for img in all_imgs])
    return all_imgs, features, images


def german_words(concepts):
    """Ярлыки 4-го языка по ключам понятий (для O(1)-добавления)."""
    out = {}
    for c in concepts:
        if ":" in c.key:
            col, shape = c.key.split(":", 1)
            out[c.key] = f"{COLORS_DE[col]} {SHAPES_DE[shape]}"
        else:
            out[c.key] = NATURAL_DE[c.key]
    return out
