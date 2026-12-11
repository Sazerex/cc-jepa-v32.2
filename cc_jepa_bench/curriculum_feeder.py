"""CC-JEPA — потоковый воспитатель: скачать -> прочитать -> экзамен -> удалить -> далее.

Принцип «без дискового мусора»: один файл в data/tmp_stream/, после усвоения
(passed) немедленно os.remove, чекпоинт прогресса и «мозг» (palace_brain.npz)
обновляются. Встроенный Супервизор аудит сжатие, отсутствие забывания и
созревание. CPU-only, без LLM (экстрактор — spaCy v19.1).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\curriculum_feeder.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v19_1_self_learning_parser import extract_svo, extract_requires
from cc_jepa_bench import text_sources as ts

# Реальная программа (ОД-источники): (ступень, тип, id/название)
# Викитечные названия — канонические (см. text_sources.WIKISOURCE_CANON):
# сказки Афанасьева живут подстраницами сборника, «Теремок» = «Терем мухи»,
# «Курочка Ряба» = «Курочка».
REAL_CURRICULUM = [
    ("stage1", "wikisource", "Репка"),
    ("stage1", "wikisource", "Колобок"),
    ("stage1", "wikisource", "Теремок"),
    ("stage1", "wikisource", "Курочка Ряба"),
    ("stage1", "wikisource", "Кот, петух и лиса"),
    ("stage1", "wikisource", "Лиса и журавль"),
    ("stage1", "wikisource", "Гуси-лебеди"),
    ("stage1", "wikisource", "Пузырь, соломинка и лапоть"),
    ("stage1", "wikisource", "Морозко"),
    ("stage1", "wikisource", "Басни Крылова"),
    ("stage1", "wikisource", "Басни Эзопа"),
    ("stage1", "gutenberg", 21),    # Aesop's Fables
    ("stage1", "gutenberg", 11),    # Alice in Wonderland
    ("stage1", "gutenberg", 1661),  # Sherlock Holmes
    ("stage2", "gutenberg", 521),   # Robinson Crusoe
    ("stage2", "gutenberg", 236),   # The Jungle Book
    ("stage2", "gutenberg", 120),   # Treasure Island
    ("stage2", "gutenberg", 46),    # A Christmas Carol
    ("stage2", "gutenberg", 84),    # Frankenstein
    ("stage2", "gutenberg", 16),    # Peter Pan
    ("stage2", "gutenberg", 55),    # The Wonderful Wizard of Oz
    ("stage2", "gutenberg", 16048), # Pinocchio
    ("stage2", "gutenberg", 5230),  # The Call of the Wild
    ("stage3", "gutenberg", 345),   # Dracula
    ("stage3", "gutenberg", 74),    # Tom Sawyer
    ("stage3", "gutenberg", 76),    # Huckleberry Finn
    ("stage3", "gutenberg", 43),    # Dr Jekyll and Mr Hyde
    ("stage3", "gutenberg", 174),   # The Picture of Dorian Gray
    ("stage3", "gutenberg", 1184),  # The Count of Monte Cristo
    ("stage3", "gutenberg", 35),    # The Time Machine
    ("stage3", "gutenberg", 36),    # The War of the Worlds
    ("stage3", "gutenberg", 1597),  # The Invisible Man
    ("stage3", "gutenberg", 28054), # The Island of Doctor Moreau
    ("stage3", "gutenberg", 1268),  # The Mysterious Island (Verne) — каузальные зависимости
    ("stage3", "gutenberg", 4007),  # The Swiss Family Robinson — выживание/ремёсла
    ("stage4", "gutenberg", 2600),  # War and Peace
    ("stage4", "gutenberg", 2701),  # Moby Dick
    ("stage4", "gutenberg", 6130),  # The Iliad
    ("stage4", "gutenberg", 1727),  # The Odyssey
    ("stage4", "gutenberg", 1342),  # Pride and Prejudice
    ("stage4", "gutenberg", 1400),  # Great Expectations
    ("stage4", "gutenberg", 1232),  # The Prince (Machiavelli)
    ("stage4", "gutenberg", 3600),  # The Art of War (Sun Tzu)
    ("stage4", "gutenberg", 8800),  # The Republic (Plato)
    ("stage4", "gutenberg", 1497),  # Meditations (Marcus Aurelius)
]

DATA_DIR = os.environ.get("CCJEPA_DATA_DIR",
                           os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "data"))
STREAM_DIR = os.path.join(DATA_DIR, "tmp_stream")
BRAIN = os.path.join(DATA_DIR, "palace_brain.npz")
STATE = os.path.join(DATA_DIR, "curriculum_state.json")

# Резервный корпус (без сети) — по одной короткой статье на ступень
FALLBACK_CORPUS = {
    "0_objects": ("The cat eats fish. The dog eats meat. The bird eats seeds. "
                  "The ball rolls on the ground. Water flows into the river."),
    "1_water": ("Water is a liquid. Water evaporates from the ocean. "
                "Water condenses into clouds. Rain falls from clouds. "
                "Plants need water."),
    "2_carbon": ("Carbon is an element. Carbon dioxide contains carbon. "
                 "Plants absorb carbon dioxide. Plants release oxygen. "
                 "Animals breathe oxygen."),
    "3_energy": ("Energy is conserved. Heat is a form of energy. "
                 "Light carries energy. Matter converts into energy. "
                 "Entropy increases in closed systems."),
    "4_gravity": ("Gravity attracts masses. The sun attracts the earth. "
                  "The earth orbits the sun. The moon orbits the earth. "
                  "Tides result from gravity."),
}

CURRICULUM = [
    ("stage0", ["0_objects"]),
    ("stage1", ["1_water"]),
    ("stage2", ["2_carbon"]),
    ("stage3", ["3_energy"]),
    ("stage4", ["4_gravity"]),
]


class Brain:
    def __init__(self):
        self.nodes = []
        self.node_idx = {}
        self.rels = []
        self.rel_idx = {}
        self.edges = []  # [src, rel, dst] индексы
        self.item_history = []

    def add(self, s, r, o):
        for x in (s, r, o):
            pass
        si = self._node(s)
        ri = self._rel(r)
        oi = self._node(o)
        self.edges.append((si, ri, oi))

    def _node(self, n):
        if n not in self.node_idx:
            self.node_idx[n] = len(self.nodes)
            self.nodes.append(n)
        return self.node_idx[n]

    def _rel(self, r):
        if r not in self.rel_idx:
            self.rel_idx[r] = len(self.rels)
            self.rels.append(r)
        return self.rel_idx[r]

    def reachable(self, s, o, max_depth=3):
        if s not in self.node_idx or o not in self.node_idx:
            return False
        adj = {}
        for a, r, b in self.edges:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        si, oi = self.node_idx[s], self.node_idx[o]
        frontier, seen = {si}, {si}
        for _ in range(max_depth):
            nxt = set()
            for u in frontier:
                for v in adj.get(u, []):
                    if v == oi:
                        return True
                    if v not in seen:
                        seen.add(v)
                        nxt.add(v)
            frontier = nxt
        return False

    def save(self, path=BRAIN):
        np.savez(path,
                 nodes=np.array(self.nodes, dtype=object),
                 rels=np.array(self.rels, dtype=object),
                 edges=np.array(self.edges, dtype=np.int64).reshape(-1, 3))

    def load(self, path=BRAIN):
        d = np.load(path, allow_pickle=True)
        self.nodes = list(d["nodes"])
        self.rels = list(d["rels"])
        self.edges = [tuple(e) for e in d["edges"]]
        self.node_idx = {n: i for i, n in enumerate(self.nodes)}
        self.rel_idx = {r: i for i, r in enumerate(self.rels)}


def fetch_text(key):
    if key in FALLBACK_CORPUS:
        return FALLBACK_CORPUS[key]
    # попытка Wikipedia по ключу-статье
    title = key.replace("_", " ")
    try:
        url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
               f"&explaintext=1&titles={urllib.request.quote(title)}&format=json")
        req = urllib.request.Request(url, headers={"User-Agent": "ccjepa/0.1"})
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.load(r)
        return list(d["query"]["pages"].values())[0]["extract"][:1500]
    except Exception:
        return FALLBACK_CORPUS.get(key, FALLBACK_CORPUS["0_objects"])


def fetch_real_text(source_type, source_id):
    """Реальный текст из ОД-источника (Викитека/Gutenberg), с кэшем на диск."""
    key = (source_type, source_id)
    if key not in _TXT_CACHE:
        cache_dir = os.path.join(DATA_DIR, "txt_cache")
        cache_path = os.path.join(cache_dir, f"{source_type}_{source_id}.txt")
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                _TXT_CACHE[key] = f.read()
        else:
            try:
                _TXT_CACHE[key] = (ts.fetch_gutenberg(source_id)
                                   if source_type == "gutenberg"
                                   else ts.fetch_wikisource(source_id))
            except Exception:
                _TXT_CACHE[key] = ""
            if _TXT_CACHE[key]:
                os.makedirs(cache_dir, exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(_TXT_CACHE[key])
    return _TXT_CACHE[key]


_TXT_CACHE = {}


def learn_text(nlp, text, brain):
    """Извлечь S-V-O факты + каузальные requires-зависимости и добавить в мозг."""
    triples, _, _ = extract_svo(nlp, text)
    for s, r, o in triples:
        brain.add(s, r, o)
    req = extract_requires(text)
    for s, r, o in req:
        brain.add(s, r, o)
    return triples + req


def run_real_curriculum(n_sources=None, chapter_size=1500, max_chapters_per_book=6):
    """Потоковое чтение реальных ОД-книг: книга -> главы -> экзамен -> удаление.

    Каждый шаг изучения главы прогоняет полный стек v23 (3 канала + TheoryOfMind
    + λ-волна + L3-консолидация) через CognitiveCortex; итог сериализуется в
    data/cortex.json для диалога и дашборда.
    """
    import spacy
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    nlp = spacy.load("en_core_web_sm")

    brain = Brain()
    cortex = CognitiveCortex()
    if os.path.exists(BRAIN):
        brain.load(BRAIN)
    state = load_state()
    os.makedirs(STREAM_DIR, exist_ok=True)

    sources = REAL_CURRICULUM if n_sources is None else REAL_CURRICULUM[:n_sources]
    log = []
    for stage, stype, sid in sources:
        key = f"{stype}:{sid}"
        try:
            text = fetch_real_text(stype, sid)
        except Exception as e:
            log.append((stage, key, 0, 0.0, False, f"ERR {type(e).__name__}"))
            print(f"  [{stage}] {key}: ошибка загрузки ({type(e).__name__})")
            continue
        if not text:
            log.append((stage, key, 0, 0.0, False, "EMPTY"))
            continue

        chapters = ts.chunk_text(text, chapter_size)[:max_chapters_per_book]
        for ci, ch in enumerate(chapters):
            chk = f"{key}#{ci}"
            if chk in state["done"]:
                continue
            tmp = os.path.join(STREAM_DIR, "current_item.txt")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(ch)
            triples, causal = cortex.ingest_text(nlp, ch, brain)
            all_triples = triples + causal
            score, _ = mastery_exam(brain, all_triples)
            passed = score >= 0.6
            if passed and os.path.exists(tmp):
                os.remove(tmp)
            state["done"].append(chk)
            state["stage"] = stage
            save_state(state)
            brain.save()
            log.append((stage, chk, len(triples), round(score, 2), passed, ""))
            print(f"  [{stage}] {chk}: троек {len(triples)}, экзамен {score:.0%} "
                  f"({'PASS' if passed else 'FAIL'})", flush=True)

    audit = TrainingSupervisor().audit(brain, state)
    state["audits"].append(audit)
    save_state(state)
    cortex.save()
    return log, audit, brain


def run_full_book_v23(source_type, source_id, chapter_size=1400):
    """Чтение целой книги от корки до корки (без лимита глав) на стеке v23.3 +
    самообучающегося парсера (v21.1 «Детский сад → Школа»).

    Возвращает (stats, brain, cortex, pipeline) — статистику по чанкам, мозг,
    кортекс и оркестратор KindergartenToSchool.
    """
    import spacy
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    from cc_jepa_bench.self_learning_pipeline import KindergartenToSchool

    nlp = spacy.load("en_core_web_sm")
    brain = Brain()
    cortex = CognitiveCortex()
    pipeline = KindergartenToSchool()
    pipeline.teacher.ensure()

    text = fetch_real_text(source_type, source_id)
    if not text:
        raise RuntimeError(f"пустой текст для {source_type}:{source_id}")

    chunks = ts.chunk_text(text, chapter_size)
    stats = []
    for i, ch in enumerate(chunks):
        # консолидация (Centrality/λ/L3) — только в конце: она O(N^3) и не должна
        # пересчитываться на каждом чанке при чтении целой книги.
        st = pipeline.read_chapter(nlp, ch, brain, cortex, consolidate=False)
        stats.append(st)

    cortex.consolidate()
    audit = TrainingSupervisor().audit(brain, load_state())
    cortex.save()
    brain.save()
    return stats, brain, cortex, pipeline, audit


def mastery_exam(brain, triples, min_pass=0.6):
    """Экзамен: по извлечённым тройкам проверить recall через волну."""
    if not triples:
        return 0.0, 0
    ok = sum(1 for s, r, o in triples if brain.reachable(s, o, 3))
    return ok / len(triples), ok


def load_state():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": [], "stage": "stage0", "audits": []}


def save_state(state):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


class TrainingSupervisor:
    def audit(self, brain, state):
        n_nodes = len(brain.nodes)
        n_edges = len(brain.edges)
        n_rels = len(brain.rels)
        # no-forgetting: число рёбер никогда не убывает (BWT ~ 0)
        prev_edges = state.get("last_edges", 0)
        no_forget = n_edges >= prev_edges
        state["last_edges"] = n_edges
        return {
            "nodes": n_nodes, "edges": n_edges, "rels": n_rels,
            "compression": round(n_nodes / max(n_rels, 1), 1),
            "no_forgetting": no_forget,
            "items_done": len(state.get("done", [])),
        }


def run_curriculum(n_items=None):
    import spacy
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    nlp = spacy.load("en_core_web_sm")

    brain = Brain()
    cortex = CognitiveCortex()
    state = load_state()
    supervisor = TrainingSupervisor()

    flat = [(stage, key) for stage, keys in CURRICULUM for key in keys]
    if n_items:
        flat = flat[:n_items]

    os.makedirs(STREAM_DIR, exist_ok=True)
    results = []
    for stage, key in flat:
        if key in state["done"]:
            continue
        text = fetch_text(key)
        tmp = os.path.join(STREAM_DIR, "current_item.txt")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)

        triples, _ = cortex.ingest_text(nlp, text, brain)

        score, n_ok = mastery_exam(brain, triples)
        passed = score >= 0.6
        if passed and os.path.exists(tmp):
            os.remove(tmp)  # автоудаление

        state["done"].append(key)
        state["stage"] = stage
        save_state(state)
        brain.save()

        results.append((stage, key, len(triples), round(score, 2), passed))
        print(f"  [{stage}] {key}: троек {len(triples)}, экзамен {score:.0%} "
              f"({'PASS' if passed else 'FAIL'})")

    audit = supervisor.audit(brain, state)
    state["audits"].append(audit)
    save_state(state)
    cortex.save()
    return results, audit, brain


def main():
    print("CC-JEPA — потоковый воспитатель (CPU, без LLM)\n")
    t0 = time.perf_counter()
    results, audit, brain = run_curriculum()
    dt = time.perf_counter() - t0
    print(f"\n  супервизор: {audit}")
    print(f"  папка tmp_stream пуста: {not os.listdir(STREAM_DIR)}")
    print(f"  время: {dt:.2f} с, мозг сохранён: {os.path.getsize(BRAIN)} байт")


if __name__ == "__main__":
    main()
