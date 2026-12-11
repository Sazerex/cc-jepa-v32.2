"""CC-JEPA v23.3 — боевая интеграция ядра рассуждений (v23.0–v23.2) в конвейер.

Единый когнитивный цикл поверх книжного чтения:
  1. 3 канала (extract_causality: requires/triggers/blocks) + SVO-факты -> мозг;
  2. TheoryOfMind: belief персонажей vs world_graph (regex, без LLM);
  3. λ-волна (lambda_backpropagate / wave_risk) + Causal Centrality;
  4. L3-консолидация мотивов (channel_wl_colors / l3_factorize).

Состояние сериализуется в data/cortex.json и подхватывается дашбордом и диалогом.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v23_3_integration.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.curriculum_feeder import DATA_DIR
from cc_jepa_bench.v19_1_self_learning_parser import (
    _head, extract_causality, extract_svo, prune_dead_ends,
)
from cc_jepa_bench.v23_tom import (
    CAUSAL_CHANNELS, TheoryOfMind,
)
from cc_jepa_bench.v23_2_wave import (
    WaveAdvisor, causal_centrality_edges, wave_risk, find_goal,
)
from cc_jepa_bench.v23_2_l3 import CAUSAL_CHANNELS as _L3_CH, l3_factorize

CORTEX = os.path.join(DATA_DIR, "cortex.json")

# ---------------------------------------------------------------------------
# Живой ответ через полный стек v23 (диалог и дашборд используют одну функцию)
# ---------------------------------------------------------------------------


def causal_edges_from_brain(brain):
    """Восстановить 3-канальные рёбра (x, c, y) из Brain (rels includes каналы)."""
    chan = set(CAUSAL_CHANNELS)
    return [(brain.nodes[a], brain.rels[r], brain.nodes[b])
            for a, r, b in brain.edges if brain.rels[r] in chan]


# Санитария узлов: функциональные/служебные слова не должны попадать в
# Centrality, ToM и L3 (шум «to», «for», «with» из head-эвристики).
FUNCTION_WORDS = {
    "to", "for", "of", "with", "by", "on", "at", "in", "and", "or", "but",
    "if", "as", "it", "is", "be", "was", "were", "are", "been", "being",
    "a", "an", "the", "not", "no", "do", "does", "did", "done", "will",
    "would", "shall", "should", "may", "might", "can", "could", "must",
    "have", "has", "had", "he", "she", "they", "we", "you", "i", "me",
    "him", "her", "them", "us", "my", "his", "her", "their", "our", "your",
    "its", "this", "that", "these", "those", "so", "then", "there", "here",
    "when", "where", "who", "whom", "which", "what", "why", "how", "more",
    "very", "much", "some", "any", "all", "both", "such", "own", "same",
    # расширенный фильтр (Итерация 12): обрывки/междометия/служебные «хвосты»
    "itself", "himself", "herself", "myself", "yourself", "themselves",
    "ii", "iii", "iv", "out", "still", "even", "just", "also", "yet",
    "would", "could", "should", "shall", "will", "may", "might", "must",
    "soul", "virtue", "fortune", "thing", "things", "matter", "manner",
    "part", "parts", "way", "ways", "sort", "kind", "kinds", "case",
    "nothing", "something", "anything", "everything", "someone", "anyone",
    "meanwhile", "indeed", "rather", "quite", "perhaps", "maybe",
}


def sanitize_node(s):
    """Очистить узел от краевой пунктуации и функциональных стоп-слов."""
    if not s:
        return None
    s = s.strip(".,;:!?\"'()[]{}«»„“”…—–- \t")
    if not s or len(s) < 2 or s in FUNCTION_WORDS:
        return None
    if any(c.isdigit() for c in s):
        return None
    return s


def _answer_essence(cx):
    s = cx if isinstance(cx, dict) else cx.summary()
    cent = s.get("centrality") or []
    if not cent:
        return "граф пуст (глава ещё не прочитана)"
    piv = ", ".join(f"{c['node']} (C={c['c']})" for c in cent[:3])
    parts = [f"поворотные узлы главы: {piv}"]
    if s.get("l3", {}).get("principles"):
        parts.append("L3-принципы: " + "; ".join(s["l3"]["principles"][:3]))
    if s.get("lambda"):
        parts.append("риск λ: " + ", ".join(f"{l['node']}={l['l']}" for l in s["lambda"][:3]))
    return " | ".join(parts)


def _answer_tom(cx, agent=None):
    s = cx if isinstance(cx, dict) else cx.summary()
    tom = s.get("tom") or {}
    agents = tom.get("agents") or []
    if not agents:
        return "в прочитанном нет субъектов с верой (belief)"
    if agent is None or agent not in agents:
        agent = agents[0]
    delusions = [d for d in tom.get("delusions", []) if d["agent"] == agent]
    blind = [b for b in tom.get("blind_spots", []) if b["agent"] == agent]
    parts = []
    if delusions:
        parts.append("заблуждения: " + ", ".join(f"{d['x']}→{d['y']}" for d in delusions))
    if blind:
        parts.append("слепые зоны: " + ", ".join(f"{b['x']}→{b['y']}" for b in blind))
    if not parts:
        return f"агент «{agent}»: расхождений веры и мира нет"
    return f"агент «{agent}»: " + "; ".join(parts)


def _answer_risk(brain, question):
    """«plan <goal> <r1> <r2> …» — контрфактический прогон через WaveAdvisor.

    Цель ищется по точному имени, затем по стему/префиксу (survive -> survival).
    """
    toks = question.split()
    goal = toks[1] if len(toks) > 1 else None
    proposed = set(toks[2:])
    if not goal:
        return "формат: plan <цель> <ресурс1> <ресурс2> …"
    edges = causal_edges_from_brain(brain)
    if not edges:
        return "в графе нет каузальных рёбер — план не проверить"
    resolved = find_goal(edges, goal)
    if resolved is None:
        return f"цель «{goal}» не найдена в каузальном графе"
    adv = WaveAdvisor(edges)
    valid, backtrace, lam = adv.rollout(resolved, proposed)
    if valid:
        return f"план «{resolved}» выполним (λ-градиент чист, предпосылки замкнуты)"
    return (f"ОТКАЗ по плану «{resolved}»: каузальная цепочка {' → '.join(backtrace)}; "
            f"базовый ресурс «{backtrace[-1]}» отсутствует")


def answer_v23(brain, cx, question, offline=True):
    """Живой ответ: факт-пакет (ядро CC-JEPA) -> вербализация (живая речь).

    cx — summary-дикт кортекса (или сам CognitiveCortex). Шаг 1 собирает строгий
    факт-пакет из графа; шаг 2 озвучивает его связными предложениями (LLM при
    наличии qwen3.5:4b и offline=False, иначе — структурный конструктор).
    """
    from cc_jepa_bench.verbalize import fact_packet, verbalize_answer
    summary = cx if isinstance(cx, dict) else cx.summary()
    packet = fact_packet(summary, brain, question)
    return verbalize_answer(packet, question=question, offline=offline)


def _answer_recall(brain, q):
    words = q.split()
    for i, w in enumerate(words):
        if i + 2 < len(words):
            a, b = w, words[i + 2]
            if brain.reachable(a, b, 3):
                return f"да, {a} — {b} связаны в графе"
    for i, w in enumerate(words):
        if w in ("does", "do", "делает") and i + 1 < len(words):
            subj = words[i + 1]
            outs = [brain.rels[r] for a, r, b in brain.edges if brain.nodes[a] == subj]
            if outs:
                return f"{subj}: {', '.join(outs)}"
    return "не знаю (нет факта в графе)"

# Эпистемические глаголы (EN + RU) — для извлечения belief персонажей без LLM.
EPISTEMIC_EN = {
    "believes": "believes", "believed": "believes",
    "thinks": "thinks", "thought": "thinks",
    "expects": "expects", "expected": "expects",
    "fears": "fears", "feared": "fears",
    "assumes": "assumes", "assumed": "assumes",
    "hopes": "hopes", "hoped": "hopes",
}
EPISTEMIC_RU = {
    "думал": "thinks", "думала": "thinks", "думало": "thinks", "думали": "thinks",
    "верил": "believes", "верила": "believes", "верили": "believes",
    "ожидал": "expects", "ожидала": "expects",
    "боялся": "fears", "боялась": "fears",
}


def extract_beliefs_regex(text):
    """(agent, epi, x, c, y) из «X believes/expects/fears that …» — без LLM.

    Вера самоссылочна: агент полагает, что он сам совершит/достигнет y
    (x = agent, c = 'triggers' как каузальный прогноз), y = head придаточного.
    """
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        s = sent.lower().strip()
        m = re.search(
            r"^(.+?)\s+(believes?|thinks?|expects?|fears?|assumes?|hopes?)\s+"
            r"(?:that\s+)?(.+)$", s)
        if m:
            agent = _head(m.group(1))
            epi = EPISTEMIC_EN.get(m.group(2), "believes")
            y = _head(m.group(3))
            if agent and y and agent != y:
                out.append((agent, epi, agent, "triggers", y))
            continue
        # русская конструкция: «…, — думал колобок» / «он думал, что …»
        m = re.search(r"^(.+?),\s*[-—]?\s*(?:думал|думала|думало|думали|верил|верила|"
                      r"верили|ожидал|ожидала|боялся|боялась)\s+(.+?)$", s)
        if m:
            agent = _head(m.group(2))
            epi = EPISTEMIC_RU.get(m.group(0).split()[0], "thinks")
            y = _head(m.group(1))
            if agent and y and agent != y:
                out.append((agent, epi, agent, "triggers", y))
    return out


class CognitiveCortex:
    """Единый когнитивный цикл: 3 канала + ToM + λ-волна + L3-принципы."""

    def __init__(self):
        self.causal_edges = []      # list[(x, c, y)]
        self.tom = TheoryOfMind()
        self.centrality = {}        # node -> causal centrality
        self.lambda_field = {}      # node -> λ (волновой градиент)
        self.l3_protos = {}         # node -> L3-прототип
        self.n_l3 = 0
        self.l3_principles = []     # абстрактные L3-рёбра между прототипами
        self.visual_grounded = {}   # node -> id визуального прототипа
        self.visual_lambda = {}     # node -> λ (визуальные конфликты повышают)
        self.current_book = None    # источник факта (source_book)
        self.surfaces = {}          # (x, c, y) -> глагольный мостик из текста
        self.bridge_edges = set()   # (x, c, y) — межэпизодные временные мосты
        self.precedents = []        # сбои ожиданий (Шенк/Анохин): pattern -> прецедент
        self.qualifiers = {}        # (x, c, y) -> {"trend":±1, "condition":str, "modality":str}
        self.ontology_edges = []    # (x, c, y) — структурные каналы (is_a/part_of/…)
        self.hyperedges = []        # N-арные гиперрёбра (participants + qualifiers)
        self.hypotheses = []        # абдуктивные гипотезы (modality="hypothesis")

    def set_book(self, name):
        """Установить источник (книгу/сказку) для последующих фактов."""
        self.current_book = name

    def index_precedents(self):
        """Индексация сбоев ожиданий (Шенк/Анохин): mismatches -> прецеденты памяти."""
        self.precedents = []
        for agent in self.tom.agents():
            name = agent.rsplit("@", 1)[0] if "@" in agent else agent
            d, b = self.tom.divergence(agent)
            for x, c, y, kind in d:
                self.precedents.append({"agent": name, "x": x, "c": c, "y": y,
                                        "kind": kind, "type": "delusion"})
            for x, c, y, crit in b:
                self.precedents.append({"agent": name, "x": x, "c": c, "y": y,
                                        "kind": "blind_spot", "type": "blind_spot"})

    def match_precedent(self, x, c, y):
        """Предупреждение по аналогии: похожий паттерн уже был сбоем ожидания?"""
        try:
            from cc_jepa_bench.v19_1_self_learning_parser import stem_match
        except Exception:
            stem_match = None
        for p in self.precedents:
            hit = (p["c"] == c)
            if stem_match:
                hit = hit and stem_match(p["x"], x) and stem_match(p["y"], y)
            else:
                hit = hit and p["x"] == x and p["y"] == y
            if hit:
                return p
        return None

    # --- визуальное заземление (v24.1) ---
    def ground_visual(self, node, proto_id):
        """Привязать узел к визуальному прототипу -> снять неопределённость λ."""
        node = sanitize_node(node)
        if not node:
            return
        self.visual_grounded[node] = proto_id
        self.visual_lambda[node] = 0.0

    def observe_transition(self, state_a, state_b):
        """Наблюдаемый визуальный переход state_A --triggers--> state_B.

        Сверяет с книгой: совпало -> уверенность (λ→0), противоречит (blocks) ->
        λ-конфликт. Возвращает словарь-исход.
        """
        sa, sb = sanitize_node(state_a), sanitize_node(state_b)
        if not sa or not sb or sa == sb:
            return {"edge": None, "status": "invalid"}
        self.add_world(sa, "triggers", sb)
        edge = (sa, "triggers", sb)
        if (sa, "blocks", sb) in self.causal_edges:
            self.visual_lambda[sa] = self.visual_lambda.get(sa, 0.0) + 0.5
            self.visual_lambda[sb] = self.visual_lambda.get(sb, 0.0) + 0.5
            return {"edge": edge, "status": "conflict"}
        if edge in self.causal_edges:
            self.visual_lambda[sa] = 0.0
            self.visual_lambda[sb] = 0.0
            return {"edge": edge, "status": "confirmed"}
        return {"edge": edge, "status": "new"}

    # --- персистентность (v25.0 Disk-Backed L2/L3) ---
    def flush_to_disk(self, path=None):
        """Синхронизировать кортекс в DiskBackedHierarchy (персистентный бэкенд).

        Пишет 3-канальные рёбра + мультимодальные прототипы на SSD (sqlite3 WAL);
        возвращает DiskBackedHierarchy для дискового поиска/rollout.
        """
        from cc_jepa_bench.v25_0_disk_l2_l3 import DiskBackedHierarchy
        path = path or os.path.join(DATA_DIR, "palace_l2_l3.db")
        disk = DiskBackedHierarchy(path)
        for x, c, y in self.causal_edges:
            disk.add_edge(x, c, y)
        for agent, graph in self.tom.belief.items():
            for (x, c), ys in graph.items():
                for y in ys:
                    disk.add_belief(agent, "believes", x, c, y)
        for node, proto in self.visual_grounded.items():
            disk.add_prototype(node, "dino", str(proto))
        disk.commit()
        return disk

    def load_from_disk(self, path=None):
        """Холодный рестарт: поднять кортекс только с диска (без LLM/текстов).

        Перестраивает causal_edges и belief-проекции из DiskBackedHierarchy и
        консолидирует (Centrality/λ/L3). Возвращает disk-объект.
        """
        from cc_jepa_bench.v25_0_disk_l2_l3 import DiskBackedHierarchy
        path = path or os.path.join(DATA_DIR, "palace_l2_l3.db")
        disk = DiskBackedHierarchy(path)
        self.causal_edges = list(disk.all_edges())
        for agent, epi, x, c, y in disk.all_beliefs():
            self.add_belief(agent, x, c, y)
        self.consolidate()
        return disk

    # --- запись ---
    def add_world(self, x, c, y, surface=None, bridge=False, trend=None,
                  condition=None, modality=None):
        if c not in CAUSAL_CHANNELS:
            return
        x, y = sanitize_node(x), sanitize_node(y)
        if not x or not y or x == y:
            return
        self.causal_edges.append((x, c, y))
        self.tom.add_world(x, c, y)
        if surface:
            self.surfaces[(x, c, y)] = surface
        if bridge:
            self.bridge_edges.add((x, c, y))
        if trend is not None or condition or modality:
            self.qualifiers[(x, c, y)] = {
                "trend": trend if trend is not None else 0,
                "condition": condition, "modality": modality}

    def add_ontology_edge(self, x, c, y, surface=None):
        """Структурный канал (is_a / part_of / located_at / used_for / motivated_by)."""
        x, y = sanitize_node(x), sanitize_node(y)
        if not x or not y or x == y:
            return
        self.ontology_edges.append((x, c, y))
        if surface:
            self.surfaces[(x, c, y)] = surface

    def add_hyperedge(self, participants, relation, condition=None, trend=0, context=None):
        """N-арное гиперребро (v28.1/v29.0): участники + квалификаторы."""
        self.hyperedges.append({"participants": list(participants),
                                "relation": relation, "condition": condition,
                                "trend": trend, "context": context})

    def add_belief(self, agent, x, c, y, source=None, surface=None):
        agent = sanitize_node(agent)
        x, y = sanitize_node(x), sanitize_node(y)
        if not agent or not x or not y:
            return
        src = source or self.current_book
        if src:
            # изоляция одноимённых персонажей по произведению: «старуха@Колобок»
            agent = f"{agent}@{src}"
        self.tom.add_belief(agent, x, c, y)
        if surface:
            self.surfaces[(x, c, y)] = surface

    # --- чтение ---
    def ingest_text(self, nlp, text, brain):
        """Полный v23-шаг изучения главы: факты + 3 канала + belief -> мозг и кортекс."""
        triples, _, _ = extract_svo(nlp, text)
        for s, r, o in triples:
            brain.add(s, r, o)
        causal = prune_dead_ends(extract_causality(text))
        for x, c, y in causal:
            brain.add(x, c, y)
            self.add_world(x, c, y)
        for agent, epi, x, c, y in extract_beliefs_regex(text):
            self.add_belief(agent, x, c, y)
        self.consolidate()
        return triples, causal

    def consolidate(self):
        self.centrality = causal_centrality_edges(self.causal_edges)
        self.lambda_field = wave_risk(self.causal_edges, cent=self.centrality)
        if self.causal_edges:
            self.l3_protos, self.n_l3, quotient = l3_factorize(self.causal_edges)
            self.l3_principles = [
                f"L3[{a}] --{_L3_CH[ch]}--> L3[{b}]" for a, ch, b in sorted(quotient)
            ]
        else:
            self.l3_protos, self.n_l3, self.l3_principles = {}, 0, []

    def divergence(self, agent):
        return self.tom.divergence(agent)

    # --- сериализация ---
    def summary(self, topk=10):
        cent_top = sorted(self.centrality.items(), key=lambda kv: -kv[1])[:topk]
        lam_top = sorted(self.lambda_field.items(), key=lambda kv: -kv[1])[:topk]
        channels = Counter(c for _, c, _ in self.causal_edges)
        tom = {"agents": self.tom.agents(), "facts": []}

        def _severity(x, y):
            sx = self.centrality.get(x, 0.0) * self.lambda_field.get(x, 0.0)
            sy = self.centrality.get(y, 0.0) * self.lambda_field.get(y, 0.0)
            return round(max(sx, sy), 2)

        for a in self.tom.agents():
            name, src = a.rsplit("@", 1) if "@" in a else (a, None)
            d, b = self.tom.divergence(a)
            for x, c, y, kind in d:
                tom["facts"].append({"agent": name, "source": src, "type": "delusion",
                                     "x": x, "c": c, "y": y, "kind": kind,
                                     "surface": self.surfaces.get((x, c, y)),
                                     "severity": _severity(x, y)})
            for x, c, y, crit in b:
                tom["facts"].append({"agent": name, "source": src, "type": "blind_spot",
                                     "x": x, "c": c, "y": y, "crit": round(crit, 2),
                                     "surface": self.surfaces.get((x, c, y)),
                                     "severity": _severity(x, y)})
        tom["facts"].sort(key=lambda f: -f["severity"])
        # обратная совместимость: delusions/blind_spots (ранжированные)
        tom["delusions"] = [f for f in tom["facts"] if f["type"] == "delusion"]
        tom["blind_spots"] = [f for f in tom["facts"] if f["type"] == "blind_spot"]
        return {
            "causal_edges": len(self.causal_edges),
            "causal": [{"x": x, "c": c, "y": y, "surface": self.surfaces.get((x, c, y)),
                        "bridge": (x, c, y) in self.bridge_edges,
                        "qualifiers": self.qualifiers.get((x, c, y))}
                       for x, c, y in self.causal_edges],
            "ontology": [{"x": x, "c": c, "y": y, "surface": self.surfaces.get((x, c, y))}
                         for x, c, y in self.ontology_edges],
            "channels": dict(channels),
            "centrality": [{"node": n, "c": c} for n, c in cent_top],
            "lambda": [{"node": n, "l": round(l, 3)} for n, l in lam_top],
            "tom": tom,
            "l3": {"n_protos": self.n_l3, "principles": self.l3_principles[:topk]},
            "visual": {
                "grounded": len(self.visual_grounded),
                "nodes": sorted(self.visual_grounded),
                "lambda": {n: round(l, 2) for n, l in self.visual_lambda.items()},
            },
        }

    def save(self, path=CORTEX):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, ensure_ascii=False, indent=1)

    def load(self, path=CORTEX):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return None

    def answer(self, brain, question):
        return answer_v23(brain, self.summary(), question)


# Короткий крафт-отрывок в духе «Таинственного острова» (для офлайн-теста и
# демонстрации полного стека без сети). Содержит requires/triggers/blocks и
# базовый ресурс «water» (неоткуда добыть -> критичен для плана «survive»).
MYSTERIOUS_ISLAND_EXCERPT = (
    "To survive you need water. To survive you need shelter. "
    "To make a shelter you need wood. To get wood you need an axe. "
    "An axe requires iron. Iron requires a furnace. A furnace needs fire. "
    "Fire requires wood. Fire prevents freezing. Water prevents dehydration. "
    "Hunger leads to weakness. Weakness blocks the building of the shelter."
)


def main():
    print("CC-JEPA v23.3 — интеграция ядра рассуждений в книжный конвейер\n")
    import spacy
    from cc_jepa_bench.curriculum_feeder import Brain
    nlp = spacy.load("en_core_web_sm")
    brain = Brain()
    ctx = CognitiveCortex()

    triples, causal = ctx.ingest_text(nlp, MYSTERIOUS_ISLAND_EXCERPT, brain)
    print(f"  SVO-фактов: {len(triples)}, каузальных рёбер: {len(causal)}")
    print(f"  каналы: {Counter(c for _, c, _ in ctx.causal_edges)}")
    print(f"  центральность (top): {ctx.summary()['centrality'][:5]}")
    print(f"  λ-волна (top): {ctx.summary()['lambda'][:5]}")
    print(f"  L3-прототипов: {ctx.n_l3}, принципов: {len(ctx.l3_principles)}")
    for p in ctx.l3_principles[:8]:
        print(f"    {p}")


if __name__ == "__main__":
    main()
