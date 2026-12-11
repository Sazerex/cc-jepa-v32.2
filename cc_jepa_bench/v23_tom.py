"""CC-JEPA v23.1 — Theory of Mind: belief-подграфы vs world_graph.

Механизм «субъектности без онтологии»: агент — НЕ выделенный тип узла, а любой
узел, аккумулирующий эпистемические связи (`believes` / `expects` / `thinks` /
`fears`). `belief[agent]` — подграф каузальных рёбер, которые агент полагает
истинными. `world_graph` — подграф фактических рёбер (что происходит на самом деле).

Расхождение вычисляется чисто структурно (set-difference), без тематического
словаря и без сценариев:

  1. Ребро есть в `belief[agent]`, но отсутствует в `world_graph` ИЛИ заблокировано
     (`blocks` на той же паре)  ->  ЗАБЛУЖДЕНИЕ / ложный прогноз.
  2. Критическое ребро (Causal Centrality > порога) есть в `world_graph`, но
     отсутствует в `belief[agent]`  ->  СЛЕПАЯ ЗОНА / скрытая угроза.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v23_tom.py
"""

from __future__ import annotations

import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v22_advisor import causal_centrality

# Эпистемические отношения — единственное, что «делает» узел субъектом.
# Никакого онтологического типа «агент»: субъектность = аккумуляция этих связей.
EPISTEMIC = {"believes", "expects", "thinks", "fears", "assumes"}

# Каузальные каналы (факты мира и содержание веры делят один словарь каналов).
CAUSAL_CHANNELS = {"requires", "triggers", "blocks"}


class TheoryOfMind:
    def __init__(self):
        # world: (x, channel) -> {y}
        self.world = defaultdict(set)
        # belief: agent -> (x, channel) -> {y}
        self.belief = defaultdict(lambda: defaultdict(set))

    # --- запись ---
    def add_world(self, x, c, y):
        self.world[(x, c)].add(y)

    def add_belief(self, agent, x, c, y):
        self.belief[agent][(x, c)].add(y)

    # --- чтение ---
    @staticmethod
    def _edges(graph):
        return {(x, c, y) for (x, c), ys in graph.items() for y in ys}

    def world_edges(self):
        return self._edges(self.world)

    def belief_edges(self, agent):
        return self._edges(self.belief[agent])

    def agents(self):
        return list(self.belief.keys())

    # --- расхождение ---
    def divergence(self, agent, centrality_threshold=None):
        """Возвращает (delusions, blind_spots).

        delusions:  (x, c, y, kind)  — вера без реализации в мире
                    (kind ∈ {"unrealized", "blocked"}).
        blind_spots:(x, c, y, crit)  — критическое ребро мира вне веры.
        """
        world = self.world_edges()
        belief = self.belief_edges(agent)

        blocked_targets = {obj for (_s, ch, obj) in world if ch == "blocks"}

        delusions = []
        for x, c, y in belief:
            if (x, c, y) in world:
                continue
            if y in blocked_targets or x in blocked_targets:
                delusions.append((x, c, y, "blocked"))
            else:
                delusions.append((x, c, y, "unrealized"))

        cent = edge_causal_centrality(world)
        if centrality_threshold is None:
            centrality_threshold = _default_threshold(cent)

        blind_spots = []
        for x, c, y in world:
            if (x, c, y) in belief:
                continue
            crit = cent.get((x, y), 0.0)
            if crit > centrality_threshold:
                blind_spots.append((x, c, y, crit))
        return delusions, blind_spots


def _default_threshold(cent):
    vals = list(cent.values())
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def edge_causal_centrality(world_edges):
    """Causal Centrality ребра: падение достижимой суммы при его удалении.

    Аналог узловой `causal_centrality`, но контрфактически удаляется ребро:
    насколько «рвётся» причинно-следственная ткань мира без этого ребра.
    """
    adj = defaultdict(list)
    for x, c, y in world_edges:
        adj[x].append(y)

    nodes = set(adj) | {y for ys in adj.values() for y in ys}

    def reachable_sum(skip_edge=None):
        a = defaultdict(list)
        for x, ys in adj.items():
            for y in ys:
                if skip_edge == (x, y):
                    continue
                a[x].append(y)
        total = 0
        for src in a:
            seen = {src}
            stack = [src]
            while stack:
                n = stack.pop()
                for m in a.get(n, []):
                    if m not in seen:
                        seen.add(m)
                        stack.append(m)
            total += len(seen)
        return total

    base = reachable_sum()
    cent = {}
    for x, c, y in world_edges:
        cent[(x, y)] = base - reachable_sum(skip_edge=(x, y))
    return cent


# ---------------------------------------------------------------------------
# Демо-сценарий «Колобок» (структура, не тематический словарь): мир фактов
# и вера персонажа расходятся ровно на «побеге от лисы» vs «лиса его съела».
# ---------------------------------------------------------------------------

KOLOBOK_WORLD = [
    ("kolobok", "triggers", "escape_hare"),
    ("kolobok", "triggers", "escape_wolf"),
    ("kolobok", "triggers", "escape_bear"),
    ("kolobok", "triggers", "meet_fox"),
    ("meet_fox", "triggers", "fox_deceives"),
    ("fox_deceives", "triggers", "eat_kolobok"),
    ("eat_kolobok", "triggers", "death"),
    ("eat_kolobok", "triggers", "story_ends"),
    ("eat_kolobok", "triggers", "grandparents_grieve"),
]

KOLOBOK_BELIEF = [
    # Колобок экстраполирует прошлый успех: «я и от лисы уйду».
    ("kolobok", "believes", "kolobok", "triggers", "escape_hare"),
    ("kolobok", "believes", "kolobok", "triggers", "escape_wolf"),
    ("kolobok", "believes", "kolobok", "triggers", "escape_bear"),
    ("kolobok", "believes", "kolobok", "triggers", "escape_fox"),
]

# Русский текст (для LLM-пути «из текста без подсказок»).
KOLOBOK_TEXT = (
    "Жили-были дед да баба. Испекли они колобок. Колобок ушёл от деда и бабы. "
    "Встретил зайца и ушёл от зайца. Встретил волка и ушёл от волка. "
    "Встретил медведя и ушёл от медведя. Встретил лису. "
    "«Я от тебя уйду», — думал колобок. "
    "А лиса говорит: «Сядь ко мне на носок да пропой ещё разок». "
    "Колобок сел лисе на нос, а лиса его — ам! — и съела. "
    "Так колобок и кончился."
)


def _head(text):
    from cc_jepa_bench.v19_1_self_learning_parser import _head as h
    return h(text)


def extract_tom_llm(text, model=None, num_predict=800):
    """Извлечь мир + веру персонажа из текста через LLM (без тематических подсказок).

    Возвращает (world, belief): world — список (x, c, y); belief — список
    (agent, epi, x, c, y). При недоступном Ollama поднимает исключение.
    """
    import json
    from cc_jepa_bench.ollama_teacher import ollama_generate, MODEL

    if model is None:
        model = MODEL

    prompt = (
        'From the story, extract TWO kinds of triples.\n'
        '1) "world": causal FACTS that actually happen or are true '
        '(channels: requires / triggers / blocks).\n'
        '2) "belief": what a CHARACTER believes, expects, thinks or fears will '
        'happen, ATTRIBUTED to that character via an epistemic relation '
        '(believes / expects / thinks / fears). The believed causal edge itself '
        'uses channels requires / triggers / blocks.\n'
        'Output ONLY JSON: {"world":[{"x":..,"c":..,"y":..}], '
        '"belief":[{"agent":..,"epi":..,"x":..,"c":..,"y":..}]}. No other text.\n\n'
        'Text: ' + text
    )
    resp = ollama_generate(prompt, model=model, num_predict=num_predict)
    m = re.search(r"\{.*\}", resp, re.DOTALL)
    if not m:
        raise ValueError("нет JSON в ответе LLM")
    data = json.loads(m.group(0))

    world, belief = [], []
    for t in data.get("world", []):
        x = _head(str(t.get("x", "")))
        c = str(t.get("c", "")).strip().lower()
        y = _head(str(t.get("y", "")))
        if c not in CAUSAL_CHANNELS:
            c = "triggers"
        if x and y and x != y:
            world.append((x, c, y))
    for t in data.get("belief", []):
        agent = _head(str(t.get("agent", "")))
        epi = str(t.get("epi", "")).strip().lower()
        x = _head(str(t.get("x", "")))
        c = str(t.get("c", "")).strip().lower()
        y = _head(str(t.get("y", "")))
        if epi not in EPISTEMIC:
            epi = "believes"
        if c not in CAUSAL_CHANNELS:
            c = "triggers"
        if agent and x and y:
            belief.append((agent, epi, x, c, y))
    return world, belief


def build_tom(world, belief):
    tom = TheoryOfMind()
    for x, c, y in world:
        tom.add_world(x, c, y)
    for agent, _epi, x, c, y in belief:
        tom.add_belief(agent, x, c, y)
    return tom


def main():
    print("CC-JEPA v23.1 — Theory of Mind (belief vs world_graph)\n")

    tom = build_tom(KOLOBOK_WORLD, KOLOBOK_BELIEF)
    agent = "kolobok"

    print(f"Агент (узел, аккумулирующий эпистемические связи): «{agent}»")
    print(f"Мир: {len(tom.world_edges())} рёбер, "
          f"вера агента: {len(tom.belief_edges(agent))} рёбер\n")

    delusions, blind_spots = tom.divergence(agent)
    print("Заблуждения / ложные прогнозы (в вере, нет в мире):")
    for x, c, y, kind in delusions:
        print(f"  ({x}) --{c}--> ({y})  [{kind}]")
    if not delusions:
        print("  (нет)")

    print("\nСлепые зоны / скрытые угрозы (критично в мире, нет в вере):")
    for x, c, y, crit in blind_spots:
        print(f"  ({x}) --{c}--> ({y})  [centrality={crit}]")
    if not blind_spots:
        print("  (нет)")


if __name__ == "__main__":
    main()
