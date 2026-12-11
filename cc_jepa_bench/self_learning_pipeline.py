"""CC-JEPA v21.1 — «Детский сад → Школа»: самообучение парсера + отмирание LLM.

Итерация 7. Двухступенчатая связка специализированных учителей без обрезки JSON:
  * Ступень A (nuextract) — массовые триплеты requires/triggers/blocks;
  * Ступень B (phi4-mini) — неявная логика и Theory of Mind (belief персонажей).

На первых чанках книги работает связка учителей, а `SelfLearningCausalParser`
запоминает синтаксические паттерны (иммунный фильтр частоты). Как только
согласованность CPU-парсера с учителями достигает порога, обе LLM отключаются,
и остаток книги читает только CPU-парсер. Ответы учителей кэшируются на диск.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\self_learning_pipeline.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.curriculum_feeder import DATA_DIR
from cc_jepa_bench.ollama_teacher import (
    ensure_models, extract_causality_nuextract, extract_tom_phi4,
    extract_causality_ru, extract_tom_ru, detect_lang,
)
from cc_jepa_bench.v19_1_self_learning_parser import SelfLearningCausalParser
from cc_jepa_bench.v23_3_integration import extract_beliefs_regex

TEACHER_CACHE = os.path.join(DATA_DIR, "teacher_cache.json")
CONSISTENCY_THRESHOLD = 0.7
MIN_PATTERNS_TO_SWITCH = 5
MIN_TEACHER_TRIPLES = 20   # минимальная выборка эталонов до отключения LLM


def _chunk_key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class TeacherPair:
    """Связка nuextract + phi4-mini с кэшем ответов на диск."""

    def __init__(self, cache_path=TEACHER_CACHE):
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            try:
                self.cache = json.load(open(cache_path, encoding="utf-8"))
            except json.JSONDecodeError:
                self.cache = {}
        self.n_truncated = 0  # обрезанных JSON

    def ensure(self):
        ensure_models()

    def _save(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, ensure_ascii=False)

    def extract(self, text):
        """(causal, world, belief) для чанка, из кэша или из связки учителей.

        Языковой роутинг: EN -> nuextract + phi4-mini, RU -> qwen3.5:4b.
        """
        lang = detect_lang(text)
        key = _chunk_key(text) + "_" + lang
        if key in self.cache:
            e = self.cache[key]
            return e.get("causal", []), e.get("world", []), e.get("belief", [])
        if lang == "ru":
            causal = extract_causality_ru(text)
            world, belief = extract_tom_ru(text)
        else:
            causal = extract_causality_nuextract(text)
            world, belief = extract_tom_phi4(text)
        self.cache[key] = {"causal": causal, "world": world, "belief": belief}
        self._save()
        return causal, world, belief


class KindergartenToSchool:
    """Оркестрация самообучения: учитель → обучение парсера → отмирание учителя."""

    def __init__(self, threshold=CONSISTENCY_THRESHOLD, min_freq=2,
                 max_kindergarten_chunks=25):
        self.teacher = TeacherPair()
        self.parser = SelfLearningCausalParser(min_freq=min_freq)
        self.threshold = threshold
        self.max_kindergarten = max_kindergarten_chunks
        self.llm_calls = 0
        self.chunks_read = 0
        self.switch_chunk = None       # на каком чанке отключили LLM
        self.switch_reason = None
        self.curve = []                # [(chunk_index, consistency)]

    def read_chapter(self, nlp, text, brain, cortex, consolidate=False):
        """Прочитать чанк: kindergarten (учителя) или school (CPU). Возвращает статистику."""
        from cc_jepa_bench.v19_1_self_learning_parser import extract_svo
        self.chunks_read += 1
        triples, _, _ = extract_svo(nlp, text)
        for s, r, o in triples:
            brain.add(s, r, o)
        if self.parser.llm_enabled:
            causal, world, belief = self.teacher.extract(text)
            self.llm_calls += 1
            self.parser.learn(text, causal, nlp=nlp)
            for x, c, y in causal:
                brain.add(x, c, y)
                cortex.add_world(x, c, y)
            for x, c, y in world:
                brain.add(x, c, y)
                cortex.add_world(x, c, y)
            for agent, epi, x, c, y in belief:
                cortex.add_belief(agent, x, c, y)
            cons = self.parser.consistency()
            self.curve.append((self.chunks_read, cons))
            if (self.parser.llm_enabled and cons >= self.threshold
                    and len(self.parser.teacher_triples) >= MIN_TEACHER_TRIPLES):
                self.parser.llm_enabled = False
                self.switch_chunk = self.chunks_read
                self.switch_reason = "consistency"
            elif self.chunks_read >= self.max_kindergarten:
                # защитный потолок «Детского сада»: не читать LLM бесконечно
                self.parser.llm_enabled = False
                self.switch_chunk = self.chunks_read
                self.switch_reason = "cap"
        else:
            causal = self.parser.extract(text, nlp=nlp)
            for x, c, y in causal:
                brain.add(x, c, y)
                cortex.add_world(x, c, y)
            for agent, epi, x, c, y in extract_beliefs_regex(text):
                cortex.add_belief(agent, x, c, y)
        if consolidate:
            cortex.consolidate()
        return {
            "chunk": self.chunks_read,
            "llm": not self.parser.llm_enabled,  # True = школа (CPU), False = детсад
            "consistency": round(self.parser.consistency(), 2),
            "accepted_patterns": len(self.parser.accepted()),
        }


def main():
    print("CC-JEPA v21.1 — самообучающийся парсер (Детский сад → Школа)\n")
    from cc_jepa_bench.curriculum_feeder import Brain
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    import spacy
    nlp = spacy.load("en_core_web_sm")
    brain = Brain()
    cortex = CognitiveCortex()
    k2s = KindergartenToSchool()

    from cc_jepa_bench.v23_3_integration import MYSTERIOUS_ISLAND_EXCERPT
    chunks = [MYSTERIOUS_ISLAND_EXCERPT]
    for ch in chunks:
        stat = k2s.read_chapter(nlp, ch, brain, cortex)
        print(f"  чанк {stat['chunk']}: режим={'школа(CPU)' if stat['llm'] else 'детсад(LLM)'} "
              f"согласованность={stat['consistency']:.0%} паттернов={stat['accepted_patterns']}")


if __name__ == "__main__":
    main()
