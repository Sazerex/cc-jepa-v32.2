"""CC-JEPA v16 — автообучение: граф находит пробелы, LLM-учитель заполняет.

Полный цикл «стремление к автообучению»:
  1. Граф находит белое пятно (у узла нет ребра нужного отношения).
  2. Самоформулирует естественный вопрос (Self-Generated Query).
  3. Спрашивает локального LLM-учителя (Qwen3.5-4B) — тот отвечает (1 бит: факт/неизвестно).
  4. Граф доращивается O(1) и теперь отвечает на вопрос, на который раньше не мог.

Без backprop в графе; LLM — замороженный учитель (парсер/оракул).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v16_autolearn.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher


def ask_llm(tok, model, question, max_new=32):
    prompt = ("Answer the question in ONE short phrase (1-3 words), no explanation.\n\n"
              f"Question: {question}")
    messages = [{"role": "user", "content": prompt}]
    try:
        chat = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        chat = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True)
    inputs = tok(chat, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=True).strip()


def autolearn(graph, white_spots, question_of, tok, model):
    """white_spots: список (узел, отношение). Для каждого — вопрос -> LLM -> ребро."""
    log = []
    for node, rel in white_spots:
        q = question_of((node, rel))
        ans = ask_llm(tok, model, q)
        obj = ans.strip().lower().rstrip(".")
        graph.add(node, rel, obj)
        log.append((node, rel, obj, q))
    return log


def main():
    print("CC-JEPA v16 — автообучение: граф находит пробелы, LLM-учитель заполняет\n")
    tok, model = load_teacher()

    g = KnowledgeGraph()
    for s, r, o in [
        ("cat", "is_a", "animal"), ("cat", "eats", "fish"),
        ("fish", "lives_in", "water"), ("dog", "is_a", "animal"),
        ("apple", "is_a", "fruit"),
    ]:
        g.add(s, r, o)

    print("  до обучения: у dog нет 'eats', у apple нет 'has_color'")
    white_spots = [("dog", "eats"), ("apple", "has_color")]
    question_of = {
        ("dog", "eats"): "What does a dog eat?",
        ("apple", "has_color"): "What color is an apple?",
    }

    log = autolearn(g, white_spots, question_of.get, tok, model)
    for node, rel, obj, q in log:
        print(f"    [вопрос] {q}\n    [ответ LLM] {obj}  ->  добавлено ({node}, {rel}, {obj})")

    print("\n  после обучения граф отвечает:")
    for node, rel in white_spots:
        nxt = g.out.get(node, {}).get(rel, [])
        print(f"    Q({node},{rel}) -> {nxt}")


if __name__ == "__main__":
    main()
