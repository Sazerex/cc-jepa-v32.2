"""CC-JEPA v15 — локальный LLM-учитель (Qwen3.5-4B) как экстрактор знаний.

Гибрид из STRATEGIC_ASSESSMENT: LLM — «глаза/парсер» (читает прозу, извлекает
чистые тройки «субъект-отношение-объект»), граф CC-JEPA — «память» (хранит,
recall, заземление, нет забывания). Это снимает потолок 0.72 шумного открытого KG:
данные становятся чистыми по построению.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_llm_teacher.py
Первый запуск качает Qwen3.5-4B (~8 ГБ, CUDA).
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_text_graph import traverse, render, ENTITIES, RELATIONS

MODEL_ID = "Qwen/Qwen3.5-4B"

# словарь отношений для демо (расширенный — чтобы LLM не схлопывал в has_a)
REL_VOCAB = ["is_a", "eats", "lives_in", "lives_on", "needs", "contains",
             "has_a", "has_color", "grows_into", "produces", "made_of", "part_of"]


def load_teacher():
    if os.environ.get("CCJEPA_OFFLINE") == "1":
        raise RuntimeError("CCJEPA_OFFLINE=1: LLM-учитель отключён")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"  загрузка учителя ({MODEL_ID}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto")
    return tok, model


def normalize(e):
    """Нормализация сущности: регистр, артикли, простое множественное."""
    e = e.lower().strip()
    for art in ("the ", "a ", "an "):
        if e.startswith(art):
            e = e[len(art):]
    for art in (" the", " a", " an"):
        if e.endswith(art):
            e = e[:-len(art)]
    e = e.strip()
    if e.endswith("s") and not e.endswith("ss") and len(e) > 3:
        e = e[:-1]
    return e


def extract_triples(tok, model, text, max_new=256):
    prompt = (
        f"Extract factual triples (subject, relation, object) from the text.\n"
        f"Use ONLY these relations: {', '.join(REL_VOCAB)}.\n"
        f"Answer with ONLY a JSON array of {{\"s\":..., \"r\":..., \"o\":...}}.\n\n"
        f"Text: {text}"
    )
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
    resp = tok.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)

    m = re.search(r"\[.*\]", resp, re.DOTALL)
    if not m:
        return [], resp
    try:
        triples = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [], resp
    out = []
    for t in triples:
        if not (t.get("s") and t.get("o")):
            continue
        s = normalize(t.get("s", ""))
        r = t.get("r", "").strip().lower()  # отношение НЕ сингуляризуем
        o = normalize(t.get("o", ""))
        if o.endswith(" color"):
            o = o[:-len(" color")]
        out.append((s, r, o))
    return out, resp


def extract_from_text(tok, model, text, chunk_size=4, max_new=512):
    """Разбить длинный текст на группы предложений и извлечь тройки по чанкам."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    triples = []
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i + chunk_size]).strip()
        if not chunk:
            continue
        t, _ = extract_triples(tok, model, chunk, max_new=max_new)
        triples.extend(t)
    return triples


def main():
    print("CC-JEPA v15 — локальный LLM-учитель (гибрид LLM-парсер + граф)\n")
    tok, model = load_teacher()

    text = ("The cat is an animal. Cats eat fish. Fish live in water. "
            "The apple is a fruit. Apples have red color. The dog is an animal. Dogs eat meat.")

    triples, raw = extract_triples(tok, model, text)
    print(f"  LLM извлёк {len(triples)} троек:\n  сырой вывод: {raw.strip()[:200]}\n")
    for s, r, o in triples:
        print(f"    ({s}, {r}, {o})")

    # тройки -> граф CC-JEPA (заземление через BGE-M3 в v15 уже готово; здесь
    # демонстрируем структурную сборку графа + multi-hop recall)
    g = KnowledgeGraph()
    for s, r, o in triples:
        if r in REL_VOCAB:
            g.add(s.lower(), r, o.lower())
    print(f"\n  граф: узлов={len(g.out)} рёбер={g.n_edges}")
    for start, path in [("cat", ["eats"]), ("apple", ["is_a"]), ("fish", ["lives_in"])]:
        steps, ans = traverse(g, start, path)
        if steps:
            print(f"    Q({start},{path}) -> {ans}")


if __name__ == "__main__":
    main()
