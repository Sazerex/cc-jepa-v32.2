"""CC-JEPA — локальный визуальный дашборд «Чертогов разума» (http://localhost:8080).

100% офлайн: чистый Python (http.server) + встроенный HTML5/Canvas/JS, без CDN.
Показывает созревание, живой граф, отчёты супервизора и чат с моделью.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\palace_dashboard.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.curriculum_feeder import (
    Brain, load_state, save_state, BRAIN, STREAM_DIR, REAL_CURRICULUM,
    fetch_real_text, mastery_exam, DATA_DIR,
)
from cc_jepa_bench.text_sources import chunk_text
from cc_jepa_bench.v19_1_self_learning_parser import extract_svo, extract_requires
from cc_jepa_bench.v23_3_integration import answer_v23, CORTEX, CognitiveCortex

PORT = 8080

# глобальное состояние стенда
brain = Brain()
if os.path.exists(BRAIN):
    brain.load(BRAIN)
state = load_state()
cortex = CognitiveCortex()
cortex_data = cortex.load()
train_lock = threading.Lock()

training_running = False
training_thread = None
_nlp = None


def _reload_cortex():
    global cortex_data
    cortex_data = cortex.load() or cortex_data
    return cortex_data


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def train_next_chapter(chapter_size=1500, max_chapters=6):
    """Обработать ровно одну следующую не-изученную главу. Вернуть кортеж или None."""
    global brain
    os.makedirs(STREAM_DIR, exist_ok=True)
    for stage, stype, sid in REAL_CURRICULUM:
        try:
            text = fetch_real_text(stype, sid)
        except Exception:
            continue
        if not text:
            continue
        chapters = chunk_text(text, chapter_size)[:max_chapters]
        for ci, ch in enumerate(chapters):
            chk = f"{stype}:{sid}#{ci}"
            if chk in state["done"]:
                continue
            tmp = os.path.join(STREAM_DIR, "current_item.txt")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(ch)
            triples, causal = cortex.ingest_text(_get_nlp(), ch, brain)
            all_triples = triples + causal
            score, _ = mastery_exam(brain, all_triples)
            passed = score >= 0.6
            if passed and os.path.exists(tmp):
                os.remove(tmp)
            state["done"].append(chk)
            state["stage"] = stage
            save_state(state)
            brain.save()
            cortex.save()
            _reload_cortex()
            return (stage, chk, len(triples), round(score, 2), passed)
    return None


def training_loop():
    global training_running
    while training_running:
        with train_lock:
            r = train_next_chapter()
        if r is None:
            training_running = False
            break
        time.sleep(1.0)


def api_train_start():
    global training_running, training_thread
    if training_running:
        return {"status": "already running", **api_status()}
    training_running = True
    training_thread = threading.Thread(target=training_loop, daemon=True)
    training_thread.start()
    return {"status": "started", **api_status()}


def api_train_pause():
    global training_running
    training_running = False
    return {"status": "paused", **api_status()}


def api_status():
    size = os.path.getsize(BRAIN) if os.path.exists(BRAIN) else 0
    audit = state.get("audits", [{}])[-1] if state.get("audits") else {}
    return {
        "stage": state.get("stage", "—"),
        "items_done": len(state.get("done", [])),
        "training": training_running,
        "nodes": len(brain.nodes),
        "edges": len(brain.edges),
        "rels": len(brain.rels),
        "brain_kb": round(size / 1024, 1),
        "tmp_kb": round(sum(os.path.getsize(os.path.join(STREAM_DIR, f))
                            for f in os.listdir(STREAM_DIR))
                        if os.path.exists(STREAM_DIR) else 0, 1),
        "supervisor": audit,
    }


def api_graph(limit=120):
    cx = cortex_data or {}
    lam = {d["node"]: d["l"] for d in (cx.get("lambda") or [])}
    cent = {d["node"]: d["c"] for d in (cx.get("centrality") or [])}
    causal = {"requires", "triggers", "blocks"}
    nodes = [{"id": i, "name": n, "deg": 0, "l": lam.get(n, 0), "c": cent.get(n, 0)}
             for i, n in enumerate(brain.nodes)]
    edges = []
    adj = {}
    for a, r, b in brain.edges:
        a, r, b = int(a), int(r), int(b)
        adj[a] = adj.get(a, 0) + 1
        adj[b] = adj.get(b, 0) + 1
        rel = brain.rels[r]
        edges.append({"s": a, "t": b, "r": rel,
                      "ch": rel if rel in causal else "svo"})
    for n in nodes:
        n["deg"] = adj.get(n["id"], 0)
    if len(nodes) > limit:
        nodes.sort(key=lambda x: -x["deg"])
        keep = {n["id"] for n in nodes[:limit]}
        nodes = [n for n in nodes if n["id"] in keep]
        edges = [e for e in edges if e["s"] in keep and e["t"] in keep]
    return {"nodes": nodes, "edges": edges, "rels": brain.rels}


def api_cortex():
    return _reload_cortex() or {"causal_edges": 0, "channels": {}, "centrality": [],
                                "lambda": [], "tom": {"agents": [], "delusions": [],
                                                      "blind_spots": []},
                                "l3": {"n_protos": 0, "principles": []},
                                "visual": {"grounded": 0, "nodes": [], "lambda": {}}}


def api_vision():
    """Индикатор визуального заземления: Key-Frame события + заземлённые узлы."""
    from cc_jepa_bench.v24_1_vision import make_video, key_frame_trigger
    frames = make_video(40)
    keys = key_frame_trigger(frames)
    skip = 1.0 - len(keys) / len(frames)
    return {
        "total_frames": len(frames),
        "key_frames": len(keys),
        "skipped_ratio": round(skip, 2),
        "grounded": len(cortex.visual_grounded),
    }


def api_audio():
    """Индикатор аудиоконтура: отсечённая тишина (VAD), сегменты, заземление."""
    from cc_jepa_bench.v24_2_audio import make_audio, energy_vad, silence_ratio, speech_segments
    audio = make_audio(10)
    mask = energy_vad(audio)
    segs = speech_segments(mask)
    return {
        "silence_cut": round(silence_ratio(audio, mask), 2),
        "segments": [[round(s, 2), round(e, 2)] for s, e in segs],
        "grounded": len(cortex.visual_grounded),
    }


def api_storage():
    """Индикатор дискового хранилища v25.0: объём БД, L1/L2/L3-узлы, задержка."""
    import time
    from cc_jepa_bench.v25_0_disk_l2_l3 import DiskBackedHierarchy
    path = os.path.join(DATA_DIR, "palace_l2_l3.db")
    if not os.path.exists(path):
        return {"db": "none", "size_mb": 0, "nodes": 0, "edges": 0, "latency_ms": 0}
    h = DiskBackedHierarchy(path)
    t0 = time.perf_counter()
    n = h.node_count()
    e = h.edge_count()
    latency = (time.perf_counter() - t0) * 1000
    size = h.db_size()
    h.close()
    return {"db": path, "size_mb": round(size / 1e6, 1),
            "nodes": n, "edges": e, "latency_ms": round(latency, 2)}


def api_ask(question):
    ans = answer_v23(brain, _reload_cortex(), question)
    path = _wave_path_for(question)
    return {"answer": ans, "path": path}


def _wave_path_for(question):
    q = question.strip().lower().rstrip("?")
    words = q.split()
    for i, w in enumerate(words):
        if i + 2 < len(words) and brain.node_idx.get(w) is not None:
            a, b = w, words[i + 2]
            if brain.node_idx.get(b) is not None and brain.reachable(a, b, 3):
                return _wave_path(a, b)
    return []


def _wave_path(a, b):
    si, oi = brain.node_idx[a], brain.node_idx[b]
    adj = {}
    for x, r, y in brain.edges:
        adj.setdefault(x, []).append(y)
        adj.setdefault(y, []).append(x)
    from collections import deque
    prev = {si: None}
    q = deque([si])
    while q:
        u = q.popleft()
        if u == oi:
            p = []
            while u is not None:
                p.append(brain.nodes[u])
                u = prev[u]
            return p[::-1]
        for v in adj.get(u, []):
            if v not in prev:
                prev[v] = u
                q.append(v)
    return []


def api_train_step():
    with train_lock:
        r = train_next_chapter()
        return {"results": [r] if r else [], "status": api_status()}


HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>Чертоги разума — CC-JEPA</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#0d1117;color:#c9d1d9;display:grid;
grid-template-columns:1fr 320px;grid-template-rows:auto 1fr auto;height:100vh}
#top{grid-column:1/3;padding:10px 16px;border-bottom:1px solid #21262d;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#mid{display:flex;overflow:hidden}
#canvaswrap{flex:1;position:relative}
canvas{width:100%;height:100%;display:block}
#right{width:320px;border-left:1px solid #21262d;display:flex;flex-direction:column}
#chat{flex:1;overflow-y:auto;padding:8px;font-size:13px}
#chat .u{color:#58a6ff}.c{color:#d2a8ff}
#input{padding:8px;border-top:1px solid #21262d;display:flex}
#input input{flex:1;background:#161b22;border:1px solid #30363d;color:#c9d1d9;padding:6px;border-radius:6px}
button{background:#238636;color:#fff;border:none;padding:7px 12px;border-radius:6px;cursor:pointer;font-size:13px}
#bottom{grid-column:1/3;padding:8px 16px;border-top:1px solid #21262d;display:flex;gap:24px;flex-wrap:wrap;font-size:13px}
.metric b{color:#58a6ff;font-size:15px}
#stage{color:#d2a8ff;font-weight:600}
#wave{color:#f0883e}
#cortex{max-height:42%;overflow-y:auto;padding:8px;border-bottom:1px solid #21262d;font-size:12px}
#cortex h4{margin:6px 0 2px;color:#d2a8ff}
#cortex div{line-height:1.5}
#cortex .b{color:#f85149}.cortex .w{color:#f0883e}.cortex .l3{color:#7ee787}
#legend{display:flex;gap:12px;font-size:12px}
#legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}
</style></head><body>
<div id="top">
  <span id="stage">Ступень: —</span>
  <span id="cycle">Цикл: —</span>
  <button onclick="trainStart()">▶ Старт обучения</button>
  <button onclick="trainPause()">⏸ Пауза</button>
  <button onclick="poll()">Обновить</button>
</div>
<div id="mid">
  <div id="canvaswrap"><canvas id="c"></canvas></div>
  <div id="right">
    <div id="cortex"></div>
    <div id="chat"><div class="u">Система: задай вопрос — покажу волну по графу.</div></div>
    <div id="input"><input id="q" placeholder="вопрос..." onkeydown="if(event.key==='Enter')ask()">
      <button onclick="ask()">→</button></div>
  </div>
</div>
<div id="bottom">
  <span class="metric">Узлы <b id="m_nodes">0</b></span>
  <span class="metric">Рёбра <b id="m_edges">0</b></span>
  <span class="metric">Отношения <b id="m_rels">0</b></span>
  <span class="metric">Мозг <b id="m_brain">0 КБ</b></span>
  <span class="metric">tmp_stream <b id="m_tmp">0 КБ</b></span>
  <span id="wave">—</span>
  <div id="legend">
    <span><i style="background:#58a6ff"></i>requires</span>
    <span><i style="background:#f0883e"></i>triggers</span>
    <span><i style="background:#f85149"></i>blocks</span>
    <span><i style="background:#30363d"></i>svo</span>
    <span><i style="background:#f85149"></i>узел λ&gt;0.5</span>
  </div>
</div>
<script>
let GRAPH={nodes:[],edges:[]},WAVE=[];
const cv=document.getElementById('c'),cx=cv.getContext('2d');
function api(u,cb){fetch(u).then(r=>r.json()).then(cb).catch(e=>console.error(e))}
function chat(m){document.getElementById('chat').innerHTML+='<div>'+m+'</div>';}
function trainStart(){
  chat('<div class="u">ИИ: запускаю автообучение… (скачивание → чтение → экзамен → удаление)</div>');
  document.getElementById('wave').textContent='обучение…';
  api('/api/train/start',d=>{chat('<div class="u">ИИ: '+d.status+'</div>');poll();});
}
function trainPause(){
  api('/api/train/pause',d=>{chat('<div class="u">ИИ: '+d.status+'</div>');poll();});
}
function poll(){api('/api/status',d=>{
  document.getElementById('stage').textContent='Ступень: '+d.stage+' (изучено '+d.items_done+')';
  document.getElementById('m_nodes').textContent=d.nodes;
  document.getElementById('m_edges').textContent=d.edges;
  document.getElementById('m_rels').textContent=d.rels;
  document.getElementById('m_brain').textContent=d.brain_kb+' КБ';
  document.getElementById('m_tmp').textContent=d.tmp_kb+' КБ';
  document.getElementById('cycle').textContent='Цикл: '+ (d.tmp_kb>0?'чтение...':'завершён (файл удалён)');
});api('/api/graph',d=>{GRAPH=d;draw()});api('/api/cortex',d=>renderCortex(d));}
function renderCortex(cx){
  const el=document.getElementById('cortex');if(!cx){el.innerHTML='';return;}
  let h='';
  const ch=cx.channels||{};
  h+='<h4>Каузальный граф</h4><div>рёбер: '+cx.causal_edges+
     ' &nbsp;requires='+(ch.requires||0)+' triggers='+(ch.triggers||0)+' blocks='+(ch.blocks||0)+'</div>';
  const lam=(cx.lambda||[]).slice(0,5).map(x=>x.node+'='+x.l).join(', ');
  const cent=(cx.centrality||[]).slice(0,5).map(x=>x.node+'='+x.c).join(', ');
  h+='<h4>Риск λ (тепло)</h4><div class="w">'+lam+'</div>';
  h+='<h4>Causal Centrality</h4><div>'+cent+'</div>';
  const tom=cx.tom||{agents:[],delusions:[],blind_spots:[]};
  h+='<h4>Belief vs World</h4><div>агенты: '+(tom.agents||[]).join(', ')+'</div>';
  h+='<div class="b">заблуждения: '+(tom.delusions||[]).map(d=>d.x+'→'+d.y).join(', ')+'</div>';
  h+='<div class="w">слепые зоны: '+(tom.blind_spots||[]).map(b=>b.x+'→'+b.y).join(', ')+'</div>';
  const l3=cx.l3||{n_protos:0,principles:[]};
  h+='<h4>L3-принципы ('+l3.n_protos+' прототипов)</h4><div class="l3">'+(l3.principles||[]).join('; ')+'</div>';
  el.innerHTML=h;
}
function ask(){const q=document.getElementById('q').value;document.getElementById('q').value='';
  document.getElementById('chat').innerHTML+='<div class="c">Вы: '+q+'</div>';
  api('/api/ask?q='+encodeURIComponent(q),d=>{
    document.getElementById('chat').innerHTML+='<div class="u">ИИ: '+d.answer+'</div>';
    WAVE=d.path;draw();document.getElementById('wave').textContent='волна: '+d.path.join(' → ');
  });}
function draw(){
  cv.width=cv.clientWidth;cv.height=cv.clientHeight;cx.clearRect(0,0,cv.width,cv.height);
  const N=GRAPH.nodes.length;if(!N)return;
  const R=Math.min(cv.width,cv.height)/2-30,cx0=cv.width/2,cy0=cv.height/2;
  const pos={};GRAPH.nodes.forEach((n,i)=>{const a=2*Math.PI*i/N;
    pos[n.id]=[cx0+R*Math.cos(a),cy0+R*Math.sin(a)];});
  const ECOL={requires:'#58a6ff',triggers:'#f0883e',blocks:'#f85149',svo:'#30363d'};
  GRAPH.edges.forEach(e=>{const p=pos[e.s],q=pos[e.t];if(!p||!q)return;
    cx.beginPath();cx.moveTo(p[0],p[1]);cx.lineTo(q[0],q[1]);
    cx.strokeStyle=ECOL[e.ch]||'#30363d';
    cx.lineWidth=(e.ch==='svo')?1:2;cx.stroke();});
  const wset=new Set(WAVE.map(n=>GRAPH.nodes.find(x=>x.name===n)?.id));
  GRAPH.nodes.forEach(n=>{const p=pos[n.id];cx.beginPath();cx.arc(p[0],p[1],3+n.deg,0,7);
    cx.fillStyle=wset.has(n.id)?'#f0883e':(n.l>0.5?'#f85149':(n.c>0?'#58a6ff':'#238636'));cx.fill();
    if(N<40){cx.fillStyle='#c9d1d9';cx.fillText(n.name,p[0],p[1]-5);}});
}
setInterval(poll,1500);poll();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = self.path.split("?")[0]
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if path == "/":
            b = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif path == "/api/status":
            self._json(api_status())
        elif path == "/api/graph":
            self._json(api_graph())
        elif path == "/api/cortex":
            self._json(api_cortex())
        elif path == "/api/vision":
            self._json(api_vision())
        elif path == "/api/audio":
            self._json(api_audio())
        elif path == "/api/storage":
            self._json(api_storage())
        elif path == "/api/ask":
            self._json(api_ask(q.get("q", [""])[0]))
        elif path == "/api/train/step":
            self._json(api_train_step())
        elif path == "/api/train/start":
            self._json(api_train_start())
        elif path == "/api/train/pause":
            self._json(api_train_pause())
        else:
            self._json({"error": "not found"}, 404)

    def log_message(self, *a):
        pass


def main():
    print(f"CC-JEPA — дашборд: http://localhost:{PORT}")
    HTTPServer(("localhost", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
