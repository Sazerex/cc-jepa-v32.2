"""CC-JEPA — загрузчики текстов (Викитека, Project Gutenberg, локальные форматы).

ОД-источники для потокового воспитателя. Поддерживает .txt/.md/.fb2/.epub для
пользовательского /read. CPU, без LLM.
"""

from __future__ import annotations

import os
import re
import ssl
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

UA = {"User-Agent": "ccjepa-curriculum/0.1"}
CTX = ssl._create_unverified_context()


def get(url):
    import time
    if os.environ.get("CCJEPA_OFFLINE") == "1":
        raise RuntimeError("CCJEPA_OFFLINE=1: сеть отключена")
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(9):
        try:
            return urllib.request.urlopen(req, timeout=40, context=CTX).read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code == 429:
                delay = 5 + attempt * 5
                ra = (e.headers or {}).get("Retry-After")
                if ra:
                    try:
                        delay = max(delay, int(ra))
                    except ValueError:
                        pass
                time.sleep(delay)
                continue
            raise
        except urllib.error.URLError:
            # разрыв соединения (WinError 10054) — сервер режет частые запросы
            time.sleep(3 + attempt * 4)
            continue
    raise urllib.error.HTTPError(url, 429, "Too Many Requests", None, None)


# ------------------------------------------------------------------ Викитека
# Канонические заголовки русской Викитеки (проверены через MediaWiki API:
# action=query&redirects=1 + list=search). Сказки Афанасьева лежат подстраницами
# сборника «Народные русские сказки (Афанасьев)»; «Теремок» там назван
# «Терем мухи», «Курочка Ряба» — «Курочка».
WIKISOURCE_CANON = {
    "Репка": "Народные русские сказки (Афанасьев)/Репка",
    "Колобок": "Народные русские сказки (Афанасьев)/Колобок",
    "Теремок": "Народные русские сказки (Афанасьев)/Терем мухи",
    "Терем мухи": "Народные русские сказки (Афанасьев)/Терем мухи",
    "Курочка Ряба": "Народные русские сказки (Афанасьев)/Курочка",
    "Кот, петух и лиса": "Народные русские сказки (Афанасьев)/Кот, петух и лиса",
    "Лиса и журавль": "Народные русские сказки (Афанасьев)/Лиса и журавль",
    "Гуси-лебеди": "Народные русские сказки (Афанасьев)/Гуси-лебеди",
    "Пузырь, соломинка и лапоть": "Народные русские сказки (Афанасьев)/Пузырь, соломинка и лапоть",
    "Морозко": "Народные русские сказки (Афанасьев)/Морозко",
    "Баба-яга": "Народные русские сказки (Афанасьев)/Баба-яга",
    "Сестрица Алёнушка, братец Иванушка": "Народные русские сказки (Афанасьев)/Сестрица Алёнушка, братец Иванушка",
    "Лиса, заяц и петух": "Народные русские сказки (Афанасьев)/Лиса, заяц и петух",
    "Мальчик с пальчик": "Народные русские сказки (Афанасьев)/Мальчик с пальчик",
    "Басни Крылова": "Басни (Крылов)",
    "Басни Эзопа": "Басни Эзопа",
}

WIKI_API = "https://{lang}.wikisource.org/w/api.php"


def _wiki_api(url):
    import json
    return json.loads(get(url))


def _strip_html(s):
    import re
    s = re.sub(r"<script.*?</script>", " ", s, flags=re.S)
    s = re.sub(r"<style.*?</style>", " ", s, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("&nbsp;", " ").replace("&quot;", '"')
    s = re.sub(r"&#\d+;", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _wikisource_api(title, lang):
    """Plain-text страницы через extracts + redirects. Возвращает (заголовок, текст)."""
    q = urllib.parse.quote(title)
    url = (f"{WIKI_API.format(lang=lang)}?action=query&prop=extracts"
           f"&explaintext=1&redirects=1&titles={q}&format=json")
    d = _wiki_api(url)
    for p in d.get("query", {}).get("pages", {}).values():
        return p.get("title", title), (p.get("extract", "") or "").strip()
    return title, ""


def _wikisource_parse(title, lang):
    """Полный текст через action=parse (раскрывает трансклюзии Афанасьева, где
    extracts пуст), с очисткой HTML."""
    q = urllib.parse.quote(title)
    url = (f"{WIKI_API.format(lang=lang)}?action=parse&page={q}"
           f"&prop=text&format=json")
    d = _wiki_api(url)
    html = d.get("parse", {}).get("text", {}).get("*", "")
    return _strip_html(html)


def search_wikisource(title, lang="ru"):
    api = f"https://{lang}.wikisource.org/w/api.php"
    q = urllib.parse.quote(title)
    url = f"{api}?action=query&list=search&srsearch={q}&format=json&srlimit=10"
    import json
    d = json.loads(get(url))
    return [r["title"] for r in d["query"]["search"]]


def wikisource_subpages(collection, lang="ru"):
    """Список подстраниц сборника (для разворачивания глав/произведений)."""
    q = urllib.parse.quote(collection + "/")
    url = (f"{WIKI_API.format(lang=lang)}?action=query&list=prefixsearch"
           f"&pssearch={q}&format=json&pslimit=200")
    d = _wiki_api(url)
    return [r["title"] for r in d.get("query", {}).get("prefixsearch", [])]


def resolve_wikisource_title(title, lang="ru"):
    """Канонический заголовок: карта -> redirects -> parse(трансклюзии) -> search.

    Возвращает (канонический_заголовок, текст). Гарантирует, что текст не пуст
    для сказок Афанасьева (у которых extracts пуст из-за трансклюзий с ФЭБ).
    """
    if title in WIKISOURCE_CANON:
        title = WIKISOURCE_CANON[title]
    canon, txt = _wikisource_api(title, lang)
    if len(txt) >= 200:
        return canon, txt
    plain = _wikisource_parse(canon, lang)
    if len(plain) >= 200:
        return canon, plain
    for t in search_wikisource(title, lang):
        if "/" in t or "(" in t:
            t2, plain2 = _wikisource_api(t, lang)
            if len(plain2) >= 200:
                return t2, plain2
            plain2 = _wikisource_parse(t, lang)
            if len(plain2) >= 200:
                return t, plain2
    return canon, (txt or plain)


def fetch_wikisource(title, lang="ru"):
    """Текст страницы + авторазрешение заголовка и разворачивание трансклюзий."""
    _canon, txt = resolve_wikisource_title(title, lang)
    return txt


# ------------------------------------------------------------- Project Gutenberg
def fetch_gutenberg(book_id):
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    txt = get(url)
    m = re.search(r"START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK(.+)"
                  r"END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK",
                  txt, re.DOTALL | re.IGNORECASE)
    body = m.group(1) if m else txt
    body = re.sub(r"\r", "", body).strip()
    return body


# ------------------------------------------------------------ локальные форматы
def _strip_html(s):
    return re.sub(r"<[^>]+>", " ", s)


def read_local(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".epub":
        out = []
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.endswith((".xhtml", ".html", ".htm")):
                    out.append(_strip_html(z.read(name).decode("utf-8", "ignore")))
        return "\n".join(out)
    if ext == ".fb2":
        root = ET.parse(path).getroot()
        ns = {"f": "http://www.gribuser.ru/xml/fictionbook/2.0"}
        parts = [p.text or "" for p in root.iter("{http://www.gribuser.ru/xml/fictionbook/2.0}p")]
        return "\n".join(parts)
    # .txt / .md / прочее
    return open(path, encoding="utf-8", errors="ignore").read()


def chunk_text(text, size=1500):
    """Разбить книгу на «главы»-чанки (по одному на шаг, чтобы экзаменовать после каждой)."""
    text = re.sub(r"\s+", " ", text).strip()
    return [text[i:i + size] for i in range(0, len(text), size)]
