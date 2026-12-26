"""通用知识库：D2L 章节、网页、本地笔记都能导入、切分并用 BM25 检索（纯标准库）。

统一的数据结构（data/kb.json）：
  kb = {
    "built_at": "...",
    "chapters": {chapter_code: {"title": ..., "pages": [...]}},   # D2L 章节登记
    "docs": {doc_key: {"doc","origin","source","title","url","saved_at","chunks"}},  # 其他导入的资料
    "chunks": [{"id","origin","source","doc","doc_title","heading","text","url"}, ...]
  }
  origin: "D2L" | "web" | "file"

检索：BM25。中文按「字符二元组」切分（不需要分词库），英文/数字按单词切分。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

from .config import CACHE_DIR, CHAPTER_TITLES, D2L_BASE, KB_PATH

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[a-z0-9]+")
SPACE_RE = re.compile(r"\s+")
MAIN_RE = re.compile(r'<main[^>]*id="quarto-document-content"[^>]*>(.*?)</main>', re.S)
MAX_FETCH_BYTES = 600_000


# ----------------------------------------------------------------------------
# 分词与 BM25
# ----------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """英文按单词、中文按二元字符组切分；中英混排如 softmax回归 -> [softmax, 回归]。"""
    text = text.lower()
    tokens = WORD_RE.findall(text)
    for run in CJK_RE.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def _as_int(value, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


class KB:
    """内存中的知识库：小节列表 + BM25 统计量。"""

    def __init__(self, data: dict):
        self.chapters: dict = data.get("chapters", {})
        self.docs: dict = data.get("docs", {})
        self.built_at: str = data.get("built_at", "")
        self.chunks: list[dict] = data.get("chunks", [])
        self.by_id: dict = {c["id"]: c for c in self.chunks}
        self._build_index()

    @classmethod
    def load(cls) -> "KB | None":
        data = load_kb()
        if not data or not data.get("chunks"):
            return None
        return cls(data)

    def _build_index(self) -> None:
        self._tfs: list[Counter] = []
        self._lens: list[int] = []
        df: Counter = Counter()
        for c in self.chunks:
            tokens = tokenize(c["heading"] + " " + c["heading"] + " " + c["text"])
            tf = Counter(tokens)
            self._tfs.append(tf)
            self._lens.append(len(tokens))
            df.update(tf.keys())
        self._df = df
        self._N = len(self.chunks)
        self._avgdl = (sum(self._lens) / self._N) if self._N else 0.0

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log((self._N - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        q_tokens = tokenize(query or "")
        if not q_tokens or not self._N:
            return []
        terms = [t for t in dict.fromkeys(q_tokens) if t in self._df]
        if not terms:
            return []
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tfs):
            dl = self._lens[i]
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self._avgdl))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        out = []
        for score, i in scored[:top_k]:
            c = self.chunks[i]
            out.append({
                "id": c["id"],
                "origin": c.get("origin", ""),
                "source": c.get("source", ""),
                "doc": c.get("doc", ""),
                "doc_title": c.get("doc_title", ""),
                "heading": c.get("heading", ""),
                "url": c.get("url", ""),
                "score": round(score, 3),
                "snippet": make_snippet(c["text"], query),
            })
        return out


def make_snippet(text: str, query: str, width: int = 200) -> str:
    """以查询词首次出现位置为中心截取一段，供模型快速判断相关性。"""
    flat = SPACE_RE.sub(" ", text).strip()
    terms = [t for t in (query or "").split() if len(t) >= 2]
    pos = -1
    low = flat.lower()
    for t in terms:
        pos = low.find(t.lower())
        if pos >= 0:
            break
    if pos < 0:
        return flat[:width] + ("…" if len(flat) > width else "")
    start = max(0, pos - 30)
    end = min(len(flat), start + width)
    return ("…" if start > 0 else "") + flat[start:end] + ("…" if end < len(flat) else "")


# ----------------------------------------------------------------------------
# HTML 正文抽取
# ----------------------------------------------------------------------------

class _TextExtractor(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    HEAD = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
    BLOCK = {"p", "li", "tr", "pre", "blockquote", "figcaption", "dt", "dd", "th", "td", "div",
             "ul", "ol", "table", "section", "article", "main", "br", "hr"}

    def __init__(self, skip_tags: set[str], skip_class_prefix: tuple[str, ...]):
        super().__init__(convert_charrefs=True)
        self.skip_tags = skip_tags
        self.skip_class_prefix = skip_class_prefix
        self.blocks: list[tuple] = []
        self.buf: list[str] = []
        self.skip = 0
        self.head_level = 0

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_starttag(self, tag, attrs):
        if self.skip > 0:
            if tag not in self.VOID:
                self.skip += 1
            return
        attr_map = dict(attrs)
        classes = (attr_map.get("class") or "").split()
        if tag in self.skip_tags or any(c.startswith(p) for c in classes for p in self.skip_class_prefix):
            if tag not in self.VOID:
                self.skip = 1
            return
        if tag in self.HEAD:
            self._flush()
            self.head_level = self.HEAD[tag]
            self.buf = []
            return
        if tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if self.skip > 0:
            self.skip -= 1
            return
        if self.head_level and tag == f"h{self.head_level}":
            text = self._clean()
            self.buf = []
            if text:
                self.blocks.append(("h", self.head_level, text))
            self.head_level = 0
            return
        if tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if self.skip > 0:
            return
        self.buf.append(data)

    def _clean(self) -> str:
        return SPACE_RE.sub(" ", "".join(self.buf)).strip()

    def _flush(self):
        if self.head_level:  # 正在收集标题文字
            return
        text = self._clean()
        self.buf = []
        if len(text) >= 2:
            self.blocks.append(("p", text))

    def flush(self):
        self._flush()


D2L_SKIP_TAGS = {"script", "style", "nav", "svg", "button", "noscript", "template", "footer", "select", "head", "title"}
D2L_SKIP_CLASS = ("cell-output", "code-copy", "quarto-title-meta", "sidebar", "toc", "prompt", "header-section-number")
WEB_SKIP_TAGS = D2L_SKIP_TAGS | {"header", "aside", "iframe", "form"}
WEB_SKIP_CLASS = ("cell-output", "code-copy", "sidebar", "toc", "prompt", "headerlink", "breadcrumb",
                  "sr-only", "visually-hidden", "footer", "menu", "navbar", "share", "social", "comment", "advert")


def split_long_sections(sections: list[dict], max_chars: int = 1500) -> list[dict]:
    """把过长的小节按段落拆成若干块，避免一个 chunk 过长影响检索粒度。"""
    out: list[dict] = []
    for sec in sections:
        text = sec["text"]
        if len(text) <= max_chars * 1.6:
            out.append(sec)
            continue
        paras = [p for p in text.split("\n") if p.strip()]
        part, buf, size = 1, [], 0
        for para in paras:
            if buf and size + len(para) > max_chars:
                out.append({"heading": sec["heading"] + ("" if part == 1 else f"（续{part}）"), "text": "\n".join(buf)})
                part, buf, size = part + 1, [], 0
            buf.append(para)
            size += len(para)
        if buf:
            out.append({"heading": sec["heading"] + ("" if part == 1 else f"（续{part}）"), "text": "\n".join(buf)})
    return out


def blocks_to_sections(blocks: list[tuple], title: str = "") -> tuple[str, list[dict]]:
    """把 (类型, 内容) 块序列组织成小节；第一个 h1 作文档标题，最浅层级的标题作切分点。"""
    blocks = list(blocks)
    if blocks and blocks[0][0] == "h" and blocks[0][1] == 1:
        title = blocks[0][2] or title
        blocks = blocks[1:]
    levels = [b[1] for b in blocks if b[0] == "h"]
    if not levels:
        text = "\n".join(b[1] for b in blocks if b[0] == "p").strip()
        sections = [{"heading": title or "正文", "text": text}] if len(text) >= 15 else []
        return title, split_long_sections(sections)
    split_level = min(levels)
    sections: list[dict] = []
    cur: dict | None = None
    for b in blocks:
        if b[0] == "h":
            if b[1] <= split_level:
                if cur:
                    sections.append(cur)
                cur = {"heading": b[2], "parts": []}
            else:
                if cur is None:
                    cur = {"heading": title or b[2], "parts": []}
                cur["parts"].append(f"### {b[2]}")
        else:
            if cur is None:
                cur = {"heading": title or "概述", "parts": []}
            cur["parts"].append(b[1])
    if cur:
        sections.append(cur)
    out = [{"heading": s["heading"], "text": "\n".join(s["parts"]).strip()} for s in sections]
    out = [s for s in out if len(s["text"]) >= 15]
    out = split_long_sections(out)
    # 网页里常有按语言标签重复渲染的段落，按正文指纹去重
    seen: set[str] = set()
    unique: list[dict] = []
    for sec in out:
        key = SPACE_RE.sub("", sec["text"])[:160]
        if key in seen:
            continue
        seen.add(key)
        unique.append(sec)
    return title, unique


def parse_d2l_page(html: str) -> tuple[str, list[dict]]:
    """抽取 D2L 页面 <main id="quarto-document-content"> 里的标题和段落。"""
    m = MAIN_RE.search(html)
    body = m.group(1) if m else html
    parser = _TextExtractor(D2L_SKIP_TAGS, D2L_SKIP_CLASS)
    parser.feed(body)
    parser.close()
    parser.flush()
    return blocks_to_sections(parser.blocks)


def parse_generic_html(html: str, fallback_title: str = "") -> tuple[str, list[dict]]:
    """抽取任意网页的标题与正文。"""
    title_m = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    page_title = SPACE_RE.sub(" ", title_m.group(1)).strip() if title_m else ""
    parser = _TextExtractor(WEB_SKIP_TAGS, WEB_SKIP_CLASS)
    parser.feed(html)
    parser.close()
    parser.flush()
    title, sections = blocks_to_sections(parser.blocks, page_title or fallback_title)
    if not sections:
        text = SPACE_RE.sub(" ", re.sub(r"<[^>]+>", " ", html)).strip()
        if len(text) >= 60:
            sections = [{"heading": title or "正文", "text": text[:3000]}]
    return title or page_title or fallback_title, sections


def parse_plain_text(text: str, fallback_title: str = "") -> tuple[str, list[dict]]:
    paras = [SPACE_RE.sub(" ", p).strip() for p in re.split(r"\n\s*\n", text)]
    blocks = [("p", p) for p in paras if p]
    return blocks_to_sections(blocks, fallback_title)


def parse_markdown(text: str, fallback_title: str = "") -> tuple[str, list[dict]]:
    blocks: list[tuple] = []
    buf: list[str] = []

    def flush():
        s = SPACE_RE.sub(" ", " ".join(buf)).strip()
        buf.clear()
        if s:
            blocks.append(("p", s))

    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            flush()
            blocks.append(("h", len(m.group(1)), m.group(2).strip()))
        elif not line.strip():
            flush()
        else:
            buf.append(line.strip())
    flush()
    return blocks_to_sections(blocks, fallback_title)


# ----------------------------------------------------------------------------
# 抓取
# ----------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 30) -> tuple[bytes, str]:
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (course-ta-agent/0.1; educational use)",
        "Accept": "text/html,application/xhtml+xml,text/plain,*/*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    })
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        raw = resp.read(MAX_FETCH_BYTES)
        ctype = resp.headers.get("Content-Type", "")
    return raw, ctype


def _decode(raw: bytes, ctype: str = "") -> str:
    m = re.search(r"charset=([\w-]+)", ctype or "", re.I)
    if not m:
        m = re.search(rb'<meta[^>]+charset=["\']?([\w-]+)', raw[:4096], re.I)
    enc = m.group(1) if m else "utf-8"
    if isinstance(enc, bytes):
        enc = enc.decode("ascii", "ignore")
    try:
        return raw.decode(enc, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _fetch_cached(cache_key: str, url: str, force: bool = False) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{cache_key.replace('/', '__')}.html"
    if path.exists() and not force:
        return path.read_text(encoding="utf-8", errors="replace")
    last_err: Exception | None = None
    for _ in range(2):
        try:
            raw, ctype = _http_get(url)
            html = _decode(raw, ctype)
            path.write_text(html, encoding="utf-8")
            return html
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
    raise RuntimeError(f"抓取失败 {url}: {last_err}")


# ----------------------------------------------------------------------------
# 知识库读写
# ----------------------------------------------------------------------------

def load_kb() -> dict | None:
    if not KB_PATH.exists():
        return None
    try:
        return json.loads(KB_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save_kb(kb: dict) -> None:
    KB_PATH.parent.mkdir(parents=True, exist_ok=True)
    kb.setdefault("docs", {})
    kb.setdefault("chapters", {})
    kb["built_at"] = datetime.now().isoformat(timespec="seconds")
    KB_PATH.write_text(json.dumps(kb, ensure_ascii=False, indent=1), encoding="utf-8")


def _empty_kb() -> dict:
    return {"built_at": "", "chapters": {}, "docs": {}, "chunks": []}


# ----------------------------------------------------------------------------
# D2L 章节
# ----------------------------------------------------------------------------

def chapter_page_keys(chapter: str, force: bool = False) -> list[str]:
    """读取章节索引页，按出现顺序返回该章页面 key（形如 chapter_x/page）。"""
    html = _fetch_cached(f"{chapter}__index", f"{D2L_BASE}/{chapter}/index.html", force)
    pattern = re.compile(r'href="(?:\.\./|\./|/)?' + re.escape(chapter) + r'/([a-z0-9\-]+)\.html"')
    names = [n for n in pattern.findall(html) if n != "index"]
    if not names:
        rel = re.compile(r'href="(?:\./)?([a-z0-9\-]+)\.html"')
        names = [n for n in rel.findall(html) if n != "index"]
    pages: list[str] = []
    for name in names:
        key = f"{chapter}/{name}"
        if key not in pages:
            pages.append(key)
    return pages


def chapter_title(chapter: str, force: bool = False) -> str:
    try:
        html = _fetch_cached(f"{chapter}__index", f"{D2L_BASE}/{chapter}/index.html", force)
        title, _ = parse_d2l_page(html)
        if title:
            return title
    except Exception:
        pass
    return CHAPTER_TITLES.get(chapter, chapter)


def build_kb(chapters: list[str], force: bool = False, echo=print) -> dict:
    """抓取并切分指定 D2L 章节，合并进 data/kb.json 后返回。"""
    kb = load_kb() or _empty_kb()
    for chapter in chapters:
        echo(f"[知识库] 抓取 D2L {chapter} ...")
        pages = chapter_page_keys(chapter, force=force)
        if not pages:
            echo(f"  没有找到页面，跳过 {chapter}（章节代码是否拼写正确？）")
            continue
        kb["chunks"] = [c for c in kb["chunks"] if c.get("chapter") != chapter and c.get("doc") != chapter]
        title = chapter_title(chapter, force=force)
        new_chunks: list[dict] = []
        for key in pages:
            html = _fetch_cached(key, f"{D2L_BASE}/{key}.html", force)
            page_title, sections = parse_d2l_page(html)
            for idx, sec in enumerate(sections):
                new_chunks.append({
                    "id": f"{key}#{idx}",
                    "origin": "D2L",
                    "source": "D2L 教材",
                    "chapter": chapter,
                    "doc": key,
                    "doc_title": page_title or key,
                    "heading": sec["heading"],
                    "text": sec["text"],
                    "url": f"{D2L_BASE}/{key}.html",
                })
        kb["chunks"].extend(new_chunks)
        kb["chapters"][chapter] = {"title": title, "pages": [p.split("/", 1)[1] for p in pages]}
        echo(f"  {len(pages)} 页 -> {len(new_chunks)} 个小节")
    save_kb(kb)
    echo(f"[知识库] 完成：共 {len(kb['chunks'])} 个小节，已保存到 {KB_PATH}")
    return kb


# ----------------------------------------------------------------------------
# 通用资料导入：网页 / 本地文件
# ----------------------------------------------------------------------------

def _save_document(doc: dict, chunks: list[dict]) -> None:
    kb = load_kb() or _empty_kb()
    kb["chunks"] = [c for c in kb["chunks"] if c.get("doc") != doc["doc"]]
    kb["chunks"].extend(chunks)
    kb["docs"][doc["doc"]] = doc
    save_kb(kb)


def _doc_chunks(doc: dict, sections: list[dict]) -> list[dict]:
    return [{
        "id": f"{doc['doc']}#{i}",
        "origin": doc["origin"],
        "source": doc["source"],
        "doc": doc["doc"],
        "doc_title": doc["title"],
        "heading": s["heading"],
        "text": s["text"],
        "url": doc.get("url", ""),
    } for i, s in enumerate(sections)]


def register_web_document(url: str, title: str, sections: list[dict]) -> dict:
    """把已经抽取好的网页正文存入知识库。返回登记信息 doc。"""
    host = urllib.parse.urlparse(url).netloc or "web"
    doc_key = "web:" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    doc = {"doc": doc_key, "origin": "web", "source": f"网页 · {host}", "title": title or host,
           "url": url, "saved_at": datetime.now().isoformat(timespec="seconds"), "chunks": len(sections)}
    _save_document(doc, _doc_chunks(doc, sections))
    return doc


def add_web_document(url: str) -> dict:
    """抓取一个网页，抽取正文并存入知识库。返回登记信息 doc。"""
    raw, ctype = _http_get(url)
    html = _decode(raw, ctype)
    host = urllib.parse.urlparse(url).netloc or "web"
    looks_html = "html" in ctype.lower() or bool(re.search(r"<html|<body|<h1", html[:2000], re.I))
    if looks_html:
        title, sections = parse_generic_html(html, host)
    else:
        title, sections = parse_plain_text(html, host)
    if not sections:
        raise RuntimeError(f"网页没有抽取到正文（可能需要登录或由 JS 动态渲染）：{url}")
    return register_web_document(url, title, sections)


def add_local_document(path: str) -> dict:
    """导入本地 .md / .txt / .html 文件到知识库。返回登记信息 doc。"""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"找不到文件：{p}")
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        raise ValueError("暂不支持 PDF，请先转成 .txt / .md / .html 再导入")
    text = p.read_text(encoding="utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        title, sections = parse_generic_html(text, p.stem)
    elif suffix in {".md", ".markdown"}:
        title, sections = parse_markdown(text, p.stem)
    elif suffix in {".txt", ".text"}:
        title, sections = parse_plain_text(text, p.stem)
    else:
        title, sections = parse_plain_text(text, p.stem)
    if not sections:
        raise RuntimeError(f"文件内容为空或太短，无法切分：{p}")
    doc_key = "file:" + hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:10]
    doc = {"doc": doc_key, "origin": "file", "source": f"文件 · {p.name}", "title": title or p.name,
           "url": "", "saved_at": datetime.now().isoformat(timespec="seconds"), "chunks": len(sections)}
    _save_document(doc, _doc_chunks(doc, sections))
    return doc


def add_document(target: str) -> dict:
    """根据『URL 还是本地路径』自动选择导入方式。"""
    if re.match(r"^https?://", target.strip(), re.I):
        return add_web_document(target.strip())
    return add_local_document(target.strip())


# ----------------------------------------------------------------------------
# 资料清单
# ----------------------------------------------------------------------------

def describe_sources(kb: dict, limit_docs: int = 30) -> str:
    """列出知识库中已有的资料，供 CLI /sources 与模型了解知识边界。"""
    chapters = kb.get("chapters", {})
    docs = kb.get("docs", {})
    chunks = kb.get("chunks", [])
    lines = [f"知识库共 {len(chunks)} 个小节。"]
    if chapters:
        lines.append("D2L 教材章节：")
        for code, info in chapters.items():
            lines.append(f"  - {code}：{info.get('title', '')}（{len(info.get('pages', []))} 页）")
    else:
        lines.append("D2L 教材章节：（尚未导入）")
    if docs:
        lines.append("其他已导入资料：")
        for i, doc in enumerate(list(docs.values())[-limit_docs:], 1):
            tag = "网页" if doc["origin"] == "web" else "文件"
            extra = f"  {doc['url']}" if doc.get("url") else ""
            lines.append(f"  {i}. [{tag}] {doc['title']}（{doc['chunks']} 段）{extra}")
    else:
        lines.append("其他已导入资料：暂无（可用 /add <文件或URL> 或 fetch_webpage 工具添加）")
    return "\n".join(lines)
