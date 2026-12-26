"""助教可用的工具（ToolBox）：知识库检索、读小节、抓网页、看错题与复习计划。

每个工具 = 一个 Python 函数 + 给模型看的说明。模型只能通过 ToolBox.call 调用它们，
调用记录会写进 toolbox.log，方便调试和评测统计。
"""

from __future__ import annotations

import json
import re
import urllib.parse

from . import progress
from .knowledge import (
    KB,
    _decode,
    _http_get,
    describe_sources,
    load_kb,
    parse_generic_html,
    parse_plain_text,
    register_web_document,
)

READ_LIMIT = 2600


def _as_int(value, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def _flat(text: str, width: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= width else text[:width] + "…"


class ToolBox:
    def __init__(self, kb: KB):
        self.kb = kb
        self.log: list[dict] = []
        self.tools = {
            "search_knowledge": {
                "desc": "在知识库里按关键词/问题检索（D2L 教材章节 + 已导入的网页和笔记），返回最相关的小节标题、id 和摘录。回答课程问题前先用它。",
                "params": {"query": "检索词或问题（中英文皆可）", "top_k": "可选，返回条数，默认 5，最多 8"},
                "func": self._search_knowledge,
            },
            "read_section": {
                "desc": "读取某个小节/段落的完整正文（过长会截断）。参数 id 来自 search_knowledge 的结果。",
                "params": {"section_id": "小节 id，例如 chapter_linear-classification/softmax-regression#2 或 web:ab12cd34ef#1"},
                "func": self._read_section,
            },
            "fetch_webpage": {
                "desc": "抓取指定 URL 的网页正文（适合查官方文档、课程外资料或学生给出的链接）。save=true 时会把正文存入知识库，之后 search_knowledge 也能搜到。",
                "params": {"url": "以 http:// 或 https:// 开头的链接", "save": "可选，true（默认）表示同时存入知识库"},
                "func": self._fetch_webpage,
            },
            "list_sources": {
                "desc": "列出知识库里已有资料（已导入的 D2L 章节、网页、文件），用来判断某个问题知识库能否覆盖。",
                "params": {},
                "func": self._list_sources,
            },
            "list_mistakes": {
                "desc": "查看学生最近的错题记录（来自 /quiz 练习）。",
                "params": {"limit": "可选，条数，默认 8"},
                "func": self._list_mistakes,
            },
            "get_review_plan": {
                "desc": "根据错题本统计薄弱知识点并给出复习建议。学生问「我哪里薄弱 / 该怎么复习」时调用。",
                "params": {},
                "func": self._get_review_plan,
            },
        }

    @property
    def names(self) -> list[str]:
        return list(self.tools)

    def specs_text(self) -> str:
        lines = []
        for i, (name, spec) in enumerate(self.tools.items(), 1):
            params = ", ".join(f"{k}: {v}" for k, v in spec["params"].items()) or "（无参数）"
            lines.append(f"{i}. {name}({params})\n   {spec['desc']}")
        return "\n".join(lines)

    def reload(self) -> None:
        """知识库发生变更（导入新资料）后重新加载。"""
        data = load_kb()
        if data:
            self.kb = KB(data)

    def call(self, name: str, args) -> str:
        spec = self.tools.get(name)
        if spec is None:
            return f"错误：不存在名为 {name!r} 的工具。可用工具：{', '.join(self.tools)}"
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return '错误：args 必须是 JSON 对象，例如 {"query": "softmax"}'
        kwargs = {k: v for k, v in args.items() if k in spec["params"]}
        try:
            result = spec["func"](**kwargs)
        except Exception as exc:  # 工具出错时把错误文本交还给模型，让它自己纠正
            result = f"工具执行出错：{type(exc).__name__}: {exc}"
        self.log.append({"tool": name, "args": args, "result": result})
        return result

    # ------------------------------------------------------------------ 检索
    def _search_knowledge(self, query: str = "", top_k=5) -> str:
        query = str(query or "").strip()
        if not query:
            return "错误：query 不能为空。"
        k = _as_int(top_k, 5, 1, 8)
        hits = self.kb.search(query, k)
        if not hits:
            return f"知识库里没有检索到与「{query}」相关的内容。可以换个说法/英文术语再搜，或用 fetch_webpage 查外部资料，或直接用你自己的知识回答并注明来源。"
        lines = []
        for i, r in enumerate(hits, 1):
            lines.append(f"[{i}] {r['source']}《{r['doc_title']}》{r['heading']}  (id={r['id']})\n    {r['snippet']}")
        return "\n".join(lines)

    def _read_section(self, section_id: str = "") -> str:
        sid = str(section_id or "").strip()
        if not sid:
            return "错误：section_id 不能为空，请先用 search_knowledge 获得 id。"
        chunk = self.kb.by_id.get(sid)
        if chunk is None:
            candidates = [c for c in self.kb.chunks if c["id"].startswith(sid) or c.get("doc") == sid]
            if len(candidates) == 1:
                chunk = candidates[0]
            elif candidates:
                listing = "；".join(f"{c['id']}「{c['heading']}」" for c in candidates[:6])
                return f"id {sid!r} 对应多个小节，请选择其一：{listing}"
            else:
                return f"没有找到 id 为 {sid!r} 的小节，请先用 search_knowledge 获取正确 id。"
        text = chunk["text"]
        suffix = f"\n……（已截断，原文共 {len(text)} 字）" if len(text) > READ_LIMIT else ""
        return f"《{chunk.get('doc_title', '')}》{chunk['heading']}（{chunk.get('source', '')}，id={chunk['id']}）\n{text[:READ_LIMIT]}{suffix}"

    # ------------------------------------------------------------------ 网页
    def _fetch_webpage(self, url: str = "", save=True) -> str:
        url = str(url or "").strip()
        if not re.match(r"^https?://", url, re.I):
            return "错误：url 必须以 http:// 或 https:// 开头。"
        raw, ctype = _http_get(url, timeout=25)
        html = _decode(raw, ctype)
        host = urllib.parse.urlparse(url).netloc or "web"
        looks_html = "html" in (ctype or "").lower() or bool(re.search(r"<html|<body|<h1", html[:2000], re.I))
        if looks_html:
            title, sections = parse_generic_html(html, host)
        else:
            title, sections = parse_plain_text(html, host)
        if not sections:
            return f"页面没有抽取到正文（可能需要登录或由 JS 动态渲染）：{url}"
        excerpt = "\n\n".join(f"【{s['heading']}】\n{s['text'][:600]}" for s in sections[:4])
        out = f"网页标题：{title or host}\nURL：{url}\n正文摘录（共 {len(sections)} 段，先展示前 4 段）：\n{excerpt[:2000]}"
        if str(save).lower() not in {"false", "0", "no"}:
            register_web_document(url, title, sections)
            self.reload()
            out += f"\n\n（已存入知识库，共 {len(sections)} 段，之后可用 search_knowledge 检索，id 前缀 {_doc_prefix(url)}）"
        return out

    # ------------------------------------------------------------------ 其他
    def _list_sources(self) -> str:
        data = load_kb() or {}
        return describe_sources(data)

    def _list_mistakes(self, limit=8) -> str:
        limit = _as_int(limit, 8, 1, 30)
        rows = progress.recent_mistakes(limit)
        if not rows:
            return "错题本还是空的（学生还没做错过题，或还没做过 /quiz 练习）。"
        lines = []
        for i, r in enumerate(rows, 1):
            src = f"；出处：{r['source']}" if r.get("source") else ""
            lines.append(
                f"[{i}] 知识点：{r['topic']}（{r['time']}）\n    题目：{_flat(r['question'], 60)}\n"
                f"    学生答案：{r['user_answer']}；正确答案：{r['correct_answer']}{src}"
            )
        return "\n".join(lines)

    def _get_review_plan(self) -> str:
        return progress.render_review(progress.review_plan())


def _doc_prefix(url: str) -> str:
    import hashlib

    return "web:" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]


def debug_args(args) -> str:
    try:
        return json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(args)
