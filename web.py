#!/usr/bin/env python3
"""课程助教 agent 的本地网页界面（纯标准库 http.server，无第三方依赖）。

用法：
    python web.py                # 启动并自动打开浏览器 http://127.0.0.1:8765
    python web.py --port 9000    # 指定端口
    python web.py --no-open      # 只启动服务，不自动打开浏览器

它复用与命令行完全相同的核心：TaAgent(手写 ReAct 循环) + ToolBox + KB + quiz + progress。
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ta import config, progress  # noqa: E402
from ta.agent import TaAgent  # noqa: E402
from ta.knowledge import KB, add_document, describe_sources  # noqa: E402
from ta.llm import LLM, is_llm_ready  # noqa: E402
from ta.quiz import QuizError, generate_quiz  # noqa: E402
from ta.tools import ToolBox  # noqa: E402

NEED_LLM_TEXT = (
    "还没有配置模型接口：请编辑 config.json 填写 api_key"
    "（base_url 和 model 默认指向 DeepSeek，README 里有通义千问 / GLM / Kimi / Ollama 的填法），"
    "或设置环境变量 TA_API_KEY、TA_BASE_URL、TA_MODEL，然后重启 python web.py。"
)


class App:
    """把 CLI 里的能力包成线程安全的服务对象。"""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.RLock()
        kb = KB.load()
        if kb is None:
            from ta.knowledge import build_kb  # 延迟导入，避免启动时无谓加载

            print("[知识库] 还没有本地知识库，首次使用先抓取 D2L 默认章节（需联网，视网络情况约 1–4 分钟）……")
            build_kb(cfg["chapters"])
            kb = KB.load()
        if kb is None:
            raise RuntimeError("知识库为空，请先在命令行运行：python run.py build")
        self.kb = kb
        self.llm = (
            LLM(cfg["base_url"], cfg["api_key"], cfg["model"], temperature=float(cfg.get("temperature", 0.3)))
            if is_llm_ready(cfg)
            else None
        )
        self.toolbox = ToolBox(self.kb)
        self.agent = TaAgent(self.llm, self.toolbox) if self.llm is not None else None
        self.quizzes: dict[str, dict] = {}

    # ---------- 状态 ----------
    def status(self) -> dict:
        with self.lock:
            raw_docs = self.kb.docs.values() if isinstance(self.kb.docs, dict) else self.kb.docs
            docs = [
                {"title": d.get("title", ""), "source": d.get("source", ""),
                 "origin": d.get("origin", ""), "chunks": d.get("chunks", 0)}
                for d in raw_docs
            ]
            chapters = []
            for code, meta in (self.kb.chapters or {}).items():
                title = meta.get("title", "") if isinstance(meta, dict) else str(meta)
                n = sum(1 for c in self.kb.chunks if c.get("chapter") == code)
                chapters.append({"code": code, "title": title, "chunks": n})
            plan = progress.review_plan()
            return {
                "llm_ready": self.llm is not None,
                "model": self.cfg.get("model", ""),
                "base_url": self.cfg.get("base_url", ""),
                "need_llm_text": NEED_LLM_TEXT,
                "chunks": len(self.kb.chunks),
                "chapters": chapters,
                "docs": docs,
                "mistakes": plan.get("total_mistakes", 0),
                "quiz_count": plan.get("quiz_count", 0),
                "has_history": bool(self.agent and self.agent.history),
            }

    def sources_text(self) -> str:
        with self.lock:
            return describe_sources({"chapters": self.kb.chapters, "docs": self.kb.docs, "chunks": self.kb.chunks})

    def review_text(self) -> str:
        return progress.render_review(progress.review_plan())

    def mistakes_text(self, limit: int = 8) -> str:
        rows = progress.recent_mistakes(limit)
        if not rows:
            return "错题本还是空的。先用「出题练习」做几题试试。"
        out = []
        for i, r in enumerate(rows, 1):
            out.append(f"[{i}] {r['time']}  知识点：{r['topic']}")
            out.append(f"    题目：{r['question']}")
            out.append(f"    你的答案：{r['user_answer']}  ｜ 正确答案：{r['correct_answer']}")
            if r.get("explanation"):
                out.append(f"    解析：{r['explanation']}")
            if r.get("source"):
                out.append(f"    出处：{r['source']}")
        return "\n".join(out)

    # ---------- 问答 ----------
    def ask(self, question: str, verbose: bool = True) -> dict:
        question = (question or "").strip()
        if not question:
            return {"error": "问题不能为空。"}
        if self.agent is None:
            return {"error": NEED_LLM_TEXT, "need_llm": True}
        trace: list[str] = []
        echo = (lambda s: trace.append(str(s).rstrip("\n"))) if verbose else (lambda s: None)
        with self.lock:
            answer = self.agent.ask(question, echo=echo, verbose=verbose)
        return {"answer": answer, "trace": trace}

    def reset(self) -> str:
        if self.agent:
            self.agent.reset()
        return "已清空对话记忆。"

    # ---------- 导入资料 ----------
    def add(self, target: str) -> dict:
        target = (target or "").strip().strip('"').strip("'")
        if not target:
            return {"error": "请填写本地文件路径（.md/.txt/.html）或网页链接（http/https）。"}
        with self.lock:
            try:
                doc = add_document(target)
            except Exception as exc:  # 网络、文件、解析错误都转成可读消息
                return {"error": f"导入失败：{exc}"}
            self.toolbox.reload()
            self.kb = self.toolbox.kb
        tag = "网页" if doc.get("origin") == "web" else "文件"
        return {"message": f"[导入成功] [{tag}]《{doc.get('title', '')}》{doc.get('chunks', 0)} 段 → {doc.get('source', '')}"}

    # ---------- 出题 / 判分 ----------
    def quiz_generate(self, topic: str, n: int = 3) -> dict:
        topic = (topic or "").strip()
        if not topic:
            return {"error": "请填写练习主题，例如「softmax 回归」。"}
        if self.llm is None:
            return {"error": NEED_LLM_TEXT, "need_llm": True}
        try:
            n = max(1, min(int(n), 8))
        except (TypeError, ValueError):
            n = 3
        with self.lock:
            try:
                questions = generate_quiz(self.llm, self.kb, topic, n)
            except QuizError as exc:
                return {"error": str(exc)}
            quiz_id = secrets.token_hex(6)
            self.quizzes[quiz_id] = {"topic": topic, "questions": questions, "time": time.time()}
            # 只保留最近 20 份
            for k in sorted(self.quizzes, key=lambda x: self.quizzes[x]["time"])[:-20]:
                self.quizzes.pop(k, None)
        public = [
            {"topic": q["topic"], "question": q["question"], "options": q["options"]}
            for q in questions
        ]
        return {"quiz_id": quiz_id, "topic": topic, "questions": public}

    def quiz_grade(self, quiz_id: str, answers: list) -> dict:
        with self.lock:
            quiz = self.quizzes.get(quiz_id)
            if not quiz:
                return {"error": "这份练习已失效，请重新出题。"}
            questions = quiz["questions"]
            if not isinstance(answers, list) or len(answers) != len(questions):
                return {"error": "请为每一题选择一个答案。"}
            results, correct = [], 0
            for i, q in enumerate(questions):
                raw = answers[i]
                try:
                    idx = int(raw)
                except (TypeError, ValueError):
                    idx = -1
                if not 0 <= idx <= 3:
                    return {"error": f"第 {i + 1} 题还没有选择答案。"}
                ok = idx == q["answer_index"]
                right = "ABCD"[q["answer_index"]]
                if ok:
                    correct += 1
                else:
                    chosen = "ABCD"[idx]
                    progress.add_mistake(
                        topic=q["topic"],
                        question=f"{q['question']}（选项：{' / '.join('ABCD'[k] + '. ' + o for k, o in enumerate(q['options']))}）",
                        user_answer=f"{chosen}. {q['options'][idx]}",
                        correct_answer=f"{right}. {q['options'][q['answer_index']]}",
                        explanation=q.get("explanation", ""),
                        source=q.get("source", "") or q["topic"],
                    )
                results.append({
                    "chosen": idx,
                    "correct": ok,
                    "answer_index": q["answer_index"],
                    "explanation": q.get("explanation", ""),
                    "source": q.get("source", ""),
                })
            progress.add_quiz(quiz["topic"], len(questions), correct)
            self.quizzes.pop(quiz_id, None)
        return {"topic": quiz["topic"], "total": len(questions), "correct": correct, "results": results}


class Handler(BaseHTTPRequestHandler):
    server_version = "D2LTutorWeb/1.0"
    app: App  # 由 serve() 注入

    # ---------- 基础工具 ----------
    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj: dict, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            return data if isinstance(data, dict) else {}
        except (ValueError, UnicodeDecodeError):
            return {}

    def log_message(self, fmt: str, *args) -> None:  # 安静一点，只打关键日志
        pass

    # ---------- GET ----------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path in {"/", "/index.html"}:
                html = (ROOT / "web" / "index.html").read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
            elif path == "/api/status":
                self._json(self.app.status())
            elif path == "/api/sources":
                self._json({"text": self.app.sources_text()})
            elif path == "/api/review":
                self._json({"text": self.app.review_text()})
            elif path == "/api/mistakes":
                self._json({"text": self.app.mistakes_text()})
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # 防止单个请求把服务打崩
            self._json({"error": f"服务端错误：{exc}"}, 500)

    # ---------- POST ----------
    def do_POST(self) -> None:
        path = urlparse(self.path).path
        data = self._body()
        try:
            if path == "/api/ask":
                self._json(self.app.ask(str(data.get("question", "")), bool(data.get("trace", True))))
            elif path == "/api/reset":
                self._json({"text": self.app.reset()})
            elif path == "/api/add":
                self._json(self.app.add(str(data.get("target", ""))))
            elif path == "/api/quiz":
                self._json(self.app.quiz_generate(str(data.get("topic", "")), data.get("n", 3)))
            elif path == "/api/quiz/grade":
                self._json(self.app.quiz_grade(str(data.get("quiz_id", "")), data.get("answers")))
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:
            self._json({"error": f"服务端错误：{exc}"}, 500)


def serve(host: str, port: int, open_browser: bool) -> None:
    if config.ensure_config_file():
        print("[配置] 已生成 config.json（api_key 为空）。填入你的模型 api_key 后即可问答、出题和评测。")
    cfg = config.load_config()
    try:
        app = App(cfg)
    except Exception as exc:
        print(f"[启动失败] {exc}")
        sys.exit(1)
    Handler.app = app
    try:
        httpd = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        print(f"[启动失败] 端口 {port} 无法监听（可能被占用）：{exc}")
        print(f"         换一个端口试试：python web.py --port {port + 1}")
        sys.exit(1)
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    print("=" * 60)
    print("  课程助教 agent · 网页界面")
    print(f"  地址：{url}")
    print(f"  模型：{cfg['model'] if app.llm else '（尚未配置 api_key，问答与出题不可用）'}")
    print(f"  知识库：{len(app.kb.chunks)} 个小节 · {len(app.kb.chapters)} 个 D2L 章节 · {len(app.kb.docs)} 份其他资料")
    print("  按 Ctrl+C 停止")
    print("=" * 60)
    if open_browser:
        threading.Thread(target=lambda: (time.sleep(0.6), webbrowser.open(url)), daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="课程助教 agent 网页界面")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="端口，默认 8765")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()
    serve(args.host, args.port, not args.no_open)


if __name__ == "__main__":
    main()
