#!/usr/bin/env python3
"""课程助教 agent 的命令行入口（交互式 REPL + 单次子命令）。"""

from __future__ import annotations

import argparse
import sys


def _fix_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_fix_stdout()

from ta import config, progress  # noqa: E402
from ta.agent import TaAgent  # noqa: E402
from ta.evaluate import run_eval  # noqa: E402
from ta.knowledge import KB, add_document, build_kb, describe_sources  # noqa: E402
from ta.llm import LLM, is_llm_ready  # noqa: E402
from ta.quiz import run_quiz  # noqa: E402
from ta.tools import ToolBox  # noqa: E402

NEED_LLM_TEXT = (
    "还没有配置模型接口：请编辑 config.json 填写 api_key"
    "（base_url 和 model 默认指向 DeepSeek，README 里有通义千问 / GLM / Kimi / Ollama 的填法），"
    "或设置环境变量 TA_API_KEY、TA_BASE_URL、TA_MODEL。"
)

HELP_TEXT = """可用命令：
  /quiz <主题> [题数]   按主题出单选题、逐题作答并判分（默认 3 题）
  /mistakes [条数]      查看最近错题
  /review               查看复习计划与薄弱知识点
  /sources              查看知识库里已有的资料
  /add <文件或URL>      导入本地笔记（.md/.txt/.html）或网页到知识库
  /load <章节代码>      追加一个 D2L 章节，例如 /load chapter_optimization
  /build [--force]      重新抓取默认章节
  /eval [trace]         运行评测集 eval/eval_set.json
  /trace on|off         开关「思考 / 工具调用」过程的显示
  /clear                清空对话记忆
  /quit                 退出

直接输入问题即可提问，例如：
  什么是 softmax 回归？
  ReLU 和 sigmoid 的梯度有什么区别？
  帮我看看我最近错题里的薄弱点，排个复习计划"""


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------

def make_llm(cfg: dict) -> LLM | None:
    if not is_llm_ready(cfg):
        return None
    return LLM(cfg["base_url"], cfg["api_key"], cfg["model"], temperature=float(cfg.get("temperature", 0.3)))


def need_llm(llm: LLM | None) -> bool:
    if llm is not None:
        return True
    print(NEED_LLM_TEXT)
    return False


def load_kb_or_build(cfg: dict) -> KB:
    kb = KB.load()
    if kb is not None:
        return kb
    print("[知识库] 还没有本地知识库，首次使用先抓取 D2L 默认章节（大约需要十几秒）……")
    try:
        build_kb(cfg["chapters"])
    except Exception as exc:  # 网络失败时不至于直接崩掉
        print(f"[知识库] 抓取失败：{exc}")
        print("         请检查网络后运行 `python run.py build`，或先用 `python run.py add <文件>` 导入本地笔记。")
        sys.exit(1)
    kb = KB.load()
    if kb is None:
        print("[知识库] 构建失败：没有可用的章节。")
        sys.exit(1)
    return kb


def _int_or(text: str, default: int) -> int:
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return default


def _split_quiz_args(rest: str) -> tuple[str, int]:
    parts = rest.rsplit(" ", 1)
    if len(parts) == 2 and parts[1].isdigit() and parts[0].strip():
        return parts[0].strip(), max(1, min(8, int(parts[1])))
    return rest.strip(), 3


def _print_mistakes(limit: int) -> None:
    rows = progress.recent_mistakes(max(1, limit))
    if not rows:
        print("错题本还是空的。先用 /quiz <主题> 练几题吧。")
        return
    for i, r in enumerate(rows, 1):
        print(f"[{i}] {r['time']}  知识点：{r['topic']}")
        print(f"    题目：{r['question']}")
        print(f"    你的答案：{r['user_answer']}  ｜ 正确答案：{r['correct_answer']}")
        if r.get("explanation"):
            print(f"    解析：{r['explanation']}")
        if r.get("source"):
            print(f"    出处：{r['source']}")


def _sources_text(kb: KB) -> str:
    return describe_sources({"chapters": kb.chapters, "docs": kb.docs, "chunks": kb.chunks})


def _banner(cfg: dict, llm: LLM | None, kb: KB) -> None:
    model = cfg["model"] if llm else "（尚未配置 api_key）"
    print("=" * 64)
    print("  课程助教 agent · 手写 ReAct 循环 + 通用知识库")
    print(f"  模型：{model}")
    print(f"  知识库：{len(kb.chunks)} 个小节 · {len(kb.chapters)} 个 D2L 章节 · {len(kb.docs)} 份其他资料")
    print("  直接输入问题即可提问；/help 查看命令；/quit 退出")
    print("=" * 64)


# ---------------------------------------------------------------------------
# 交互式 REPL
# ---------------------------------------------------------------------------

def repl(cfg: dict) -> int:
    kb = load_kb_or_build(cfg)
    llm = make_llm(cfg)
    toolbox = ToolBox(kb)
    agent = TaAgent(llm, toolbox) if llm is not None else None
    show_trace = bool(cfg.get("show_trace", True))
    _banner(cfg, llm, kb)
    if llm is None:
        print("提示：" + NEED_LLM_TEXT + "\n（现在仍可使用 /sources /add /load /build /mistakes /review 等本地命令）")

    while True:
        try:
            line = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, rest = line[1:].partition(" ")
            cmd, rest = cmd.lower(), rest.strip()
            if cmd in {"quit", "exit", "q"}:
                print("再见。")
                break
            if cmd in {"help", "h", "?"}:
                print(HELP_TEXT)
            elif cmd == "clear":
                if agent:
                    agent.reset()
                print("已清空对话记忆。")
            elif cmd == "trace":
                if rest in {"on", "off"}:
                    show_trace = rest == "on"
                    print(f"思考 / 工具过程显示：{'开' if show_trace else '关'}")
                else:
                    print("用法：/trace on 或 /trace off")
            elif cmd == "quiz":
                if not need_llm(llm):
                    continue
                topic, n = _split_quiz_args(rest)
                run_quiz(llm, kb, topic, n)
            elif cmd == "mistakes":
                _print_mistakes(_int_or(rest, 8))
            elif cmd == "review":
                print(progress.render_review(progress.review_plan()))
            elif cmd in {"sources", "chapters"}:
                print(_sources_text(kb))
            elif cmd == "add":
                if not rest:
                    print("用法：/add <文件路径 或 网页链接>")
                    continue
                try:
                    doc = add_document(rest)
                except Exception as exc:
                    print(f"[导入失败] {exc}")
                    continue
                toolbox.reload()
                kb = toolbox.kb
                tag = "网页" if doc["origin"] == "web" else "文件"
                print(f"[导入成功] [{tag}]《{doc['title']}》{doc['chunks']} 段 → {doc['source']}")
            elif cmd == "load":
                if not rest:
                    print("用法：/load <D2L 章节代码>，例如 /load chapter_optimization")
                    continue
                try:
                    build_kb([rest.split()[0]])
                    toolbox.reload()
                    kb = toolbox.kb
                except Exception as exc:
                    print(f"[加载失败] {exc}")
            elif cmd == "build":
                try:
                    build_kb(cfg["chapters"], force="--force" in rest.split())
                    toolbox.reload()
                    kb = toolbox.kb
                except Exception as exc:
                    print(f"[构建失败] {exc}")
            elif cmd == "eval":
                if not need_llm(llm):
                    continue
                try:
                    run_eval(llm, kb, trace="trace" in rest.split())
                except Exception as exc:
                    print(f"[评测失败] {exc}")
            else:
                print(f"未知命令 /{cmd}，输入 /help 查看命令。")
            continue
        if agent is None:
            if not need_llm(llm):
                continue
        print()
        answer = agent.ask(line, echo=print, verbose=show_trace)
        print(f"\n助教> {answer}")
    return 0


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------

def cmd_ask(args, cfg: dict) -> int:
    llm = make_llm(cfg)
    if not need_llm(llm):
        return 1
    kb = load_kb_or_build(cfg)
    agent = TaAgent(llm, ToolBox(kb))
    question = " ".join(args.question)
    print(f"你> {question}")
    print()
    answer = agent.ask(question, echo=print, verbose=not args.quiet)
    print(f"\n助教> {answer}")
    return 0


def cmd_quiz(args, cfg: dict) -> int:
    llm = make_llm(cfg)
    if not need_llm(llm):
        return 1
    kb = load_kb_or_build(cfg)
    run_quiz(llm, kb, args.topic, args.n)
    return 0


def cmd_build(args, cfg: dict) -> int:
    try:
        build_kb(args.chapters or cfg["chapters"], force=args.force)
    except Exception as exc:
        print(f"[构建失败] {exc}")
        return 1
    return 0


def cmd_load(args, cfg: dict) -> int:
    try:
        build_kb([args.chapter], force=args.force)
    except Exception as exc:
        print(f"[加载失败] {exc}")
        return 1
    return 0


def cmd_add(args, cfg: dict) -> int:
    try:
        doc = add_document(args.target)
    except Exception as exc:
        print(f"[导入失败] {exc}")
        return 1
    tag = "网页" if doc["origin"] == "web" else "文件"
    print(f"[导入成功] [{tag}]《{doc['title']}》{doc['chunks']} 段 → {doc['source']}")
    return 0


def cmd_chapters(args, cfg: dict) -> int:
    print(_sources_text(load_kb_or_build(cfg)))
    return 0


def cmd_mistakes(args, cfg: dict) -> int:
    _print_mistakes(args.limit)
    return 0


def cmd_review(args, cfg: dict) -> int:
    print(progress.render_review(progress.review_plan()))
    return 0


def cmd_eval(args, cfg: dict) -> int:
    llm = make_llm(cfg)
    if not need_llm(llm):
        return 1
    kb = load_kb_or_build(cfg)
    try:
        run_eval(llm, kb, trace=args.trace)
    except Exception as exc:
        print(f"[评测失败] {exc}")
        return 1
    return 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="课程助教 agent：手写 ReAct 循环 + 通用知识库（D2L 教材 / 网页 / 本地笔记）",
    )
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("repl", help="交互式助教（默认）")
    p.set_defaults(func=None)

    p = sub.add_parser("ask", help="单次提问，例如：python run.py ask 什么是softmax")
    p.add_argument("question", nargs="+", help="要问的问题")
    p.add_argument("-q", "--quiet", action="store_true", help="不显示思考与工具调用过程")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("quiz", help="按主题出题练习")
    p.add_argument("topic", help="主题，例如 softmax 回归")
    p.add_argument("n", nargs="?", type=int, default=3, help="题数，默认 3")
    p.set_defaults(func=cmd_quiz)

    p = sub.add_parser("build", help="重新抓取并切分 D2L 章节（默认章节或指定章节）")
    p.add_argument("chapters", nargs="*", help="章节代码，如 chapter_optimization；留空用 config.json 的 chapters")
    p.add_argument("--force", action="store_true", help="忽略本地缓存重新下载")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("load", help="追加一个 D2L 章节")
    p.add_argument("chapter", help="章节代码，如 chapter_optimization")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_load)

    p = sub.add_parser("add", help="导入本地笔记（.md/.txt/.html）或网页到知识库")
    p.add_argument("target", help="文件路径或 http(s) 链接")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("chapters", help="查看知识库已有资料")
    p.set_defaults(func=cmd_chapters)

    p = sub.add_parser("sources", help="同 chapters")
    p.set_defaults(func=cmd_chapters)

    p = sub.add_parser("mistakes", help="查看最近错题")
    p.add_argument("limit", nargs="?", type=int, default=8)
    p.set_defaults(func=cmd_mistakes)

    p = sub.add_parser("review", help="查看复习计划")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("eval", help="运行评测集 eval/eval_set.json")
    p.add_argument("--trace", action="store_true", help="显示每道题的完整推理过程")
    p.set_defaults(func=cmd_eval)

    return parser


KNOWN_COMMANDS = {"repl", "ask", "quiz", "build", "load", "add", "chapters", "sources", "mistakes", "review", "eval"}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and not argv[0].startswith("-") and argv[0] not in KNOWN_COMMANDS:
        argv = ["ask"] + argv  # 方便直接 python run.py "问题"
    args = build_parser().parse_args(argv)
    if config.ensure_config_file():
        print("[配置] 已生成 config.json（api_key 为空）。填入你的模型 api_key 后即可问答、出题和评测。")
    cfg = config.load_config()
    if args.cmd is None or getattr(args, "func", None) is None:
        return repl(cfg)
    return args.func(args, cfg) or 0


if __name__ == "__main__":
    sys.exit(main())
