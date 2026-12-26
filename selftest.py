#!/usr/bin/env python3
"""离线自测：不需要 API key。

用「脚本化的假 LLM」把整个流程跑一遍：
  知识库检索 -> 工具调用 -> ReAct 循环（含格式错误重试/未知工具/步数上限）-> 错题本与复习计划 -> 出题判分流程 -> 评测关键词匹配

运行：python selftest.py
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from ta import progress  # noqa: E402
from ta.agent import TaAgent, parse_step  # noqa: E402
from ta.config import DEFAULT_CHAPTERS  # noqa: E402
from ta.evaluate import match_groups  # noqa: E402
from ta.knowledge import KB, build_kb, parse_generic_html, parse_markdown  # noqa: E402
from ta.quiz import QuizError, generate_quiz, parse_choice, run_quiz  # noqa: E402
from ta.tools import ToolBox  # noqa: E402

PASSED = 0
FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  [PASS] {name}")
    else:
        FAILED += 1
        print(f"  [FAIL] {name}  {detail}")


class ScriptedLLM:
    """按剧本依次返回预设回复的假模型，用来在不消耗 token 的情况下测试循环。"""

    model = "scripted-mock"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **kwargs) -> str:
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("脚本化假模型的回复用完了，说明循环次数超出预期")
        return self.responses.pop(0)


def quiet(*args, **kwargs):
    pass


def main() -> int:
    print("== 1. 知识库与 BM25 检索 ==")
    kb = KB.load()
    if kb is None:
        print("  知识库不存在，先构建默认章节……")
        build_kb(DEFAULT_CHAPTERS)
        kb = KB.load()
    check("知识库不少于 200 个小节", kb is not None and len(kb.chunks) >= 200,
          f"实际 {0 if kb is None else len(kb.chunks)}")
    top = kb.search("softmax 交叉熵", 5)
    check("检索「softmax 交叉熵」命中 linear-classification 章",
          any("chapter_linear-classification" in r["id"] for r in top[:3]), str([r["id"] for r in top[:3]]))
    top = kb.search("requires_grad", 3)
    check("检索「requires_grad」命中 autograd 小节",
          any("autograd" in r["id"] for r in top[:2]), str([r["id"] for r in top[:2]]))
    top = kb.search("dropout 暂退法", 3)
    check("检索「dropout 暂退法」命中 dropout 小节",
          any("dropout" in r["id"] for r in top[:3]), str([r["id"] for r in top[:3]]))

    print("== 2. 工具 ==")
    tb = ToolBox(kb)
    res = tb.call("search_knowledge", {"query": "K 折交叉验证"})
    check("search_knowledge 返回编号与 id", "[1]" in res and "id=" in res, res[:90])
    m = re.search(r"id=([^\s)]+)", res)
    sec = tb.call("read_section", {"section_id": m.group(1)}) if m else ""
    check("read_section 能读到对应小节", bool(m) and "折交叉验证" in sec, sec[:80])
    check("read_section 对未知 id 给出提示", "没有找到" in tb.call("read_section", {"section_id": "no_such_id"}))
    check("未知工具返回错误文本", "不存在" in tb.call("nope", {}))
    check("args 不是对象时返回错误文本", "JSON 对象" in tb.call("search_knowledge", ["softmax"]))
    check("list_sources 列出 D2L 章节", "chapter_preliminaries" in tb.call("list_sources", {}))
    check("工具调用被记入日志", len(tb.log) >= 4, f"log={len(tb.log)}")

    print("== 3. 手写 ReAct 循环 ==")
    step_search = json.dumps({"thought": "先查教材", "tool": "search_knowledge", "args": {"query": "softmax 交叉熵"}}, ensure_ascii=False)
    step_final = json.dumps({"thought": "信息够了", "final": "softmax 的输出非负且和为 1，可看作概率分布（详见 D2L 1.4.2 softmax 运算）。"}, ensure_ascii=False)
    llm = ScriptedLLM([step_search, step_final])
    tb = ToolBox(kb)
    agent = TaAgent(llm, tb)
    answer = agent.ask("softmax 是什么？", echo=quiet, verbose=False)
    check("两次模型调用后得到最终回答", "非负" in answer and len(llm.calls) == 2, f"回答={answer[:40]!r} 调用={len(llm.calls)}")
    check("循环中确实执行了工具", any(item["tool"] == "search_knowledge" for item in tb.log))
    check("历史里记下了本轮问答", len(agent.history) == 2)
    check("第二次请求携带了工具观察结果", "工具 search_knowledge 的返回结果" in json.dumps(llm.calls[1], ensure_ascii=False))

    print("== 4. 异常输出与边界情况 ==")
    llm = ScriptedLLM(["抱歉，这次我忘了输出 JSON。", step_final])
    answer = TaAgent(llm, ToolBox(kb)).ask("随便问问", echo=quiet, verbose=False)
    check("格式错误后自动重试并恢复", len(llm.calls) == 2 and "非负" in answer, f"调用={len(llm.calls)}")
    bad_tool = json.dumps({"thought": "试一下", "tool": "no_such_tool", "args": {}}, ensure_ascii=False)
    llm = ScriptedLLM([bad_tool, step_final])
    TaAgent(llm, ToolBox(kb)).ask("x", echo=quiet, verbose=False)
    check("未知工具的错误会反馈给模型", "不存在名为" in json.dumps(llm.calls[1], ensure_ascii=False))
    llm = ScriptedLLM([step_search, step_search, step_search, step_final])
    answer = TaAgent(llm, ToolBox(kb), max_steps=3).ask("一直查", echo=quiet, verbose=False)
    check("超过 max_steps 后收尾作答", "非负" in answer and len(llm.calls) == 4, f"调用={len(llm.calls)}")
    check("parse_step 容忍 ```json 围栏", (parse_step('```json\n{"thought": "t", "final": "ok"}\n```') or {}).get("final") == "ok")
    check("parse_step 容忍前后废话", (parse_step('好的：{"tool": "list_sources", "args": {}} 完毕') or {}).get("tool") == "list_sources")
    check("parse_step 拒绝非 JSON", parse_step("我不知道") is None)
    check("parse_step 处理字符串形式的 args",
          (parse_step('{"tool":"search_knowledge","args":"{\\"query\\": \\"relu\\"}"}') or {}).get("args") == {"query": "relu"})

    print("== 5. 错题本与复习计划 ==")
    orig_store = progress.STORE
    progress.STORE = Path(tempfile.mkdtemp(prefix="ta_test_")) / "progress.json"
    try:
        progress.add_mistake("softmax 运算", "q1", "A", "B", "解析1", "1.4.2 softmax运算")
        progress.add_mistake("softmax 运算", "q2", "A", "B", "解析2", "1.4.2 softmax运算")
        progress.add_mistake("ReLU", "q3", "C", "D", "解析3", "")
        progress.add_quiz("softmax", 3, 2)
        progress.add_quiz("relu", 3, 1)
        plan = progress.review_plan()
        check("薄弱知识点按错误次数排序", plan["weak_topics"][0]["topic"] == "softmax 运算" and plan["weak_topics"][0]["count"] == 2)
        check("统计最近正确率", plan["recent_accuracy"] == round(3 / 6, 3), str(plan["recent_accuracy"]))
        text = progress.render_review(plan)
        check("复习计划文本含薄弱点与建议", "softmax 运算" in text and "下一步建议" in text)
        check("错题按时间后进先出", progress.recent_mistakes(1)[0]["question"] == "q3")
        tb = ToolBox(kb)
        check("list_mistakes 工具可用", "softmax 运算" in tb.call("list_mistakes", {"limit": 5}))
        check("get_review_plan 工具可用", "薄弱知识点" in tb.call("get_review_plan", {}))
    finally:
        progress.STORE = orig_store

    print("== 6. 出题与判分流程 ==")
    progress.STORE = Path(tempfile.mkdtemp(prefix="ta_quiz_")) / "progress.json"
    try:
        quiz_payload = {"questions": [
            {"type": "mcq", "topic": "softmax 运算", "question": "softmax 输出各分量之和等于？",
             "options": ["0", "1", "不一定", "等于类别数"], "answer_index": 1,
             "explanation": "除以 logit 指数之和后，各分量之和为 1。", "source": "1.4.2 softmax运算"},
            {"type": "mcq", "topic": "softmax 运算", "question": "softmax 中取指数的主要作用是？",
             "options": ["保证非负且保持大小顺序", "减少参数量", "加速收敛", "让输出变成 0/1"],
             "answer_index": 0, "explanation": "exp 恒正且单调递增。", "source": "1.4.2 softmax运算"},
        ]}
        llm = ScriptedLLM(["```json\n" + json.dumps(quiz_payload, ensure_ascii=False) + "\n```"])
        inputs = iter(["a", "a"])  # 第 1 题答 A（错，应为 B）；第 2 题答 A（对）
        lines: list[str] = []
        result = run_quiz(llm, kb, "softmax 运算", 2, ask=lambda prompt="": next(inputs), echo=lines.append)
        check("判分得到 1/2 正确", bool(result) and result["correct"] == 1 and result["total"] == 2, str(result))
        check("答错的题自动记入错题本",
              len(progress.recent_mistakes(5)) == 1 and progress.recent_mistakes(1)[0]["topic"] == "softmax 运算")
        check("练习记录写入统计", progress.review_plan()["quiz_count"] == 1)
        check("输出里包含解析与结果", any("解析" in line for line in lines) and any("答对 1/2" in line for line in lines))

        bad = ScriptedLLM(["不是 JSON", "还不是 JSON", "依然不是 JSON"])
        raised = False
        try:
            generate_quiz(bad, kb, "softmax", 2)
        except QuizError:
            raised = True
        check("出题输出连续非法时抛出 QuizError", raised)
    finally:
        progress.STORE = orig_store

    check("parse_choice 识别字母与数字", parse_choice("b") == 1 and parse_choice("C.") == 2 and parse_choice("2") == 1 and parse_choice("xyz") is None)

    print("== 7. 通用网页 / 笔记切分与评测匹配 ==")
    title, secs = parse_markdown("# 我的笔记\n\n## 梯度\n\n梯度指向函数值增长最快的方向，所以更新时沿负梯度走。\n\n## 学习率\n\n学习率太大会让训练剧烈震荡，太小则收敛得很慢。", "笔记")
    check("Markdown 笔记按标题切分", title == "我的笔记" and len(secs) == 2 and secs[0]["heading"] == "梯度")
    title, secs = parse_generic_html(
        "<html><head><title>示例页</title></head><body><nav>导航</nav><h1>主标题</h1>"
        "<p>这是正文的第一段内容，长度足够被保留下来。</p><h2>小节甲</h2>"
        "<p>这是小节甲的正文内容，也足够长，可以保留。</p></body></html>", "x")
    check("通用网页抽取标题与小节", title == "主标题" and len(secs) == 2 and secs[1]["heading"] == "小节甲",
          f"title={title!r} secs={[s['heading'] for s in secs]}")
    matched, missing = match_groups("Softmax 输出非负，而且总和为 1。", [["非负", "正数"], ["和为 1", "总和为 1"]])
    check("评测关键词命中判定", len(matched) == 2 and not missing)
    matched, missing = match_groups("不太清楚", [["非负"], ["和为 1"]])
    check("评测关键词缺失识别", len(missing) == 2)

    print("== 8. 联网抓取（可选） ==")
    tb = ToolBox(kb)
    res = tb.call("fetch_webpage", {"url": "https://docs.python.org/zh-cn/3/library/math.html", "save": False})
    if res.startswith("工具执行出错") or "没有抽取到正文" in res:
        print(f"  [SKIP] 当前网络无法完成抓网测试：{res[:80]}")
    else:
        check("fetch_webpage 能抽取网页正文", "网页标题" in res and "正文摘录" in res, res[:80])

    print()
    print(f"自测完成：通过 {PASSED} 项，失败 {FAILED} 项。")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
