"""手写 ReAct 循环：模型每一步只输出一个 JSON —— 要么调用工具，要么给出最终回答。

循环逻辑：
  1. 把「系统提示 + 历史对话 + 本轮问题」发给模型
  2. 解析模型输出里的 JSON
     - 解析失败：把格式提示追加回去，让它重来
     - 含 tool/args：执行工具，把结果作为新的上下文追加，进入下一步
     - 含 final：结束，返回回答
  3. 超过 max_steps 还没结束：再给一次不带工具的收尾机会
"""

from __future__ import annotations

import json

from .jsonutil import extract_json
from .llm import LLMError
from .tools import debug_args

SYSTEM_PROMPT = """你是机器学习课程的助教，主要教材是《动手学深度学习》(D2L 2.0)，但你不只依赖教材：可以查知识库（D2L 章节 + 已导入的网页和笔记）、抓取外部网页，也可以用自己的知识回答。

可用工具：
__TOOLS__

# 输出协议（每次只输出一个 JSON 对象，不要输出任何其他文字，也不要加代码块标记）
- 调用工具：{"thought": "简短的思考", "tool": "工具名", "args": {"参数": "值"}}
- 直接回答：{"thought": "简短的思考", "final": "给学生的回答"}

# 工作规则
1. 先查再答：涉及课程概念、公式、代码、作业时，先用 search_knowledge 在知识库里检索；需要细节再用 read_section 读完整小节，也可以多次检索、换关键词（中英文术语、缩写都试试）。
2. 不被教材局限：知识库里确实没有时，可以 fetch_webpage 打开可信网页（官方文档、知名课程的开放讲义等），或直接用你自己的知识回答。凡是知识库之外的补充，都要注明来源类别，例如「（补充：教材/知识库之外，来自通用知识）」或「（来源：网页 xxx）」。绝不编造教材小节编号、链接或页码。
3. 学生给出链接、或你想查证外部资料时，用 fetch_webpage（save=true 会顺手存入知识库，之后能直接搜到）。不确定知识库里有什么资料时，先调 list_sources。
4. 学生问到错题、复习计划、薄弱点时，调用 get_review_plan 或 list_mistakes，再给出具体建议。
5. 回答像一个好助教：先给直觉/结论，再给关键公式（LaTeX，用 $...$）或代码要点，最后用一两句话点出「为什么」。回答要精炼，细节留给学生追问。
6. 指明依据：教材内容写清小节（如「详见 D2L 1.4.2 softmax 运算」），导入资料或网页写清出处，通用知识就大方说是补充知识。
7. 工具返回错误时，读错误信息、换一种调用方式，不要重复同样的错误调用。"""

BAD_FORMAT_HINT = """你的上一条输出无法解析为协议要求的 JSON。请只输出一个 JSON 对象，不要加解释或代码块标记，例如：
{"thought": "先查教材", "tool": "search_knowledge", "args": {"query": "softmax"}}
或
{"thought": "信息够了", "final": "你的回答"}"""

MAX_STEPS_HINT = "已达到工具调用步数上限。请不要再调用工具，直接基于上面的信息输出 final JSON 回答。"


def parse_step(text: str) -> dict | None:
    """把模型输出解析成 {"thought","final"} 或 {"thought","tool","args"}；不合协议返回 None。"""
    obj = extract_json(text)
    if not isinstance(obj, dict):
        return None
    final = obj.get("final")
    if isinstance(final, str) and final.strip():
        return {"thought": str(obj.get("thought", "")), "final": final.strip()}
    tool = obj.get("tool")
    if isinstance(tool, str) and tool.strip():
        args = obj.get("args", {})
        if isinstance(args, str):  # 模型偶尔把 args 序列化成字符串
            try:
                args = json.loads(args)
            except (ValueError, TypeError):
                args = {}
        if not isinstance(args, dict):
            args = {}
        return {"thought": str(obj.get("thought", "")), "tool": tool.strip(), "args": args}
    return None


class TaAgent:
    """课程助教 agent：带短期对话记忆的手写 ReAct 循环。"""

    def __init__(self, llm, toolbox, max_steps: int = 8, keep_turns: int = 4):
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.keep_turns = keep_turns
        self.history: list[dict] = []

    def reset(self) -> None:
        self.history = []

    def _system(self) -> str:
        return SYSTEM_PROMPT.replace("__TOOLS__", self.toolbox.specs_text())

    def _remember(self, question: str, answer: str) -> None:
        self.history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        self.history = self.history[-2 * self.keep_turns:]

    def ask(self, question: str, echo=print, verbose: bool = True) -> str:
        messages: list[dict] = [{"role": "system", "content": self._system()}] + self.history
        messages.append({"role": "user", "content": question})
        tools_used = 0
        for step in range(1, self.max_steps + 1):
            try:
                raw = self.llm.chat(messages)
            except LLMError as exc:
                return f"（模型调用失败：{exc}）"
            parsed = parse_step(raw)
            if parsed is None:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": BAD_FORMAT_HINT})
                if verbose:
                    echo("  [格式] 模型输出不符合协议，已要求重试")
                continue
            thought = parsed.get("thought", "").strip()
            if thought and verbose:
                echo(f"  [思考] {thought[:110]}")
            if "final" in parsed:
                self._remember(question, parsed["final"])
                if verbose:
                    echo(f"  [完成] 共 {step} 步，调用工具 {tools_used} 次")
                return parsed["final"]
            tool, args = parsed["tool"], parsed["args"]
            if verbose:
                echo(f"  [工具] {tool}({debug_args(args)[:100]})")
            observation = self.toolbox.call(tool, args)
            tools_used += 1
            if verbose:
                echo(f"  [观察] {observation[:110].replace(chr(10), ' ')} ...")
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"工具 {tool} 的返回结果：\n{observation}\n\n请继续。若信息已足够，就输出 final 回答；否则继续调用工具。",
            })
        # 步数用完：再给一次「不带工具」的收尾机会
        messages.append({"role": "user", "content": MAX_STEPS_HINT})
        try:
            raw = self.llm.chat(messages, temperature=0)
        except LLMError as exc:
            return f"（已达到最大步数，且收尾调用失败：{exc}）"
        parsed = parse_step(raw)
        if parsed and "final" in parsed:
            self._remember(question, parsed["final"])
            if verbose:
                echo(f"  [完成] 达到步数上限 {self.max_steps}，已收尾作答")
            return parsed["final"]
        if verbose:
            echo(f"  [警告] 达到步数上限 {self.max_steps}，仍未能得到最终回答")
        return "（这个问题我查了太多轮资料，仍没整理出可靠答案。请把问题问得更具体一些，我再试一次。）"
