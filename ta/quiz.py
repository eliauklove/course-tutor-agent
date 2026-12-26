"""出题与答题流程：检索知识库 -> 生成单选题 -> 逐题作答 -> 判分 -> 错题入库。"""

from __future__ import annotations

import re

from . import progress
from .jsonutil import extract_json
from .llm import LLMError

QUIZ_SYSTEM = "你是机器学习课程的出题老师，负责出单选题检验学生是否真正理解概念。你只输出 JSON，不输出任何其他文字。"


class QuizError(RuntimeError):
    """出题失败（模型输出无法解析等）。"""


def _quiz_prompt(topic: str, n: int, context: str, error: str | None = None) -> str:
    prompt = f"""请针对主题「{topic}」出 {n} 道单选题，用来检验学生是否真正理解（不要考死记硬背的数字或代码细节）。

下面的资料优先（来自课程知识库；若资料与主题关系不大，可结合通用机器学习知识出题）：
{context}

只输出一个 JSON 对象，格式：
{{"questions": [{{"type": "mcq", "topic": "知识点（如：softmax 运算）", "question": "题干", "options": ["选项A", "选项B", "选项C", "选项D"], "answer_index": 0, "explanation": "解析：为什么选它、其它选项错在哪", "source": "依据的小节标题，如 1.4.2 softmax运算；非教材内容写「通用知识」"}}]}}

要求：
- 每题恰好 4 个选项、只有 1 个正确，answer_index 是 0-3 的整数；
- 题目之间不重复，干扰项要似是而非（对应常见误解）；
- 题干用中文，公式用 LaTeX（$...$）。"""
    if error:
        prompt += f"\n\n注意：你上一次的输出有问题（{error}），请重新输出完全合法的 JSON。"
    return prompt


def _gather_context(kb, topic: str, limit_chars: int = 3600) -> tuple[str, list[dict]]:
    hits = kb.search(topic, 4)
    parts = []
    for h in hits:
        chunk = kb.by_id.get(h["id"])
        if not chunk:
            continue
        parts.append(f"【{h['source']} · {h['doc_title']} · {h['heading']}】\n{chunk['text'][:1100]}")
    context = "\n\n".join(parts)[:limit_chars]
    if not context:
        context = "（知识库没有检索到与主题直接相关的资料，请用通用机器学习知识出题，source 写「通用知识」。）"
    return context, hits


def _normalize_question(item, default_topic: str) -> tuple[dict | None, str]:
    if not isinstance(item, dict):
        return None, "题目不是对象"
    question = str(item.get("question") or "").strip()
    options = item.get("options")
    if not question or not isinstance(options, list) or len(options) != 4:
        return None, "缺少题干或选项数不为 4"
    try:
        answer_index = int(item.get("answer_index"))
    except (TypeError, ValueError):
        return None, "answer_index 不是整数"
    if not 0 <= answer_index <= 3:
        return None, "answer_index 超出 0-3"
    options = [str(o).strip() for o in options]
    if any(not o for o in options):
        return None, "存在空选项"
    return {
        "type": "mcq",
        "topic": str(item.get("topic") or default_topic).strip() or default_topic,
        "question": question,
        "options": options,
        "answer_index": answer_index,
        "explanation": str(item.get("explanation") or "").strip(),
        "source": str(item.get("source") or "").strip(),
    }, ""


def generate_quiz(llm, kb, topic: str, n: int = 3, max_attempts: int = 3) -> list[dict]:
    """检索 + 出题，返回规范化后的题目列表。"""
    n = max(1, min(int(n), 8))
    context, _ = _gather_context(kb, topic)
    error: str | None = None
    for _ in range(max_attempts):
        try:
            raw = llm.chat(
                [{"role": "system", "content": QUIZ_SYSTEM}, {"role": "user", "content": _quiz_prompt(topic, n, context, error)}],
                temperature=0.5,
            )
        except LLMError as exc:
            raise QuizError(f"调用模型失败：{exc}") from exc
        obj = extract_json(raw)
        raw_questions = obj.get("questions") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
        if not isinstance(raw_questions, list) or not raw_questions:
            error = "输出里没有 questions 数组"
            continue
        cleaned, problems = [], []
        for q in raw_questions:
            norm, why = _normalize_question(q, topic)
            if norm:
                cleaned.append(norm)
            else:
                problems.append(why)
        if cleaned:
            return cleaned[:n]
        error = "；".join(problems)[:180] or "没有一题通过校验"
    raise QuizError(f"出题失败：{error or '模型输出无法解析'}")


def parse_choice(text: str, count: int = 4) -> int | None:
    """把 A/B/C/D（或 a、1-4）转成下标；无法识别返回 None。"""
    s = (text or "").strip().upper()
    if not s:
        return None
    c = s[0]
    if c in "ABCD" and ord(c) - 65 < count:
        return ord(c) - 65
    if s.isdigit() and 1 <= int(s) <= count:
        return int(s) - 1
    return None


def run_quiz(llm, kb, topic: str, n: int = 3, ask=input, echo=print) -> dict | None:
    """交互式练习：出题 -> 逐题作答 -> 判分 -> 记错题。返回本次成绩；中途退出返回 None。"""
    topic = (topic or "").strip()
    if not topic:
        echo("请给出练习主题，例如：/quiz softmax 回归 3")
        return None
    echo(f"[出题] 主题「{topic}」，共 {n} 题，正在检索知识库并出题……")
    try:
        questions = generate_quiz(llm, kb, topic, n)
    except QuizError as exc:
        echo(f"[出题] {exc}")
        return None
    correct = 0
    wrong: list[dict] = []
    for i, q in enumerate(questions, 1):
        echo("")
        echo(f"第 {i}/{len(questions)} 题（{q['topic']}）")
        echo(q["question"])
        for j, opt in enumerate(q["options"]):
            echo(f"  {'ABCD'[j]}. {opt}")
        idx: int | None = None
        while idx is None:
            try:
                raw = ask("你的答案 (A/B/C/D，输入 q 退出): ")
            except (EOFError, KeyboardInterrupt):
                echo("\n已退出本次练习。")
                return None
            if raw.strip().lower() in {"q", "quit", "exit"}:
                echo("已退出本次练习。")
                return None
            idx = parse_choice(raw)
            if idx is None:
                echo("请输入 A、B、C 或 D。")
        right = "ABCD"[q["answer_index"]]
        if idx == q["answer_index"]:
            correct += 1
            echo("  正确！")
        else:
            chosen = "ABCD"[idx]
            echo(f"  不对。你的答案是 {chosen}，正确答案是 {right}。")
            wrong.append(q)
            progress.add_mistake(
                topic=q["topic"],
                question=f"{q['question']}（选项：{' / '.join('ABCD'[k] + '. ' + o for k, o in enumerate(q['options']))}）",
                user_answer=f"{chosen}. {q['options'][idx]}",
                correct_answer=f"{right}. {q['options'][q['answer_index']]}",
                explanation=q["explanation"],
                source=q["source"] or q["topic"],
            )
        if q["explanation"]:
            echo(f"  解析：{q['explanation']}")
        if q["source"]:
            echo(f"  出处：{q['source']}")
    progress.add_quiz(topic, len(questions), correct)
    echo("")
    echo(f"[结果] 答对 {correct}/{len(questions)} 题。")
    if wrong:
        echo("错题已记入错题本；输入 /review 查看复习建议。")
    else:
        echo("全部正确！可以换一个主题继续练。")
    return {"topic": topic, "total": len(questions), "correct": correct}


def _strip_prefix(text: str) -> str:
    """去掉形如「1.4.2 」「3.3 」的编号，方便按标题找资料。"""
    return re.sub(r"^[0-9]+(?:\.[0-9]+)*\s+", "", (text or "").strip())
