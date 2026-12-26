"""错题本、练习记录与复习计划（存 data/progress.json）。"""

from __future__ import annotations

import json
from datetime import datetime

from .config import PROGRESS_PATH

# 测试时可以替换成临时文件
STORE = PROGRESS_PATH


def _load() -> dict:
    if STORE.exists():
        try:
            data = json.loads(STORE.read_text(encoding="utf-8"))
            data.setdefault("mistakes", [])
            data.setdefault("quizzes", [])
            return data
        except (json.JSONDecodeError, OSError):
            pass
    return {"mistakes": [], "quizzes": []}


def _save(data: dict) -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def add_mistake(topic: str, question: str, user_answer: str, correct_answer: str,
                explanation: str = "", source: str = "") -> dict:
    data = _load()
    item = {
        "time": _now(),
        "topic": (topic or "未分类").strip(),
        "question": question,
        "user_answer": user_answer,
        "correct_answer": correct_answer,
        "explanation": explanation,
        "source": source or "",
    }
    data["mistakes"].append(item)
    _save(data)
    return item


def add_quiz(topic: str, total: int, correct: int) -> dict:
    data = _load()
    item = {"time": _now(), "topic": topic, "total": total, "correct": correct}
    data["quizzes"].append(item)
    _save(data)
    return item


def recent_mistakes(limit: int = 8) -> list[dict]:
    """最近的错题（最新的在前）。"""
    return list(reversed(_load()["mistakes"]))[:max(1, limit)]


def review_plan() -> dict:
    """按知识点汇总错题，给出薄弱点排序和下一步建议。"""
    data = _load()
    mistakes = data["mistakes"]
    groups: dict[str, dict] = {}
    for m in mistakes:
        g = groups.setdefault(m["topic"], {
            "topic": m["topic"], "count": 0, "last": "", "sources": [], "examples": [],
        })
        g["count"] += 1
        g["last"] = max(g["last"], m.get("time", ""))
        src = m.get("source") or ""
        if src and src not in g["sources"]:
            g["sources"].append(src)
        if len(g["examples"]) < 2 and m["question"] not in g["examples"]:
            g["examples"].append(m["question"][:48])
    weak = sorted(groups.values(), key=lambda g: g["last"], reverse=True)
    weak = sorted(weak, key=lambda g: g["count"], reverse=True)  # 稳定排序：错误次数优先，同次数看最近
    quizzes = data["quizzes"]
    recent = quizzes[-5:]
    acc = None
    if recent:
        total = sum(q["total"] for q in recent)
        acc = round(sum(q["correct"] for q in recent) / total, 3) if total else None
    advice = []
    for g in weak[:5]:
        if g["sources"]:
            advice.append(f"回看教材/资料「{g['sources'][0]}」，再针对「{g['topic']}」做 3 题。")
        else:
            advice.append(f"针对「{g['topic']}」再练 3 题，并回看对应小节。")
    return {
        "total_mistakes": len(mistakes),
        "weak_topics": weak[:5],
        "recent_accuracy": acc,
        "quiz_count": len(quizzes),
        "advice": advice,
    }


def render_review(plan: dict) -> str:
    head = f"错题总数：{plan['total_mistakes']}；已做练习：{plan['quiz_count']} 次"
    if plan["recent_accuracy"] is not None:
        head += f"；最近练习正确率：{int(plan['recent_accuracy'] * 100)}%"
    lines = [head]
    if not plan["weak_topics"]:
        lines.append("错题本还是空的，先用 /quiz <主题> 练几题吧。")
        return "\n".join(lines)
    lines.append("薄弱知识点（按错误次数排序）：")
    for i, g in enumerate(plan["weak_topics"], 1):
        tail = f"，建议回看：{g['sources'][0]}" if g["sources"] else ""
        lines.append(f"  {i}. {g['topic']}：错 {g['count']} 次（最近 {g['last']}）{tail}")
    lines.append("下一步建议：")
    lines.extend(f"  - {a}" for a in plan["advice"])
    return "\n".join(lines)
