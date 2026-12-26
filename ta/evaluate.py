"""评测：用固定的题目集跑完整助教流程，按「必须提到的关键词组」自动判分。

每题给出若干关键词组，回答里每组至少命中一个词才算过；这样不需要人工批改，
也不依赖裁判模型（可复现、零成本）。结果写入 eval/last_report.json。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from .agent import TaAgent
from .config import ROOT
from .tools import ToolBox

EVAL_PATH = ROOT / "eval" / "eval_set.json"
REPORT_PATH = ROOT / "eval" / "last_report.json"


def load_eval_set(path: Path = EVAL_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def match_groups(answer: str, groups: list[list[str]]) -> tuple[list[str], list[str]]:
    """返回 (命中的关键词, 未命中组的首个关键词)。"""
    low = (answer or "").lower()
    matched, missing = [], []
    for group in groups:
        hit = next((k for k in group if k.lower() in low), None)
        if hit is not None:
            matched.append(hit)
        else:
            missing.append(group[0])
    return matched, missing


def run_eval(llm, kb, trace: bool = False, echo=print, path: Path = EVAL_PATH) -> dict:
    items = load_eval_set(path)
    rows = []
    total = len(items)
    t_start = time.time()
    for i, item in enumerate(items, 1):
        toolbox = ToolBox(kb)
        agent = TaAgent(llm, toolbox, max_steps=6)
        if trace:
            echo(f"\n--- [{i}/{total}] {item['id']}: {item['question']}")
        t0 = time.time()
        answer = agent.ask(item["question"], echo=echo if trace else (lambda *a, **k: None), verbose=trace)
        matched, missing = match_groups(answer, item["must_mention"])
        passed = not missing
        row = {
            "id": item["id"],
            "chapter": item.get("chapter", ""),
            "question": item["question"],
            "passed": passed,
            "coverage": round(len(matched) / len(item["must_mention"]), 2),
            "missing": missing,
            "tools": [t["tool"] for t in toolbox.log],
            "seconds": round(time.time() - t0, 1),
            "answer": answer,
        }
        rows.append(row)
        flag = "通过" if passed else "未过"
        line = (f"[{i:02d}/{total}] {flag}  覆盖 {len(matched)}/{len(item['must_mention'])}  "
                f"工具 {','.join(row['tools']) or '无'}  {row['seconds']}s  {item['id']} {item['question'][:26]}…")
        if not passed:
            line += f"\n       缺少关键词：{missing}"
        echo(line)
    passed_n = sum(1 for r in rows if r["passed"])
    report = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": getattr(llm, "model", "unknown"),
        "total": total,
        "passed": passed_n,
        "accuracy": round(passed_n / total, 3) if total else 0.0,
        "avg_coverage": round(sum(r["coverage"] for r in rows) / total, 3) if total else 0.0,
        "seconds": round(time.time() - t_start, 1),
        "rows": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    searched = sum(1 for r in rows if "search_knowledge" in r["tools"])
    echo("")
    echo(f"[评测] 通过 {passed_n}/{total}（{report['accuracy'] * 100:.0f}%），"
         f"平均关键词覆盖 {report['avg_coverage'] * 100:.0f}%，"
         f"主动检索 {searched}/{total} 题，总用时 {report['seconds']}s")
    echo(f"[评测] 报告已保存：{REPORT_PATH}")
    return report
