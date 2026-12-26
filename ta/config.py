"""配置读取：config.json 为准，环境变量 TA_BASE_URL / TA_API_KEY / TA_MODEL 可覆盖。"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
KB_PATH = DATA_DIR / "kb.json"
PROGRESS_PATH = DATA_DIR / "progress.json"
CONFIG_PATH = ROOT / "config.json"
EXAMPLE_PATH = ROOT / "config.example.json"

D2L_BASE = "https://zh.d2l.ai"

# 默认导入《动手学深度学习》前四章：预备知识、线性回归、softmax 回归、多层感知机
DEFAULT_CHAPTERS = [
    "chapter_preliminaries",
    "chapter_linear-regression",
    "chapter_linear-classification",
    "chapter_multilayer-perceptrons",
]

CHAPTER_TITLES = {
    "chapter_preliminaries": "预备知识",
    "chapter_linear-regression": "线性神经网络：线性回归",
    "chapter_linear-classification": "线性神经网络：softmax 回归",
    "chapter_multilayer-perceptrons": "多层感知机",
}

DEFAULT_CONFIG = {
    "base_url": "https://api.deepseek.com/v1",
    "api_key": "",
    "model": "deepseek-chat",
    "temperature": 0.3,
    "show_trace": True,
    "chapters": DEFAULT_CHAPTERS,
}


def ensure_config_file() -> bool:
    """config.json 不存在时从 config.example.json 复制一份，返回是否新建。"""
    if CONFIG_PATH.exists():
        return False
    if EXAMPLE_PATH.exists():
        text = EXAMPLE_PATH.read_text(encoding="utf-8")
    else:
        text = json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2)
    CONFIG_PATH.write_text(text, encoding="utf-8")
    return True


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            print(f"[配置] config.json 解析失败（{exc}），暂时使用默认配置。")
    cfg["base_url"] = os.environ.get("TA_BASE_URL", cfg["base_url"])
    cfg["api_key"] = os.environ.get("TA_API_KEY", cfg["api_key"])
    cfg["model"] = os.environ.get("TA_MODEL", cfg["model"])
    if not cfg.get("chapters"):
        cfg["chapters"] = list(DEFAULT_CHAPTERS)
    return cfg
