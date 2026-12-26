"""从模型输出里稳健地提取 JSON 对象/数组（处理 ``` 围栏、前后废话、单个代码块）。"""

from __future__ import annotations

import json
import re

_FENCE_HEAD = re.compile(r"^```[a-zA-Z0-9_-]*\s*")
_FENCE_TAIL = re.compile(r"\s*```\s*$")


def extract_json(text: str):
    """返回 text 中第一个能解析出的 JSON 对象或数组；找不到返回 None。"""
    if not text:
        return None
    s = text.strip()
    s = _FENCE_HEAD.sub("", s)
    s = _FENCE_TAIL.sub("", s)
    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(s[i:])
        except ValueError:
            continue
        if isinstance(obj, (dict, list)):
            return obj
    return None
