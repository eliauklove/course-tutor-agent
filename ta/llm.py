"""OpenAI 兼容的 Chat Completions 客户端，只用标准库（urllib）。

DeepSeek / 通义千问 / 智谱 GLM / Kimi / Ollama 等都提供 OpenAI 兼容接口，
只要换 config.json 里的 base_url、api_key、model 即可。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    """模型接口调用失败（网络、鉴权、限流等）。"""


class LLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.3, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "stream": False,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:400]
            raise LLMError(f"接口返回 HTTP {exc.code}：{body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(f"无法连接模型接口（{self.base_url}）：{exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError(f"接口返回的不是 JSON：{exc}") from exc
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"接口返回格式不符合 OpenAI 约定：{str(data)[:300]}") from exc


def is_llm_ready(cfg: dict) -> bool:
    """没有 api_key 时，只有本地地址（如 Ollama）视为可用。"""
    if cfg.get("api_key"):
        return True
    base = cfg.get("base_url", "")
    return "localhost" in base or "127.0.0.1" in base
