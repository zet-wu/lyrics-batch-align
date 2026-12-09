from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: LLMUsage = field(default_factory=LLMUsage)
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_output_tokens_per_s(self) -> float | None:
        """Output (including reasoning) / response latency, not pure decode speed."""
        if self.latency_s <= 0:
            return None
        return self.usage.completion_tokens / self.latency_s


class OpenAICompatLLMClient:
    """OpenAI-compatible Chat Completions client for llama-server / vLLM / Strata."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local",
        model: str = "Qwen4-35B-A3B-UD-Q6_K_XL",
        timeout_s: float = 300.0,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        max_tokens: int = 65536,
        max_retries: int = 4,
        retry_backoff_s: float = 5.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.max_tokens = max_tokens
        self.max_retries = max(0, max_retries)
        self.retry_backoff_s = max(0.0, retry_backoff_s)
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout_s, trust_env=False)

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def list_models(self) -> dict[str, Any]:
        resp = self._http.get(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        resp.raise_for_status()
        return resp.json()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort

        retryable_statuses = {429, 500, 502, 503, 504}
        resp: httpx.Response | None = None
        latency = 0.0
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                resp = self._http.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                )
                latency = time.monotonic() - t0
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"LLM transport error after {attempt + 1} attempts: {exc}") from exc
                delay = min(60.0, self.retry_backoff_s * (2**attempt))
                if delay > 0:
                    time.sleep(delay)
                continue
            if resp.status_code in retryable_statuses and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else min(60.0, self.retry_backoff_s * (2**attempt))
                except ValueError:
                    delay = min(60.0, self.retry_backoff_s * (2**attempt))
                if delay > 0:
                    time.sleep(delay)
                continue
            break
        assert resp is not None
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            if isinstance(raw_args, dict):
                args_dict = raw_args
                raw_args_str = json.dumps(raw_args, ensure_ascii=False)
            else:
                raw_args_str = str(raw_args)
                try:
                    args_dict = json.loads(raw_args_str) if raw_args_str.strip() else {}
                except json.JSONDecodeError:
                    args_dict = {"__parse_error__": raw_args_str}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=args_dict if isinstance(args_dict, dict) else {"value": args_dict},
                    raw_arguments=raw_args_str,
                )
            )

        usage_raw = data.get("usage") or {}
        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        completion_details = usage_raw.get("completion_tokens_details") or {}
        usage = LLMUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            total_tokens=int(usage_raw.get("total_tokens") or 0),
            reasoning_tokens=int(completion_details.get("reasoning_tokens") or 0),
            cached_tokens=int(prompt_details.get("cached_tokens") or 0),
        )
        raw_content = str(msg.get("content") or "")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if not reasoning and raw_content:
            m = _THINK_BLOCK_RE.match(raw_content)
            if m:
                reasoning = m.group(1).strip()
                raw_content = raw_content[m.end() :]

        return LLMResponse(
            content=raw_content,
            reasoning_content=str(reasoning) if reasoning is not None else None,
            tool_calls=parsed_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            usage=usage,
            latency_s=latency,
            raw=data,
        )
