from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


class StudioMCPError(RuntimeError):
    """Raised when an MCP JSON-RPC call fails."""


@dataclass
class MCPImage:
    mime_type: str
    data_base64: str
    saved_path: Path | None = None


@dataclass
class MCPToolResult:
    tool_name: str
    is_error: bool
    text_parts: list[str] = field(default_factory=list)
    parsed_json: Any = None
    images: list[MCPImage] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def combined_text(self) -> str:
        return "\n".join(self.text_parts)


class StudioMCPClient:
    """Minimal Streamable HTTP client for Lazulite Studio MCP (/mcp)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:15174/mcp",
        timeout_s: float = 120.0,
        evidence_dir: Path | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self.evidence_dir = evidence_dir
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=timeout_s, trust_env=False)
        self._session_id: str | None = None
        self._req_id = 0
        self._tools_cache: list[dict[str, Any]] | None = None
        self._image_seq = 0

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "StudioMCPClient":
        self.initialize()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _parse_response(self, resp: httpx.Response) -> dict[str, Any]:
        if resp.status_code >= 400:
            raise StudioMCPError(f"HTTP {resp.status_code} from Studio MCP: {resp.text[:400]}")
        sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
        if sid:
            self._session_id = sid
        ctype = resp.headers.get("content-type", "")
        raw_text = resp.text.strip()
        if not raw_text:
            return {}
        if "text/event-stream" in ctype or raw_text.startswith("event:") or raw_text.startswith("data:"):
            last_payload: dict[str, Any] | None = None
            for line in raw_text.splitlines():
                if line.startswith("data: "):
                    chunk = line[6:].strip()
                    if chunk:
                        last_payload = json.loads(chunk)
            if last_payload is None:
                raise StudioMCPError(f"Empty SSE stream from Studio MCP: {raw_text[:200]}")
            return last_payload
        return json.loads(raw_text)

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, notify: bool = False) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params
        resp = self._http.post(self.url, json=payload, headers=headers)
        if notify:
            if resp.status_code >= 400:
                raise StudioMCPError(f"Notification {method} failed: HTTP {resp.status_code}")
            return {}
        data = self._parse_response(resp)
        if "error" in data and data["error"] is not None:
            raise StudioMCPError(f"MCP error in {method}: {json.dumps(data['error'], ensure_ascii=False)}")
        return data.get("result", {})

    def initialize(self) -> dict[str, Any]:
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "lazulite-agent", "version": "0.1.0"},
            },
        )
        try:
            self._rpc("notifications/initialized", {}, notify=True)
        except StudioMCPError:
            pass
        return result

    def list_tools(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if self._session_id is None:
            self.initialize()
        if self._tools_cache is None or refresh:
            result = self._rpc("tools/list", {})
            self._tools_cache = list(result.get("tools", []))
        return list(self._tools_cache)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> MCPToolResult:
        if self._session_id is None:
            self.initialize()
        result = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        text_parts: list[str] = []
        images: list[MCPImage] = []
        for item in result.get("content", []):
            kind = item.get("type")
            if kind == "text":
                text_parts.append(str(item.get("text", "")))
            elif kind == "image":
                mime = item.get("mimeType", "image/png")
                b64 = item.get("data", "")
                saved_path: Path | None = None
                if self.evidence_dir and b64:
                    self.evidence_dir.mkdir(parents=True, exist_ok=True)
                    self._image_seq += 1
                    ext = "png" if "png" in mime else "jpg"
                    saved_path = self.evidence_dir / f"{self._image_seq:04d}_{name}.{ext}"
                    saved_path.write_bytes(base64.b64decode(b64))
                images.append(MCPImage(mime_type=mime, data_base64=b64, saved_path=saved_path))
        parsed: Any = None
        if len(text_parts) == 1:
            try:
                parsed = json.loads(text_parts[0])
            except json.JSONDecodeError:
                parsed = None
        return MCPToolResult(
            tool_name=name,
            is_error=bool(result.get("isError", False)),
            text_parts=text_parts,
            parsed_json=parsed,
            images=images,
            raw=result,
        )

    def poll_job(
        self,
        job_id: str,
        *,
        interval_s: float = 1.0,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            res = self.call_tool("get_job_status", {"job_id": job_id, "detail": "full"})
            data = res.parsed_json if isinstance(res.parsed_json, dict) else {"raw": res.combined_text}
            status = data.get("status")
            if status in {"succeeded", "failed", "cancelled", "interrupted"}:
                return data
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s (last status={status})")
            time.sleep(interval_s)
