"""Lightweight HTTP + Streamable HTTP MCP client for Lazulite Studio."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx


class StudioClient:
    def __init__(
        self,
        studio_url: str = "http://127.0.0.1:18000",
        mcp_url: str = "http://127.0.0.1:18174/mcp",
        password: str | None = None,
    ) -> None:
        self.studio_url = studio_url.rstrip("/")
        self.mcp_url = mcp_url
        self.http = httpx.Client(timeout=180.0, trust_env=False)
        self._mcp_session_id: str | None = None
        self._rpc_id = 0
        if password is None:
            password = os.getenv("STUDIO_PASSWORD", "batch")
        if password:
            resp = self.http.post(f"{self.studio_url}/api/v1/session", json={"password": password})
            resp.raise_for_status()
            csrf = self.http.cookies.get("studio_csrf")
            if csrf:
                self.http.headers["x-csrf-token"] = csrf

    def close(self) -> None:
        self.http.close()

    # ---- Studio HTTP API ----

    def upload_audio(self, audio_path: Path) -> dict[str, Any]:
        with audio_path.open("rb") as f:
            resp = self.http.post(
                f"{self.studio_url}/api/v1/uploads",
                files={"file": (audio_path.name, f, "audio/mp4")},
            )
        resp.raise_for_status()
        return resp.json()

    def create_project(self, name: str, upload_id: str, source_filename: str) -> dict[str, Any]:
        resp = self.http.post(
            f"{self.studio_url}/api/v1/projects",
            json={"name": name, "upload_id": upload_id, "source_filename": source_filename},
        )
        resp.raise_for_status()
        return resp.json()

    def get_document(self, project_id: str) -> dict[str, Any]:
        resp = self.http.get(f"{self.studio_url}/api/v1/projects/{project_id}/document")
        resp.raise_for_status()
        return resp.json()

    def delete_project(self, project_id: str) -> None:
        resp = self.http.delete(f"{self.studio_url}/api/v1/projects/{project_id}")
        if resp.status_code not in (200, 204, 404):
            resp.raise_for_status()

    # ---- Studio MCP Streamable HTTP ----

    def _mcp_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self._mcp_session_id:
            headers["Mcp-Session-Id"] = self._mcp_session_id
        resp = self.http.post(self.mcp_url, json=payload, headers=headers)
        resp.raise_for_status()
        sid = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id")
        if sid:
            self._mcp_session_id = sid

        ctype = resp.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            last_data = None
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if raw:
                        last_data = json.loads(raw)
            if last_data is None:
                raise RuntimeError(f"Empty SSE response from MCP: {resp.text[:200]}")
            return last_data
        return resp.json()

    def mcp_init(self) -> None:
        self._rpc_id += 1
        self._mcp_post(
            {
                "jsonrpc": "2.0",
                "id": self._rpc_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "lyric-batch", "version": "0.2.0"},
                },
            }
        )
        # Send initialized notification (ignore 202/empty body)
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        if self._mcp_session_id:
            headers["Mcp-Session-Id"] = self._mcp_session_id
        self.http.post(
            self.mcp_url,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=headers,
        )

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if not self._mcp_session_id:
            self.mcp_init()
        self._rpc_id += 1
        res = self._mcp_post(
            {
                "jsonrpc": "2.0",
                "id": self._rpc_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        if "error" in res:
            raise RuntimeError(f"MCP error calling {name}: {res['error']}")
        result = res.get("result", {})
        if result.get("isError"):
            raise RuntimeError(f"MCP tool {name} failed: {result.get('content')}")
        for part in result.get("content", []):
            if part.get("type") == "text":
                txt = part.get("text", "")
                try:
                    return json.loads(txt)
                except json.JSONDecodeError:
                    return txt
        return result
