"""本地服务：家属端页面 + 最小 API。纯标准库。

    python -m watchman_life serve --port 8791

为什么不用 FastAPI / 不挂到 `seed_api`：`seed_api` 那条链路要 torch，
而生活层是"树莓派装个 Python 就能跑"。把两者绑在一起，等于把最轻的那层
拖进最重的那层。这里只用 `http.server`，零依赖。

端点：

    GET  /                      家属端首页（app/life/index.html）
    GET  /<静态文件>             同目录静态资源
    GET  /state.json            状态包（页面读它）
    GET  /api/life/state        同上，给外部客户端轮询
    GET  /api/life/health       服务与房间健康状况
    GET  /api/life/report?day=  某天的 Markdown 报告
    GET  /api/life/exemptions   已记录的家属确认
    POST /api/life/exempt       新增一条确认 {"day","reason","tenant"}
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .anomaly import EXEMPT_REASONS, add_exemption, load_exemptions
from .rooms import load_registry

__all__ = ["serve", "build_server"]

DEFAULT_PORT = 8791
REPO_ROOT = Path(__file__).resolve().parent.parent

_EXTRA_TYPES = {
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def _content_type(path: Path) -> str:
    return (
        _EXTRA_TYPES.get(path.suffix)
        or mimetypes.guess_type(str(path))[0]
        or "application/octet-stream"
    )


def build_server(
    *,
    app_dir: str | Path = REPO_ROOT / "app" / "life",
    exempt_file: str | Path = REPO_ROOT / "out" / "exemptions.json",
    rooms_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    verbose: bool = False,
) -> ThreadingHTTPServer:
    app_root = Path(app_dir).resolve()
    exempt_path = Path(exempt_file).resolve()

    class Handler(BaseHTTPRequestHandler):
        server_version = "WatchmanLife/0.5"
        protocol_version = "HTTP/1.1"

        # ---------------- 工具

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, obj: Any):
            body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self._send(code, body, "application/json; charset=utf-8")

        def _error(self, code: int, msg: str):
            self._json(code, {"ok": False, "error": msg})

        def log_message(self, fmt, *args):  # noqa: A003
            if verbose:
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _static(self, rel: str) -> bool:
            """安全地发静态文件。越界直接 404，不暴露仓库其它目录。"""
            rel = rel.lstrip("/").split("?", 1)[0]
            if rel in ("", "/"):
                rel = "index.html"
            target = (app_root / rel).resolve()
            try:
                target.relative_to(app_root)  # 防 ../ 穿越
            except ValueError:
                self._error(404, "not found")
                return True
            if not target.is_file():
                return False
            self._send(200, target.read_bytes(), _content_type(target))
            return True

        # ---------------- GET

        def do_HEAD(self):  # noqa: N802
            self.do_GET()

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            path, qs = u.path, parse_qs(u.query)

            if path in ("/state.json", "/api/life/state"):
                f = app_root / "state.json"
                if not f.is_file():
                    self._error(404, "还没有状态包，先运行 python -m watchman_life export")
                    return
                self._send(200, f.read_bytes(), "application/json; charset=utf-8")
                return

            if path == "/api/life/health":
                reg = load_registry(rooms_path)
                f = app_root / "state.json"
                age = None
                if f.is_file():
                    age = round(datetime.now().timestamp() - f.stat().st_mtime, 1)
                self._json(
                    200,
                    {
                        "ok": True,
                        "version": "0.5.0",
                        "app_dir": str(app_root),
                        "state_exists": f.is_file(),
                        "state_age_s": age,
                        "tenant": reg.tenant,
                        "person": reg.person,
                        "rooms": reg.names,
                        "bedrooms": reg.bedrooms,
                        "warnings": reg.warnings,
                    },
                )
                return

            if path == "/api/life/report":
                day = (qs.get("day") or [""])[0]
                if day:
                    cand = app_root / f"daily-{day}.md"
                else:
                    cands = sorted(app_root.glob("daily-*.md"))
                    cand = cands[-1] if cands else None
                if not cand or not cand.is_file():
                    self._error(404, "找不到该日报告")
                    return
                self._send(200, cand.read_bytes(), "text/markdown; charset=utf-8")
                return

            if path == "/api/life/exemptions":
                self._json(200, {"ok": True, "exemptions": [x.to_dict() for x in load_exemptions(exempt_path)]})
                return

            if self._static(path):
                return
            self._error(404, "not found")

        # ---------------- POST

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path != "/api/life/exempt":
                self._error(404, "not found")
                return

            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._error(400, "请求体不是合法 JSON")
                return

            day = str(body.get("day") or "").strip()
            reason = str(body.get("reason") or "").strip()
            tenant = str(body.get("tenant") or "").strip()

            if not day:
                self._error(400, "缺少 day")
                return
            if reason not in EXEMPT_REASONS:
                self._error(400, f"原因必须是：{'、'.join(EXEMPT_REASONS)}")
                return

            try:
                ex = add_exemption(exempt_path, day, reason, tenant)
            except (OSError, ValueError) as e:
                self._error(500, f"记录失败：{e}")
                return

            self._json(200, {"ok": True, "exemption": ex.to_dict(),
                             "note": "已记录：当天不判异常，也不计入习惯基线"})

    return ThreadingHTTPServer((host, port), Handler)


def serve(
    *,
    app_dir: str | Path = REPO_ROOT / "app" / "life",
    exempt_file: str | Path = REPO_ROOT / "out" / "exemptions.json",
    rooms_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    verbose: bool = False,
) -> None:
    httpd = build_server(
        app_dir=app_dir,
        exempt_file=exempt_file,
        rooms_path=rooms_path,
        host=host,
        port=port,
        verbose=verbose,
    )
    reg = load_registry(rooms_path)
    print(f"守望生活层 · 本地服务  http://{host}:{port}/")
    print(f"  页面目录：{Path(app_dir)}")
    print(f"  确认文件：{Path(exempt_file)}")
    print(f"  租户：{reg.tenant or '（未配置）'}  房间：{'、'.join(reg.names)}")
    if reg.warnings:
        for w in reg.warnings:
            print(f"  ⚠️ {w}")
    print("  Ctrl+C 停止")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()
