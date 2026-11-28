"""房间注册表与本地服务的测试。

两件事要钉住：
1. 旧的三字段 `rooms.json` 必须照常能用（不能因为产品化把别人的配置弄坏）；
2. 服务只发 `app/life/` 里的东西，越界一律 404。
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from watchman_life.rooms import Registry, Room, is_bedroom_name, load_registry, save_registry
from watchman_life.server import build_server


class TestRegistry(unittest.TestCase):
    def _write(self, d: str, obj) -> Path:
        p = Path(d) / "rooms.json"
        p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        return p

    def test_legacy_three_field_config(self):
        """旧格式 {name, port, baseline} 必须照常工作。"""
        with tempfile.TemporaryDirectory() as d:
            p = self._write(
                d,
                {"rooms": [{"name": "主卧", "port": "COM12", "baseline": "a.json"}]},
            )
            reg = load_registry(p)
        self.assertEqual(reg.names, ["主卧"])
        self.assertEqual(reg.bedrooms, ["主卧"])  # 名字含「卧」→ 自动识别
        self.assertEqual(reg.expected, ["主卧"])
        self.assertEqual(reg.tenant, "")

    def test_new_fields(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(
                d,
                {
                    "tenant_id": "org-7",
                    "person": "张阿姨",
                    "rooms": [
                        {"name": "卧室A", "is_bedroom": False, "expected": False},
                        {"name": "客厅", "is_bedroom": True},
                    ],
                },
            )
            reg = load_registry(p)
        self.assertEqual(reg.tenant, "org-7")
        self.assertEqual(reg.person, "张阿姨")
        # 显式 is_bedroom=False 要能压过名字推断
        self.assertEqual(reg.bedrooms, ["客厅"])
        # expected=False 的房间不进"应当在线"清单
        self.assertEqual(reg.expected, ["客厅"])

    def test_missing_file_falls_back_with_warning(self):
        reg = load_registry(Path(tempfile.gettempdir()) / "no-such-rooms.json")
        self.assertTrue(reg.rooms)
        self.assertTrue(any("没有找到" in w for w in reg.warnings))

    def test_broken_json_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rooms.json"
            p.write_text("{ not json", encoding="utf-8")
            reg = load_registry(p)
        self.assertTrue(reg.rooms)
        self.assertTrue(any("读不出来" in w for w in reg.warnings))

    def test_duplicate_names_warn(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(
                d, {"rooms": [{"name": "主卧"}, {"name": "主卧"}]}
            )
            reg = load_registry(p)
        self.assertTrue(any("重复" in w for w in reg.warnings))

    def test_no_bedroom_warns(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"rooms": [{"name": "客厅"}, {"name": "厨房"}]})
            reg = load_registry(p)
        self.assertFalse(reg.bedrooms)
        self.assertTrue(any("卧室" in w for w in reg.warnings))

    def test_save_roundtrip(self):
        reg = Registry(
            tenant="org-1",
            person="李叔",
            rooms=[Room(name="卧室", port="COM3", is_bedroom=True)],
        )
        with tempfile.TemporaryDirectory() as d:
            p = save_registry(Path(d) / "rooms.json", reg)
            again = load_registry(p)
        self.assertEqual(again.tenant, "org-1")
        self.assertEqual(again.person, "李叔")
        self.assertEqual(again.bedrooms, ["卧室"])

    def test_bedroom_name_rule(self):
        for name in ("主卧", "次卧", "卧室", "床位", "睡眠区"):
            self.assertTrue(is_bedroom_name(name), name)
        for name in ("客厅", "厨房", "卫生间"):
            self.assertFalse(is_bedroom_name(name), name)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        root = Path(cls.tmp)
        app = root / "app"
        app.mkdir()
        (app / "index.html").write_text("<h1>hi</h1>", encoding="utf-8")
        (app / "state.json").write_text('{"ok": true}', encoding="utf-8")
        (app / "daily-2026-11-21.md").write_text("# 报告", encoding="utf-8")
        cls.app_dir = app
        cls.exempt = root / "exemptions.json"

        cls.httpd = build_server(
            app_dir=app, exempt_file=cls.exempt, host="127.0.0.1", port=0
        )
        cls.port = cls.httpd.server_address[1]
        cls.t = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.t.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.t.join(timeout=3)

    def _get(self, path: str):
        url = f"http://127.0.0.1:{self.port}{path}"
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    def _post(self, path: str, obj: dict):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_index(self):
        code, body = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn("hi", body)

    def test_state_endpoint(self):
        self.assertEqual(self._get("/state.json")[0], 200)
        self.assertEqual(self._get("/api/life/state")[0], 200)

    def test_health(self):
        code, body = self._get("/api/life/health")
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(body)["ok"])

    def test_report(self):
        code, body = self._get("/api/life/report?day=2026-11-21")
        self.assertEqual(code, 200)
        self.assertIn("报告", body)

    def test_traversal_blocked(self):
        """不许通过 ../ 读到 app 目录之外的文件。"""
        code, _ = self._get("/../watchman_life/schema.py")
        self.assertEqual(code, 404)

    def test_exempt_flow(self):
        code, body = self._post(
            "/api/life/exempt", {"day": "2026-11-21", "reason": "住院", "tenant": "t1"}
        )
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        code, body = self._get("/api/life/exemptions")
        days = [x["day"] for x in json.loads(body)["exemptions"]]
        self.assertIn("2026-11-21", days)

    def test_bad_reason_rejected(self):
        code, body = self._post("/api/life/exempt", {"day": "2026-11-21", "reason": "瞎编"})
        self.assertEqual(code, 400)
        self.assertFalse(body["ok"])


if __name__ == "__main__":
    unittest.main()
