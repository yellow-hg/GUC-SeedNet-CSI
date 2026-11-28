# -*- coding: utf-8 -*-
r"""
alert_manager.py —— 跌倒告警去重与升级（产品化：告警闭环）

规则（与部署手册/用户手册一致）：
    1. 单次检测到跌倒（fall_state=WATCH 或 fall_alarm=True）→ 进入 **WATCH**（只上墙，不强推）；
    2. 跌倒相关状态持续 **60 秒**未复位 → 升级 **CONFIRMED**（发一次微信/看板红色告警，去重）；
    3. CONFIRMED 后再 **60 秒**无人确认（未 ack）→ 升级 **ESCALATED**（调用电话/短信预留 hook）；
    4. 跌倒状态消失（fall_state=NONE 且 fall_alarm=False）即"复位"，本轮结束；
    5. 同一轮内所有通知只发一次（去重）；人工 ack 后不再升级。

阈值可用环境变量覆盖（便于测试/不同机构）：
    WATCH_TO_CONFIRM_S=60   CONFIRM_TO_ESCALATE_S=60
"""
import os
import time
import threading

WATCH_TO_CONFIRM_S = float(os.environ.get("WATCH_TO_CONFIRM_S", "60"))
CONFIRM_TO_ESCALATE_S = float(os.environ.get("CONFIRM_TO_ESCALATE_S", "60"))

LEVELS = ("NONE", "WATCH", "CONFIRMED", "ESCALATED")


def _fall_related(r: dict) -> bool:
    if r.get("fall_alarm"):
        return True
    return str(r.get("fall_state", "NONE")).upper() in ("WATCH", "CONFIRMED")


class AlertManager:
    def __init__(self, confirm_s: float = None, escalate_s: float = None, clock=None):
        self.confirm_s = WATCH_TO_CONFIRM_S if confirm_s is None else float(confirm_s)
        self.escalate_s = CONFIRM_TO_ESCALATE_S if escalate_s is None else float(escalate_s)
        self.clock = clock or time.time
        self._lock = threading.Lock()
        self._rooms = {}

    def _fresh(self):
        return dict(active=False, start=None, confirmed=False, confirmed_at=None,
                    escalated=False, acked=False, acked_at=None, level="NONE")

    def _get(self, room):
        if room not in self._rooms:
            self._rooms[room] = self._fresh()
        return self._rooms[room]

    def update(self, result: dict, room: str = "主卧", now: float = None) -> dict:
        """喂入一次预测结果；返回 {level, action, changed, ...}。action ∈ None/watch/confirmed/escalated/reset。"""
        now = self.clock() if now is None else float(now)
        with self._lock:
            s = self._get(room)
            changed = False
            action = None
            if not _fall_related(result):
                if s["active"]:
                    s.clear()
                    s.update(self._fresh())
                    changed, action = True, "reset"
                return self._snapshot(room, action, changed, now)
            if not s["active"]:
                s.update(active=True, start=now, level="WATCH")
                changed, action = True, "watch"
            if s["active"] and not s["confirmed"] and (now - s["start"]) >= self.confirm_s:
                s.update(confirmed=True, confirmed_at=now, level="CONFIRMED")
                changed, action = True, "confirmed"
            if s["confirmed"] and not s["acked"] and not s["escalated"] and \
                    (now - s["confirmed_at"]) >= self.escalate_s:
                s.update(escalated=True, level="ESCALATED")
                changed, action = True, "escalated"
            return self._snapshot(room, action, changed, now)

    def ack(self, room: str = "主卧", now: float = None, operator: str = "") -> dict:
        now = self.clock() if now is None else float(now)
        with self._lock:
            s = self._get(room)
            if s["active"]:
                s.update(acked=True, acked_at=now, acked_by=operator or "未署名")
                if s["level"] in ("CONFIRMED", "ESCALATED"):
                    s["level"] = "CONFIRMED"     # 已处理，不再升级
            return self._snapshot(room, "ack", True, now)

    def _snapshot(self, room, action, changed, now):
        s = self._get(room)
        age = round(now - s["start"], 1) if s["start"] else 0.0
        return {"room": room, "level": s["level"], "active": s["active"],
                "acked": s["acked"], "acked_by": s.get("acked_by"),
                "escalated": s["escalated"],
                "since": s["start"], "age_s": age,
                "changed": bool(changed), "action": action,
                "thresholds": {"confirm_s": self.confirm_s, "escalate_s": self.escalate_s}}

    def status(self, room: str = None, now: float = None) -> dict:
        now = self.clock() if now is None else float(now)
        with self._lock:
            if room:
                return self._snapshot(room, None, False, now)
            return {r: self._snapshot(r, None, False, now) for r in self._rooms}

    def reset_all(self):
        with self._lock:
            self._rooms.clear()


def self_test():
    """无依赖自检：时间注入验证 WATCH→CONFIRMED→ESCALATED 与去重/复位。"""
    t = [1000.0]
    am = AlertManager(confirm_s=60, escalate_s=60, clock=lambda: t[0])
    fall = {"fall_alarm": True, "fall_state": "WATCH"}
    none = {"fall_alarm": False, "fall_state": "NONE"}
    ok = True

    r = am.update(fall, "主卧")
    ok &= (r["level"] == "WATCH" and r["action"] == "watch")
    r = am.update(fall, "主卧", now=t[0] + 59)
    ok &= (r["level"] == "WATCH" and r["action"] is None)          # 去重：不重复触发
    r = am.update(fall, "主卧", now=t[0] + 61)
    ok &= (r["level"] == "CONFIRMED" and r["action"] == "confirmed")
    r = am.update(fall, "主卧", now=t[0] + 90)
    ok &= (r["level"] == "CONFIRMED" and r["action"] is None)      # 不重复 confirm
    r = am.update(fall, "主卧", now=t[0] + 122)
    ok &= (r["level"] == "ESCALATED" and r["action"] == "escalated")
    r = am.update(fall, "主卧", now=t[0] + 200)
    ok &= (r["level"] == "ESCALATED" and r["action"] is None)      # 不重复升级
    r = am.update(none, "主卧", now=t[0] + 210)
    ok &= (r["level"] == "NONE" and r["action"] == "reset")
    # ack 停止升级
    am2 = AlertManager(confirm_s=60, escalate_s=60, clock=lambda: 2000.0)
    am2.update(fall, "卫生间")
    am2.update(fall, "卫生间", now=2061)
    a = am2.ack("卫生间", now=2070)
    r = am2.update(fall, "卫生间", now=2140)
    ok &= (a["acked"] is True and r["level"] == "CONFIRMED" and r["escalated"] is False)
    print("alert_manager self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
