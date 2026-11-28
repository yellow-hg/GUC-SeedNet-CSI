"""房间注册表。

产品化之后，`rooms.json` 不只是串口清单，它还要回答三个问题：

1. **哪间是卧室**——决定能不能判断起床、就寝、起夜（红线 4）；
2. **哪间应当在线**——掉线的房间必须被点名，不能从统计里静默消失（红线 3）；
3. **属于哪个租户**——机构版一个主机管多户，`tenant_id` 要从这里开始贯穿。

向后兼容：旧的 `{name, port, baseline}` 三字段写法照常能用，
`is_bedroom` 不给就按房间名推断（含「卧/床/睡」），`expected` 不给就是 True。

不依赖 `watchman_seed/rooms.py`：那一层是串口采集用的，这一层是产品语义用的。
两者读同一个文件，各取所需。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

DEFAULT_ROOMS: tuple[dict, ...] = (
    {"name": "主卧", "port": "COM12", "baseline": "csi_firmware/tools/raw/amp_baseline.json"},
)

#: 卧室房间名关键词
BEDROOM_KEYWORDS: tuple[str, ...] = ("卧", "床", "睡")

DEFAULT_REGISTRY_PATH = Path("watchman_seed") / "rooms.json"


def is_bedroom_name(name: str) -> bool:
    return any(k in name for k in BEDROOM_KEYWORDS)


@dataclass(slots=True)
class Room:
    name: str
    port: str = ""
    baseline: str = ""
    is_bedroom: bool = False
    expected: bool = True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "port": self.port,
            "baseline": self.baseline,
            "is_bedroom": self.is_bedroom,
            "expected": self.expected,
        }


@dataclass(slots=True)
class Registry:
    """一个租户（一户人家）的房间清单。"""

    tenant: str = ""
    person: str = ""
    rooms: list[Room] = field(default_factory=list)
    source: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [r.name for r in self.rooms]

    @property
    def bedrooms(self) -> list[str]:
        return [r.name for r in self.rooms if r.is_bedroom]

    @property
    def expected(self) -> list[str]:
        return [r.name for r in self.rooms if r.expected]

    def get(self, name: str) -> Room | None:
        for r in self.rooms:
            if r.name == name:
                return r
        return None

    def to_dict(self) -> dict:
        return {
            "tenant": self.tenant,
            "person": self.person,
            "source": self.source,
            "rooms": [r.to_dict() for r in self.rooms],
            "bedrooms": self.bedrooms,
            "expected": self.expected,
            "warnings": list(self.warnings),
        }


def _parse_room(raw, warnings: list[str]) -> Room | None:
    if isinstance(raw, str):
        raw = {"name": raw}
    if not isinstance(raw, dict) or not raw.get("name"):
        warnings.append(f"忽略一条无法识别的房间配置：{raw!r}")
        return None

    name = str(raw["name"]).strip()
    if not name:
        return None

    is_bedroom = raw.get("is_bedroom")
    if is_bedroom is None:
        is_bedroom = is_bedroom_name(name)

    expected = raw.get("expected")
    if expected is None:
        expected = True

    return Room(
        name=name,
        port=str(raw.get("port") or ""),
        baseline=str(raw.get("baseline") or ""),
        is_bedroom=bool(is_bedroom),
        expected=bool(expected),
    )


def load_registry(path: str | Path | None = None) -> Registry:
    """读房间注册表。文件缺失/损坏时回落到默认单房间，并给出警告。"""
    p = Path(path or os.environ.get("WATCHMAN_ROOMS") or DEFAULT_REGISTRY_PATH)
    warnings: list[str] = []

    if not p.exists():
        rooms = [r for r in (_parse_room(d, warnings) for d in DEFAULT_ROOMS) if r]
        warnings.append(f"没有找到房间配置 {p}，使用默认单房间")
        return Registry(rooms=rooms, source=str(p), warnings=warnings)

    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        rooms = [r for r in (_parse_room(d, warnings) for d in DEFAULT_ROOMS) if r]
        warnings.append(f"房间配置读不出来（{e}），使用默认单房间")
        return Registry(rooms=rooms, source=str(p), warnings=warnings)

    raw_rooms: Iterable = []
    tenant = person = ""
    if isinstance(cfg, dict):
        raw_rooms = cfg.get("rooms") or []
        tenant = str(cfg.get("tenant_id") or cfg.get("tenant") or "")
        person = str(cfg.get("person") or "")
    elif isinstance(cfg, list):
        raw_rooms = cfg

    rooms = [r for r in (_parse_room(x, warnings) for x in raw_rooms) if r]
    if not rooms:
        rooms = [r for r in (_parse_room(d, warnings) for d in DEFAULT_ROOMS) if r]
        warnings.append("房间列表为空，使用默认单房间")

    names = [r.name for r in rooms]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        warnings.append(f"房间名重复：{'、'.join(sorted(dupes))}——轨迹会串在一起")

    if not any(r.is_bedroom for r in rooms):
        warnings.append(
            "没有任何房间被标为卧室，起床/就寝/起夜将无法判断"
            "（房间名含「卧/床/睡」会自动识别，也可在配置里写 is_bedroom: true）"
        )

    return Registry(
        tenant=tenant,
        person=person,
        rooms=rooms,
        source=str(p),
        warnings=warnings,
    )


def save_registry(path: str | Path, reg: Registry) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "tenant_id": reg.tenant,
                "person": reg.person,
                "rooms": [r.to_dict() for r in reg.rooms],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return p
