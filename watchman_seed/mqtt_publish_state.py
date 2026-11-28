# -*- coding: utf-8 -*-
r"""
mqtt_publish_state.py —— 把 Pi 的 /api/state 以 JSON 发布到 MQTT（跨网络推送）

用途：APP 设置里选 “MQTT 跨网络”，订阅 `watchman/<deviceId>/state` 即可远程看。
默认公共 broker 仅演示；生产请自建 Mosquitto/EMQX + TLS + 随机 topic token。

用法（Pi 上）：
  # 公共 broker（仅测试，数据公开可读！）
  python mqtt_publish_state.py --broker ssl://broker.emqx.io:8883 \
      --topic watchman/demo/state

  # 自建 broker（推荐：TLS + 认证）
  python mqtt_publish_state.py --broker ssl://mqtt.example.com:8883 \
      --topic watchman/home-01/9f3a.../state --token '***'

  # 本机 API 读取（默认），也可直接读状态文件
  python mqtt_publish_state.py --state-url http://127.0.0.1:8321/api/state ...
  python mqtt_publish_state.py --state-file /opt/watchman/watchman_seed/data/live_state.json ...

依赖：paho-mqtt（requirements-pi.txt 已包含）。
"""
import os
import sys
import json
import time
import ssl
import argparse
import urllib.request


def read_state(url, path):
    if url:
        with urllib.request.urlopen(url, timeout=3) as r:
            return json.loads(r.read().decode("utf-8"))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Pi → MQTT 状态发布（/api/state JSON）")
    ap.add_argument("--broker", default="ssl://broker.emqx.io:8883",
                    help="mqtt(s)://host:port；默认公共演示 broker")
    ap.add_argument("--topic", default="watchman/demo/state",
                    help="发布 topic，建议 watchman/<deviceId>/state")
    ap.add_argument("--token", default="", help="私有 broker 密码（用户名固定 watchman）")
    ap.add_argument("--state-url", default="http://127.0.0.1:8321/api/state")
    ap.add_argument("--state-file", default=None,
                    help="直接读 live_state.json（指定后忽略 --state-url）")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--insecure", action="store_true",
                    help="跳过 TLS 证书校验（仅内网自签测试；生产勿用）")
    args = ap.parse_args()

    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        print("[mqtt] 缺少 paho-mqtt：pip install paho-mqtt", file=sys.stderr)
        return 2

    uri = args.broker
    secure = uri.startswith("ssl://") or uri.startswith("mqtts://") or uri.startswith("tls://")
    rest = uri.split("://", 1)[1] if "://" in uri else uri
    host, _, port_s = rest.partition(":")
    port = int(port_s) if port_s else (8883 if secure else 1883)

    client_id = f"watchman-pi-{int(time.time()) % 100000}"
    # paho 1.x/2.x 兼容
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    except Exception:
        client = mqtt.Client(client_id=client_id)
    if args.token:
        client.username_pw_set("watchman", args.token)
    if secure:
        client.tls_set(cert_reqs=ssl.CERT_NONE if args.insecure else ssl.CERT_REQUIRED)
        if args.insecure:
            client.tls_insecure_set(True)
    client.reconnect_delay_set(min_delay=1, max_delay=30)
    client.connect(host, port, keepalive=30)
    client.loop_start()
    print(f"[mqtt] 已连接 {host}:{port}（{'TLS' if secure else '明文'}）"
          f" → {args.topic}，每 {args.interval:g}s 一条", flush=True)

    n = 0
    try:
        while True:
            try:
                st = read_state(None if args.state_file else args.state_url,
                                args.state_file)
                payload = json.dumps(st, ensure_ascii=False)
                client.publish(args.topic, payload, qos=1)
                n += 1
                if n % 10 == 0:
                    print(f"[mqtt] 已发布 {n} 条（最后 {len(payload)} 字节）", flush=True)
            except Exception as e:
                print(f"[mqtt] 读取/发布失败：{e}", file=sys.stderr, flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[mqtt] 停止")
    finally:
        client.loop_stop()
        client.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
