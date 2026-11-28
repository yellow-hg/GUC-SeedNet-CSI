import serial
import time


def normal_boot(port, baud):
    s = serial.Serial()
    s.port = port
    s.baudrate = baud
    s.timeout = 0.2
    s.open()
    s.setRTS(False)
    s.setDTR(True)
    time.sleep(0.15)
    s.setDTR(False)
    s.setRTS(False)
    time.sleep(0.3)
    s.close()


def dump(port, baud, secs, keys=None):
    s = serial.Serial()
    s.port = port
    s.baudrate = baud
    s.timeout = 0.2
    s.open()
    s.setRTS(False)
    s.setDTR(False)
    buf = b""
    t0 = time.time()
    while time.time() - t0 < secs:
        try:
            buf += s.read(8192)
        except Exception:
            pass
    s.close()
    txt = buf.decode("utf-8", "replace")
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    if keys:
        lines = [l for l in lines if any(k in l for k in keys)]
    return buf, lines


print("=== 1) 复位 TX（ttyACM0 @115200）===")
normal_boot("/dev/ttyACM0", 115200)
print("   done")
time.sleep(1)

print("=== 2) 采集 TX 启动日志 12 秒（过滤 wifi/ip/connect/CSI_TX）===")
buf, lines = dump("/dev/ttyACM0", 115200, 12.0,
                  keys=["wifi", "WiFi", "WIFI", "ip", "IP", "connect", "CSI_TX", "sta", "channel", "ssid", "SSID"])
for l in lines[:25]:
    print("   TX |", l[:140])

print("=== 3) TX 日志里 sendto 失败计数 ===")
print("   sendto failed 次数:", buf.count(b"sendto failed"))
print("   sent 次数:", buf.count(b"sent "))

print("=== 4) RX 侧 sta_num（ttyACM1 @921600）===")
rbuf, rlines = dump("/dev/ttyACM1", 921600, 8.0)
stat = [l for l in rlines if l.startswith("STAT")]
print("   STAT 行数:", len(stat))
for l in stat[-3:]:
    print("   RX |", l[:140])
print("   CSI 行数:", rbuf.count(b"CSI,"))
