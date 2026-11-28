import serial
import time


def try_reset(port, baud=115200):
    """多种 DTR/RTS 组合，尽量触发 EN 复位（不拉低 IO0）。"""
    results = []
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = baud
        s.timeout = 0.2
        s.open()
    except Exception as e:
        return ["OPEN_FAIL %s" % e]

    # 组合 1：RTS 拉低(IO0 高) → DTR 拉低再拉高（EN 脉冲）
    try:
        s.setRTS(False)
        s.setDTR(True)
        time.sleep(0.2)
        s.setDTR(False)
        results.append("combo1_ok")
    except Exception as e:
        results.append("combo1_fail %s" % e)
    time.sleep(0.5)

    # 组合 2：DTR 拉高保持，RTS 脉冲
    try:
        s.setDTR(True)
        s.setRTS(True)
        time.sleep(0.2)
        s.setRTS(False)
        s.setDTR(False)
        results.append("combo2_ok")
    except Exception as e:
        results.append("combo2_fail %s" % e)

    s.close()
    return results


print("=== 复位尝试 ===")
for r in try_reset("/dev/ttyACM0"):
    print("  ", r)
time.sleep(1.0)

print("=== 抓 TX 启动后 10 秒日志（全部行，看 Wi-Fi 初始化）===")
s = serial.Serial()
s.port = "/dev/ttyACM0"
s.baudrate = 115200
s.timeout = 0.2
s.open()
s.setRTS(False)
s.setDTR(False)
buf = b""
t0 = time.time()
while time.time() - t0 < 10:
    try:
        buf += s.read(8192)
    except Exception:
        pass
s.close()
txt = buf.decode("utf-8", "replace")
lines = [l.strip() for l in txt.splitlines() if l.strip()]
print("   行数:", len(lines), " sendto失败:", buf.count(b"sendto failed"), " 含boot:", buf.count(b"boot:"))
for l in lines[:20]:
    print("   |", l[:140])
