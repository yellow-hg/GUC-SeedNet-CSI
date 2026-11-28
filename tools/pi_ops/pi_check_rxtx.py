import serial
import time


def read_lines(port, secs=4.0, baud=921600):
    out = []
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = baud
        s.timeout = 0.2
        s.open()
        s.setRTS(False)
        s.setDTR(False)
    except Exception as e:
        return ["OPEN_FAIL %s" % e]
    t0 = time.time()
    buf = b""
    while time.time() - t0 < secs:
        try:
            buf += s.read(4096)
        except Exception:
            pass
    s.close()
    for ln in buf.split(b"\n"):
        t = ln.decode("utf-8", "replace").strip()
        if t:
            out.append(t[:160])
    return out[:12]


def pulse_reset(port, baud=921600):
    """拉低 DTR 触发 EN，再放开，让板子重新启动。"""
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = baud
        s.timeout = 0.2
        s.open()
        s.setRTS(True)
        s.setDTR(True)
        time.sleep(0.15)
        s.setDTR(False)
        s.setRTS(False)
        time.sleep(0.2)
        s.close()
        return "PULSE_OK"
    except Exception as e:
        return "PULSE_FAIL %s" % e


print("=== RX 侧（ttyACM0）前若干行 ===")
for ln in read_lines("/dev/ttyACM0", 4.0):
    print("   ", ln)

print("=== 复位 TX 板（ttyACM1）===")
print("   ", pulse_reset("/dev/ttyACM1"))
time.sleep(2)
print("=== TX 复位后输出 ===")
for ln in read_lines("/dev/ttyACM1", 4.0):
    print("   ", ln)
