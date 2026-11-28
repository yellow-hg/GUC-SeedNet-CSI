import serial
import time


def normal_boot(port):
    """正常启动：IO0 保持高(RTS=False)，脉冲 EN(DTR)，避免进下载模式。"""
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = 115200
        s.timeout = 0.2
        s.open()
        s.setRTS(False)          # IO0 = 高 → 正常启动
        s.setDTR(True)           # EN = 低 → 复位
        time.sleep(0.15)
        s.setDTR(False)          # EN = 高 → 启动
        s.setRTS(False)
        time.sleep(0.3)
        s.close()
        return "BOOT_PULSE_OK"
    except Exception as e:
        return "BOOT_PULSE_FAIL %s" % e


def dump(port, baud, secs=3.0):
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = baud
        s.timeout = 0.2
        s.open()
        s.setRTS(False)
        s.setDTR(False)
    except Exception as e:
        return "OPEN_FAIL %s" % e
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
    return {
        "bytes": len(buf),
        "csi": buf.count(b"CSI,"),
        "stat": buf.count(b"STAT"),
        "first_lines": lines[:6],
    }


for port in ("/dev/ttyACM0", "/dev/ttyACM1"):
    print("\n########", port, "########")
    print("boot:", normal_boot(port))
    time.sleep(1.0)
    for baud in (115200, 921600):
        r = dump(port, baud, 3.0)
        if isinstance(r, dict):
            print("  baud=%d bytes=%d CSI=%d STAT=%d" % (baud, r["bytes"], r["csi"], r["stat"]))
            for l in r["first_lines"]:
                print("     |", l[:130])
        else:
            print("  baud=%d %s" % (baud, r))
