import serial
import time


def dump(port, baud, secs=6.0, rts=False, dtr=False):
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = baud
        s.timeout = 0.2
        s.open()
        s.setRTS(rts)
        s.setDTR(dtr)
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
        "sent": buf.count(b"sent"),
        "hex": buf[:24].hex(),
        "lines": lines[:8],
    }


print("### ttyACM1 多波特率普查 ###")
for baud in (115200, 230400, 460800, 921600, 74880):
    r = dump("/dev/ttyACM1", baud, 5.0)
    if isinstance(r, dict):
        print("baud=%-7d bytes=%-6d CSI=%d STAT=%d sent=%d hex=%s"
              % (baud, r["bytes"], r["csi"], r["stat"], r["sent"], r["hex"]))
        for l in r["lines"][:5]:
            print("      |", l[:120])
    else:
        print("baud=%-7d %s" % (baud, r))

print("\n### ttyACM0 再确认（应为 TX，115200 有 sent 行）###")
r = dump("/dev/ttyACM0", 115200, 5.0)
if isinstance(r, dict):
    print("bytes=%d CSI=%d STAT=%d sent=%d" % (r["bytes"], r["csi"], r["stat"], r["sent"]))
    for l in r["lines"][:6]:
        print("      |", l[:120])
