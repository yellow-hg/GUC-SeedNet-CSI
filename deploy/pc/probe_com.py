"""探测两块板子：找出哪一个是 CSI 接收板（打印 CSI,）。"""
import serial
import time


def probe(port, baud, secs=3.0):
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = baud
        s.timeout = 0.3
        s.open()
        s.setRTS(False)
        s.setDTR(False)
    except Exception as e:
        return f"打开失败: {e}"
    time.sleep(0.3)
    try:
        s.reset_input_buffer()
    except Exception:
        pass
    buf = b""
    t0 = time.time()
    while time.time() - t0 < secs:
        try:
            buf += s.read(8192)
        except Exception:
            pass
    s.close()
    return (f"bytes={len(buf):6d} CSI={buf.count(b'CSI,'):4d} "
            f"STAT={buf.count(b'STAT'):3d} TX={buf.count(b'CSI_TX'):3d} "
            f"head={buf[:40]!r}")


for port in ("COM9", "COM12"):
    for baud in (921600, 115200):
        print(f"{port} @{baud}: {probe(port, baud)}", flush=True)
