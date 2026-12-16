#!/usr/bin/env python3
"""重启一个 Dynamixel 舵机并读取 hw_error / temperature。

用法:
    ./dxl_reboot_check.py                 # 默认 /dev/ttyDXL, 1M baud, ID 9
    ./dxl_reboot_check.py -i 1 -b 57600
    ./dxl_reboot_check.py --no-reboot    # 只读取，不重启
"""

import argparse
import sys
import time

from dynamixel_sdk import PortHandler, PacketHandler

PROTOCOL_VERSION = 2.0
ADDR_HW_ERROR = 70
ADDR_TEMPERATURE = 146


def read_with_retry(pkt, port, dxl_id, addr, retries=5, delay=0.2):
    """刚重启后第一次读常常超时，重试几次。"""
    val = comm = err = None
    for _ in range(retries):
        val, comm, err = pkt.read1ByteTxRx(port, dxl_id, addr)
        if comm == 0:          # 0 = COMM_SUCCESS
            break
        time.sleep(delay)
    return val, comm, err


def main():
    ap = argparse.ArgumentParser(description="Reboot a Dynamixel and read status.")
    ap.add_argument("-p", "--port", default="/dev/ttyDXL", help="串口设备")
    ap.add_argument("-b", "--baud", type=int, default=1_000_000, help="波特率")
    ap.add_argument("-i", "--id", type=int, default=9, help="舵机 ID")
    ap.add_argument("--wait", type=float, default=2.0, help="重启后等待秒数")
    ap.add_argument("--no-reboot", action="store_true", help="跳过重启，只读取")
    ap.add_argument("--retries", type=int, default=5, help="读取重试次数")
    args = ap.parse_args()

    port = PortHandler(args.port)
    if not port.openPort():
        sys.exit(f"无法打开串口: {args.port}")
    if not port.setBaudRate(args.baud):
        port.closePort()
        sys.exit(f"无法设置波特率: {args.baud}")

    pkt = PacketHandler(PROTOCOL_VERSION)
    ok = True

    try:
        if not args.no_reboot:
            comm, err = pkt.reboot(port, args.id)
            print(f"reboot       id={args.id} comm={comm} err={err}")
            if comm != 0:
                sys.exit(f"重启失败 (comm={comm})，检查 ID / 波特率 / 接线")
            time.sleep(args.wait)

        for name, addr in (("hw_error", ADDR_HW_ERROR),
                           ("temperature", ADDR_TEMPERATURE)):
            val, comm, err = read_with_retry(
                pkt, port, args.id, addr, retries=args.retries
            )
            unit = "°C" if name == "temperature" else ""
            print(f"{name:12s} = {val}{unit}  comm={comm}  err={err}")
            if comm != 0 or err != 0:
                ok = False
    finally:
        port.closePort()

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()