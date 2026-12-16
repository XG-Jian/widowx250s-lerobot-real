#!/usr/bin/env python3
"""扫描并读取 Dynamixel 总线（U2D2）上所有舵机的型号与参数。

用法:
    python3 query_dxl.py [串口] [--baud 1000000]
默认串口 /dev/ttyUSB0，会自动尝试常见波特率。
"""
import argparse
import sys

from dynamixel_sdk import PortHandler, PacketHandler

# X 系列控制表地址（Protocol 2.0）
ADDR_MODEL_NUMBER = 0
ADDR_FIRMWARE = 6
ADDR_ID = 7
ADDR_BAUD_RATE = 8
ADDR_OPERATING_MODE = 11
ADDR_MIN_POSITION = 52
ADDR_MAX_POSITION = 48
ADDR_TORQUE_ENABLE = 64
ADDR_HW_ERROR = 70
ADDR_PRESENT_CURRENT = 126
ADDR_PRESENT_VELOCITY = 128
ADDR_PRESENT_POSITION = 132
ADDR_PRESENT_VOLTAGE = 144
ADDR_PRESENT_TEMPERATURE = 146

COMMON_BAUDS = [1000000, 57600, 115200, 2000000, 3000000, 4000000, 4500000, 9600]
BAUD_INDEX = {0: 9600, 1: 57600, 2: 115200, 3: 1000000,
              4: 2000000, 5: 3000000, 6: 4000000, 7: 4500000}
MODEL_NAMES = {
    1000: "XH430-W350",
    1010: "XH430-W210",
    1020: "XM430-W350",
    1030: "XM430-W210",
    1060: "XL430-W250 (legacy)",
    1230: "XL430-W250",
    1070: "XC430-W150",
    1080: "XC430-W240",
    1090: "2XL430-W250",
    350: "XL320",
}
OPERATING_MODES = {
    0: "current", 1: "velocity", 3: "position",
    4: "extended position", 5: "current-based position", 16: "PWM",
}


def s32(v):
    return v - (1 << 32) if v >= (1 << 31) else v


def s16(v):
    return v - (1 << 16) if v >= (1 << 15) else v


def read(port, pkt, dxl_id, addr, length):
    fn = {1: pkt.read1ByteTxRx, 2: pkt.read2ByteTxRx, 4: pkt.read4ByteTxRx}[length]
    data, comm, err = fn(port, dxl_id, addr)
    if comm != 0:
        return None
    return data


def scan_baud(port, pkt, baud):
    port.setBaudRate(baud)
    ids, comm = pkt.broadcastPing(port)
    return ids if comm == 0 else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=None,
                    help="只尝试该波特率（默认遍历常见值）")
    args = ap.parse_args()

    port = PortHandler(args.port)
    if not port.openPort():
        print(f"打不开 {args.port}：检查设备是否存在。")
        return 1
    pkt = PacketHandler(2.0)

    bauds = [args.baud] if args.baud else COMMON_BAUDS
    found_ids, found_baud = [], None
    for baud in bauds:
        ids = scan_baud(port, pkt, baud)
        print(f"波特率 {baud:>7}: 发现 ID {ids if ids else '—'}")
        if ids:
            found_ids, found_baud = ids, baud
            break
    if not found_ids:
        print("\n未发现任何舵机。请检查: U2D2 是否接好、机械臂电源(12V)是否打开、"
              "排线是否插紧。注意: 仅靠 USB 供电时舵机不会响应。")
        port.closePort()
        return 2

    print(f"\n=== 使用波特率 {found_baud}，共 {len(found_ids)} 个舵机 ===")
    print(f"{'ID':>3} {'型号':<18} {'固件':>4} {'运行模式':<22} "
          f"{'位置(°)':>9} {'负载':>7} {'电压(V)':>7} {'温度(°C)':>7}")
    for dxl_id in sorted(found_ids):
        model = read(port, pkt, dxl_id, ADDR_MODEL_NUMBER, 2)
        fw = read(port, pkt, dxl_id, ADDR_FIRMWARE, 1)
        mode = read(port, pkt, dxl_id, ADDR_OPERATING_MODE, 1)
        pos = read(port, pkt, dxl_id, ADDR_PRESENT_POSITION, 4)
        cur = read(port, pkt, dxl_id, ADDR_PRESENT_CURRENT, 2)
        volt = read(port, pkt, dxl_id, ADDR_PRESENT_VOLTAGE, 2)
        temp = read(port, pkt, dxl_id, ADDR_PRESENT_TEMPERATURE, 2)
        min_pos = read(port, pkt, dxl_id, ADDR_MIN_POSITION, 4)
        max_pos = read(port, pkt, dxl_id, ADDR_MAX_POSITION, 4)
        hw = read(port, pkt, dxl_id, ADDR_HW_ERROR, 1)
        torque = read(port, pkt, dxl_id, ADDR_TORQUE_ENABLE, 1)

        deg = None if pos is None else (s32(pos) - 2048) * 360.0 / 4096.0
        amps = None if cur is None else s16(cur) * 2.69 / 1000.0
        print(f"{dxl_id:>3} {MODEL_NAMES.get(model, 'model ' + str(model)) if model is not None else '—':<18} "
              f"{fw if fw is not None else '—':>4} "
              f"{OPERATING_MODES.get(mode, str(mode)) if mode is not None else '—':<22} "
              f"{deg if deg is not None else float('nan'):>9.1f} "
              f"{amps if amps is not None else float('nan'):>7.3f} "
              f"{volt / 10.0 if volt is not None else float('nan'):>7.1f} "
              f"{temp if temp is not None else float('nan'):>7.1f}")
        if min_pos is not None and max_pos is not None:
            lo = (s32(min_pos) - 2048) * 360.0 / 4096.0
            hi = (s32(max_pos) - 2048) * 360.0 / 4096.0
            print(f"    型号号={model}, 限位=[{lo:.1f}°, {hi:.1f}°], "
                  f"扭矩={'开' if torque else '关'}, 硬件错误=0x{(hw or 0):02X}")
    port.closePort()
    return 0


if __name__ == "__main__":
    sys.exit(main())
