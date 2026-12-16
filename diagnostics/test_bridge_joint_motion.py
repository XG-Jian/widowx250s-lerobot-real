#!/usr/bin/env python3
"""Minimal physical-chain test through the WidowX joint bridge.

It reads the current state, commands a small downward joint change, reads the
state again, then returns to the original pose.  This checks whether joint
commands are actually executed, independently of the policy/model.

Requirements:
  * xs_sdk driver running;
  * widowx_joint_bridge.py running with --passive=false (active mode);
  * nobody else is running inference/teleoperation.

Use only with clear space around the arm.  The default change is 0.02 rad
(about 1.1 degrees) on shoulder/elbow/wrist_angle.

Run with system Python 3.10 (no ROS imports needed; the bridge owns ROS):

    python3 widowx_tools/diagnostics/test_bridge_joint_motion.py --execute
    python3 widowx_tools/diagnostics/test_bridge_joint_motion.py --execute --delta 0.01

Without --execute it only prints the current state and the proposed target.
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time


class StateReader(threading.Thread):
    """Continuously drain bridge broadcasts; keeps the latest 7-D state."""

    def __init__(self, sock: socket.socket) -> None:
        super().__init__(daemon=True)
        self.sock = sock
        self.lock = threading.Lock()
        self.latest: list[float] | None = None
        self.stop_event = threading.Event()

    def run(self) -> None:
        buf = b""
        self.sock.settimeout(0.2)
        while not self.stop_event.is_set():
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                state = msg.get("state") if isinstance(msg, dict) else None
                if isinstance(state, list) and len(state) == 7:
                    with self.lock:
                        self.latest = [float(v) for v in state]

    def snapshot(self) -> list[float] | None:
        with self.lock:
            return list(self.latest) if self.latest is not None else None

    def wait(self, timeout: float = 5.0) -> list[float]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.snapshot()
            if state is not None:
                return state
            time.sleep(0.02)
        raise TimeoutError("no bridge frame with a 7-D state")

    def stop(self) -> None:
        self.stop_event.set()


def send_for(sock: socket.socket, action: list[float], seconds: float = 1.0) -> None:
    """Repeat the action so ROS publisher discovery cannot swallow the first one."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        sock.sendall(
            json.dumps({"action": [float(v) for v in action]}).encode() + b"\n"
        )
        time.sleep(0.05)


def fmt(state: list[float]) -> str:
    return "[" + ", ".join(f"{float(v):+.4f}" for v in state) + "]"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default="/tmp/wx250s.sock")
    parser.add_argument(
        "--delta",
        type=float,
        default=0.02,
        help="small joint change in radians on shoulder/elbow/wrist_angle",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually publish the move and return sequence",
    )
    args = parser.parse_args()
    if not (0.005 <= args.delta <= 0.05):
        raise SystemExit("--delta must be between 0.005 and 0.05 rad")

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(args.socket)
    reader = StateReader(sock)
    reader.start()
    try:
        state = reader.wait()
        # The 7-D contract is: waist, shoulder, elbow, forearm_roll,
        # wrist_angle, wrist_rotate, gripper(mm).  There is no XYZ/Z channel;
        # a small downward motion is coupled shoulder/elbow/wrist_angle.
        target = list(state)
        target[1] += args.delta   # shoulder
        target[2] -= args.delta   # elbow
        target[4] -= args.delta   # wrist_angle
        print("current state :", fmt(state))
        print("proposed delta:", fmt(target))
        if not args.execute:
            print("dry check only; pass --execute to move")
            return 0

        send_for(sock, target, seconds=1.0)
        time.sleep(1.5)
        after = reader.wait()
        print("after move    :", fmt(after))
        print("joint deltas  :", fmt([after[i] - state[i] for i in range(7)]))

        send_for(sock, state, seconds=1.0)
        time.sleep(1.5)
        final = reader.wait()
        print("returned      :", fmt(final))
        return 0
    finally:
        reader.stop()
        sock.close()


if __name__ == "__main__":
    raise SystemExit(main())