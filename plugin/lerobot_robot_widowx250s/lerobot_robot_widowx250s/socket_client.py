"""Thin client for the WidowX 250s ROS 2 joint bridge.

Runs under the LeRobot Python 3.12 environment. It only uses the standard
library (socket/json/threading), so it never imports rclpy.
"""

from __future__ import annotations

import json
import socket
import threading
import time


class JointBridgeClient:
    def __init__(self, path: str, timeout: float = 5.0):
        self.path = path
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._latest: dict | None = None
        self._latest_t = 0.0
        self._connected = False
        self._stop = threading.Event()

    @property
    def connected(self) -> bool:
        return self._connected

    def start(self) -> None:
        """Connect to the bridge, retrying for up to ``timeout`` seconds."""
        deadline = time.monotonic() + self.timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(self.path)
            except OSError as exc:
                last_error = exc
                try:
                    sock.close()
                except OSError:
                    pass
                time.sleep(0.2)
                continue

            sock.settimeout(None)
            self._sock = sock
            self._connected = True
            self._stop.clear()
            self._reader = threading.Thread(target=self._read_loop, daemon=True)
            self._reader.start()
            return

        raise ConnectionError(
            f"cannot connect to the WidowX joint bridge at {self.path!r}: "
            f"{last_error}. Start widowx_joint_bridge.py first."
        )

    def _read_loop(self) -> None:
        try:
            assert self._sock is not None
            with self._sock.makefile("r", encoding="utf-8") as reader:
                for line in reader:
                    if self._stop.is_set():
                        break
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    with self._lock:
                        self._latest = msg
                        self._latest_t = time.monotonic()
        except OSError:
            pass
        finally:
            self._connected = False

    def latest(self, max_age_s: float | None = None) -> dict | None:
        """Return the latest bridge message, or None if missing/stale."""
        with self._lock:
            msg = self._latest
            stamp = self._latest_t
        if msg is None:
            return None
        if max_age_s is not None and (time.monotonic() - stamp) > max_age_s:
            return None
        return msg

    def send_action(self, action) -> None:
        if not self._connected or self._sock is None:
            raise ConnectionError("WidowX joint bridge is not connected")
        line = (
            json.dumps({"action": [float(v) for v in action]}, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        with self._write_lock:
            self._sock.sendall(line)

    def stop(self) -> None:
        self._stop.set()
        self._connected = False
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


# The Robot and Teleoperator objects live in the same process during
# lerobot-record. Share one socket client between them.
_registry: dict[str, dict] = {}
_registry_lock = threading.Lock()


def acquire_client(path: str, timeout: float = 5.0) -> JointBridgeClient:
    with _registry_lock:
        entry = _registry.get(path)
        if entry is None:
            client = JointBridgeClient(path, timeout=timeout)
            client.start()
            entry = {"client": client, "refs": 0}
            _registry[path] = entry
        entry["refs"] += 1
        return entry["client"]


def release_client(path: str) -> None:
    with _registry_lock:
        entry = _registry.get(path)
        if entry is None:
            return
        entry["refs"] -= 1
        if entry["refs"] <= 0:
            entry["client"].stop()
            del _registry[path]
