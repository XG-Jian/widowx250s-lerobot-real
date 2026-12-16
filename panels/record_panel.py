#!/usr/bin/env python3
"""WidowX 250s 数据采集面板（PyQt5）。

运行（系统 Python 3.10，需要 python3-pyqt5）：
    /usr/bin/python3 ~/widowx_tools/panels/record_panel.py

前提：
    1. 另一个终端先运行 ~/widowx_tools/collection/start_arm_joy.sh
    2. 手柄按 Options 上力矩
    3. 本面板点击「开始录制」

面板会：
    - 显示 xs_sdk / xsarm_joy / 关节桥 / 两台相机 / 录制进程 / 数据集集数
    - 显示 6 个关节 + 夹爪的当前状态与遥操作动作
    - 控制 lerobot-record：下一集(n)、重录(r)、暂停、保存停止(q)
    - 默认任务：Pick up the chili pepper and place it in the iron bowl.
    - 录制时间、复位时间、目标集数均可在面板中自定义并记住上次值
"""

from __future__ import annotations

import json
import math
import os
import pty
import queue
import re
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

from PyQt5.QtCore import QObject, QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

HOME = Path.home()
PANELS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = PANELS_DIR.parent

RECORD_SCRIPT = TOOLS_DIR / "collection" / "record_wx250s.sh"
WS = HOME / "interbotix_ws"
SOCKET_PATH = "/tmp/wx250s.sock"
CAM_GLOBAL = "/dev/wx250s_cam_global"
CAM_GRIPPER = "/dev/wx250s_cam_gripper"
CAM_GRIPPER_BYID = "/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0"
if not os.path.exists(CAM_GRIPPER):
    # The udev rule creates the alias; fall back to the stable by-id node so
    # the panel still starts before the rule is reinstalled.
    CAM_GRIPPER = CAM_GRIPPER_BYID
if not os.path.exists(CAM_GLOBAL):
    # RealSense color node is USB interface 1.3; its video number / PCI path
    # changes with the USB port, so discover it by the by-path suffix.
    for _p in sorted(Path("/dev/v4l/by-path").glob("*:1.3-video-index0")):
        CAM_GLOBAL = str(_p)
        break
CAM_SIDE = "/dev/wx250s_cam_side"
if not os.path.exists(CAM_SIDE):
    # Syntek side camera: RGB is interface 1.0 (174f:179a).  The same device
    # also exposes an IR node, so check the vendor property before using it.
    for _p in sorted(Path("/dev/v4l/by-path").glob("*:1.0-video-index0")):
        try:
            _out = subprocess.run(
                ["udevadm", "info", "--query=property", "--name", str(_p)],
                capture_output=True,
                text=True,
                timeout=1,
            ).stdout
        except Exception:
            _out = ""
        if "ID_VENDOR_ID=174f" in _out:
            CAM_SIDE = str(_p)
            break
BRIDGE_LOG = "/tmp/wx250s_panel_bridge.log"

EPISODE_TIME = 30
RESET_TIME = 5
DEFAULT_REPO = "Gaojianjun123/evo1_wx250s_chili_bowl_mm_v1"
DEFAULT_ROOT = str(HOME / "datasets" / "evo1_wx250s_chili_bowl_mm_v1")
DEFAULT_TASK = "Pick up the chili pepper and place it in the iron bowl."
PANEL_SETTINGS_FILE = HOME / ".local" / "state" / "evo1" / "record_panel_settings.json"
DEFAULT_PANEL_SETTINGS = {
    "task": DEFAULT_TASK,
    "repo": DEFAULT_REPO,
    "root": DEFAULT_ROOT,
    "target_episodes": 30,
    "episode_time_s": EPISODE_TIME,
    "reset_time_s": RESET_TIME,
    "resume": False,
    "arm_rate_hz": 30,
    "waist_rate_hz": 30,
    "beep": True,
    "reset_motor_id": 9,
}

JOINT_NAMES = ["腰", "肩", "肘", "前臂旋转", "腕角", "腕旋转", "夹爪"]


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def pgrep(pattern: str) -> bool:
    return (
        subprocess.run(
            ["pgrep", "-f", pattern],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def dataset_episodes(root: str | Path) -> int:
    info = Path(root).expanduser() / "meta" / "info.json"
    try:
        data = json.loads(info.read_text(encoding="utf-8"))
        return int(data.get("total_episodes", 0) or 0)
    except Exception:
        return 0


def _bounded_int(value, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number))


def load_panel_settings() -> dict:
    """Last-used collection settings; invalid/missing fields fall back."""
    data = dict(DEFAULT_PANEL_SETTINGS)
    try:
        saved = json.loads(PANEL_SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return data
    if not isinstance(saved, dict):
        return data
    for key in ("task", "repo", "root"):
        value = saved.get(key)
        if isinstance(value, str) and value.strip():
            data[key] = value.strip()
    data["target_episodes"] = _bounded_int(
        saved.get("target_episodes"), data["target_episodes"], 1, 1000
    )
    data["episode_time_s"] = _bounded_int(
        saved.get("episode_time_s"), data["episode_time_s"], 1, 600
    )
    data["reset_time_s"] = _bounded_int(
        saved.get("reset_time_s"), data["reset_time_s"], 0, 600
    )
    data["resume"] = bool(saved.get("resume", data["resume"]))
    data["arm_rate_hz"] = _bounded_int(
        saved.get("arm_rate_hz"), data["arm_rate_hz"], 1, 100
    )
    data["waist_rate_hz"] = _bounded_int(
        saved.get("waist_rate_hz"), data["waist_rate_hz"], 1, 100
    )
    data["beep"] = bool(saved.get("beep", data["beep"]))
    data["reset_motor_id"] = _bounded_int(
        saved.get("reset_motor_id"), data["reset_motor_id"], 1, 9
    )
    return data


def save_panel_settings(data: dict) -> None:
    try:
        PANEL_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        PANEL_SETTINGS_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass


def fmt_state(i: int, value: float) -> str:
    if i == 6:
        return f"{value:.1f} mm"
    return f"{math.degrees(value):+7.1f}°"


def fmt_action(i: int, value: float) -> str:
    if i == 6:
        return f"{value:.1f} mm"
    return f"{math.degrees(value):+7.1f}°"


# ---------------------------------------------------------------------------
# 关节桥 socket 读取
# ---------------------------------------------------------------------------
class BridgeReader(QThread):
    state = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        self._stop = False
        self._sock: socket.socket | None = None
        self._last_emit = 0.0

    def stop(self) -> None:
        self._stop = True
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def run(self) -> None:
        while not self._stop:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(1.0)
                sock.connect(SOCKET_PATH)
                self._sock = sock
                buf = b""
                while not self._stop:
                    try:
                        ready, _, _ = select.select([sock], [], [], 0.5)
                    except (OSError, ValueError):
                        break
                    if not ready:
                        continue
                    try:
                        data = sock.recv(65536)
                    except (socket.timeout, OSError):
                        continue
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        try:
                            msg = json.loads(line.decode("utf-8", "replace"))
                        except Exception:
                            continue
                        if not isinstance(msg, dict):
                            continue
                        now = time.monotonic()
                        if now - self._last_emit >= 0.05:  # ~20 Hz 刷新界面
                            self._last_emit = now
                            self.state.emit(msg)
            except Exception:
                pass
            finally:
                try:
                    if self._sock is not None:
                        self._sock.close()
                except OSError:
                    pass
                self._sock = None
            if not self._stop:
                time.sleep(0.5)


# ---------------------------------------------------------------------------
# 遥操作频率控制（ROS 2）
# ---------------------------------------------------------------------------
class RateController(QThread):
    ready = pyqtSignal()
    arm_feedback = pyqtSignal(int)
    waist_feedback = pyqtSignal(int)
    unavailable = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._commands: queue.Queue[tuple[int, int]] = queue.Queue()
        self._stop = False

    def set_rates(self, arm_hz: int, waist_hz: int) -> None:
        self._commands.put((int(arm_hz), int(waist_hz)))

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        node = None
        rclpy = None
        try:
            import rclpy as _rclpy
            from rclpy.signals import SignalHandlerOptions
            from std_msgs.msg import Int32

            rclpy = _rclpy
            # Do not let rclpy install SIGINT/SIGTERM handlers; the GUI owns them.
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node(f"widowx_record_panel_{os.getpid()}")
            pub_arm = node.create_publisher(
                Int32, "/wx250s/teleop/loop_rate_cmd", 10
            )
            pub_waist = node.create_publisher(
                Int32, "/wx250s/teleop/waist_loop_rate_cmd", 10
            )
            node.create_subscription(
                Int32,
                "/wx250s/teleop/loop_rate",
                lambda msg: self.arm_feedback.emit(int(msg.data)),
                10,
            )
            node.create_subscription(
                Int32,
                "/wx250s/teleop/waist_loop_rate",
                lambda msg: self.waist_feedback.emit(int(msg.data)),
                10,
            )
            self.ready.emit()
            while not self._stop:
                try:
                    arm, waist = self._commands.get_nowait()
                    pub_arm.publish(Int32(data=arm))
                    pub_waist.publish(Int32(data=waist))
                except queue.Empty:
                    pass
                rclpy.spin_once(node, timeout_sec=0.1)
        except Exception as exc:  # noqa: BLE001
            self.unavailable.emit(str(exc))
        finally:
            try:
                if node is not None:
                    node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
            try:
                if rclpy is not None:
                    rclpy.shutdown()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# 录制子进程（PTY，强制走 TerminalKeyListener）
# ---------------------------------------------------------------------------
class OutputReader(QThread):
    output = pyqtSignal(str)
    done = pyqtSignal()

    def __init__(self, fd: int) -> None:
        super().__init__()
        self.fd = fd

    def run(self) -> None:
        while True:
            try:
                data = os.read(self.fd, 4096)
            except OSError:
                break
            if not data:
                break
            self.output.emit(data.decode("utf-8", "replace"))
        self.done.emit()


class RecorderController(QObject):
    output = pyqtSignal(str)
    finished = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.proc: subprocess.Popen | None = None
        self.master_fd: int | None = None
        self.reader: OutputReader | None = None
        self.paused = False
        self._stopping = False
        self._stop_deadline = 0.0

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, env: dict[str, str]) -> tuple[bool, str]:
        if self.is_running():
            return False, "录制进程已在运行"
        master_fd, slave_fd = pty.openpty()
        child_env = env.copy()
        # 让 lerobot-record 选择 TerminalKeyListener，而不是 pynput 全局键盘
        child_env.pop("DISPLAY", None)
        child_env.pop("WAYLAND_DISPLAY", None)
        child_env["XDG_SESSION_TYPE"] = "tty"
        child_env["TERM"] = "xterm-256color"
        child_env["PYTHONUNBUFFERED"] = "1"
        child_env["NO_COLOR"] = "1"
        try:
            self.proc = subprocess.Popen(
                ["bash", str(RECORD_SCRIPT)],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=child_env,
                start_new_session=True,
                close_fds=True,
            )
        except Exception as exc:  # noqa: BLE001
            os.close(master_fd)
            os.close(slave_fd)
            return False, str(exc)
        os.close(slave_fd)
        self.master_fd = master_fd
        self.paused = False
        self._stopping = False
        self.reader = OutputReader(master_fd)
        self.reader.output.connect(self.output)
        self.reader.done.connect(self._on_reader_done)
        self.reader.start()
        return True, ""

    def send_key(self, key: str) -> bool:
        if not self.is_running() or self.master_fd is None:
            return False
        try:
            os.write(self.master_fd, key.encode("utf-8"))
            return True
        except OSError:
            return False

    def pause(self) -> bool:
        if not self.is_running() or self.paused:
            return False
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGSTOP)
            self.paused = True
            return True
        except OSError:
            return False

    def resume(self) -> bool:
        if not self.is_running() or not self.paused:
            return False
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGCONT)
            self.paused = False
            return True
        except OSError:
            return False

    def stop(self) -> None:
        if not self.is_running():
            return
        if self.paused:
            self.resume()
        self._stopping = True
        self._stop_deadline = time.monotonic() + 10.0
        self.send_key("q")

    def force_stop(self) -> None:
        if not self.is_running():
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except OSError:
            pass

    def kill(self) -> None:
        if not self.is_running():
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
        except OSError:
            pass

    def _on_reader_done(self) -> None:
        rc = -1
        if self.proc is not None:
            try:
                rc = self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                rc = -1
        if self.master_fd is not None:
            try:
                os.close(self.master_fd)
            except OSError:
                pass
            self.master_fd = None
        self.finished.emit(rc)


# ---------------------------------------------------------------------------
# 关节桥进程管理
# ---------------------------------------------------------------------------
class BridgeManager:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.started_by_panel = False

    def is_running(self) -> bool:
        return pgrep(r"[w]idowx_joint_bridge.py")

    @staticmethod
    def _wait_socket(timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if os.path.exists(SOCKET_PATH):
                return True
            time.sleep(0.1)
        return os.path.exists(SOCKET_PATH)

    def start(self) -> bool:
        if self.is_running():
            self.started_by_panel = False
            return self._wait_socket(4.0)
        cmd = (
            "source /opt/ros/humble/setup.bash && "
            f"source {WS}/install/setup.bash && "
            f"exec /usr/bin/python3 {TOOLS_DIR}/bridge/widowx_joint_bridge.py "
            f"--socket {SOCKET_PATH} --passive --gripper-action-source target --data-units radians_millimeters"
        )
        log = open(BRIDGE_LOG, "ab", buffering=0)
        try:
            self.proc = subprocess.Popen(
                ["bash", "-lc", cmd],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        except Exception:  # noqa: BLE001
            self.proc = None
            self.started_by_panel = False
            return False
        finally:
            log.close()
        self.started_by_panel = True
        for _ in range(40):
            if os.path.exists(SOCKET_PATH):
                return True
            if self.proc is None or self.proc.poll() is not None:
                return False
            time.sleep(0.25)
        return os.path.exists(SOCKET_PATH)

    def stop(self) -> None:
        if not self.started_by_panel or self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except OSError:
                    pass
        self.proc = None
        self.started_by_panel = False


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            "WidowX 250s 数据采集面板 · Pick up the grapes and place them on the cutting board."
        )
        self.resize(1180, 860)

        self.panel_settings = load_panel_settings()
        self.last_msg: dict = {}
        self.last_msg_time = 0.0
        self.last_state_age = 1e9

        self.phase_name = "空闲"
        self.phase_start = 0.0
        self.phase_seconds = 0.0
        self.phase_active = False
        self.paused_display = False
        self.stopping = False
        self._shutting_down = False
        self._out_buf = ""

        self.bridge_reader = BridgeReader()
        self.bridge_reader.state.connect(self.on_bridge_state)
        self.bridge_reader.start()

        self.bridge = BridgeManager()
        self.recorder = RecorderController()
        self.recorder.output.connect(self.on_output)
        self.recorder.finished.connect(self.on_finished)

        self.rate_ready = False
        self.rate_arm_fb: int | None = None
        self.rate_waist_fb: int | None = None
        self.rate_controller = RateController()
        self.rate_controller.ready.connect(self.on_rate_ready)
        self.rate_controller.arm_feedback.connect(
            lambda value: self.on_rate_feedback("arm", value)
        )
        self.rate_controller.waist_feedback.connect(
            lambda value: self.on_rate_feedback("waist", value)
        )
        self.rate_controller.unavailable.connect(self.on_rate_unavailable)

        self._build_ui()
        self._apply_style()
        self._beep_cmd = (
            shutil.which("paplay")
            or shutil.which("pw-play")
            or shutil.which("aplay")
        )
        self._beep_files: dict[str, str] = {}
        self._prepare_beeps()
        self.rate_controller.start()

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.update_phase)
        self.ui_timer.start(100)

        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.update_status)
        self.status_timer.start(1000)

        self.watchdog_timer = QTimer(self)
        self.watchdog_timer.timeout.connect(self.on_watchdog)
        self.watchdog_timer.start(1000)

        self.update_status()
        self.update_buttons()
        self.log.appendPlainText("面板已启动，等待开始录制。")
        root = os.path.expanduser(self.root_edit.text().strip())
        existing = dataset_episodes(root)
        self.log.appendPlainText(
            f"数据集：{root}（已有 {existing} 集，目标 {int(self.target_spin.value())} 集）"
        )
        QTimer.singleShot(800, self.maybe_start_bridge)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        title = QLabel("WidowX 250s 数据采集面板")
        title.setObjectName("Title")
        root.addWidget(title)

        hint = QLabel(
            "启动顺序：1) 启动手柄栈  2) 按 Options 上力矩  3) 开始录制。"
            "  录制中：n=结束本集/下一集，r=重录本集，q=保存停止。"
        )
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        root.addWidget(hint)

        top = QHBoxLayout()
        top.addWidget(self._build_status_group(), 0)
        top.addWidget(self._build_arm_group(), 1)
        root.addLayout(top)

        middle = QHBoxLayout()
        middle.addWidget(self._build_settings_group(), 1)
        middle.addWidget(self._build_control_group(), 1)
        root.addLayout(middle)

        root.addWidget(self._build_log_group(), 1)

    def _build_status_group(self) -> QGroupBox:
        box = QGroupBox("系统状态")
        layout = QGridLayout(box)
        layout.setVerticalSpacing(7)
        self.lights: dict[str, tuple[QLabel, QLabel]] = {}

        rows = [
            ("sdk", "驱动 xs_sdk"),
            ("joy", "手柄 xsarm_joy"),
            ("bridge", "关节桥进程"),
            ("bridge_data", "机械臂数据"),
            ("cam_global", "全局相机"),
            ("cam_gripper", "夹爪相机"),
            ("cam_side", "侧视相机"),
            ("recorder", "录制进程"),
            ("dataset", "数据集"),
        ]
        for row, (key, name) in enumerate(rows):
            dot = QLabel("●")
            dot.setFixedWidth(20)
            dot.setAlignment(Qt.AlignCenter)
            dot.setObjectName("Dot")
            value = QLabel("—")
            value.setWordWrap(True)
            layout.addWidget(dot, row, 0)
            layout.addWidget(QLabel(name), row, 1)
            layout.addWidget(value, row, 2)
            self.lights[key] = (dot, value)

        layout.setColumnStretch(2, 1)
        note = QLabel("扭矩状态面板不读取：按手柄 Options 切换（短按开/关）。")
        note.setObjectName("Note")
        note.setWordWrap(True)
        layout.addWidget(note, len(rows), 0, 1, 3)
        return box

    def _build_arm_group(self) -> QGroupBox:
        box = QGroupBox("机械臂状态（来自关节桥）")
        layout = QGridLayout(box)
        layout.addWidget(QLabel("关节"), 0, 0)
        layout.addWidget(QLabel("当前状态"), 0, 1)
        layout.addWidget(QLabel("遥操作动作"), 0, 2)

        mono = QFont("Monospace")
        mono.setStyleHint(QFont.TypeWriter)
        self.state_labels: list[QLabel] = []
        self.action_labels: list[QLabel] = []
        for i, name in enumerate(JOINT_NAMES):
            layout.addWidget(QLabel(name), i + 1, 0)
            state = QLabel("—")
            action = QLabel("—")
            state.setFont(mono)
            action.setFont(mono)
            layout.addWidget(state, i + 1, 1)
            layout.addWidget(action, i + 1, 2)
            self.state_labels.append(state)
            self.action_labels.append(action)

        self.age_label = QLabel("state_age: —   action_age: —")
        self.age_label.setObjectName("Note")
        layout.addWidget(self.age_label, len(JOINT_NAMES) + 1, 0, 1, 3)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(2, 1)
        return box

    def _build_settings_group(self) -> QGroupBox:
        box = QGroupBox("数据集与遥操作设置")
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignRight)

        saved = self.panel_settings
        self.task_edit = QLineEdit(saved["task"])
        self.repo_edit = QLineEdit(saved["repo"])
        self.root_edit = QLineEdit(saved["root"])
        self.target_spin = QSpinBox()
        self.target_spin.setRange(1, 1000)
        self.target_spin.setValue(int(saved["target_episodes"]))
        self.resume_check = QCheckBox("续录已有数据集（RESUME=true）")
        self.resume_check.setChecked(bool(saved["resume"]))

        form.addRow("任务指令", self.task_edit)
        form.addRow("数据集 repo", self.repo_edit)
        form.addRow("本地目录", self.root_edit)
        form.addRow("目标集数", self.target_spin)

        self.episode_time_spin = QSpinBox()
        self.episode_time_spin.setRange(1, 600)
        self.episode_time_spin.setSuffix(" 秒")
        self.episode_time_spin.setValue(int(saved["episode_time_s"]))
        self.reset_time_spin = QSpinBox()
        self.reset_time_spin.setRange(0, 600)
        self.reset_time_spin.setSuffix(" 秒")
        self.reset_time_spin.setValue(int(saved["reset_time_s"]))
        form.addRow("录制时间", self.episode_time_spin)
        form.addRow("复位时间", self.reset_time_spin)
        form.addRow("", self.resume_check)

        timing = QLabel("数据集帧率 30 fps")
        timing.setObjectName("Note")
        form.addRow("时间", timing)

        self.arm_rate_spin = QSpinBox()
        self.arm_rate_spin.setRange(1, 100)
        self.arm_rate_spin.setValue(int(saved["arm_rate_hz"]))
        self.arm_rate_spin.setSuffix(" Hz")
        self.waist_rate_spin = QSpinBox()
        self.waist_rate_spin.setRange(1, 100)
        self.waist_rate_spin.setValue(int(saved["waist_rate_hz"]))
        self.waist_rate_spin.setSuffix(" Hz")
        self.apply_rate_btn = QPushButton("应用频率")
        self.apply_rate_btn.clicked.connect(lambda: self.apply_rates())
        self.rate_feedback = QLabel("反馈：—")
        self.rate_feedback.setObjectName("Note")
        self.rate_feedback.setWordWrap(True)

        form.addRow("其他关节频率", self.arm_rate_spin)
        form.addRow("腰部频率", self.waist_rate_spin)
        form.addRow("", self.apply_rate_btn)
        form.addRow("", self.rate_feedback)

        self.beep_check = QCheckBox("录制提示音（每集开始 / 复位 / 停止）")
        self.beep_check.setChecked(bool(saved["beep"]))
        form.addRow("", self.beep_check)
        return box

    def _build_control_group(self) -> QGroupBox:
        box = QGroupBox("录制控制")
        layout = QVBoxLayout(box)

        self.phase_label = QLabel("空闲")
        self.phase_label.setObjectName("Phase")
        self.phase_label.setWordWrap(True)
        layout.addWidget(self.phase_label)

        self.phase_bar = QProgressBar()
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setValue(0)
        self.phase_bar.setTextVisible(False)
        layout.addWidget(self.phase_bar)

        grid = QGridLayout()
        self.btn_start = QPushButton("开始录制")
        self.btn_next = QPushButton("结束本集 / 下一集 (n)")
        self.btn_rerecord = QPushButton("重新录制本集 (r)")
        self.btn_pause = QPushButton("暂停")
        self.btn_stop = QPushButton("保存并停止 (q)")
        self.btn_joy = QPushButton("启动手柄栈（新终端）")
        self.btn_bridge = QPushButton("启动关节桥")
        self.btn_open = QPushButton("打开数据集目录")
        self.reset_id_spin = QSpinBox()
        self.reset_id_spin.setRange(1, 9)
        self.reset_id_spin.setValue(int(self.panel_settings["reset_motor_id"]))
        self.reset_id_spin.setToolTip("要 reboot 的舵机 ID；夹爪是 ID9")
        self.btn_reset = QPushButton("重置 0x20 / 硬件错误")
        self.btn_reset.setToolTip(
            "驱动运行时通过 /wx250s/reboot_motors 重启 ID9；\n"
            "驱动停止时直接占用 /dev/ttyDXL 读取错误码并 reboot。"
        )

        self.btn_start.setObjectName("BtnStart")
        self.btn_stop.setObjectName("BtnStop")

        grid.addWidget(self.btn_start, 0, 0, 1, 2)
        grid.addWidget(self.btn_next, 1, 0)
        grid.addWidget(self.btn_rerecord, 1, 1)
        grid.addWidget(self.btn_pause, 2, 0)
        grid.addWidget(self.btn_stop, 2, 1)
        grid.addWidget(self.btn_joy, 3, 0)
        grid.addWidget(self.btn_bridge, 3, 1)
        grid.addWidget(self.btn_open, 4, 0, 1, 2)
        reset_row = QHBoxLayout()
        reset_row.addWidget(QLabel("重置舵机 ID"))
        reset_row.addWidget(self.reset_id_spin)
        reset_row.addWidget(self.btn_reset, 1)
        grid.addLayout(reset_row, 5, 0, 1, 2)
        layout.addLayout(grid)

        note = QLabel(
            "提示：暂停只是冻结录制进程，机械臂仍受手柄控制；暂停期间不要动遥操作。"
            " 重新录制会先进入 8 秒复位，再丢弃当前集重录。"
        )
        note.setObjectName("Note")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.btn_start.clicked.connect(self.start_recording)
        self.btn_next.clicked.connect(lambda: self.send_key("n", "已发送 n：结束本集，进入复位/下一集"))
        self.btn_rerecord.clicked.connect(lambda: self.send_key("r", "已发送 r：复位后丢弃并重录本集"))
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_stop.clicked.connect(self.save_and_stop)
        self.btn_joy.clicked.connect(self.start_joy_stack)
        self.btn_bridge.clicked.connect(self.toggle_bridge)
        self.btn_open.clicked.connect(self.open_dataset_dir)
        self.btn_reset.clicked.connect(self.reset_dynamixel)
        return box

    def _build_log_group(self) -> QGroupBox:
        box = QGroupBox("运行日志")
        layout = QVBoxLayout(box)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        log_font = QFont("Monospace")
        log_font.setStyleHint(QFont.TypeWriter)
        log_font.setPointSize(9)
        self.log.setFont(log_font)
        layout.addWidget(self.log)
        return box

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background: #f4f5f7; }
            QLabel#Title { font-size: 22px; font-weight: 700; color: #1f2937; }
            QLabel#Hint { color: #4b5563; font-size: 13px; }
            QLabel#Note { color: #6b7280; font-size: 12px; }
            QLabel#Phase { font-size: 16px; font-weight: 600; color: #111827; }
            QGroupBox {
                font-weight: 600; border: 1px solid #d1d5db; border-radius: 8px;
                margin-top: 8px; padding-top: 10px; background: #ffffff;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }
            QPushButton {
                min-height: 38px; border-radius: 6px; border: 1px solid #cbd5e1;
                background: #ffffff; padding: 4px 10px; font-size: 13px;
            }
            QPushButton:hover { background: #f1f5f9; }
            QPushButton:disabled { color: #9ca3af; background: #f3f4f6; }
            QPushButton#BtnStart { background: #16a34a; color: white; border: none; font-weight: 600; }
            QPushButton#BtnStart:hover { background: #15803d; }
            QPushButton#BtnStop { background: #dc2626; color: white; border: none; font-weight: 600; }
            QPushButton#BtnStop:hover { background: #b91c1c; }
            QLineEdit, QSpinBox { min-height: 30px; border: 1px solid #cbd5e1; border-radius: 5px; padding: 2px 6px; }
            QProgressBar { min-height: 14px; border: 1px solid #d1d5db; border-radius: 6px; background: #e5e7eb; }
            QProgressBar::chunk { background: #2563eb; border-radius: 6px; }
            """
        )

    # ------------------------------------------------------------- 提示音
    @staticmethod
    def _write_beep_wav(path: Path, freq: float, ms: int, volume: float = 0.25) -> None:
        rate = 44100
        n = max(int(rate * ms / 1000), 1)
        with wave.open(str(path), "w") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            frames = b"".join(
                struct.pack(
                    "<h",
                    int(volume * 32767 * math.sin(2 * math.pi * freq * i / rate)),
                )
                for i in range(n)
            )
            wav.writeframes(frames)

    def _prepare_beeps(self) -> None:
        specs = {
            "start": (880, 120),
            "episode": (1000, 100),
            "reset": (600, 150),
            "stop": (440, 250),
        }
        for name, (freq, ms) in specs.items():
            path = Path(tempfile.gettempdir()) / f"widowx_record_panel_{name}.wav"
            try:
                self._write_beep_wav(path, freq, ms)
                self._beep_files[name] = str(path)
            except Exception:  # noqa: BLE001
                pass

    def play_beep(self, kind: str = "episode") -> None:
        if not self.beep_check.isChecked():
            return
        path = self._beep_files.get(kind)
        if path and self._beep_cmd:
            try:
                subprocess.Popen(
                    [self._beep_cmd, path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:  # noqa: BLE001
                pass
        QApplication.beep()

    # ------------------------------------------------------------- UI 更新
    def set_light(self, key: str, ok: bool, text: str, warn: bool = False) -> None:
        dot, value = self.lights[key]
        color = "#f59e0b" if warn else ("#16a34a" if ok else "#dc2626")
        dot.setStyleSheet(f"color: {color}; font-size: 18px;")
        value.setText(text)

    def update_status(self) -> None:
        if not self.isVisible():
            return
        sdk = pgrep(r"[x]s_sdk")
        joy = pgrep(r"[x]sarm_joy")
        bridge = self.bridge.is_running()
        fresh = self.last_state_age < 0.5

        self.set_light("sdk", sdk, "运行中" if sdk else "未运行")
        self.set_light("joy", joy, "运行中" if joy else "未运行")
        self.set_light("bridge", bridge, "运行中" if bridge else "未运行")
        self.set_light(
            "bridge_data",
            fresh,
            "新鲜" if fresh else "无数据 / 过期",
            warn=bridge and not fresh,
        )

        self.set_light(
            "cam_global",
            os.path.exists(CAM_GLOBAL),
            CAM_GLOBAL if os.path.exists(CAM_GLOBAL) else "缺失",
        )
        self.set_light(
            "cam_gripper",
            os.path.exists(CAM_GRIPPER),
            CAM_GRIPPER if os.path.exists(CAM_GRIPPER) else "缺失",
        )
        self.set_light(
            "cam_side",
            os.path.exists(CAM_SIDE),
            CAM_SIDE if os.path.exists(CAM_SIDE) else "缺失",
        )

        running = self.recorder.is_running()
        if running:
            rec_text = "已暂停" if self.recorder.paused else "录制中"
        else:
            rec_text = "空闲"
        self.set_light("recorder", running, rec_text, warn=self.recorder.paused)

        n = dataset_episodes(self.root_edit.text().strip())
        self.set_light("dataset", n > 0, f"{n} 集", warn=False)
        self.update_buttons()

    def update_buttons(self) -> None:
        running = self.recorder.is_running()
        busy = self.stopping
        self.btn_start.setEnabled(not running)
        for btn in (self.btn_next, self.btn_rerecord, self.btn_stop):
            btn.setEnabled(running and not busy)
        self.btn_pause.setEnabled(running and not busy)
        self.btn_pause.setText("继续" if self.recorder.paused else "暂停")
        self.apply_rate_btn.setEnabled(self.rate_ready)
        for widget in (
            self.task_edit,
            self.repo_edit,
            self.root_edit,
            self.target_spin,
            self.episode_time_spin,
            self.reset_time_spin,
            self.resume_check,
        ):
            widget.setEnabled(not running)
        if self.bridge.is_running():
            if self.bridge.started_by_panel:
                self.btn_bridge.setText("停止关节桥")
                self.btn_bridge.setEnabled(True)
            else:
                self.btn_bridge.setText("关节桥（外部）")
                self.btn_bridge.setEnabled(False)
        else:
            self.btn_bridge.setText("启动关节桥")
            self.btn_bridge.setEnabled(True)

    def on_bridge_state(self, msg: dict) -> None:
        self.last_msg = msg
        self.last_msg_time = time.monotonic()
        self.last_state_age = float(msg.get("state_age", 1e9))
        state = msg.get("state") or []
        action = msg.get("action") or []
        if len(state) == 7:
            for i in range(7):
                self.state_labels[i].setText(fmt_state(i, float(state[i])))
        if len(action) == 7:
            for i in range(7):
                self.action_labels[i].setText(fmt_action(i, float(action[i])))
        self.age_label.setText(
            f"state_age: {float(msg.get('state_age', 1e9)):.2f}s   "
            f"action_age: {float(msg.get('action_age', 1e9)):.2f}s"
        )

    # ------------------------------------------------------------- 频率控制
    def on_rate_ready(self) -> None:
        self.rate_ready = True
        self.apply_rate_btn.setEnabled(True)
        if self.rate_arm_fb is None and self.rate_waist_fb is None:
            self.rate_feedback.setText("频率控制就绪；点「应用频率」下发。")

    def on_rate_unavailable(self, err: str) -> None:
        self.rate_ready = False
        self.apply_rate_btn.setEnabled(False)
        self.rate_feedback.setText(f"频率控制不可用：{err}")

    def on_rate_feedback(self, kind: str, value: int) -> None:
        if kind == "arm":
            self.rate_arm_fb = value
        else:
            self.rate_waist_fb = value
        arm = f"{self.rate_arm_fb} Hz" if self.rate_arm_fb is not None else "—"
        waist = f"{self.rate_waist_fb} Hz" if self.rate_waist_fb is not None else "—"
        self.rate_feedback.setText(f"反馈：其他 {arm} / 腰部 {waist}")

    def apply_rates(self, silent: bool = False) -> None:
        if not pgrep(r"[x]sarm_joy"):
            if not silent:
                QMessageBox.warning(
                    self,
                    "手柄栈未运行",
                    "频率命令需要 xsarm_joy 在运行；请先启动手柄栈。",
                )
            return
        if not self.rate_ready:
            if not silent:
                QMessageBox.warning(
                    self,
                    "频率控制未就绪",
                    self.rate_feedback.text(),
                )
            return
        arm = int(self.arm_rate_spin.value())
        waist = int(self.waist_rate_spin.value())
        self.rate_controller.set_rates(arm, waist)
        self.rate_feedback.setText(
            f"已发送：其他 {arm} Hz / 腰部 {waist} Hz（等待反馈）"
        )

    def save_ui_settings(self) -> None:
        """Persist the current collection form for the next launch."""
        data = {
            "task": self.task_edit.text().strip(),
            "repo": self.repo_edit.text().strip(),
            "root": self.root_edit.text().strip(),
            "target_episodes": int(self.target_spin.value()),
            "episode_time_s": int(self.episode_time_spin.value()),
            "reset_time_s": int(self.reset_time_spin.value()),
            "resume": self.resume_check.isChecked(),
            "arm_rate_hz": int(self.arm_rate_spin.value()),
            "waist_rate_hz": int(self.waist_rate_spin.value()),
            "beep": self.beep_check.isChecked(),
            "reset_motor_id": int(self.reset_id_spin.value()),
        }
        self.panel_settings = data
        save_panel_settings(data)

    # ------------------------------------------------------------- 录制流程
    def start_recording(self) -> None:
        if self.recorder.is_running():
            return
        if not RECORD_SCRIPT.exists():
            self.log.appendPlainText(f"未开始录制：找不到采集脚本 {RECORD_SCRIPT}")
            QMessageBox.critical(self, "错误", f"找不到采集脚本：\n{RECORD_SCRIPT}")
            return
        if not pgrep(r"[x]sarm_joy"):
            self.log.appendPlainText(
                "未开始录制：xsarm_joy 未运行。请先启动 start_arm_joy.sh；"
                "如果手柄型号不匹配，xsarm_joy 会启动后立即退出。"
            )
            QMessageBox.warning(
                self,
                "手柄栈未运行",
                "请先启动手柄遥操作栈：\n"
                "  bash ~/widowx_tools/collection/start_arm_joy.sh\n\n"
                "可以点击面板上的「启动手柄栈（新终端）」。",
            )
            return
        if (
            not os.path.exists(CAM_GLOBAL)
            or not os.path.exists(CAM_GRIPPER)
            or not os.path.exists(CAM_SIDE)
        ):
            self.log.appendPlainText(
                f"未开始录制：相机缺失 {CAM_GLOBAL} / {CAM_GRIPPER} / {CAM_SIDE}"
            )
            QMessageBox.critical(
                self,
                "相机缺失",
                f"请检查相机：\n{CAM_GLOBAL}\n{CAM_GRIPPER}\n{CAM_SIDE}",
            )
            return

        task = self.task_edit.text().strip()
        repo = self.repo_edit.text().strip()
        root = os.path.expanduser(self.root_edit.text().strip())
        if not task or not repo or not root:
            self.log.appendPlainText("未开始录制：任务指令、repo、本地目录不能为空。")
            QMessageBox.warning(self, "配置不完整", "任务指令、repo、目录都不能为空。")
            return
        self.save_ui_settings()

        target = int(self.target_spin.value())
        episode_time = int(self.episode_time_spin.value())
        reset_time = int(self.reset_time_spin.value())
        resume = self.resume_check.isChecked()
        existing = dataset_episodes(root)
        if existing > 0 and not resume:
            self.log.appendPlainText(
                f"未开始录制：{root} 已有 {existing} 集，但未勾选“续录已有数据集”。"
            )
            QMessageBox.warning(
                self,
                "数据集已存在",
                f"{root}\n已有 {existing} 集。\n\n"
                "如果要继续采集，请勾选「续录已有数据集」；\n"
                "如果要重新采集，请换一个目录/repo。",
            )
            return
        if resume and existing >= target:
            self.log.appendPlainText(
                f"未开始录制：数据集已有 {existing} 集，达到目标 {target} 集；请把目标集数调大。"
            )
            QMessageBox.information(
                self,
                "已完成",
                f"数据集已有 {existing} 集，达到目标 {target} 集。",
            )
            return
        episodes = target - existing if resume else target
        if episodes <= 0:
            self.log.appendPlainText("未开始录制：没有需要新录的集数。")
            QMessageBox.information(self, "已完成", "没有需要新录的集数。")
            return

        if not self.bridge.start():
            self.log.appendPlainText(f"未开始录制：关节桥启动失败，见 {BRIDGE_LOG}")
            QMessageBox.critical(
                self,
                "关节桥启动失败",
                f"请查看日志：{BRIDGE_LOG}\n"
                "常见原因：ROS 环境/工作空间未编译、/dev/ttyDXL 不存在。",
            )
            return

        self.apply_rates(silent=True)

        env = os.environ.copy()
        env.update(
            {
                "REPO_ID": repo,
                "DATASET_ROOT": root,
                "TASK": task,
                "EPISODES": str(episodes),
                "EPISODE_TIME": str(episode_time),
                "RESET_TIME": str(reset_time),
                "RESUME": "true" if resume else "false",
                "DISPLAY_DATA": "false",
                "PLAY_SOUNDS": "false",
            }
        )
        ok, err = self.recorder.start(env)
        if not ok:
            self.log.appendPlainText(f"未开始录制：录制进程启动失败：{err}")
            QMessageBox.critical(self, "启动失败", err)
            return

        self.stopping = False
        self.paused_display = False
        self._out_buf = ""
        self.set_phase("启动录制中…", 0)
        self.log.appendPlainText(
            f"\n===== 开始录制 =====\n"
            f"repo: {repo}\nroot: {root}\n"
            f"task: {task}\n"
            f"本次新增: {episodes} 集（目标 {target}，已有 {existing}，resume={resume}）\n"
            f"时间: 录制 {episode_time}s / 复位 {reset_time}s\n"
        )
        self.play_beep("start")
        self.update_buttons()

    def send_key(self, key: str, message: str) -> None:
        if not self.recorder.is_running():
            return
        if key == "q":
            self.save_and_stop()
            return
        if self.recorder.paused:
            QMessageBox.information(
                self,
                "已暂停",
                "录制进程处于暂停状态，请先点「继续」再操作。",
            )
            return
        if self.recorder.send_key(key):
            self.log.appendPlainText(message)
        else:
            self.log.appendPlainText(f"发送 {key!r} 失败：录制进程不可写。")

    def toggle_pause(self) -> None:
        if not self.recorder.is_running():
            return
        if self.recorder.paused:
            if self.recorder.resume():
                self.paused_display = False
                self.log.appendPlainText("继续录制。")
        else:
            if self.recorder.pause():
                self.paused_display = True
                self.log.appendPlainText(
                    "已暂停录制进程。注意：机械臂仍受手柄控制，请不要动遥操作；"
                    "本集计时仍按墙钟走，恢复后可能直接结束本集。"
                )
        self.update_buttons()

    def save_and_stop(self) -> None:
        if not self.recorder.is_running():
            return
        self.stopping = True
        self.stop_deadline = time.monotonic() + 20.0
        self.set_phase("正在保存并停止…", 0)
        if self.recorder.paused:
            self.recorder.resume()
            self.paused_display = False
        self.recorder.send_key("q")
        self.log.appendPlainText("已发送 q：保存当前集并停止。")
        self.update_buttons()

    def on_output(self, chunk: str) -> None:
        self._out_buf += chunk.replace("\r", "")
        while "\n" in self._out_buf:
            line, self._out_buf = self._out_buf.split("\n", 1)
            if not line.strip():
                continue
            self.log.appendPlainText(line)
            self.log.moveCursor(QTextCursor.End)
            self._parse_line(line)

    def _parse_line(self, line: str) -> None:
        match = re.search(r"Recording episode\s+(\d+)", line)
        if match:
            episode = int(match.group(1)) + 1
            self.set_phase(
                f"录制第 {episode} 集", int(self.episode_time_spin.value())
            )
            self.play_beep("episode")
            return
        if "Reset the environment" in line:
            self.set_phase(
                "复位中（请摆放物体）", int(self.reset_time_spin.value())
            )
            self.play_beep("reset")
            return
        if "Re-record episode" in line:
            # This line appears *after* the 8 s reset; the next
            # "Recording episode" line starts the 25 s countdown.
            self.set_phase("正在重录本集…", 0)
            return
        if "Stop recording" in line:
            self.set_phase("正在保存并停止…", 0)
            self.play_beep("stop")
            return
        if "Traceback" in line or "Error" in line or "错误" in line:
            # 只记录，不弹窗，避免挡住录制
            return

    def on_finished(self, rc: int) -> None:
        self.stopping = False
        self.paused_display = False
        self.set_phase("空闲", 0)
        self.log.appendPlainText(f"\n===== 录制进程结束（code={rc}）=====")
        n = dataset_episodes(self.root_edit.text().strip())
        self.log.appendPlainText(f"数据集当前共 {n} 集。")
        self.update_status()
        self.update_buttons()
        if rc not in (0, -1) and not self.stopping:
            self.log.appendPlainText("注意：进程返回非零，请检查上面的日志。")

    def set_phase(self, name: str, seconds: float) -> None:
        self.phase_name = name
        self.phase_start = time.monotonic()
        self.phase_seconds = float(seconds)
        self.phase_active = name not in ("空闲", "启动录制中…")
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setValue(0)
        self.phase_label.setText(name)

    def update_phase(self) -> None:
        if not self.phase_active:
            self.phase_label.setText(self.phase_name)
            self.phase_bar.setValue(0)
            return
        if self.paused_display:
            self.phase_label.setText(f"{self.phase_name} — 已暂停")
            return
        if self.phase_seconds <= 0:
            self.phase_label.setText(self.phase_name)
            return
        elapsed = max(0.0, time.monotonic() - self.phase_start)
        remaining = max(0.0, self.phase_seconds - elapsed)
        value = min(1000, int(elapsed / self.phase_seconds * 1000))
        self.phase_bar.setValue(value)
        if remaining <= 0:
            self.phase_label.setText(f"{self.phase_name} — 等待下一阶段…")
        else:
            self.phase_label.setText(f"{self.phase_name} — 剩余 {remaining:.0f}s")

    def on_watchdog(self) -> None:
        if self.stopping and self.recorder.is_running():
            if time.monotonic() > getattr(self, "stop_deadline", 0):
                self.log.appendPlainText("保存超时，正在终止录制进程…")
                self.recorder.force_stop()
        if not self.recorder.is_running():
            self.stopping = False

    # ------------------------------------------------------------- 其他按钮
    def maybe_start_bridge(self) -> None:
        if pgrep(r"[x]sarm_joy") and not self.bridge.is_running():
            self.bridge.start()
            self.update_status()

    def start_joy_stack(self) -> None:
        if pgrep(r"[x]sarm_joy"):
            QMessageBox.information(self, "已在运行", "xsarm_joy 已经在运行。")
            return
        term = shutil.which("gnome-terminal")
        if not term:
            QMessageBox.information(
                self,
                "请手动启动",
                "找不到 gnome-terminal。请另开终端执行：\n"
                "  bash ~/widowx_tools/collection/start_arm_joy.sh",
            )
            return
        subprocess.Popen(
            [
                term,
                "--",
                "bash",
                "-c",
                f"bash {TOOLS_DIR}/collection/start_arm_joy.sh; exec bash",
            ]
        )
        self.log.appendPlainText("已在新的终端窗口启动手柄栈。等驱动 up 后按 Options 上力矩。")

    def toggle_bridge(self) -> None:
        if self.bridge.is_running():
            if self.bridge.started_by_panel:
                self.bridge.stop()
                self.log.appendPlainText("已停止面板启动的关节桥。")
            else:
                QMessageBox.information(
                    self,
                    "关节桥由外部启动",
                    "当前关节桥不是本面板启动的，未自动停止。",
                )
        else:
            if self.bridge.start():
                self.log.appendPlainText("关节桥已启动。")
            else:
                QMessageBox.critical(
                    self,
                    "启动失败",
                    f"关节桥没有起来，请查看：{BRIDGE_LOG}",
                )
        self.update_status()

    def reset_dynamixel(self) -> None:
        """Reboot one Dynamixel to clear a latched 0x20 / hardware error."""
        if self.recorder.is_running() or pgrep(r"[l]erobot-record"):
            QMessageBox.warning(
                self, "录制运行中", "请先「保存并停止」，再重置舵机错误。"
            )
            return

        dxl_id = int(self.reset_id_spin.value())
        reply = QMessageBox.question(
            self,
            "重置舵机硬件错误",
            f"将对 ID{dxl_id} 发送 Dynamixel reboot。\n\n"
            "电机会短暂断电复位；如果是驱动运行中，会通过 ROS 服务完成，"
            "不会停止驱动。\n\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # Preferred path: the xs_sdk driver owns the serial port; ask it to
        # reboot the gripper instead of fighting over /dev/ttyDXL.
        if pgrep(r"[x]s_sdk"):
            if dxl_id != 9:
                QMessageBox.warning(
                    self,
                    "只支持 ID9",
                    "驱动运行时本按钮通过 joint name 'gripper' 复位 ID9。\n"
                    "其他 ID 请先停止驱动/采集栈，再使用直连模式。",
                )
                return
            cmd = (
                "source /opt/ros/humble/setup.bash >/dev/null 2>&1 && "
                f"source {WS}/install/setup.bash >/dev/null 2>&1 && "
                "ros2 service call /wx250s/reboot_motors "
                "interbotix_xs_msgs/srv/Reboot "
                "\"{cmd_type: 'single', name: 'gripper', "
                "enable: true, smart_reboot: false}\""
            )
            try:
                proc = subprocess.run(
                    ["bash", "-lc", cmd],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            except Exception as exc:  # noqa: BLE001
                self.log.appendPlainText(f"ROS reboot 失败：{exc}")
                QMessageBox.critical(self, "执行失败", str(exc))
                return
            reboot_out = (proc.stdout + proc.stderr).strip()
            self.log.appendPlainText(f"ROS reboot ID9：\n{reboot_out}")

            time.sleep(1.0)
            verify_cmd = (
                "source /opt/ros/humble/setup.bash >/dev/null 2>&1 && "
                f"source {WS}/install/setup.bash >/dev/null 2>&1 && "
                "ros2 service call /wx250s/get_motor_registers "
                "interbotix_xs_msgs/srv/RegisterValues "
                "\"{cmd_type: 'single', name: 'gripper', "
                "reg: 'Hardware_Error_Status', value: 0}\""
            )
            try:
                verify = subprocess.run(
                    ["bash", "-lc", verify_cmd],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            except Exception as exc:  # noqa: BLE001
                verify = None
                verify_out = f"读取错误码失败：{exc}"
            else:
                verify_out = (verify.stdout + verify.stderr).strip()
            self.log.appendPlainText(f"ID9 错误码：\n{verify_out}")

            ok = (
                proc.returncode == 0
                and verify is not None
                and verify.returncode == 0
                and re.search(r"values\s*[:=]\s*\[?\s*0\b", verify_out)
            )
            if ok:
                QMessageBox.information(
                    self, "已清零", "ID9 已 reboot，Hardware_Error_Status=0。"
                )
            else:
                QMessageBox.warning(
                    self,
                    "未能确认清零",
                    "已发送 reboot，但没有确认到 Hardware_Error_Status=0。\n\n"
                    f"{reboot_out}\n\n{verify_out}",
                )
            return

        # Driver stopped: take the serial port directly.
        blockers = (
            (r"[w]idowx_joint_bridge.py", "关节桥"),
            (r"[l]erobot-rollout", "lerobot-rollout"),
            (r"[l]erobot-record", "lerobot-record"),
            (r"[x]sarm_joy|[x]sarm_robot.py", "手柄遥操作栈"),
            (r"[q]uery_dxl", "query_dxl"),
        )
        for pattern, label in blockers:
            if pgrep(pattern):
                QMessageBox.warning(
                    self,
                    "串口忙",
                    f"检测到 {label} 正在运行。\n"
                    "请先停止采集栈/桥/录制，再直连 reboot。",
                )
                return
        if not os.path.exists("/dev/ttyDXL"):
            QMessageBox.critical(self, "错误", "找不到 /dev/ttyDXL。")
            return
        try:
            busy = subprocess.run(
                ["fuser", "/dev/ttyDXL"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if busy.returncode == 0 and (busy.stdout + busy.stderr).strip():
                QMessageBox.warning(
                    self,
                    "串口忙",
                    f"/dev/ttyDXL 仍被占用：\n{(busy.stdout + busy.stderr).strip()}",
                )
                return
        except Exception:  # noqa: BLE001
            pass

        script = (
            "import sys\n"
            "sys.path.insert(0, '/opt/ros/humble/local/lib/python3.10/dist-packages')\n"
            "import time\n"
            "from dynamixel_sdk import PortHandler, PacketHandler\n"
            "dxl_id = int(sys.argv[1])\n"
            "p = PortHandler('/dev/ttyDXL')\n"
            "if not p.openPort():\n"
            "    print('cannot open /dev/ttyDXL'); raise SystemExit(2)\n"
            "p.setBaudRate(1000000)\n"
            "k = PacketHandler(2.0)\n"
            "comm, err = k.reboot(p, dxl_id)\n"
            "print(f'reboot ID{dxl_id}: comm={comm} err={err}')\n"
            "time.sleep(2.0)\n"
            "data, c2, e2 = k.read1ByteTxRx(p, dxl_id, 70)\n"
            "temp, c3, e3 = k.read1ByteTxRx(p, dxl_id, 146)\n"
            "p.closePort()\n"
            "if data is None:\n"
            "    print(f'read failed: comm={c2} err={e2}'); raise SystemExit(3)\n"
            "print(f'hw_error=0x{data:02X} comm={c2} err={e2} temp={temp}C')\n"
            "raise SystemExit(0 if data == 0 else 1)\n"
        )
        try:
            proc = subprocess.run(
                ["/usr/bin/python3", "-c", script, str(dxl_id)],
                capture_output=True,
                text=True,
                timeout=15,
                env=os.environ.copy(),
            )
        except Exception as exc:  # noqa: BLE001
            self.log.appendPlainText(f"直连 reboot 失败：{exc}")
            QMessageBox.critical(self, "执行失败", str(exc))
            return
        output = (proc.stdout + proc.stderr).strip()
        self.log.appendPlainText(f"直连 reboot ID{dxl_id}：\n{output}")
        if proc.returncode == 0 and "hw_error=0x00" in output:
            QMessageBox.information(
                self, "已清零", f"ID{dxl_id} 硬件错误已清零。\n\n{output}"
            )
        else:
            QMessageBox.warning(
                self, "未清零", f"ID{dxl_id} 仍可能有硬件错误：\n\n{output}"
            )

    def open_dataset_dir(self) -> None:
        root = Path(self.root_edit.text().strip()).expanduser()
        if not root.exists():
            QMessageBox.information(self, "不存在", f"目录不存在：\n{root}")
            return
        subprocess.Popen(["xdg-open", str(root)])

    # ------------------------------------------------------------- 关闭
    def shutdown(self) -> None:
        """Idempotent cleanup used by window close, SIGINT and SIGTERM."""
        if self._shutting_down:
            return
        self._shutting_down = True
        if hasattr(self, "task_edit"):
            self.save_ui_settings()
        if self.recorder.is_running():
            self.save_and_stop()
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and self.recorder.is_running():
                QApplication.processEvents()
                time.sleep(0.1)
            if self.recorder.is_running():
                self.recorder.force_stop()
                time.sleep(1.0)
            if self.recorder.is_running():
                self.recorder.kill()
        self.bridge_reader.stop()
        self.bridge_reader.wait(2000)
        self.rate_controller.stop()
        self.rate_controller.wait(2000)
        self.bridge.stop()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.recorder.is_running() and not self._shutting_down:
            reply = QMessageBox.question(
                self,
                "录制还在进行",
                "确定退出吗？会先尝试保存当前集并停止录制。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
        self.shutdown()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("WidowX 250s 数据采集面板")
    win = MainWindow()
    app.aboutToQuit.connect(win.shutdown)

    def _on_signal(*_args) -> None:
        # Schedule the quit inside the Qt event loop; shutdown() then stops
        # the recorder/bridge/rate threads before the process exits.
        QTimer.singleShot(0, app.quit)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
