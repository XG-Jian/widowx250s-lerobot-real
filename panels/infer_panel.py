#!/usr/bin/env python3
"""WidowX 250s 策略推理面板（PyQt5，支持 Evo-1 / EO-1）。

运行：
    /usr/bin/python3 ~/widowx_tools/panels/infer_panel.py

前置：
    - 推理时不要运行 start_arm_joy.sh（只允许 xs_sdk 驱动）
    - 机械臂放到训练起始姿态，周围 1 m 清空，手边有电源开关
"""

from __future__ import annotations

import json
import math
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from PyQt5.QtCore import QEvent, QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QKeySequence, QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSpinBox,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

HOME = Path.home()
# Resolve everything relative to this file so the panel uses the code tree it
# was launched from (the live ~/widowx_tools copy or A_Wn250s_Evo1) instead of
# always pointing at $HOME.
PANELS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = PANELS_DIR.parent
WORKSPACE_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from common.units import norm_to_mm  # noqa: E402

BUNDLE = TOOLS_DIR / "deploy" / "widowx250s_inference_bundle"
SCRIPT = BUNDLE / "run_inference_grapes.sh"
EO1_SCRIPT = BUNDLE / "run_inference_eo1.sh"
VLM_PATH = Path(os.environ.get("VLM_PATH", str(HOME / "evo1_deploy" / "models" / "InternVL3-1B-hf")))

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

STATE_DIR = HOME / ".local" / "state" / "evo1"
TASK_FILE = STATE_DIR / "tasks.json"
MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", str(TOOLS_DIR / "models")))
MODEL_SEARCH_ROOTS = [
    MODELS_ROOT,
    WORKSPACE_ROOT / "Wn250s-EVO1" / "models",
    WORKSPACE_ROOT / "Wn250s-EVO1",
]
DEFAULT_TASKS = [
    "Pick up the chili pepper and place it in the iron bowl.",
    "Pick up the grapes and place them in the iron bowl.",
    "Pick up the grapes and place them on the cutting board.",
    "Pick up the banana and place it on the cutting board.",
]
DEFAULT_TASK = DEFAULT_TASKS[0]


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def load_tasks() -> tuple[list[str], str]:
    """读取任务指令列表；内置两条始终保留。"""
    data = _read_json(TASK_FILE, {})
    saved = data.get("tasks", []) if isinstance(data, dict) else []
    tasks = list(dict.fromkeys(DEFAULT_TASKS + [t for t in saved if isinstance(t, str) and t.strip()]))
    selected = data.get("selected") if isinstance(data, dict) else None
    if not isinstance(selected, str) or not selected.strip():
        selected = tasks[0]
    return tasks, selected


def save_tasks(tasks: list[str], selected: str) -> None:
    cleaned = list(dict.fromkeys(t.strip() for t in tasks if t and t.strip()))
    _write_json(TASK_FILE, {"tasks": cleaned, "selected": selected.strip()})


MODEL_META_CACHE: dict[str, dict] = {}


def model_meta(model_dir: Path) -> dict:
    """读取模型的 chunk_size / n_action_steps（带缓存）。

    夹爪支持 0/1 阈值模型和目标位置模型；速度夹爪模型会被推理脚本拒绝。
    """
    key = str(model_dir)
    if key in MODEL_META_CACHE:
        return MODEL_META_CACHE[key]

    meta = {"chunk_size": 50, "n_action_steps": 50}
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("config.json must be an object")
        meta["chunk_size"] = int(cfg.get("chunk_size", 50) or 50)
        meta["n_action_steps"] = int(cfg.get("n_action_steps", meta["chunk_size"]) or meta["chunk_size"])
    except (OSError, ValueError, TypeError):
        pass

    MODEL_META_CACHE[key] = meta
    return meta


def discover_models() -> list[tuple[str, Path, str]]:
    """扫描 Wn250s-EVO1 下的 LeRobot checkpoint，按修改时间从新到旧返回。

    识别两种目录布局：
        <name>/pretrained_model/config.json   （Evo-1 / 常规 LeRobot）
        <name>/model/config.json              （EO-1 部署包）
        <name>/config.json                    （直接平铺的微调权重）
    profile 直接取 config.json 的 type 字段（evo1 / eo1）。
    """
    found: dict[Path, tuple[float, str, str]] = {}
    for root in MODEL_SEARCH_ROOTS:
        for pattern in (
            "*/pretrained_model/config.json",
            "*/model/config.json",
            "*/config.json",
        ):
            for cfg in root.glob(pattern):
                try:
                    cfg_data = json.loads(cfg.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                kind = str(cfg_data.get("type", "")).strip().lower()
                if kind not in ("evo1", "eo1"):
                    continue
                model_dir = cfg.parent
                try:
                    mtime = cfg.stat().st_mtime
                except OSError:
                    mtime = 0.0
                parent_name = (
                    model_dir.parent.name
                    if model_dir.name in ("pretrained_model", "model")
                    else model_dir.name
                )
                found[model_dir] = (mtime, kind, parent_name)

    items: list[tuple[str, Path, str]] = []
    for model_dir, (mtime, kind, parent_name) in sorted(
        found.items(), key=lambda kv: -kv[1][0]
    ):
        stamp = time.strftime("%m-%d", time.localtime(mtime)) if mtime else "—"
        label = f"{parent_name} · {kind} · {stamp}"
        items.append((label, model_dir, kind))
    return items
JOINT_NAMES = ["腰", "肩", "肘", "前臂旋转", "腕角", "腕旋转", "夹爪"]
LOG_FILE = HOME / ".local" / "state" / "evo1" / "infer_panel.log"
VIDEO_DIR = Path(os.environ.get("VIDEO_DIR", str(TOOLS_DIR / "outputs" / "video_tui")))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def pgrep(pattern: str) -> bool:
    return (
        subprocess.run(
            ["pgrep", "-f", pattern],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


DISPLAY_UNITS = "radians_meters"


def fmt_state(i: int, value: float) -> str:
    if i == 6:
        if DISPLAY_UNITS == "degrees_normalized":
            return f"{value:.3f} ({norm_to_mm(value):.1f} mm)"
        if DISPLAY_UNITS == "radians_millimeters":
            return f"{value:.1f} mm"
        return f"{value * 1000.0:.1f} mm"
    if DISPLAY_UNITS == "degrees_normalized":
        return f"{value:+7.1f}°"
    return f"{math.degrees(value):+7.1f}°"


def fmt_action(i: int, value: float) -> str:
    """Format one raw model action under the selected checkpoint's units."""
    if i == 6:
        if DISPLAY_UNITS == "degrees_normalized":
            return f"{value:.3f}"
        if DISPLAY_UNITS == "radians_millimeters":
            return f"{value:.1f} mm"
        return f"{value * 1000.0:.1f} mm"
    if DISPLAY_UNITS == "degrees_normalized":
        return f"{value:+7.1f}°"
    return f"{math.degrees(value):+7.1f}°"


def detect_model_units(model_dir: Path) -> str:
    """Read the checkpoint unnormalizer without importing torch in this panel."""
    py = REPO_ROOT / "lerobot" / ".venv" / "bin" / "python"
    if not py.exists():
        return "radians_meters"
    script = """
import sys
from pathlib import Path
from safetensors import safe_open
p=Path(sys.argv[1])
f=next(p.glob('*unnormalizer*.safetensors'),None)
if f is None: raise SystemExit(2)
with safe_open(str(f),'pt') as sf:
    amin=sf.get_tensor('action.min').reshape(-1)
    amax=sf.get_tensor('action.max').reshape(-1)
    lo=float(amin[6]); hi=float(amax[6])
    arm=max(max(abs(float(v)) for v in amin[:6]), max(abs(float(v)) for v in amax[:6]))
print(f'{arm:.4f} {lo:.6f} {hi:.6f}')
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    try:
        proc = subprocess.run(
            [str(py), "-c", script, str(model_dir)],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
        arm, lo, hi = (float(x) for x in proc.stdout.split())
    except Exception:  # noqa: BLE001
        return "radians_meters"
    if arm <= 5.0 and 10.0 <= lo and hi <= 50.0:
        return "radians_millimeters"
    if arm > 5.0 and -0.001 <= lo and hi <= 1.001:
        return "degrees_normalized"
    return "radians_meters"


# ---------------------------------------------------------------------------
# 关节桥读取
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
                        if now - self._last_emit >= 0.05:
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
# 推理进程输出
# ---------------------------------------------------------------------------
class OutputReader(QThread):
    output = pyqtSignal(str)
    done = pyqtSignal(int)

    def __init__(self, proc: subprocess.Popen) -> None:
        super().__init__()
        self.proc = proc

    def run(self) -> None:
        try:
            if self.proc.stdout is not None:
                for line in iter(self.proc.stdout.readline, ""):
                    if not line:
                        break
                    self.output.emit(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            rc = -1
            try:
                rc = self.proc.wait(timeout=5)
            except Exception:
                pass
            self.done.emit(rc)


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("WidowX 250s 策略推理面板")
        self.setMinimumSize(880, 560)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowMinimizeButtonHint, True)
        self._was_maximized = False
        self._log_fp = None

        # Fit the panel to the actual screen. The old fixed 1160x900 (with a
        # 1170 px layout minimum) put the log pane below the bottom edge on
        # 1080p and smaller displays.
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            width = max(880, min(1280, avail.width() - 40))
            height = max(560, min(960, avail.height() - 60))
            self.resize(width, height)
        else:
            self.resize(1160, 900)

        self.proc: subprocess.Popen | None = None
        self.reader: OutputReader | None = None
        self.running = False
        self.stopping = False
        self.stop_stage = 0
        self.stop_deadline = 0.0
        self._shutting_down = False

        self.phase_name = "空闲"
        self.phase_start = 0.0
        self.phase_duration = 0.0

        self.last_state_age = 1e9

        self.models: list[tuple[str, Path, str]] = discover_models()
        self.tasks, self.task_selected = load_tasks()

        self.bridge_reader = BridgeReader()
        self.bridge_reader.state.connect(self.on_bridge_state)

        self._build_ui()
        self._apply_style()
        self._open_log_file()
        self.append_log(f"日志文件：{LOG_FILE}")
        self.append_log("面板已启动，等待操作。")
        self.model_combo.currentIndexChanged.connect(self.on_model_changed)
        self.on_model_changed(self.model_combo.currentIndex())

        self.fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        self.fullscreen_shortcut.activated.connect(self.toggle_fullscreen)
        self._update_fullscreen_button()

        # Start after the widgets exist: a running bridge can push a state
        # message immediately.
        self.bridge_reader.start()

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

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        title_row = QHBoxLayout()
        title = QLabel("WidowX 250s · 策略推理面板")
        title.setObjectName("Title")
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.btn_fullscreen = QPushButton("全屏 (F11)")
        self.btn_fullscreen.setObjectName("BtnSmall")
        self.btn_fullscreen.setFixedWidth(132)
        self.btn_fullscreen.setToolTip("F11 切换全屏；Esc 退出全屏")
        self.btn_fullscreen.clicked.connect(self.toggle_fullscreen)
        title_row.addWidget(self.btn_fullscreen)
        root.addLayout(title_row)

        default_label, default_path, default_profile = (
            self.models[0] if self.models else ("（未发现模型）", Path("."), "evo1")
        )
        self.info_label = QLabel(
            f"模型：{default_label}   |   VLM：{VLM_PATH.name}\n"
            f"任务：{self.task_selected}"
        )
        self.info_label.setObjectName("Info")
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.info_label.setToolTip(
            f"模型完整路径：{default_path}\n"
            f"VLM 完整路径：{VLM_PATH}\n"
            f"任务指令：{self.task_selected}"
        )
        root.addWidget(self.info_label)

        top = QHBoxLayout()
        top.addWidget(self._build_status_group(), 0)
        top.addWidget(self._build_arm_group(), 1)

        # Put the controls in a scroll area and keep the log in a resizable
        # splitter below it. On short screens the controls scroll; the log
        # never falls off the bottom edge.
        upper = QWidget()
        upper_layout = QVBoxLayout(upper)
        upper_layout.setContentsMargins(0, 0, 0, 0)
        upper_layout.setSpacing(10)
        upper_layout.addLayout(top)
        upper_layout.addWidget(self._build_action_group(), 0)
        upper_layout.addWidget(self._build_params_group(), 0)
        upper_layout.addWidget(self._build_gripper_group(), 0)
        upper_layout.addWidget(self._build_control_group(), 0)
        upper_layout.addStretch(1)

        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setWidget(upper)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.controls_scroll)
        self.splitter.addWidget(self._build_log_group())
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([820, 440])
        root.addWidget(self.splitter, 1)

    def _build_params_group(self) -> QGroupBox:
        box = QGroupBox("关键参数（可调）")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)

        self.chunk_label = QLabel("—")
        self.chunk_label.setObjectName("ParamValue")

        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(320)
        self._fill_model_combo()
        self.model_combo.setCurrentIndex(self._preferred_index())
        self.model_combo.setToolTip(
            "自动扫描 Wn250s-EVO1/models 下的 LeRobot checkpoint：\n"
            "  <名称>/pretrained_model/（Evo-1）\n"
            "  <名称>/model/（EO-1 部署包）\n"
            "把新微调的权重放进去后点「刷新」即可出现。\n"
            "选择后通过 POLICY_PATH 传给对应推理脚本。"
        )
        self.btn_refresh_models = QPushButton("刷新")
        self.btn_refresh_models.setObjectName("BtnSmall")
        self.btn_refresh_models.setFixedWidth(56)
        self.btn_refresh_models.setToolTip("重新扫描模型目录（新下载权重后点一下）")
        self.btn_refresh_models.clicked.connect(self.refresh_models)

        model_key = QLabel("模型权重")
        model_key.setObjectName("ParamKey")
        model_row = QHBoxLayout()
        model_row.addWidget(model_key)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(self.btn_refresh_models)
        grid.addLayout(model_row, 0, 0, 1, 4)

        # 任务指令（可编辑，新增的会自动记住）
        self.task_combo = QComboBox()
        self.task_combo.setEditable(True)
        self.task_combo.setMinimumWidth(320)
        self.task_combo.addItems(self.tasks)
        self.task_combo.setCurrentText(self.task_selected)
        self.task_combo.setToolTip(
            "下发给策略的任务文本（必须与训练数据里的任务一致）。\n"
            "可直接编辑；开始推理时会自动保存到 ~/.local/state/evo1/tasks.json。"
        )
        self.task_combo.currentTextChanged.connect(self.on_task_changed)
        task_key = QLabel("任务指令")
        task_key.setObjectName("ParamKey")
        task_row = QHBoxLayout()
        task_row.addWidget(task_key)
        task_row.addWidget(self.task_combo, 1)
        grid.addLayout(task_row, 1, 0, 1, 4)

        self.infer_steps_spin = QSpinBox()
        self.infer_steps_spin.setRange(1, 128)
        self.infer_steps_spin.setValue(32)
        self.infer_steps_spin.setSuffix(" 步")
        self.infer_steps_spin.setToolTip(
            "模型每个动作块内部做多少次去噪（num_inference_timesteps）。\n"
            "训练值是 32。调低更快但可能变差，调高更慢且通常不会更准。\n"
            "建议：24–32。"
        )

        self.action_steps_spin = QSpinBox()
        self.action_steps_spin.setRange(1, 50)
        self.action_steps_spin.setValue(16)
        self.action_steps_spin.setSuffix(" 步")
        self.action_steps_spin.setToolTip(
            "每次策略输出后计划执行的步数（n_action_steps）。\n"
            "当前模型配置文件里是 16；RTC 下实际消费完整 chunk，\n"
            "sync/非 RTC 时才直接按这个步数执行。"
        )

        self.rtc_horizon_spin = QSpinBox()
        self.rtc_horizon_spin.setRange(1, 50)
        self.rtc_horizon_spin.setValue(16)
        self.rtc_horizon_spin.setSuffix(" 步")
        self.rtc_horizon_spin.setToolTip(
            "RTC 新旧动作块的重叠/对齐步数（execution_horizon）。\n"
            "当前默认 16 步（30 Hz 下约 0.53 s）。\n"
            "越大越平滑但反应更慢；越小越跟手但可能抖。"
        )

        self.rtc_queue_spin = QSpinBox()
        self.rtc_queue_spin.setRange(10, 50)
        self.rtc_queue_spin.setValue(16)
        self.rtc_queue_spin.setSuffix(" 步")
        self.rtc_queue_spin.setToolTip(
            "动作队列剩多少步时触发下一次推理（queue_threshold）。\n"
            "当前默认 16 步（30 Hz 下约 0.53 秒）。\n"
            "要覆盖约 5–8 步的推理延迟，建议不低于 16。"
        )

        self.smooth_alpha_spin = QDoubleSpinBox()
        self.smooth_alpha_spin.setRange(0.05, 1.0)
        self.smooth_alpha_spin.setSingleStep(0.05)
        self.smooth_alpha_spin.setDecimals(2)
        self.smooth_alpha_spin.setValue(1.0)
        self.smooth_alpha_spin.setToolTip(
            "关节桥对 6 个臂关节目标的 EMA 平滑系数。\n"
            "当前默认 1.0 = 关闭平滑，直接跟随模型目标。\n"
            "模型动作抖时可降到 0.3–0.5，但会增加延迟。"
        )

        self.guidance_spin = QDoubleSpinBox()
        self.guidance_spin.setRange(0.1, 50.0)
        self.guidance_spin.setSingleStep(0.5)
        self.guidance_spin.setDecimals(1)
        self.guidance_spin.setValue(2.0)
        self.guidance_spin.setToolTip(
            "RTC 引导权重（max_guidance_weight）。\n"
            "当前默认 2.0：优先跟随新预测，避免一直保持上一块动作。\n"
            "调大更连贯但滞后；45 这种大值容易让机械臂悬停不前进。"
        )

        self.dtype_combo = QComboBox()
        self.dtype_combo.addItems(["bfloat16", "float32"])
        self.dtype_combo.setCurrentText("bfloat16")
        self.dtype_combo.setToolTip(
            "bfloat16：与训练一致，显存约 3.4 GiB、推理延迟更低；\n"
            "float32：数值更精确，但显存翻倍、延迟更高，RTC 更容易跟不上。"
        )

        items = [
            ("推理步数", self.infer_steps_spin),
            ("执行步数", self.action_steps_spin),
            ("动作块长度", self.chunk_label),
            ("RTC 视野", self.rtc_horizon_spin),
            ("RTC 引导权重", self.guidance_spin),
            ("RTC 队列阈值", self.rtc_queue_spin),
            ("命令平滑系数", self.smooth_alpha_spin),
            ("精度", self.dtype_combo),
            ("设备 / 控制频率", QLabel("cuda / 30 Hz（固定，与采集一致）")),
            ("state / action", QLabel("7 / 7（6 关节 + 夹爪）")),
        ]
        for idx, (key, widget) in enumerate(items):
            row, col = divmod(idx, 2)
            row += 3
            key_label = QLabel(key)
            key_label.setObjectName("ParamKey")
            if isinstance(widget, QLabel):
                widget.setObjectName("ParamValue")
                widget.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(key_label, row, col * 2)
            grid.addWidget(widget, row, col * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        note = QLabel(
            "执行步数会写入策略配置；当前 RTC 推理实际消费完整 50 步块，"
            "换块由 RTC 视野 / 队列阈值 / 引导权重控制。详见“参数说明”。"
        )
        note.setObjectName("Note")
        note.setWordWrap(True)
        grid.addWidget(note, 8, 0, 1, 4)

        self.help_button = QPushButton("参数说明（中文）")
        self.help_button.setObjectName("BtnSmall")
        self.help_button.setCheckable(True)
        self.help_button.toggled.connect(self._toggle_param_help)
        self.btn_reset_params = QPushButton("恢复默认参数")
        self.btn_reset_params.setObjectName("BtnSmall")
        self.btn_reset_params.clicked.connect(self.reset_params)
        help_row = QHBoxLayout()
        help_row.addWidget(self.help_button)
        help_row.addWidget(self.btn_reset_params)
        help_row.addStretch(1)
        grid.addLayout(help_row, 7, 0, 1, 4)

        self.help_browser = QTextBrowser()
        self.help_browser.setObjectName("ParamHelp")
        self.help_browser.setOpenExternalLinks(False)
        self.help_browser.setHtml(self._param_help_html())
        self.help_browser.setMinimumHeight(160)
        self.help_browser.setMaximumHeight(280)
        self.help_browser.setVisible(False)
        grid.addWidget(self.help_browser, 8, 0, 1, 4)
        return box

    def _preferred_index(self) -> int:
        """默认选中最新的 Evo-1 权重；没有则用第一个。"""
        for i, (_, _, profile) in enumerate(self.models):
            if profile == "evo1":
                return i
        return 0

    def _fill_model_combo(self) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for label, path, profile in self.models:
            self.model_combo.addItem(label, str(path))
            self.model_combo.setItemData(
                self.model_combo.count() - 1, profile, Qt.UserRole + 1
            )
        self.model_combo.blockSignals(False)

    def refresh_models(self) -> None:
        current = self.model_combo.currentData()
        # A checkpoint can be replaced in place; never keep stale chunk/gripper
        # metadata across a refresh.
        MODEL_META_CACHE.clear()
        self.models = discover_models()
        self._fill_model_combo()
        if current:
            for i in range(self.model_combo.count()):
                if self.model_combo.itemData(i) == current:
                    self.model_combo.setCurrentIndex(i)
                    break
        self.on_model_changed(self.model_combo.currentIndex())
        self.append_log(f"模型列表已刷新：共 {len(self.models)} 个")

    def current_task(self) -> str:
        text = self.task_combo.currentText().strip()
        return text or DEFAULT_TASK

    def on_task_changed(self, text: str) -> None:
        self.on_model_changed(self.model_combo.currentIndex(), log=False)

    def selected_model_path(self) -> Path:
        data = self.model_combo.currentData()
        if data:
            return Path(data)
        return self.models[0][1] if self.models else Path(".")

    def selected_profile(self) -> str:
        profile = self.model_combo.currentData(Qt.UserRole + 1)
        if profile:
            return str(profile)
        return self.models[0][2] if self.models else "evo1"

    def selected_script(self) -> Path:
        return EO1_SCRIPT if self.selected_profile() == "eo1" else SCRIPT

    def on_model_changed(self, index: int, log: bool = True) -> None:
        global DISPLAY_UNITS
        path = self.selected_model_path()
        label = self.model_combo.currentText()
        DISPLAY_UNITS = detect_model_units(path) if path is not None else "radians_meters"
        if self.selected_profile() == "eo1":
            vlm_name = "内置 Qwen2.5-VL-3B（合并权重）"
            vlm_tip = "EO-1 已把 VLM 合并进 model.safetensors，无需外部底座"
        else:
            vlm_name = VLM_PATH.name
            vlm_tip = f"VLM 完整路径：{VLM_PATH}"
        meta = model_meta(path)
        chunk = int(meta.get("chunk_size", 50))
        self.chunk_label.setText(f"{chunk} 步 = {chunk / 30.0:.2f}s（模型固定）")

        # 执行步数 / RTC 视野 / 队列阈值都随模型重置到合理值
        self.action_steps_spin.setMaximum(chunk)
        self.action_steps_spin.setValue(
            max(1, min(chunk, int(meta.get("n_action_steps", chunk))))
        )
        self.rtc_horizon_spin.setMaximum(chunk)
        self.rtc_horizon_spin.setValue(max(1, min(chunk, 16)))
        self.rtc_queue_spin.setMaximum(chunk)
        self.rtc_queue_spin.setValue(max(1, min(chunk, 16)))

        task = self.current_task()
        self.info_label.setText(
            f"模型：{label}   |   VLM：{vlm_name}\n"
            f"动作块：{chunk} 步   |   单位：{DISPLAY_UNITS}\n"
            f"任务：{task}"
        )
        self.info_label.setToolTip(
            f"模型完整路径：{path}\n"
            f"{vlm_tip}\n"
            f"任务指令：{task}"
        )
        if log:
            self.append_log(f"已选择模型：{label}\n路径：{path}")

    def _toggle_param_help(self, checked: bool) -> None:
        self.help_browser.setVisible(checked)
        self.help_button.setText("收起参数说明" if checked else "参数说明（中文）")

    def reset_params(self) -> None:
        meta = model_meta(self.selected_model_path())
        chunk = int(meta.get("chunk_size", 50))
        self.infer_steps_spin.setValue(32)
        self.action_steps_spin.setValue(
            min(chunk, int(meta.get("n_action_steps", chunk)))
        )
        self.rtc_horizon_spin.setValue(min(chunk, 16))
        self.rtc_queue_spin.setValue(min(chunk, 16))
        self.smooth_alpha_spin.setValue(1.0)
        self.guidance_spin.setValue(2.0)
        self.dtype_combo.setCurrentText("bfloat16")
        self.open_threshold_spin.setValue(0.1)
        self.close_threshold_spin.setValue(0.5)
        self.open_pos_spin.setValue(0.037)
        self.close_pos_spin.setValue(0.015)
        self.hold_spin.setValue(400)
        self.confirm_spin.setValue(800)
        self.window_spin.setValue(300)
        self.append_log("关键参数已恢复默认值。")

    def _param_help_html(self) -> str:
        return """
        <h3>参数中文说明</h3>
        <p>控制频率固定为 <b>30 Hz</b>（与采集数据集一致），动作块固定为
        <b>50 步 = 1.67 秒</b>，这些不要改。</p>

        <p><b>夹爪推理方式（阈值 / 目标位置自动选择）</b><br>
        当前推理使用关节位置控制，不再用 PWM：<br>
        action <b>&lt;= 0.1</b> → 夹爪张开到 left_finger = <b>0.037 m</b>；<br>
        action <b>&gt;= 闭合阈值</b>（0/1 模型自动取约 0.5）→ 夹紧到
        left_finger = <b>0.015 m</b>；<br>
        两者之间 → 保持当前夹爪状态，不发送新命令。<br>
        默认加 <b>400 ms hold + 800 ms open-confirm</b> 去抖，并对原始
        action 做 <b>300 ms 滑动平均</b>，防止策略在 0/1 之间抖动时夹爪反复开合。驱动内部按两指间距接收命令，所以实际
        发送值分别为 <b>0.0740 / 0.0320 m</b>。目标限制在 0.01–0.04 m。<br>
        目标位置/归一化夹爪模型（action[6] 为 0.016–0.037 m 或 0–1）会自动切换到连续位置控制：
动作直接作为 left_finger 目标，桥做限幅、限速和接触锁存。<br>
速度夹爪模型（action[6] 为 -1~+1）仍会被脚本拒绝。</p>
        <p>详细日志会记录每次实际发送的开/合命令，以及被保持/闭锁窗口拦下的
        第一次请求：<br>
        <code>~/.local/state/evo1/gripper_close_actions.log</code></p>

        <p><b>0. 模型权重</b><br>
        下拉框会<b>自动扫描</b> <code>Wn250s-EVO1/models</code> 下的两类目录：<br>
        • <code>&lt;名称&gt;/pretrained_model/config.json</code>（Evo-1）→ 用
        <code>run_inference_grapes.sh</code><br>
        • <code>&lt;名称&gt;/model/config.json</code>（EO-1 部署包）→ 用
        <code>run_inference_eo1.sh</code><br>
        • <code>&lt;名称&gt;/config.json</code>（直接平铺的微调权重）→ 用
        <code>run_inference_grapes.sh</code><br>
        新微调的权重下载解压到该目录后，点「刷新」即可在下拉框看到并直接切换。
        类型（evo1/eo1）由 checkpoint 里的 <code>type</code> 字段自动判断。</p>

        <p><b>0.2 任务指令</b><br>
        可编辑下拉框，默认内置两条：<br>
        • <code>Pick up the grapes and place them on the cutting board.</code><br>
        • <code>Pick up the banana and place it on the cutting board.</code><br>
        必须与训练数据里的任务文本<b>完全一致</b>。自定义文本会保存到
        <code>~/.local/state/evo1/tasks.json</code>，下次启动仍在列表里。</p>

        <p><b>0.1 EO-1 与 Evo-1 的差异（选中 EO-1 时生效）</b><br>
        • 模型 3.8B（Qwen2.5-VL 合并权重，7.1 GiB），显存几乎占满 8 GB；<br>
        • <b>不支持 RTC</b>，只能用 sync 推理：每 16 步重算一次，单次约 0.32 s，<br>
        &nbsp;&nbsp;因此实际控制节拍约 18–20 Hz，不是严格 30 Hz；<br>
        • 精度强制 <code>bfloat16</code>（fp32 放不进 8 GB）；<br>
        • 夹爪阈值按 EO-1 输出标定：<code>action≤0.2</code> 张开、<code>action≥0.6</code> 夹紧；<br>
        • 启动前会检查可用内存（≥18 GiB）和显存（≥7000 MiB），并用 cgroup 限制内存，<br>
        &nbsp;&nbsp;避免再次把系统拖进 OOM。</p>

        <p><b>1. 推理步数（num_inference_timesteps，默认 32）</b><br>
        模型生成一个动作块时内部做多少次去噪。32 是训练值。调低（16/24）会更快，
        但动作质量可能下降；调高（48/64）更慢，通常不会更准。建议 24–32。</p>

        <p><b>2. RTC 视野（execution_horizon，默认 16 步）</b><br>
        新旧动作块重叠/对齐的步数。默认 16 步（30 Hz 下约 0.53 s），
        足够覆盖约 5–8 步的推理延迟；调小更跟手，但重叠不足时容易抖。</p>

        <p><b>3. RTC 队列阈值（queue_threshold，默认 16 步）</b><br>
        动作队列剩多少步时开始下一次推理。默认 16 步（约 0.53 s），
        给推理延迟留出余量；不要低于实际延迟，否则队列会被抽空。</p>

        <p><b>4. RTC 引导权重（max_guidance_weight，默认 2.0）</b><br>
        新动作块向上一块动作靠拢的强度。默认 2.0，优先跟随新预测；
        45.0 这种大值会强保持上一块动作，容易出现“机械臂悬停不前进”。</p>

        <p><b>5. 精度（dtype，默认 bfloat16）</b><br>
        默认 bfloat16，与训练一致，显存约 3.4 GiB、推理延迟更低；
        float32 数值更精确，但显存翻倍、延迟更高，RTC 更容易跟不上。</p>

        <p><b>6. 执行步数（n_action_steps，默认 16）</b><br>
        会写入策略配置并通过 <code>N_ACTION_STEPS</code> 传给推理脚本。
        在 sync/非 RTC 推理中，它决定每次输出后执行多少步；
        RTC 下实际消费完整动作块，换块时机由 RTC 视野和队列阈值决定。</p>

        <p><b>7. 命令平滑系数（SMOOTH_ALPHA，默认 1.0）</b><br>
        关节桥对 6 个臂关节目标做一阶 EMA 低通滤波。默认 1.0 = 关闭，
        直接跟随模型目标；动作抖时可降到 0.3–0.5，但会增加延迟。</p>

        <p><b>8. 动作块长度 / 夹爪控制（随模型自动变化）</b><br>
        “动作块长度”读取自所选模型的 <code>config.json</code>，不可改；<br>
        执行步数、RTC 视野、RTC 队列阈值都会被自动限制在动作块长度以内。<br>
        <b>夹爪支持两种控制方式，按模型自动识别</b>：<br>
        0/1 阈值模型：action ≤ 张开阈值为张开，≥ 闭合阈值为夹紧，中间保持；<br>
        目标位置模型（action[6] 约 0.016–0.037 m 或归一化 0–1）：动作映射到
        left_finger 目标，桥做 0.015–0.037 m 限幅、0.05 m/s 限速和接触锁存。<br>
        速度夹爪模型（action[6] 为 -1~+1）仍会被拒绝；请先用
        <code>relabel_gripper_binary.py</code> 重标并重新训练。<br>
        设备 cuda；控制频率 30 Hz；state/action 7/7（6 关节 + 夹爪）。</p>

        <p><b>当前默认组合</b><br>
        推理 32、执行 7、视野 1、引导 45、队列 50、平滑 0.05、float32。<br>
        这套参数偏平滑/强保持；如果动作太滞后，优先降低 guidance 或队列阈值，
        或提高 SMOOTH_ALPHA。</p>
        """

    def _build_status_group(self) -> QGroupBox:
        box = QGroupBox("系统状态")
        layout = QGridLayout(box)
        layout.setVerticalSpacing(7)
        self.lights: dict[str, tuple[QLabel, QLabel]] = {}
        rows = [
            ("sdk", "驱动 xs_sdk"),
            ("joy", "手柄栈（应关闭）"),
            ("bridge", "关节桥"),
            ("bridge_data", "机械臂数据"),
            ("cam_global", "全局相机"),
            ("cam_gripper", "夹爪相机"),
            ("cam_side", "侧视相机"),
            ("proc", "推理进程"),
            ("gpu", "GPU"),
        ]
        for idx, (key, name) in enumerate(rows):
            block, row = divmod(idx, 4)
            col = block * 3
            dot = QLabel("●")
            dot.setFixedWidth(20)
            dot.setAlignment(Qt.AlignCenter)
            value = QLabel("—")
            value.setWordWrap(True)
            layout.addWidget(dot, row, col)
            layout.addWidget(QLabel(name), row, col + 1)
            layout.addWidget(value, row, col + 2)
            self.lights[key] = (dot, value)
        layout.setColumnStretch(2, 1)
        layout.setColumnStretch(5, 1)
        return box

    def _build_arm_group(self) -> QGroupBox:
        box = QGroupBox("机械臂状态")
        layout = QGridLayout(box)
        layout.addWidget(QLabel("关节"), 0, 0)
        layout.addWidget(QLabel("当前"), 0, 1)
        layout.addWidget(QLabel("关节"), 0, 2)
        layout.addWidget(QLabel("当前"), 0, 3)
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.TypeWriter)
        self.state_labels: list[QLabel] = []
        for i, name in enumerate(JOINT_NAMES):
            block, row = divmod(i, 4)
            col = block * 2
            layout.addWidget(QLabel(name), row + 1, col)
            value = QLabel("—")
            value.setFont(mono)
            layout.addWidget(value, row + 1, col + 1)
            self.state_labels.append(value)
        self.age_label = QLabel("state_age: —")
        self.age_label.setObjectName("Note")
        layout.addWidget(self.age_label, 5, 0, 1, 4)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)
        return box

    def _build_action_group(self) -> QGroupBox:
        box = QGroupBox("模型输出动作（7 维，实时）")
        layout = QGridLayout(box)
        layout.addWidget(QLabel("关节"), 0, 0)
        layout.addWidget(QLabel("模型 action"), 0, 1)
        layout.addWidget(QLabel("关节"), 0, 2)
        layout.addWidget(QLabel("模型 action"), 0, 3)
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.TypeWriter)
        self.action_labels: list[QLabel] = []
        for i, name in enumerate(JOINT_NAMES):
            block, row = divmod(i, 4)
            col = block * 2
            layout.addWidget(QLabel(name), row + 1, col)
            value = QLabel("—")
            value.setFont(mono)
            layout.addWidget(value, row + 1, col + 1)
            self.action_labels.append(value)
        self.gripper_action_state = QLabel("夹爪判定：—")
        self.gripper_action_state.setObjectName("Note")
        layout.addWidget(self.gripper_action_state, 5, 0, 1, 2)
        self.model_action_age_label = QLabel("model_action_age：—")
        self.model_action_age_label.setObjectName("Note")
        layout.addWidget(self.model_action_age_label, 5, 2, 1, 2)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)
        return box

    def _build_gripper_group(self) -> QGroupBox:
        box = QGroupBox("夹爪阈值 / 行程（threshold / target 自动）")
        grid = QGridLayout(box)

        self.open_threshold_spin = QDoubleSpinBox()
        self.open_threshold_spin.setRange(0.0, 1.0)
        self.open_threshold_spin.setSingleStep(0.01)
        self.open_threshold_spin.setDecimals(3)
        self.open_threshold_spin.setValue(0.1)
        self.open_threshold_spin.setToolTip("action <= 该值判定为张开")

        self.close_threshold_spin = QDoubleSpinBox()
        self.close_threshold_spin.setRange(0.0, 1.0)
        self.close_threshold_spin.setSingleStep(0.01)
        self.close_threshold_spin.setDecimals(3)
        self.close_threshold_spin.setValue(0.5)
        self.close_threshold_spin.setToolTip("action >= 该值判定为闭合；0/1 模型建议 0.5")

        self.open_pos_spin = QDoubleSpinBox()
        self.open_pos_spin.setRange(0.010, 0.040)
        self.open_pos_spin.setSingleStep(0.001)
        self.open_pos_spin.setDecimals(4)
        self.open_pos_spin.setValue(0.037)
        self.open_pos_spin.setSuffix(" m")
        self.open_pos_spin.setToolTip("张开时 left_finger 目标；驱动按 2× 该值发送总指距")

        self.close_pos_spin = QDoubleSpinBox()
        self.close_pos_spin.setRange(0.010, 0.040)
        self.close_pos_spin.setSingleStep(0.001)
        self.close_pos_spin.setDecimals(4)
        self.close_pos_spin.setValue(0.015)
        self.close_pos_spin.setSuffix(" m")
        self.close_pos_spin.setToolTip("闭合时 left_finger 目标；驱动按 2× 该值发送总指距")

        self.hold_spin = QSpinBox()
        self.hold_spin.setRange(0, 5000)
        self.hold_spin.setValue(400)
        self.hold_spin.setSuffix(" ms")
        self.hold_spin.setToolTip("两次换向之间的最小保持时间，防止 30 Hz 抖动")

        self.confirm_spin = QSpinBox()
        self.confirm_spin.setRange(0, 5000)
        self.confirm_spin.setValue(800)
        self.confirm_spin.setSuffix(" ms")
        self.confirm_spin.setToolTip("闭合后，张开信号需连续保持该时长才允许张开")

        self.window_spin = QSpinBox()
        self.window_spin.setRange(0, 2000)
        self.window_spin.setValue(300)
        self.window_spin.setSuffix(" ms")
        self.window_spin.setToolTip(
            "对模型原始夹爪 action 做滑动平均的窗口；0 关闭。\n"
            "用于抑制 0/1 抖动，默认 300 ms。"
        )

        rows = [
            ("张开阈值", self.open_threshold_spin, "闭合阈值", self.close_threshold_spin),
            ("张开位置", self.open_pos_spin, "闭合位置", self.close_pos_spin),
            ("保持时间", self.hold_spin, "开确认时间", self.confirm_spin),
        ]
        for r, (l1, w1, l2, w2) in enumerate(rows):
            grid.addWidget(QLabel(l1), r, 0)
            grid.addWidget(w1, r, 1)
            grid.addWidget(QLabel(l2), r, 2)
            grid.addWidget(w2, r, 3)
        note = QLabel(
            "位置为 left_finger；驱动按两指总间距发送（默认张开 0.074 m / 闭合 0.032 m）。"
            "修改后从下一次推理开始生效。驱动停止时可用下方按钮 reboot 选中 ID 清除 0x20。"
        )
        window_row = len(rows)
        grid.addWidget(QLabel("动作平滑"), window_row, 0)
        grid.addWidget(self.window_spin, window_row, 1)
        grid.addWidget(QLabel("滑动平均窗口"), window_row, 2, 1, 2)

        note.setObjectName("Note")
        note.setWordWrap(True)
        grid.addWidget(note, window_row + 1, 0, 1, 4)

        self.reboot_id_spin = QSpinBox()
        self.reboot_id_spin.setRange(1, 9)
        self.reboot_id_spin.setValue(9)
        self.reboot_id_spin.setToolTip("要 reboot 的舵机 ID；夹爪是 ID9，shoulder_shadow 是 ID3")
        self.btn_clear_0x20 = QPushButton("清除 0x20 / 硬件错误（reboot 选中 ID）")
        self.btn_clear_0x20.setObjectName("BtnSmall")
        self.btn_clear_0x20.setToolTip(
            "仅在驱动、关节桥、手柄栈都停止时使用。\n"
            "会直接占用 /dev/ttyDXL 读取错误码并 reboot 指定 ID；\n"
            "成功后硬件错误应变为 0x00。"
        )
        self.btn_clear_0x20.clicked.connect(self.clear_overload)
        clear_row = len(rows) + 2
        grid.addWidget(QLabel("舵机 ID"), clear_row, 0)
        grid.addWidget(self.reboot_id_spin, clear_row, 1)
        grid.addWidget(self.btn_clear_0x20, clear_row, 2, 1, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        return box

    def clear_overload(self) -> None:
        """Reboot one Dynamixel to clear a latched 0x20 / hardware error."""
        if self.running:
            QMessageBox.warning(self, "推理运行中", "请先停止推理，再清除舵机错误。")
            return
        blockers = (
            (r"[x]s_sdk", "xs_sdk 驱动"),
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
                    "reboot 舵机需要独占 /dev/ttyDXL，请先停止它再操作。",
                )
                return
        if not os.path.exists("/dev/ttyDXL"):
            QMessageBox.critical(self, "错误", "找不到 /dev/ttyDXL，请检查 U2U2/udev。")
            return
        # A process not in the known list can still hold the port.
        try:
            busy = subprocess.run(
                ["fuser", "/dev/ttyDXL"], capture_output=True, text=True, timeout=2
            )
            if busy.returncode == 0 and busy.stdout.strip():
                QMessageBox.warning(
                    self,
                    "串口忙",
                    f"/dev/ttyDXL 仍被进程占用：{busy.stdout.strip()}\n"
                    "请先停止占用进程。",
                )
                return
        except Exception:
            pass

        dxl_id = int(self.reboot_id_spin.value())
        reply = QMessageBox.question(
            self,
            "清除舵机硬件错误",
            f"将对 ID{dxl_id} 发送 Dynamixel reboot。\n\n"
            "驱动/桥必须已停止；该电机会短暂断电复位。\n"
            "是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        script = (
            "import sys, time\n"
            "sys.path.insert(0, '/opt/ros/humble/local/lib/python3.10/dist-packages')\n"
            "from dynamixel_sdk import PortHandler, PacketHandler\n"
            "dxl_id = int(sys.argv[1])\n"
            "p = PortHandler('/dev/ttyDXL')\n"
            "if not p.openPort():\n"
            "    print('cannot open /dev/ttyDXL'); raise SystemExit(2)\n"
            "p.setBaudRate(1000000)\n"
            "k = PacketHandler(2.0)\n"
            "comm, err = k.reboot(p, dxl_id)\n"
            "print(f'reboot ID{dxl_id}: comm={comm} err={err}')\n"
            "time.sleep(1.5)\n"
            "data, c2, e2 = k.read1ByteTxRx(p, dxl_id, 70)\n"
            "temp, c3, e3 = k.read1ByteTxRx(p, dxl_id, 146)\n"
            "p.closePort()\n"
            "if data is None:\n"
            "    print(f'read failed: comm={c2} err={e2}'); raise SystemExit(3)\n"
            "print(f'hw_error=0x{data:02X} comm={c2} err={e2} temp={temp}C')\n"
            "raise SystemExit(0 if data == 0 else 1)\n"
        )
        env = os.environ.copy()
        try:
            proc = subprocess.run(
                ["/usr/bin/python3", "-c", script, str(dxl_id)],
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"清除 ID{dxl_id} 硬件错误失败：{exc}")
            QMessageBox.critical(self, "执行失败", str(exc))
            return

        output = (proc.stdout + proc.stderr).strip()
        self.append_log(f"清除 0x20（ID{dxl_id}）：\n{output}")
        if proc.returncode == 0 and "hw_error=0x00" in output:
            QMessageBox.information(
                self,
                "已清除",
                f"ID{dxl_id} 硬件错误已清零。\n\n{output}",
            )
        else:
            QMessageBox.warning(
                self,
                "未清除",
                f"ID{dxl_id} 仍有硬件错误或读取失败。\n\n{output}",
            )

    def _build_control_group(self) -> QGroupBox:
        box = QGroupBox("推理控制")
        layout = QVBoxLayout(box)

        self.safety_check = QCheckBox(
            "安全确认：机械臂在训练起始姿态，周围 1 m 清空，手边有电源开关"
        )
        self.safety_check.setToolTip(
            "实动（非 Dry-run）前必须勾选。Dry-run 不会给机械臂发运动指令。"
        )
        self.safety_check.toggled.connect(self.update_buttons)
        layout.addWidget(self.safety_check)

        self.save_video_check = QCheckBox(
            "保存本次抓取视频（双相机 → Wn250s-EVO1/outputs/video_tui/）"
        )
        self.save_video_check.setToolTip(
            "勾选后，本次推理会创建一个时间戳子文件夹，内含："
            "global.mp4、wrist.mp4、meta.json。\n"
            "meta.json 会记录模型、推理、RTC、夹爪阈值和目标位置等参数。\n"
            f"保存根目录：{VIDEO_DIR}\n"
            "视频使用 30 fps、640×480；推理结束或停止时自动关闭文件。"
        )
        self.save_video_check.setChecked(False)
        layout.addWidget(self.save_video_check)

        grid = QGridLayout()
        self.btn_dry = QPushButton("Dry-run 5 秒（不动）")
        self.btn_10 = QPushButton("实动 10 秒")
        self.btn_30 = QPushButton("实动 30 秒")
        self.btn_60 = QPushButton("实动 60 秒")
        self.btn_stop = QPushButton("停止推理（回位后清理）")
        self.btn_dry.setToolTip(
            "不发送策略动作，也不会回 Home；只启动驱动、读相机、跑推理队列。"
        )
        for btn in (self.btn_10, self.btn_30, self.btn_60):
            btn.setToolTip("策略输出会直接驱动机械臂；请先确认安全确认已勾选。")
        self.btn_stop.setToolTip(
            "发送 Ctrl+C，先回初始位，再停止驱动和关节桥；不会主动关闭电机扭矩。"
        )

        self.btn_dry.setObjectName("BtnDry")
        self.btn_10.setObjectName("BtnMove")
        self.btn_30.setObjectName("BtnMove")
        self.btn_60.setObjectName("BtnMove")
        self.btn_stop.setObjectName("BtnStop")

        self.duration_spin = QSpinBox()
        self.duration_spin.setRange(1, 600)
        self.duration_spin.setValue(10)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.setToolTip(
            "自定义运行时长，不含回位时间。范围 1–600 秒。\n"
            "第一次建议先 Dry-run 5–10 秒，再实动 10 秒。"
        )
        self.btn_custom_dry = QPushButton("Dry-run 自定义时长")
        self.btn_custom = QPushButton("实动 自定义时长")
        self.btn_custom_dry.setObjectName("BtnDry")
        self.btn_custom.setObjectName("BtnMove")
        self.btn_custom_dry.setToolTip(
            "用上面的自定义时长做 Dry-run；不发送策略动作，也不会回 Home。"
        )
        self.btn_custom.setToolTip("用上面的自定义时长实动；必须先勾选安全确认。")

        grid.addWidget(self.btn_dry, 0, 0)
        grid.addWidget(self.btn_10, 0, 1)
        grid.addWidget(self.btn_30, 0, 2)
        grid.addWidget(self.btn_60, 1, 0)
        grid.addWidget(self.btn_custom_dry, 1, 1)
        grid.addWidget(self.btn_custom, 1, 2)
        grid.addWidget(self.btn_stop, 2, 0, 1, 3)
        grid.addWidget(QLabel("自定义时长"), 3, 0)
        grid.addWidget(self.duration_spin, 3, 1, 1, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        layout.addLayout(grid)

        self.phase_label = QLabel("空闲")
        self.phase_label.setObjectName("Phase")
        self.phase_label.setWordWrap(True)
        layout.addWidget(self.phase_label)

        self.phase_bar = QProgressBar()
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setValue(0)
        self.phase_bar.setTextVisible(False)
        layout.addWidget(self.phase_bar)

        note = QLabel(
            "推理时不要运行 start_arm_joy.sh；停止或正常结束都会先回位，再停止驱动；"
            "不会主动关闭电机扭矩（需要卸力请用状态面板的急停或断电）。"
        )
        note.setObjectName("Note")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.btn_dry.clicked.connect(lambda: self.start_run(True, 5))
        self.btn_10.clicked.connect(lambda: self.start_run(False, 10))
        self.btn_30.clicked.connect(lambda: self.start_run(False, 30))
        self.btn_60.clicked.connect(lambda: self.start_run(False, 60))
        self.btn_custom_dry.clicked.connect(
            lambda: self.start_run(True, int(self.duration_spin.value()))
        )
        self.btn_custom.clicked.connect(
            lambda: self.start_run(False, int(self.duration_spin.value()))
        )
        self.btn_stop.clicked.connect(self.stop_run)
        return box

    def _build_log_group(self) -> QGroupBox:
        box = QGroupBox("运行日志")
        box.setMinimumWidth(360)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(9, 18, 9, 9)
        layout.setSpacing(5)

        self.log_path_label = QLabel("日志文件：infer_panel.log")
        self.log_path_label.setObjectName("Note")
        self.log_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.log_path_label.setToolTip(str(LOG_FILE))
        layout.addWidget(self.log_path_label)

        bar = QHBoxLayout()
        self.autoscroll_check = QCheckBox("自动滚动")
        self.autoscroll_check.setChecked(True)
        self.autoscroll_check.setToolTip("取消后可以向上翻看历史日志，不会被新日志拉回底部。")
        bar.addWidget(self.autoscroll_check)

        self.btn_clear_log = QPushButton("清空显示")
        self.btn_clear_log.setObjectName("BtnSmall")
        self.btn_clear_log.setToolTip("只清空面板显示，不删除日志文件。")
        self.btn_clear_log.clicked.connect(lambda: self.log.clear())
        bar.addWidget(self.btn_clear_log)

        self.btn_open_log = QPushButton("打开日志")
        self.btn_open_log.setObjectName("BtnSmall")
        self.btn_open_log.setToolTip(f"用系统编辑器打开 {LOG_FILE}")
        self.btn_open_log.clicked.connect(self.open_log_file)
        bar.addWidget(self.btn_open_log)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.log = QPlainTextEdit()
        self.log.setObjectName("Log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setMinimumHeight(180)
        self.log.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Monospace")
        font.setStyleHint(QFont.TypeWriter)
        font.setPointSize(9)
        self.log.setFont(font)
        layout.addWidget(self.log, 1)
        return box

    def _open_log_file(self) -> None:
        try:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = LOG_FILE.open("a", encoding="utf-8", buffering=1)
            self._log_fp.write(
                f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 面板启动 =====\n"
            )
        except OSError:
            self._log_fp = None

    def append_log(self, text: str) -> None:
        self.log.appendPlainText(text)
        if self.autoscroll_check.isChecked():
            self.log.moveCursor(QTextCursor.End)
        if self._log_fp is not None:
            try:
                self._log_fp.write(text + "\n")
                self._log_fp.flush()
            except OSError:
                self._log_fp = None

    def open_log_file(self) -> None:
        try:
            subprocess.Popen(
                ["xdg-open", str(LOG_FILE)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:  # noqa: BLE001
            QMessageBox.information(self, "日志文件", f"日志文件：\n{LOG_FILE}")

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background: #f4f5f7; }
            QLabel#Title { font-size: 22px; font-weight: 700; color: #1f2937; }
            QLabel#Info { color: #374151; font-size: 12px; background: #ffffff;
                          border: 1px solid #e5e7eb; border-radius: 6px; padding: 8px; }
            QLabel#Note { color: #6b7280; font-size: 12px; }
            QLabel#ParamKey { color: #6b7280; font-size: 12px; }
            QLabel#ParamValue { color: #111827; font-size: 12px; font-weight: 600; }
            QLabel#Phase { font-size: 16px; font-weight: 600; color: #111827; }
            QGroupBox {
                font-weight: 600; border: 1px solid #d1d5db; border-radius: 8px;
                margin-top: 8px; padding-top: 10px; background: #ffffff;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }
            QPushButton {
                min-height: 34px; border-radius: 6px; border: 1px solid #cbd5e1;
                background: #ffffff; padding: 4px 10px; font-size: 13px;
            }
            QPushButton:hover { background: #f1f5f9; }
            QPushButton:disabled { color: #9ca3af; background: #f3f4f6; }
            QPushButton#BtnDry { background: #2563eb; color: white; border: none; font-weight: 600; }
            QPushButton#BtnDry:hover { background: #1d4ed8; }
            QPushButton#BtnMove { background: #d97706; color: white; border: none; font-weight: 600; }
            QPushButton#BtnMove:hover { background: #b45309; }
            QPushButton#BtnStop { background: #dc2626; color: white; border: none; font-weight: 600; }
            QPushButton#BtnStop:hover { background: #b91c1c; }
            QPushButton#BtnSmall {
                min-height: 28px; max-height: 30px; padding: 2px 8px;
                font-size: 12px; font-weight: 500;
            }
            QSpinBox, QDoubleSpinBox, QComboBox {
                min-height: 28px; padding: 2px 6px; font-size: 13px;
            }
            QPlainTextEdit#Log {
                background: #0f172a; color: #e5e7eb;
                border: 1px solid #334155; border-radius: 6px; padding: 6px;
                selection-background-color: #2563eb;
            }
            QTextBrowser#ParamHelp {
                background: #f8fafc; border: 1px solid #cbd5e1;
                border-radius: 6px; padding: 6px; font-size: 12px;
            }
            QSplitter::handle { background: #cbd5e1; height: 5px; }
            QProgressBar { min-height: 14px; border: 1px solid #d1d5db; border-radius: 6px; background: #e5e7eb; }
            QProgressBar::chunk { background: #2563eb; border-radius: 6px; }
            """
        )

    # ----------------------------------------------------------- 全屏
    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            if self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
        else:
            self._was_maximized = self.isMaximized()
            self.showFullScreen()
        self._update_fullscreen_button()

    def _update_fullscreen_button(self) -> None:
        if not hasattr(self, "btn_fullscreen"):
            return
        self.btn_fullscreen.setText(
            "退出全屏 (F11)" if self.isFullScreen() else "全屏 (F11)"
        )

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange:
            self._update_fullscreen_button()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape and self.isFullScreen():
            self.toggle_fullscreen()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------- 状态
    def set_light(self, key: str, ok: bool, text: str, warn: bool = False) -> None:
        dot, value = self.lights[key]
        color = "#f59e0b" if warn else ("#16a34a" if ok else "#9ca3af")
        dot.setStyleSheet(f"color: {color}; font-size: 18px;")
        value.setText(text)

    def update_status(self) -> None:
        if not self.isVisible():
            return
        sdk = pgrep(r"[x]s_sdk")
        joy = pgrep(r"[x]sarm_joy|[x]sarm_robot.py")
        bridge = pgrep(r"[w]idowx_joint_bridge.py")
        fresh = self.last_state_age < 0.5

        self.set_light("sdk", sdk, "运行中" if sdk else "未运行")
        self.set_light(
            "joy",
            not joy,
            "已关闭" if not joy else "正在运行：请先停止 start_arm_joy.sh",
            warn=joy,
        )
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
        self.set_light(
            "proc",
            self.running,
            "运行中" if self.running else "空闲",
            warn=self.running,
        )
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            self.set_light("gpu", True, out)
        except Exception:
            self.set_light("gpu", False, "nvidia-smi 不可用")
        self.update_buttons()

    def update_buttons(self) -> None:
        joy = pgrep(r"[x]sarm_joy|[x]sarm_robot.py")
        idle = not self.running and not joy
        self.btn_dry.setEnabled(idle)
        self.btn_custom_dry.setEnabled(idle)
        for btn in (self.btn_10, self.btn_30, self.btn_60, self.btn_custom):
            btn.setEnabled(idle and self.safety_check.isChecked())
        self.btn_stop.setEnabled(self.running and not self.stopping)
        self.safety_check.setEnabled(not self.running)
        self.save_video_check.setEnabled(not self.running)
        self.duration_spin.setEnabled(not self.running)
        for widget in (
            self.model_combo,
            self.task_combo,
            self.btn_refresh_models,
            self.infer_steps_spin,
            self.action_steps_spin,
            self.rtc_horizon_spin,
            self.rtc_queue_spin,
            self.smooth_alpha_spin,
            self.guidance_spin,
            self.dtype_combo,
            self.open_threshold_spin,
            self.close_threshold_spin,
            self.open_pos_spin,
            self.close_pos_spin,
            self.hold_spin,
            self.confirm_spin,
            self.window_spin,
            self.reboot_id_spin,
            self.btn_clear_0x20,
        ):
            widget.setEnabled(not self.running)
        self.btn_reset_params.setEnabled(not self.running)

    def on_bridge_state(self, msg: dict) -> None:
        self.last_state_age = float(msg.get("state_age", 1e9))
        state = msg.get("state") or []
        if len(state) == 7:
            for i in range(7):
                self.state_labels[i].setText(fmt_state(i, float(state[i])))
        self.age_label.setText(f"state_age: {self.last_state_age:.2f}s")

        model = msg.get("model_action") or []
        action_age = float(msg.get("model_action_age", 1e9))
        if len(model) == 7 and action_age <= 0.5:
            for i in range(7):
                value = float(model[i])
                self.action_labels[i].setText(fmt_action(i, value))
                self.action_labels[i].setToolTip(f"raw action[{i}] = {value:+.6f}")
            grip = float(model[6])
            open_thr = float(self.open_threshold_spin.value())
            close_thr = float(self.close_threshold_spin.value())
            if close_thr <= open_thr:
                close_thr = open_thr + 0.001
            if grip <= open_thr:
                self.gripper_action_state.setText(
                    f"夹爪判定：张开（raw action={grip:+.3f}）"
                )
                self.gripper_action_state.setStyleSheet("color:#4fc3f7;")
            elif grip >= close_thr:
                self.gripper_action_state.setText(
                    f"夹爪判定：闭合（raw action={grip:+.3f}）"
                )
                self.gripper_action_state.setStyleSheet("color:#ff8a65;")
            else:
                self.gripper_action_state.setText(
                    f"夹爪判定：保持（raw action={grip:+.3f}）"
                )
                self.gripper_action_state.setStyleSheet("color:#b0bec5;")
            self.model_action_age_label.setText(
                f"model_action_age：{action_age:.2f}s"
            )
        else:
            for label in self.action_labels:
                label.setText("—")
                label.setToolTip("")
            self.gripper_action_state.setText("夹爪判定：—（无模型动作）")
            self.gripper_action_state.setStyleSheet("")
            self.model_action_age_label.setText("model_action_age：—")

    # ------------------------------------------------------------- 推理
    def start_run(self, passive: bool, duration: int) -> None:
        if self.running:
            return
        profile = self.selected_profile()
        script = self.selected_script()
        if not script.exists():
            QMessageBox.critical(self, "错误", f"找不到推理脚本：\n{script}")
            return
        model_path = self.selected_model_path()
        model_label = self.model_combo.currentText()
        if not (model_path / "config.json").exists():
            QMessageBox.critical(self, "错误", f"找不到模型：\n{model_path}")
            return
        if profile == "eo1":
            if not (model_path / "model.safetensors").exists():
                QMessageBox.critical(
                    self, "错误", f"EO-1 缺少 model.safetensors：\n{model_path}"
                )
                return
        elif not VLM_PATH.exists():
            QMessageBox.critical(self, "错误", f"找不到 VLM 底座：\n{VLM_PATH}")
            return
        if pgrep(r"[x]sarm_joy|[x]sarm_robot.py"):
            QMessageBox.warning(
                self,
                "手柄栈正在运行",
                "推理时只允许 xs_sdk 驱动。\n"
                "请先停止 start_arm_joy.sh，再开始推理。",
            )
            return
        if not os.path.exists(CAM_GLOBAL) or not os.path.exists(CAM_GRIPPER):
            QMessageBox.critical(
                self,
                "相机缺失",
                f"请检查：\n{CAM_GLOBAL}\n{CAM_GRIPPER}",
            )
            return
        if not os.path.exists("/dev/ttyDXL"):
            QMessageBox.critical(self, "错误", "找不到 /dev/ttyDXL，请检查 U2D2。")
            return
        if not passive and not self.safety_check.isChecked():
            QMessageBox.warning(self, "安全确认", "请先勾选安全确认。")
            return

        infer_steps = int(self.infer_steps_spin.value())
        action_steps = int(self.action_steps_spin.value())
        rtc_horizon = int(self.rtc_horizon_spin.value())
        rtc_queue = int(self.rtc_queue_spin.value())
        smooth_alpha = float(self.smooth_alpha_spin.value())
        guidance = float(self.guidance_spin.value())
        open_thr = float(self.open_threshold_spin.value())
        close_thr = float(self.close_threshold_spin.value())
        open_pos = float(self.open_pos_spin.value())
        close_pos = float(self.close_pos_spin.value())
        hold_ms = int(self.hold_spin.value())
        confirm_ms = int(self.confirm_spin.value())
        window_ms = int(self.window_spin.value())
        if not (0.0 <= open_thr < close_thr <= 1.0):
            QMessageBox.warning(
                self,
                "夹爪阈值无效",
                "必须满足：0 <= 张开阈值 < 闭合阈值 <= 1。",
            )
            return
        if not (0.01 <= close_pos < open_pos <= 0.04):
            QMessageBox.warning(
                self,
                "夹爪位置无效",
                "必须满足：0.01 <= 闭合位置 < 张开位置 <= 0.04 m（left_finger）。",
            )
            return
        dtype = self.dtype_combo.currentText()
        if profile == "eo1":
            # 3.8B 权重在 fp32 下无法放进 8 GB，强制 bf16；chunk 只有 16 步
            dtype = "bfloat16"
            action_steps = min(action_steps, 16)
        save_video = self.save_video_check.isChecked()
        if save_video:
            try:
                VIDEO_DIR.mkdir(parents=True, exist_ok=True)
                if not os.access(VIDEO_DIR, os.W_OK):
                    raise OSError("目录不可写")
            except OSError as exc:
                QMessageBox.critical(
                    self,
                    "视频目录不可用",
                    f"无法写入视频目录：\n{VIDEO_DIR}\n\n{exc}",
                )
                return

        env = os.environ.copy()
        env["ROBOT_PASSIVE"] = "true" if passive else "false"
        # Pin the home-pose behavior: a passive/dry-run must never command a
        # joint move. Inheriting HOME_POSE from the desktop shell made the
        # "不动" button move the arm to the hard-coded training pose.
        env["HOME_POSE"] = "false" if passive else "true"
        # Pin the gripper mode so a stale exported value cannot change how the
        # driver is configured between runs.
        env["GRIPPER_MODE"] = "linear_position"
        env["GRIPPER_OPEN_THRESHOLD"] = f"{open_thr:.3f}"
        env["GRIPPER_CLOSE_THRESHOLD"] = f"{close_thr:.3f}"
        env["GRIPPER_OPEN_POS"] = f"{open_pos:.4f}"
        env["GRIPPER_CLOSE_POS"] = f"{close_pos:.4f}"
        env["GRIPPER_HOLD_MS"] = str(hold_ms)
        env["GRIPPER_OPEN_CONFIRM_MS"] = str(confirm_ms)
        env["GRIPPER_ACTION_WINDOW_MS"] = str(window_ms)
        # Make the wrapper scripts use the same code tree as this panel.
        env["TOOLS_DIR"] = str(TOOLS_DIR)
        _default_le = WORKSPACE_ROOT / "lerobot" if (WORKSPACE_ROOT / "lerobot").is_dir() else HOME / "lerobot"
        env["LEROBOT_DIR"] = os.environ.get("LEROBOT_DIR", str(_default_le))
        env["INTERBOTIX_WS"] = os.environ.get(
            "INTERBOTIX_WS", str(HOME / "interbotix_ws")
        )
        env["DURATION"] = str(duration)
        env["POLICY_PATH"] = str(model_path)
        env["N_ACTION_STEPS"] = str(action_steps)
        env["NUM_INFERENCE_TIMESTEPS"] = str(infer_steps)
        env["RTC_EXECUTION_HORIZON"] = str(rtc_horizon)
        env["RTC_QUEUE_THRESHOLD"] = str(rtc_queue)
        env["SMOOTH_ALPHA"] = f"{smooth_alpha:.2f}"
        env["RTC_MAX_GUIDANCE_WEIGHT"] = f"{guidance:.1f}"
        env["POLICY_DTYPE"] = dtype
        task = self.current_task()
        env["TASK"] = task
        # 记住任务列表与当前选择
        tasks = list(dict.fromkeys(
            [self.task_combo.itemText(i) for i in range(self.task_combo.count())]
            + [task]
        ))
        save_tasks(tasks, task)
        env["SAVE_VIDEO"] = "1" if save_video else "0"
        env["VIDEO_DIR"] = str(VIDEO_DIR)
        env["VIDEO_FPS"] = "30"
        # The shell pipeline is not a TTY; make the child flush each line so the
        # log appears while the robot is running, not only when it exits.
        env["PYTHONUNBUFFERED"] = "1"
        env["NO_COLOR"] = "1"

        try:
            self.proc = subprocess.Popen(
                ["bash", str(script)],
                cwd=str(BUNDLE),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "启动失败", str(exc))
            return

        self.running = True
        self.stopping = False
        self.stop_stage = 0
        self.phase_name = (
            f"Dry-run {duration}s（机械臂不动）"
            if passive
            else f"实动 {duration}s"
        )
        self.phase_start = time.monotonic()
        self.phase_duration = float(duration)
        self.set_phase(self.phase_name)
        if profile == "eo1":
            runtime_lines = (
                f"推理方式：sync（EO-1 不支持 RTC）\n"
                f"动作块：chunk={action_steps}，num_denoise_steps=10\n"
                f"夹爪：action<=0.2 张开 / action>=0.6 夹紧\n"
            )
        else:
            runtime_lines = (
                f"推理步数：num_inference_timesteps={infer_steps}\n"
                f"执行步数：n_action_steps={action_steps}"
                f"（RTC 下实际使用完整 50 步块）\n"
                f"RTC：execution_horizon={rtc_horizon}, "
                f"queue_threshold={rtc_queue}, max_guidance_weight={guidance:.1f}\n"
            )
        self.append_log(
            f"\n===== {self.phase_name} =====\n"
            f"模型：{model_label}\n"
            f"路径：{model_path}\n"
            f"脚本：{script.name}\n"
            f"任务：{task}\n"
            f"动作块：{self.chunk_label.text()}  单位：{DISPLAY_UNITS}\n"
            + runtime_lines
            + f"臂关节平滑：SMOOTH_ALPHA={smooth_alpha:.2f}\n"
            f"精度：{dtype}\n"
            f"视频保存：{'开启 → ' + str(VIDEO_DIR) if save_video else '关闭'}\n"
        )
        self.reader = OutputReader(self.proc)
        self.reader.output.connect(self.on_output)
        self.reader.done.connect(self.on_finished)
        self.reader.start()
        self.update_buttons()

    def stop_run(self) -> None:
        if not self.running or self.proc is None:
            return
        self.stopping = True
        self.stop_stage = 0
        self.stop_deadline = time.monotonic() + 15.0
        self.append_log("发送 Ctrl+C：停止推理并回位…")
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
        except OSError:
            pass
        self.update_buttons()

    def on_watchdog(self) -> None:
        if not self.running or not self.stopping or self.proc is None:
            return
        now = time.monotonic()
        if now < self.stop_deadline:
            return
        try:
            pgid = os.getpgid(self.proc.pid)
        except OSError:
            return
        if self.stop_stage == 0:
            self.stop_stage = 1
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass
            self.stop_deadline = now + 5.0
            self.append_log("停止超时，已发送 SIGTERM；再等 5 秒。")
        else:
            self.stop_stage = 2
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
            self.stop_deadline = now + 5.0
            self.append_log("已发送 SIGKILL。")

    def on_output(self, line: str) -> None:
        line = ANSI_RE.sub("", line)
        if not line.strip():
            return
        self.append_log(line)
        if "Returning robot to initial position" in line:
            self.phase_name = "回位中…"
            self.phase_start = time.monotonic()
            self.phase_duration = 5.0
            self.set_phase(self.phase_name)

    def on_finished(self, rc: int) -> None:
        self.running = False
        self.stopping = False
        self.stop_stage = 0
        self.proc = None
        self.reader = None
        self.phase_name = "空闲"
        self.set_phase("空闲")
        self.append_log(f"\n===== 推理进程结束（code={rc}）=====")
        self.update_status()
        self.update_buttons()

    def set_phase(self, name: str) -> None:
        self.phase_name = name
        self.phase_label.setText(name)
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setValue(0)

    def update_phase(self) -> None:
        if not self.running:
            if self.phase_label.text() != "空闲":
                self.phase_label.setText("空闲")
            self.phase_bar.setValue(0)
            return
        if self.phase_duration <= 0:
            return
        elapsed = max(0.0, time.monotonic() - self.phase_start)
        remaining = max(0.0, self.phase_duration - elapsed)
        self.phase_bar.setValue(min(1000, int(elapsed / self.phase_duration * 1000)))
        if remaining > 0:
            self.phase_label.setText(f"{self.phase_name} — 剩余 {remaining:.0f}s")
        else:
            self.phase_label.setText("运行结束，回位/清理中…")

    # ------------------------------------------------------------- 关闭
    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        if self.running:
            self.stop_run()
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and self.running:
                QApplication.processEvents()
                time.sleep(0.1)
            if self.running and self.proc is not None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                except OSError:
                    pass
        self.bridge_reader.stop()
        self.bridge_reader.wait(2000)
        if self._log_fp is not None:
            try:
                self._log_fp.flush()
                self._log_fp.close()
            except OSError:
                pass
            self._log_fp = None

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.running and not self._shutting_down:
            reply = QMessageBox.question(
                self,
                "推理正在运行",
                "确定停止并退出吗？会先回位，再停止驱动；不会主动关闭电机扭矩。",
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
    app.setApplicationName("WidowX 250s 策略推理面板")
    win = MainWindow()
    app.aboutToQuit.connect(win.shutdown)

    def _on_signal(*_args) -> None:
        QTimer.singleShot(0, app.quit)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    win.showMaximized()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
