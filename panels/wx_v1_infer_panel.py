#!/usr/bin/env python3
"""WX_V1: Evo-1 multi-task inference panel (chili + egg).

This file is intentionally independent of ``infer_panel.py``.  It launches the
existing ``run_inference_grapes.sh`` wrapper, pins the flat chili checkpoint,
and keeps the UI to: start, stop, live model output, and a log.

Run:
    /usr/bin/python3 panels/wx_v1_infer_panel.py
"""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from PyQt5.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

HOME = Path.home()
PANELS_DIR = Path(__file__).resolve().parent
TOOLS_DIR = PANELS_DIR.parent
WORKSPACE_ROOT = TOOLS_DIR.parent
BUNDLE = TOOLS_DIR / "deploy" / "widowx250s_inference_bundle"
SCRIPT = BUNDLE / "run_inference_grapes.sh"
MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", str(TOOLS_DIR / "models")))
TRAINED_MODELS_ROOT = Path(os.environ.get("TRAINED_MODELS_ROOT", str(WORKSPACE_ROOT / "Wn250s-EVO1" / "trained_models")))
MODEL_ROOTS = (MODELS_ROOT, TRAINED_MODELS_ROOT, WORKSPACE_ROOT / "Wn250s-EVO1" / "models")
FALLBACK_MODEL_DIR = (
    TRAINED_MODELS_ROOT
    / "evo1_chili_egg_20261114"
    / "stage2"
    / "checkpoints"
    / "030000"
    / "pretrained_model"
)
TASK = "Pick up the chili pepper and place it in the iron bowl."
EGG_TASK = "Pick up the wooden egg and place it in the iron bowl, repeat once."
GRAPES_BOWL_TASK = "Pick up the grapes and place them in the iron bowl."
GRAPES_TASK = "Pick up the grapes and place them on the cutting board."
BANANA_TASK = "Pick up the banana and place it on the cutting board."
TASK_PRESETS = (
    TASK,
    EGG_TASK,
    GRAPES_BOWL_TASK,
    GRAPES_TASK,
    BANANA_TASK,
)
DATASET_TASKS = {
    "wooden_egg_v1": EGG_TASK,
    "evo1_wx250s_chili_bowl_mm_v1": TASK,
    "evo1_wx250s_chili_bowl_mm_v1_clean": TASK,
    "chili_egg_combined_v1": TASK,
    "evo1_wx250s_grapes_bowl_target_v1": GRAPES_BOWL_TASK,
    "evo1_wx250s_grapes_v1": GRAPES_TASK,
    "evo1_wx250s_grapes_v2": GRAPES_TASK,
    "evo1_wx250s_banana_v1": BANANA_TASK,
    "evo1_wx250s_banana_target_v1": BANANA_TASK,
}
DATASET_TASK_LISTS = {
    "chili_egg_combined_v1": [TASK, EGG_TASK],
}
VIDEO_DIR = Path(os.environ.get("VIDEO_DIR", str(TOOLS_DIR / "outputs" / "video_tui")))
SOCKET_PATH = "/tmp/wx250s.sock"

CAM_GLOBAL = "/dev/wx250s_cam_global"
CAM_WRIST = "/dev/wx250s_cam_gripper"
CAM_SIDE = "/dev/wx250s_cam_side"
if not os.path.exists(CAM_WRIST):
    CAM_WRIST = "/dev/v4l/by-id/usb-WCM_USB_WEB_CAM-video-index0"
if not os.path.exists(CAM_GLOBAL):
    for _p in sorted(Path("/dev/v4l/by-path").glob("*:1.3-video-index0")):
        CAM_GLOBAL = str(_p)
        break
if not os.path.exists(CAM_SIDE):
    for _p in sorted(Path("/dev/v4l/by-path").glob("*:1.0-video-index0")):
        if not _p.exists():
            continue
        try:
            _info = subprocess.run(
                ["udevadm", "info", "--query=property", "--name", str(_p)],
                capture_output=True,
                text=True,
                timeout=1,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if "ID_VENDOR_ID=174f" in _info:
            CAM_SIDE = str(_p)
            break


def _read_json_file(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _model_step(model_dir: Path) -> int:
    for part in reversed(model_dir.parts):
        if part.startswith("step") and part[4:].isdigit():
            return int(part[4:])
        if part.isdigit():
            return int(part)
    return -1


def _model_label(model_dir: Path) -> str:
    parts: list[str] = list(model_dir.parts)
    for root in MODEL_ROOTS:
        try:
            parts = list(model_dir.relative_to(root).parts)
            break
        except ValueError:
            continue
    parts = [part for part in parts if part not in {"pretrained_model", "model"}]
    step = next(
        (
            part
            for part in reversed(parts)
            if (part.startswith("step") and part[4:].isdigit()) or part.isdigit()
        ),
        "",
    )
    run_name = next(
        (part for part in reversed(parts) if part.startswith("evo1_")), ""
    )
    stage = next((part for part in reversed(parts) if part in {"stage1", "stage2"}), "")
    if run_name and stage and step:
        return f"{run_name} · {stage} · {step}"
    if run_name and step:
        return f"{run_name} · {step}"
    if stage and step:
        return f"{stage} · {step}"
    if step:
        return step
    return parts[-1] if parts else model_dir.name


def _discover_evo1_models() -> list[Path]:
    """Find Evo1 checkpoints under models/ and trained_models/.

    Supports both complete ``model.safetensors`` checkpoints and PEFT
    ``adapter_model.safetensors`` checkpoints produced by LoRA training.
    """
    candidates: list[Path] = []
    seen: set[Path] = set()
    for root in MODEL_ROOTS:
        if not root.exists():
            continue
        for cfg in root.rglob("config.json"):
            model_dir = cfg.parent
            if model_dir in seen:
                continue
            has_weights = bool(
                any(model_dir.glob("model*.safetensors"))
                or (model_dir / "adapter_model.safetensors").exists()
            )
            if not has_weights:
                continue
            config = _read_json_file(cfg)
            if config.get("type") != "evo1":
                continue
            if "action" not in config.get("output_features", {}):
                continue
            # Stage 1 is only the frozen-VLM action-head warmup; it is not a
            # deployable policy.  Keep the checkpoint list focused on stage 2.
            if (
                root == TRAINED_MODELS_ROOT
                and config.get("training_stage") == "stage1"
            ):
                continue
            seen.add(model_dir)
            candidates.append(model_dir)
    candidates.sort(
        key=lambda p: (p.stat().st_mtime, _model_step(p), str(p)),
        reverse=True,
    )
    return candidates


def _tasks_from_override(model_dir: Path) -> list[str]:
    """Read task.txt (one task per line) next to or above a checkpoint."""
    for directory in (model_dir, *model_dir.parents):
        candidate = directory / "task.txt"
        try:
            text = candidate.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text:
            return [line.strip() for line in text.splitlines() if line.strip()]
        if directory in MODEL_ROOTS:
            break
    return []


def _tasks_from_train_config(model_dir: Path) -> list[str]:
    train_config = _read_json_file(model_dir / "train_config.json")
    dataset = train_config.get("dataset", {}) if isinstance(train_config, dict) else {}
    names = []
    for key in ("repo_id", "root"):
        value = dataset.get(key)
        if isinstance(value, str) and value:
            names.append(Path(value).name)
            names.append(value.rsplit("/", 1)[-1])
    for name in names:
        if name in DATASET_TASK_LISTS:
            return list(DATASET_TASK_LISTS[name])
        if name in DATASET_TASKS:
            return [DATASET_TASKS[name]]
    return []


def _model_tasks(model_dir: Path) -> list[str]:
    tasks = _tasks_from_override(model_dir) or _tasks_from_train_config(model_dir)
    if tasks:
        return tasks
    lowered = str(model_dir).lower()
    if "egg" in lowered:
        return [EGG_TASK]
    if "grape" in lowered:
        return [GRAPES_BOWL_TASK if "bowl" in lowered else GRAPES_TASK]
    if "banana" in lowered:
        return [BANANA_TASK]
    if "chili" in lowered:
        return [TASK]
    return [TASK]


def _model_info(model_dir: Path) -> dict:
    config = _read_json_file(model_dir / "config.json")
    inputs = config.get("input_features", {})
    camera_keys = sorted(
        key.rsplit(".", 1)[-1]
        for key in inputs
        if key.startswith("observation.images.")
    )
    tasks = _model_tasks(model_dir)
    return {
        "dir": model_dir,
        "config": config,
        "camera_keys": camera_keys,
        "needs_side": "side_image" in camera_keys,
        "chunk": int(config.get("chunk_size", 32)),
        "n_action": int(config.get("n_action_steps", 16)),
        "name": (
            model_dir.parent.name
            if model_dir.name in {"pretrained_model", "model"}
            else model_dir.name
        ),
        "label": _model_label(model_dir),
        "tasks": tasks,
        "task": tasks[0],
    }


MODEL_INFOS = [_model_info(path) for path in _discover_evo1_models()]
MODEL_INFO = (
    MODEL_INFOS[0] if MODEL_INFOS else _model_info(FALLBACK_MODEL_DIR)
)
MODEL_DIR = MODEL_INFO["dir"]
MODEL_CONFIG = MODEL_INFO["config"]
MODEL_CAMERA_KEYS = MODEL_INFO["camera_keys"]
MODEL_NEEDS_SIDE = MODEL_INFO["needs_side"]
MODEL_CHUNK = MODEL_INFO["chunk"]
MODEL_N_ACTION = MODEL_INFO["n_action"]
MODEL_NAME = MODEL_INFO["name"]


def _camera_summary(keys: list[str]) -> str:
    labels = {
        "image": "全局",
        "image2": "腕部",
        "wrist_image": "腕部",
        "side_image": "侧视",
    }
    return " + ".join(labels.get(key, key) for key in keys)

JOINT_NAMES = ["腰", "肩", "肘", "前臂旋转", "腕角", "腕旋转", "夹爪"]
SETTINGS_FILE = HOME / ".local" / "state" / "evo1" / "wx_v1_settings.json"
DEFAULTS_FILE = HOME / ".local" / "state" / "evo1" / "wx_v1_defaults.json"
BUILTIN_DEFAULTS = {
    "enable_rtc": True,
    "infer_steps": 32,
    "n_action_steps": 16,
    "rtc_horizon": 16,
    "rtc_queue": 16,
    "guidance": 2.0,
    "smooth_alpha": 1.0,
    "gripper_max_speed": 0.05,
    "gripper_open_pos": 0.037,
    "gripper_close_pos": 0.016,
    "gripper_hysteresis": True,
    "gripper_hysteresis_open_mm": 30.0,
    "gripper_hysteresis_close_mm": 18.0,
    "debug_actions": False,
    "dtype": "bfloat16",
}


def _read_saved(path: Path) -> dict:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def load_default_settings() -> dict:
    """Built-in defaults overridden by the user's saved defaults."""
    data = dict(BUILTIN_DEFAULTS)
    saved = _read_saved(DEFAULTS_FILE)
    for key in data:
        if key in saved:
            data[key] = saved[key]
    return data


DEFAULT_SETTINGS = load_default_settings()


def load_settings() -> dict:
    data = dict(DEFAULT_SETTINGS)
    saved = _read_saved(SETTINGS_FILE)
    for key in data:
        if key in saved:
            data[key] = saved[key]
    return data


def _save_json(path: Path, data: dict) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return True
    except OSError:
        return False


def save_settings(data: dict) -> None:
    _save_json(SETTINGS_FILE, data)


def save_default_settings(data: dict) -> bool:
    """Persist the dialog values as the new RestoreDefaults baseline."""
    if not _save_json(DEFAULTS_FILE, data):
        return False
    DEFAULT_SETTINGS.update(data)
    return True


class SettingsDialog(QDialog):
    """Secondary panel: RTC / gripper parameters."""

    def __init__(self, parent, values: dict) -> None:
        super().__init__(parent)
        self.setWindowTitle("WX_V1 · 高级参数")
        self.setMinimumWidth(460)
        self.values = dict(values)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.infer_steps = QSpinBox()
        self.infer_steps.setRange(8, 64)
        self.infer_steps.setValue(int(values["infer_steps"]))
        form.addRow("去噪步数", self.infer_steps)

        self.n_action_steps = QSpinBox()
        self.n_action_steps.setRange(1, 32)
        self.n_action_steps.setValue(int(values["n_action_steps"]))
        form.addRow("执行步数", self.n_action_steps)

        self.enable_rtc = QCheckBox("启用 RTC（关闭则使用 sync）")
        self.enable_rtc.setChecked(bool(values["enable_rtc"]))
        form.addRow("", self.enable_rtc)

        self.rtc_horizon = QSpinBox()
        self.rtc_horizon.setRange(1, 32)
        self.rtc_horizon.setValue(int(values["rtc_horizon"]))
        form.addRow("RTC 视野", self.rtc_horizon)

        self.rtc_queue = QSpinBox()
        self.rtc_queue.setRange(10, 32)
        self.rtc_queue.setValue(int(values["rtc_queue"]))
        form.addRow("RTC 队列阈值", self.rtc_queue)

        self.guidance = QDoubleSpinBox()
        self.guidance.setRange(0.1, 10.0)
        self.guidance.setSingleStep(0.5)
        self.guidance.setDecimals(1)
        self.guidance.setValue(float(values["guidance"]))
        form.addRow("RTC 引导权重", self.guidance)

        self.smooth_alpha = QDoubleSpinBox()
        self.smooth_alpha.setRange(0.05, 1.0)
        self.smooth_alpha.setSingleStep(0.05)
        self.smooth_alpha.setDecimals(2)
        self.smooth_alpha.setValue(float(values["smooth_alpha"]))
        form.addRow("臂关节平滑", self.smooth_alpha)

        self.gripper_speed = QDoubleSpinBox()
        self.gripper_speed.setRange(0.01, 0.5)
        self.gripper_speed.setSingleStep(0.01)
        self.gripper_speed.setDecimals(2)
        self.gripper_speed.setValue(float(values["gripper_max_speed"]))
        self.gripper_speed.setSuffix(" m/s")
        form.addRow("夹爪最大速度", self.gripper_speed)

        self.open_pos = QDoubleSpinBox()
        self.open_pos.setRange(0.030, 0.040)
        self.open_pos.setSingleStep(0.001)
        self.open_pos.setDecimals(4)
        self.open_pos.setValue(float(values["gripper_open_pos"]))
        self.open_pos.setSuffix(" m")
        form.addRow("张开位置", self.open_pos)

        self.close_pos = QDoubleSpinBox()
        self.close_pos.setRange(0.010, 0.025)
        self.close_pos.setSingleStep(0.001)
        self.close_pos.setDecimals(4)
        self.close_pos.setValue(float(values["gripper_close_pos"]))
        self.close_pos.setSuffix(" m")
        form.addRow("闭合位置", self.close_pos)

        self.hysteresis = QCheckBox("启用夹爪滞回（过滤临界点抖动）")
        self.hysteresis.setChecked(bool(values["gripper_hysteresis"]))
        form.addRow("", self.hysteresis)

        self.hysteresis_open = QDoubleSpinBox()
        self.hysteresis_open.setRange(20.0, 37.0)
        self.hysteresis_open.setSingleStep(0.5)
        self.hysteresis_open.setDecimals(1)
        self.hysteresis_open.setValue(float(values["gripper_hysteresis_open_mm"]))
        self.hysteresis_open.setSuffix(" mm")
        form.addRow("滞回张开阈值", self.hysteresis_open)

        self.hysteresis_close = QDoubleSpinBox()
        self.hysteresis_close.setRange(16.0, 30.0)
        self.hysteresis_close.setSingleStep(0.5)
        self.hysteresis_close.setDecimals(1)
        self.hysteresis_close.setValue(float(values["gripper_hysteresis_close_mm"]))
        self.hysteresis_close.setSuffix(" mm")
        form.addRow("滞回闭合阈值", self.hysteresis_close)

        self.debug_actions = QCheckBox("在日志中打印模型原始动作")
        self.debug_actions.setChecked(bool(values["debug_actions"]))
        self.debug_actions.setToolTip(
            "打印每个动作块前 7 维的模型空间数值（反归一化之前）。"
        )
        form.addRow("", self.debug_actions)

        self.dtype = QComboBox()
        self.dtype.addItems(["bfloat16", "float32"])
        self.dtype.setCurrentText(str(values["dtype"]))
        form.addRow("推理精度", self.dtype)

        layout.addLayout(form)
        hint = QLabel(
            "夹爪输出是 mm，桥会先转成 m 再发驱动。"
            " 滞回开启时：模型目标 ≥ 张开阈值才张开，≤ 闭合阈值才闭合，中间保持上一状态。"
            " 接触锁存仍会保护 ID9。"
        )
        hint.setWordWrap(True)
        hint.setObjectName("Note")
        layout.addWidget(hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        save_default = buttons.addButton(
            "保存为默认参数", QDialogButtonBox.ActionRole
        )
        save_default.clicked.connect(self.save_as_default)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore)
        layout.addWidget(buttons)

    def restore(self) -> None:
        self.enable_rtc.setChecked(DEFAULT_SETTINGS["enable_rtc"])
        self.infer_steps.setValue(DEFAULT_SETTINGS["infer_steps"])
        self.n_action_steps.setValue(DEFAULT_SETTINGS["n_action_steps"])
        self.rtc_horizon.setValue(DEFAULT_SETTINGS["rtc_horizon"])
        self.rtc_queue.setValue(DEFAULT_SETTINGS["rtc_queue"])
        self.guidance.setValue(DEFAULT_SETTINGS["guidance"])
        self.smooth_alpha.setValue(DEFAULT_SETTINGS["smooth_alpha"])
        self.gripper_speed.setValue(DEFAULT_SETTINGS["gripper_max_speed"])
        self.open_pos.setValue(DEFAULT_SETTINGS["gripper_open_pos"])
        self.close_pos.setValue(DEFAULT_SETTINGS["gripper_close_pos"])
        self.hysteresis.setChecked(DEFAULT_SETTINGS["gripper_hysteresis"])
        self.hysteresis_open.setValue(
            DEFAULT_SETTINGS["gripper_hysteresis_open_mm"]
        )
        self.hysteresis_close.setValue(
            DEFAULT_SETTINGS["gripper_hysteresis_close_mm"]
        )
        self.debug_actions.setChecked(DEFAULT_SETTINGS["debug_actions"])
        self.dtype.setCurrentText(DEFAULT_SETTINGS["dtype"])

    def _collect_values(self) -> dict | None:
        if self.close_pos.value() >= self.open_pos.value():
            QMessageBox.warning(self, "参数无效", "闭合位置必须小于张开位置。")
            return None
        if self.hysteresis_close.value() >= self.hysteresis_open.value():
            QMessageBox.warning(
                self, "参数无效", "滞回闭合阈值必须小于滞回张开阈值。"
            )
            return None
        return {
            "enable_rtc": self.enable_rtc.isChecked(),
            "infer_steps": int(self.infer_steps.value()),
            "n_action_steps": int(self.n_action_steps.value()),
            "rtc_horizon": int(self.rtc_horizon.value()),
            "rtc_queue": int(self.rtc_queue.value()),
            "guidance": float(self.guidance.value()),
            "smooth_alpha": float(self.smooth_alpha.value()),
            "gripper_max_speed": float(self.gripper_speed.value()),
            "gripper_open_pos": float(self.open_pos.value()),
            "gripper_close_pos": float(self.close_pos.value()),
            "gripper_hysteresis": self.hysteresis.isChecked(),
            "gripper_hysteresis_open_mm": float(self.hysteresis_open.value()),
            "gripper_hysteresis_close_mm": float(self.hysteresis_close.value()),
            "debug_actions": self.debug_actions.isChecked(),
            "dtype": self.dtype.currentText(),
        }

    def save_as_default(self) -> None:
        values = self._collect_values()
        if values is None:
            return
        if not save_default_settings(values):
            QMessageBox.warning(
                self, "保存失败", f"无法写入：\n{DEFAULTS_FILE}"
            )
            return
        QMessageBox.information(
            self,
            "已保存为默认参数",
            "当前参数已保存为默认参数。\n"
            "以后点击「恢复默认」会使用它；\n"
            "若还没有保存过当前参数，启动时也会使用它。\n\n"
            "如需应用到本次运行，请再点击「确定」。",
        )

    def accept(self) -> None:
        values = self._collect_values()
        if values is None:
            return
        self.values = values
        super().accept()


def alive(pattern: str) -> bool:
    return subprocess.run(
        ["pgrep", "-f", pattern],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


class BridgeReader(QThread):
    message = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        self._stop = False
        self._sock: socket.socket | None = None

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
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(1.0)
            try:
                sock.connect(SOCKET_PATH)
                self._sock = sock
                buf = b""
                while not self._stop:
                    try:
                        chunk = sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        try:
                            self.message.emit(json.loads(line))
                        except (ValueError, TypeError):
                            pass
            except OSError:
                time.sleep(0.5)
            finally:
                try:
                    sock.close()
                except OSError:
                    pass
                self._sock = None
            if not self._stop:
                time.sleep(0.5)


class MainWindow(QMainWindow):
    log_line = pyqtSignal(str)
    process_done = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("WX_V1 · Evo-1 多任务推理")
        self.resize(940, 760)

        self.proc: subprocess.Popen | None = None
        self.settings = load_settings()
        self.reader = BridgeReader()
        self.reader.message.connect(self.on_bridge)
        self.reader.start()

        self.log_line.connect(self.append_log)
        self.process_done.connect(self.on_done)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("WX_V1 · Evo-1 多任务推理")
        title.setObjectName("Title")
        root.addWidget(title)

        self.model_info = MODEL_INFO
        model_card = QGroupBox("模型")
        card = QVBoxLayout(model_card)
        select_row = QHBoxLayout()
        select_row.addWidget(QLabel("选择模型："))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(520)
        for info in MODEL_INFOS:
            self.model_combo.addItem(info["label"], str(info["dir"]))
            self.model_combo.setItemData(
                self.model_combo.count() - 1,
                str(info["dir"]),
                Qt.ToolTipRole,
            )
        if not MODEL_INFOS:
            self.model_combo.addItem(MODEL_INFO["label"], str(MODEL_DIR))
            self.model_combo.setEnabled(False)
        select_row.addWidget(self.model_combo, 1)
        card.addLayout(select_row)
        self.model_path_label = QLabel()
        self.model_path_label.setObjectName("Note")
        self.model_path_label.setWordWrap(True)
        card.addWidget(self.model_path_label)
        task_row = QHBoxLayout()
        task_row.addWidget(QLabel("任务指令："))
        self.task_combo = QComboBox()
        self.task_combo.setEditable(True)
        self.task_combo.setMinimumWidth(520)
        task_row.addWidget(self.task_combo, 1)
        card.addLayout(task_row)
        self.task_hint = QLabel(
            "可选择预设任务，也可以直接输入自定义任务；任务文本必须与训练时完全一致。"
        )
        self.task_hint.setObjectName("Note")
        self.task_hint.setWordWrap(True)
        card.addWidget(self.task_hint)
        self.model_note = QLabel()
        self.model_note.setObjectName("Note")
        self.model_note.setWordWrap(True)
        card.addWidget(self.model_note)
        self.model_combo.currentIndexChanged.connect(self.on_model_changed)
        self._refresh_model_card()
        root.addWidget(model_card)

        status = QGroupBox("状态")
        srow = QHBoxLayout(status)
        self.st_driver = self._light("驱动")
        self.st_cam_global = self._light("全局相机")
        self.st_cam_wrist = self._light("腕部相机")
        self.st_cam_side = self._light("侧视相机")
        self.st_rollout = self._light("推理进程")
        for w in (
            self.st_driver,
            self.st_cam_global,
            self.st_cam_wrist,
            self.st_cam_side,
            self.st_rollout,
        ):
            srow.addWidget(w)
        srow.addStretch(1)
        root.addWidget(status)

        controls = QGroupBox("运行")
        ctl = QVBoxLayout(controls)
        row = QHBoxLayout()
        self.btn_dry = QPushButton("Dry-run 5 秒")
        self.btn_run = QPushButton("开始实动")
        self.btn_stop = QPushButton("停止")
        self.duration = QSpinBox()
        self.duration.setRange(5, 120)
        self.duration.setValue(10)
        self.duration.setSuffix(" 秒")
        self.safety = QCheckBox("已确认周围安全")
        self.save_video = QCheckBox("保存相机视频")
        self.save_video.setChecked(True)
        self.rtc_check = QCheckBox("启用 RTC")
        self.rtc_check.setChecked(bool(self.settings["enable_rtc"]))
        self.rtc_check.setToolTip(
            "RTC：后台线程推理，动作块生成不阻塞控制回路。"
            " 关闭后使用 sync，每次生成动作块会出现瞬时停顿。"
        )
        self.btn_settings = QPushButton("高级参数")
        row.addWidget(self.btn_dry)
        row.addWidget(self.btn_run)
        row.addWidget(self.duration)
        row.addWidget(self.btn_stop)
        row.addWidget(self.btn_settings)
        row.addStretch(1)
        ctl.addLayout(row)
        opts = QHBoxLayout()
        opts.addWidget(self.safety)
        opts.addWidget(self.save_video)
        opts.addWidget(self.rtc_check)
        opts.addStretch(1)
        ctl.addLayout(opts)
        self.settings_label = QLabel()
        self.settings_label.setObjectName("Note")
        self.settings_label.setWordWrap(True)
        ctl.addWidget(self.settings_label)
        hint = QLabel(
            "Dry-run 不发送运动指令，只加载模型并显示 action。"
            " 实动前请确认周围 0.6–1 m 无人、无遮挡。"
        )
        hint.setObjectName("Note")
        hint.setWordWrap(True)
        ctl.addWidget(hint)
        root.addWidget(controls)
        self.update_settings_label()

        live = QGroupBox("实时数据")
        grid = QGridLayout(live)
        grid.addWidget(QLabel("<b>关节</b>"), 0, 0)
        grid.addWidget(QLabel("<b>实测 state</b>"), 0, 1)
        grid.addWidget(QLabel("<b>模型 action</b>"), 0, 2)
        self.state_labels: list[QLabel] = []
        self.action_labels: list[QLabel] = []
        for i, name in enumerate(JOINT_NAMES):
            grid.addWidget(QLabel(name), i + 1, 0)
            sl = QLabel("—")
            al = QLabel("—")
            sl.setFont(QFont("Monospace", 9))
            al.setFont(QFont("Monospace", 9))
            grid.addWidget(sl, i + 1, 1)
            grid.addWidget(al, i + 1, 2)
            self.state_labels.append(sl)
            self.action_labels.append(al)
        self.age = QLabel("state_age: —")
        self.age.setObjectName("Note")
        grid.addWidget(self.age, len(JOINT_NAMES) + 1, 0, 1, 3)
        root.addWidget(live)

        log_box = QGroupBox("日志")
        log_layout = QVBoxLayout(log_box)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Monospace", 9))
        self.log.setPlaceholderText("Dry-run 或实动后，这里显示 run_inference_grapes.sh 的输出。")
        log_layout.addWidget(self.log)
        root.addWidget(log_box, 1)

        self.btn_dry.clicked.connect(lambda: self.start_run(passive=True, duration=5))
        self.btn_run.clicked.connect(self.start_real)
        self.btn_settings.clicked.connect(self.open_settings)
        self.rtc_check.stateChanged.connect(self.on_rtc_toggled)
        self.btn_stop.clicked.connect(self.stop_run)
        self._set_running(False)
        self._apply_style()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_status)
        self.timer.start(1000)
        self.refresh_status()

    # ------------------------------------------------------------ helpers
    def _light(self, text: str) -> QLabel:
        label = QLabel(f"● {text}: —")
        label.setObjectName("Light")
        return label

    def _set_light(self, label: QLabel, ok: bool, text: str) -> None:
        label.setText(f"● {text}: {'OK' if ok else '—'}")
        label.setStyleSheet(f"color: {'#15803d' if ok else '#94a3b8'};")

    def _refresh_model_card(self) -> None:
        info = self.model_info
        self.model_path_label.setText(str(info["dir"]))
        self._populate_model_tasks(info)
        keys = info["camera_keys"]
        self.model_note.setText(
            f"Evo-1 · chunk {info['chunk']} / 执行 {info['n_action']} · "
            f"夹爪 16–37 mm · "
            f"{len(keys)} 相机（{_camera_summary(keys)}）"
        )

    def _populate_model_tasks(self, info: dict) -> None:
        tasks = list(info.get("tasks") or [info.get("task") or TASK])
        for task in TASK_PRESETS:
            if task not in tasks:
                tasks.append(task)
        self.task_combo.blockSignals(True)
        self.task_combo.clear()
        self.task_combo.addItems(tasks)
        self.task_combo.setCurrentText(str(info.get("task") or TASK))
        self.task_combo.blockSignals(False)

    def current_task(self) -> str:
        text = self.task_combo.currentText().strip() if hasattr(self, "task_combo") else ""
        return text or str(self.model_info.get("task") or TASK)

    def on_model_changed(self, index: int) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if index < 0 or index >= len(MODEL_INFOS):
            return
        self.model_info = MODEL_INFOS[index]
        self._refresh_model_card()
        self.append_log(
            f"已选择模型：{self.model_info['label']}\n"
            f"{self.model_info['dir']}\n"
            f"任务：{self.current_task()}"
        )

    def refresh_status(self) -> None:
        self._set_light(self.st_driver, alive(r"[x]s_sdk"), "驱动")
        self._set_light(self.st_cam_global, os.path.exists(CAM_GLOBAL), "全局相机")
        self._set_light(self.st_cam_wrist, os.path.exists(CAM_WRIST), "腕部相机")
        self._set_light(self.st_cam_side, os.path.exists(CAM_SIDE), "侧视相机")
        self._set_light(self.st_rollout, alive(r"[l]erobot-rollout"), "推理进程")

    def append_log(self, line: str) -> None:
        self.log.appendPlainText(line)

    def _set_running(self, running: bool) -> None:
        self.btn_dry.setEnabled(not running)
        self.btn_run.setEnabled(not running)
        self.duration.setEnabled(not running)
        self.safety.setEnabled(not running)
        self.save_video.setEnabled(not running)
        self.rtc_check.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_settings.setEnabled(not running)
        self.model_combo.setEnabled(not running and bool(MODEL_INFOS))
        self.task_combo.setEnabled(not running)

    def on_bridge(self, msg: dict) -> None:
        state = msg.get("state") or []
        if len(state) == 7:
            for i in range(7):
                value = float(state[i])
                if i == 6:
                    self.state_labels[i].setText(f"{value:.1f} mm")
                else:
                    self.state_labels[i].setText(f"{math.degrees(value):+7.1f}°")
            self.age.setText(f"state_age: {float(msg.get('state_age', 1e9)):.2f}s")
        model = msg.get("model_action") or []
        age = float(msg.get("model_action_age", 1e9))
        if len(model) == 7 and age <= 0.5:
            for i in range(7):
                value = float(model[i])
                if i == 6:
                    self.action_labels[i].setText(f"{value:.1f} mm")
                else:
                    self.action_labels[i].setText(f"{math.degrees(value):+7.1f}°")
        elif age > 0.5:
            for label in self.action_labels:
                label.setText("—")

    # ------------------------------------------------------------ settings
    def update_settings_label(self) -> None:
        s = self.settings
        backend = "RTC" if self.rtc_check.isChecked() else "SYNC"
        rtc_text = (
            f"RTC：视野 {s['rtc_horizon']} / 队列 {s['rtc_queue']} / "
            f"guidance {s['guidance']:.1f}"
            if self.rtc_check.isChecked()
            else "SYNC：动作块生成时会短暂停顿"
        )
        hysteresis = (
            f"滞回开 {s['gripper_hysteresis_open_mm']:.0f} / "
            f"关 {s['gripper_hysteresis_close_mm']:.0f} mm"
            if s["gripper_hysteresis"]
            else "滞回关闭"
        )
        self.settings_label.setText(
            f"{backend}   |   {rtc_text}   |   "
            f"夹爪：{s['gripper_close_pos']*1000:.1f}–"
            f"{s['gripper_open_pos']*1000:.1f} mm，"
            f"{hysteresis}，最大 {s['gripper_max_speed']:.2f} m/s   |   "
            f"精度 {s['dtype']}"
        )

    def on_rtc_toggled(self, _state: int) -> None:
        self.settings["enable_rtc"] = self.rtc_check.isChecked()
        save_settings(self.settings)
        self.update_settings_label()
        self.append_log(
            "推理后端：" + ("RTC" if self.rtc_check.isChecked() else "SYNC")
        )

    def open_settings(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        dialog = SettingsDialog(self, self.settings)
        if dialog.exec_() == QDialog.Accepted:
            self.settings = dialog.values
            save_settings(self.settings)
            self.rtc_check.blockSignals(True)
            self.rtc_check.setChecked(bool(self.settings["enable_rtc"]))
            self.rtc_check.blockSignals(False)
            self.update_settings_label()
            self.append_log(
                "高级参数已更新：\n"
                + json.dumps(self.settings, ensure_ascii=False, indent=2)
            )

    # ------------------------------------------------------------ run
    def start_real(self) -> None:
        if not self.safety.isChecked():
            QMessageBox.warning(self, "安全确认", "请先勾选「已确认周围安全」。")
            return
        answer = QMessageBox.question(
            self,
            "开始实动",
            f"将实动机器人 {self.duration.value()} 秒。\n"
            "请确认周围无人、无遮挡，手柄已关闭。\n\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.start_run(passive=False, duration=int(self.duration.value()))

    def start_run(self, passive: bool, duration: int) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if alive(r"[x]sarm_joy|[x]sarm_robot.py"):
            QMessageBox.warning(
                self, "手柄栈在运行", "推理前请先停止 start_arm_joy.sh。"
            )
            return
        info = self.model_info
        task = self.current_task()
        model_dir = info["dir"]
        if not (model_dir / "config.json").exists():
            QMessageBox.critical(self, "模型缺失", f"找不到：\n{model_dir / 'config.json'}")
            return
        required_cams = [("全局相机", CAM_GLOBAL), ("腕部相机", CAM_WRIST)]
        if info["needs_side"]:
            required_cams.append(("侧视相机", CAM_SIDE))
        missing_cams = [
            f"{name}：{path}"
            for name, path in required_cams
            if not os.path.exists(path)
        ]
        if missing_cams:
            QMessageBox.critical(
                self,
                "相机缺失",
                "当前模型需要以下相机：\n" + "\n".join(missing_cams),
            )
            return
        if not os.path.exists("/dev/ttyDXL"):
            QMessageBox.critical(self, "错误", "找不到 /dev/ttyDXL。")
            return

        save_video = self.save_video.isChecked()
        if save_video:
            VIDEO_DIR.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env.update(
            {
                "ROBOT_PASSIVE": "true" if passive else "false",
                "HOME_POSE": "false" if passive else "true",
                "DURATION": str(duration),
                "POLICY_PATH": str(model_dir),
                "TASK": task,
                "POLICY_DTYPE": str(self.settings["dtype"]),
                "N_ACTION_STEPS": str(self.settings["n_action_steps"]),
                "INFERENCE_TYPE": (
                    "rtc" if self.rtc_check.isChecked() else "sync"
                ),
                "NUM_INFERENCE_TIMESTEPS": str(self.settings["infer_steps"]),
                "RTC_EXECUTION_HORIZON": str(self.settings["rtc_horizon"]),
                "RTC_QUEUE_THRESHOLD": str(self.settings["rtc_queue"]),
                "RTC_MAX_GUIDANCE_WEIGHT": f"{self.settings['guidance']:.1f}",
                "SMOOTH_ALPHA": f"{self.settings['smooth_alpha']:.2f}",
                "DATA_UNITS": "auto",
                "GRIPPER_CONTROL": "auto",
                "GRIPPER_MODE": "linear_position",
                "GRIPPER_OPEN_THRESHOLD": "0.1",
                "GRIPPER_CLOSE_THRESHOLD": "0.5",
                "GRIPPER_OPEN_POS": f"{self.settings['gripper_open_pos']:.4f}",
                "GRIPPER_CLOSE_POS": f"{self.settings['gripper_close_pos']:.4f}",
                "GRIPPER_TARGET_MAX_SPEED": f"{self.settings['gripper_max_speed']:.2f}",
                "GRIPPER_HYSTERESIS": (
                    "1" if self.settings["gripper_hysteresis"] else "0"
                ),
                "GRIPPER_HYSTERESIS_OPEN_M": (
                    f"{self.settings['gripper_hysteresis_open_mm'] / 1000.0:.4f}"
                ),
                "GRIPPER_HYSTERESIS_CLOSE_M": (
                    f"{self.settings['gripper_hysteresis_close_mm'] / 1000.0:.4f}"
                ),
                "GRIPPER_HOLD_MS": "400",
                "GRIPPER_OPEN_CONFIRM_MS": "800",
                "GRIPPER_ACTION_WINDOW_MS": "300",
                "SAVE_VIDEO": "1" if save_video else "0",
                "VIDEO_DIR": str(VIDEO_DIR),
                "VIDEO_FPS": "30",
                "TOOLS_DIR": str(TOOLS_DIR),
                "LEROBOT_DIR": os.environ.get(
                    "LEROBOT_DIR",
                    str(WORKSPACE_ROOT / "lerobot" if (WORKSPACE_ROOT / "lerobot").is_dir() else HOME / "lerobot"),
                ),
                "INTERBOTIX_WS": os.environ.get(
                    "INTERBOTIX_WS", str(HOME / "interbotix_ws")
                ),
                "EVO1_DEBUG_ACTIONS": (
                    "1" if self.settings["debug_actions"] else "0"
                ),
                "PYTHONUNBUFFERED": "1",
                "NO_COLOR": "1",
            }
        )

        backend = "rtc" if self.rtc_check.isChecked() else "sync"
        if self.settings["gripper_hysteresis"]:
            hysteresis = (
                f"on ({self.settings['gripper_hysteresis_open_mm']:.0f}/"
                f"{self.settings['gripper_hysteresis_close_mm']:.0f} mm)"
            )
        else:
            hysteresis = "off"
        self.log.clear()
        self.log.appendPlainText(
            f"{'[Dry-run]' if passive else '[实动]'} {duration}s\n"
            f"model: {info['label']}\n"
            f"path: {model_dir}\n"
            f"cameras: {_camera_summary(info['camera_keys'])} "
            f"({len(info['camera_keys'])} 路)\n"
            f"task: {task}\n"
            f"backend: {backend} / hysteresis: {hysteresis}\n"
        )
        try:
            self.proc = subprocess.Popen(
                ["bash", str(SCRIPT)],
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

        self._set_running(True)
        threading.Thread(target=self._pump_output, daemon=True).start()

    def _pump_output(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self.log_line.emit(line.rstrip())
        code = proc.wait()
        self.process_done.emit(code)

    def on_done(self, code: int) -> None:
        self.log.appendPlainText(f"\n[进程结束] code={code}")
        self._set_running(False)
        self.proc = None

    def stop_run(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            self._set_running(False)
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except OSError:
            proc.terminate()
        self.log.appendPlainText("\n[停止] 已发送 SIGINT，等待清理…")
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                proc.kill()
        self._set_running(False)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_run()
        self.reader.stop()
        self.reader.wait(1500)
        event.accept()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget { background: #f8fafc; color: #0f172a; font-size: 13px; }
            QLabel#Title { font-size: 24px; font-weight: 700; }
            QLabel#Note { color: #64748b; }
            QLabel#Task { color: #0f172a; font-weight: 600; }
            QLabel#Light { font-size: 13px; }
            QGroupBox {
                background: white; border: 1px solid #e2e8f0;
                border-radius: 8px; margin-top: 10px; padding: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 12px; padding: 0 4px;
                color: #334155; font-weight: 600;
            }
            QPushButton {
                background: #f1f5f9; border: 1px solid #cbd5e1;
                border-radius: 6px; padding: 8px 14px;
            }
            QPushButton:hover { background: #e2e8f0; }
            QPushButton:disabled { color: #94a3b8; background: #f8fafc; }
            QPushButton#Dry { background: #e0f2fe; border-color: #7dd3fc; }
            QPushButton#Run { background: #16a34a; color: white; border: none; font-weight: 600; }
            QPushButton#Run:hover { background: #15803d; }
            QPushButton#Stop { background: #dc2626; color: white; border: none; font-weight: 600; }
            QPushButton#Stop:hover { background: #b91c1c; }
            QPushButton#Stop:disabled { background: #fecaca; color: #f8fafc; }
            QSpinBox {
                min-height: 28px; background: white;
                border: 1px solid #cbd5e1; border-radius: 5px; padding: 2px 6px;
            }
            QPlainTextEdit {
                background: #0f172a; color: #e2e8f0;
                border-radius: 6px; padding: 6px;
            }
            """
        )
        self.btn_dry.setObjectName("Dry")
        self.btn_run.setObjectName("Run")
        self.btn_stop.setObjectName("Stop")


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("WX_V1 Evo-1 多任务推理")
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())