#!/usr/bin/env python3
"""LeRobot dataset visualizer launcher (PyQt5, system Python 3.10).

The heavy lifting is done by LeRobot's built-in ``lerobot-dataset-viz``
(Rerun). This window only provides a small dataset/episode picker so the
usual CLI invocation is not needed.

Run:
    /usr/bin/python3 ~/widowx_tools/panels/dataset_viz_panel.py
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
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
_default_le = WORKSPACE_ROOT / "lerobot" if (WORKSPACE_ROOT / "lerobot").is_dir() else HOME / "lerobot"
LEROBOT_DIR = Path(os.environ.get("LEROBOT_DIR", str(_default_le)))
VIZ_BIN = LEROBOT_DIR / ".venv" / "bin" / "lerobot-dataset-viz"
DATASETS_ROOT = Path(os.environ.get("DATASETS_ROOT", str(HOME / "datasets")))
DEFAULT_EXPORT_DIR = Path(os.environ.get("EXPORT_DIR", str(TOOLS_DIR / "outputs" / "analysis" / "rerun")))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("WidowX · LeRobot 数据集可视化")
        self.resize(920, 640)

        self.datasets: dict[str, Path] = {}
        self.proc: QProcess | None = None
        self.current_action = ""

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title = QLabel("LeRobot 数据集可视化")
        title.setObjectName("Title")
        root.addWidget(title)

        subtitle = QLabel(
            "选择本地数据集和集号，直接调用 LeRobot 自带的 "
            "<code>lerobot-dataset-viz</code>（Rerun）查看双相机、状态和动作。"
        )
        subtitle.setObjectName("Note")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        picker = QGroupBox("数据集")
        form = QFormLayout(picker)
        form.setLabelAlignment(Qt.AlignRight)

        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(520)
        self.dataset_combo.currentIndexChanged.connect(self.on_dataset_changed)
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.clicked.connect(self.scan_datasets)
        ds_row = QHBoxLayout()
        ds_row.addWidget(self.dataset_combo, 1)
        ds_row.addWidget(self.refresh_btn)
        form.addRow("数据集", ds_row)

        self.info_label = QLabel("—")
        self.info_label.setObjectName("Note")
        self.info_label.setWordWrap(True)
        form.addRow("信息", self.info_label)

        self.episode_spin = QSpinBox()
        self.episode_spin.setRange(0, 0)
        self.episode_spin.setPrefix("第 ")
        self.episode_spin.setSuffix(" 集")
        form.addRow("集号", self.episode_spin)

        self.compressed_check = QCheckBox("显示压缩图像（更快、更省内存）")
        self.compressed_check.setChecked(True)
        form.addRow("", self.compressed_check)

        root.addWidget(picker)

        controls = QGroupBox("查看")
        ctrl = QVBoxLayout(controls)

        row1 = QHBoxLayout()
        self.view_btn = QPushButton("打开 Rerun 可视化")
        self.view_btn.setObjectName("BtnPrimary")
        self.view_btn.clicked.connect(lambda: self.launch(export=False))
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_process)
        self.export_btn = QPushButton("导出 .rrd")
        self.export_btn.clicked.connect(lambda: self.launch(export=True))
        row1.addWidget(self.view_btn, 2)
        row1.addWidget(self.stop_btn, 1)
        row1.addWidget(self.export_btn, 1)
        ctrl.addLayout(row1)

        row2 = QHBoxLayout()
        self.open_dataset_btn = QPushButton("打开数据集目录")
        self.open_dataset_btn.clicked.connect(self.open_dataset_dir)
        self.open_export_btn = QPushButton("打开导出目录")
        self.open_export_btn.clicked.connect(self.open_export_dir)
        row2.addWidget(self.open_dataset_btn)
        row2.addWidget(self.open_export_btn)
        row2.addStretch(1)
        ctrl.addLayout(row2)

        hint = QLabel(
            "Rerun 窗口会单独打开：用左侧时间轴播放/拖动，勾选 3D/图像面板查看双相机、"
            "state 和 action 曲线。导出 .rrd 文件会比较大（单集约 200–300 MB），"
            "用于离线分享或以后用 <code>rerun file.rrd</code> 打开。"
        )
        hint.setObjectName("Note")
        hint.setWordWrap(True)
        ctrl.addWidget(hint)
        root.addWidget(controls)

        log_box = QGroupBox("运行日志")
        log_layout = QVBoxLayout(log_box)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Monospace", 9))
        self.log.setPlaceholderText("选择数据集后点击「打开 Rerun 可视化」。")
        log_layout.addWidget(self.log)
        root.addWidget(log_box, 1)

        self.status = QLabel("就绪")
        self.status.setObjectName("Note")
        root.addWidget(self.status)

        self._apply_style()
        QTimer.singleShot(0, self.scan_datasets)

    # ------------------------------------------------------------ dataset scan
    def scan_datasets(self) -> None:
        selected = self.dataset_combo.currentText()
        self.datasets.clear()
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()

        candidates = sorted(
            DATASETS_ROOT.glob("*/meta/info.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for info_path in candidates:
            root = info_path.parent.parent
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(info, dict) or "total_episodes" not in info:
                continue
            self.datasets[root.name] = root
            self.dataset_combo.addItem(root.name)

        self.dataset_combo.blockSignals(False)
        if selected:
            idx = self.dataset_combo.findText(selected)
            if idx >= 0:
                self.dataset_combo.setCurrentIndex(idx)
        if self.dataset_combo.count() == 0:
            self.info_label.setText(f"没有找到数据集：{DATASETS_ROOT}/*/meta/info.json")
            self.episode_spin.setRange(0, 0)
        else:
            self.on_dataset_changed()
        self.status.setText(f"找到 {len(self.datasets)} 个数据集")

    def current_root(self) -> Path | None:
        name = self.dataset_combo.currentText()
        return self.datasets.get(name)

    def on_dataset_changed(self) -> None:
        root = self.current_root()
        if root is None:
            return
        info_path = root / "meta" / "info.json"
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.info_label.setText(f"无法读取 info.json：{exc}")
            return
        episodes = int(info.get("total_episodes", 0) or 0)
        frames = int(info.get("total_frames", 0) or 0)
        fps = info.get("fps", "?")
        self.episode_spin.setRange(0, max(0, episodes - 1))
        self.episode_spin.setValue(0)
        self.info_label.setText(
            f"{episodes} 集 · {frames} 帧 · {fps} fps\n{root}"
        )
        self.log.appendPlainText(f"已选择：{root.name}（{episodes} 集）")

    # ------------------------------------------------------------ process
    def _make_process(self) -> QProcess:
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)

        env = QProcessEnvironment.systemEnvironment()
        env.remove("PYTHONPATH")
        path = env.value("PATH")
        local_bin = str(HOME / ".local" / "bin")
        if local_bin not in path.split(":"):
            env.insert("PATH", f"{local_bin}:{path}")
        env.insert("HF_HUB_OFFLINE", "1")
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(LEROBOT_DIR))

        proc.readyReadStandardOutput.connect(self._read_output)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)
        return proc

    def launch(self, export: bool) -> None:
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            QMessageBox.information(self, "正在运行", "请先停止当前可视化进程。")
            return

        root = self.current_root()
        if root is None:
            QMessageBox.warning(self, "没有数据集", "请先在 ~/datasets 下选择数据集。")
            return
        if not VIZ_BIN.exists():
            QMessageBox.critical(
                self,
                "找不到可视化入口",
                f"{VIZ_BIN}\n\n请确认 LeRobot venv 已安装 lerobot-dataset-viz。",
            )
            return

        out_dir = None
        if export:
            out_dir = QFileDialog.getExistingDirectory(
                self, "选择 .rrd 导出目录", str(DEFAULT_EXPORT_DIR)
            )
            if not out_dir:
                return
            Path(out_dir).mkdir(parents=True, exist_ok=True)

        episode = int(self.episode_spin.value())
        args = [
            str(VIZ_BIN),
            "--repo-id", f"local/{root.name}",
            "--root", str(root),
            "--episode-index", str(episode),
            "--batch-size", "8",
            "--num-workers", "0",
        ]
        if self.compressed_check.isChecked():
            args.append("--display-compressed-images")
        if export:
            args += ["--save", "1", "--output-dir", out_dir]

        self.current_action = "导出 .rrd" if export else "Rerun 可视化"
        self.log.appendPlainText("\n$ " + " ".join(shlex.quote(a) for a in args))
        self.status.setText(f"{self.current_action} 启动中…")
        self._set_busy(True)

        self.proc = self._make_process()
        self.proc.start(args[0], args[1:])

    def _read_output(self) -> None:
        if self.proc is None:
            return
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        if data:
            self.log.moveCursor(self.log.textCursor().End)
            self.log.insertPlainText(data)
            self.log.moveCursor(self.log.textCursor().End)

    def _on_finished(self, code: int, _status) -> None:
        self.log.appendPlainText(f"\n[结束] {self.current_action}，退出码 {code}")
        self.status.setText(f"{self.current_action} 结束（code={code}）")
        self._set_busy(False)
        self.proc = None

    def _on_error(self, error) -> None:
        self.log.appendPlainText(f"\n[启动失败] {error}")
        self.status.setText("启动失败")
        self._set_busy(False)

    def stop_process(self) -> None:
        if self.proc is not None and self.proc.state() != QProcess.NotRunning:
            self.proc.terminate()
            if not self.proc.waitForFinished(3000):
                self.proc.kill()
            self.log.appendPlainText("\n[已停止]")
        self.status.setText("已停止")
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.view_btn.setEnabled(not busy)
        self.export_btn.setEnabled(not busy)
        self.refresh_btn.setEnabled(not busy)
        self.dataset_combo.setEnabled(not busy)
        self.episode_spin.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)

    # ------------------------------------------------------------ misc
    def open_dataset_dir(self) -> None:
        root = self.current_root()
        if root is not None:
            subprocess.Popen(["xdg-open", str(root)])

    def open_export_dir(self) -> None:
        DEFAULT_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["xdg-open", str(DEFAULT_EXPORT_DIR)])

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop_process()
        event.accept()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget { background: #f8fafc; color: #0f172a; font-size: 13px; }
            QLabel#Title { font-size: 22px; font-weight: 700; color: #0f172a; }
            QLabel#Note { color: #475569; }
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
                border-radius: 6px; padding: 7px 12px;
            }
            QPushButton:hover { background: #e2e8f0; }
            QPushButton#BtnPrimary {
                background: #2563eb; color: white; border: none; font-weight: 600;
            }
            QPushButton#BtnPrimary:hover { background: #1d4ed8; }
            QComboBox, QSpinBox {
                min-height: 30px; background: white;
                border: 1px solid #cbd5e1; border-radius: 5px; padding: 2px 6px;
            }
            QPlainTextEdit {
                background: #0f172a; color: #e2e8f0;
                border-radius: 6px; padding: 6px;
            }
            """
        )


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("WidowX 数据集可视化")
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())