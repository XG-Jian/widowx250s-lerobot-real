#!/usr/bin/env python3
"""WidowX 250s 状态面板：机械臂 / 9 个舵机状态 + 速度档位调节。"""

import argparse
import html
import math
import os
import time
from collections import deque

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32
from interbotix_xs_msgs.msg import ArmJoy
from interbotix_xs_msgs.srv import RegisterValues, TorqueEnable

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QTableWidget, QTableWidgetItem, QHeaderView, QFrame,
    QPushButton, QButtonGroup, QSlider, QAbstractItemView, QMessageBox,
    QPlainTextEdit,
)

ROBOT_NAME = "wx250s"
NS = f"/{ROBOT_NAME}"

MOTORS = [
    (1, "waist", "腰部", "joint"),
    (2, "shoulder", "肩部", "joint"),
    (3, "shoulder_shadow", "肩副舵机", "single"),
    (4, "elbow", "肘部", "joint"),
    (5, "elbow_shadow", "肘副舵机", "single"),
    (6, "forearm_roll", "前臂旋转", "joint"),
    (7, "wrist_angle", "腕俯仰", "joint"),
    (8, "wrist_rotate", "腕旋转", "joint"),
    (9, "gripper", "夹爪", "joint"),
]
ARM_GROUP = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
EXTRA_SINGLE = ["shoulder_shadow", "elbow_shadow", "gripper"]
ALL_NAMES = [m[1] for m in MOTORS]
REGISTERS = [
    "Present_Temperature",
    "Present_Input_Voltage",
    "Torque_Enable",
    "Hardware_Error_Status",
    "Operating_Mode",
]
MODE_NAMES = {0: "电流", 1: "速度", 3: "位置", 4: "扩展位置", 5: "电流位置", 16: "PWM"}
PRESETS = [(10, "10"), (25, "25"), (50, "50"), (75, "75"), (100, "100")]

C_GREEN = "#3fb950"
C_AMBER = "#f0b429"
C_RED = "#ff6b6b"
C_GRAY = "#8b949e"
C_BLUE = "#58a6ff"

QSS = """
QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Noto Sans CJK SC", "Source Han Sans SC", sans-serif;
    font-size: 13px;
}
QLabel#title { font-size: 25px; font-weight: 700; color: #ffffff; }
QLabel#subtitle { font-size: 12px; color: #8b949e; }
QFrame#card {
    background-color: #161b22;
    border: 1px solid #263041;
    border-radius: 10px;
}
QLabel#cardTitle { color: #8b949e; font-size: 12px; }
QLabel#cardValue { color: #e6edf3; font-size: 20px; font-weight: 600; }
QLabel#sectionTitle { color: #c9d1d9; font-size: 14px; font-weight: 600; }
QLabel#hint { color: #8b949e; font-size: 11px; }
QTableWidget {
    background-color: #161b22;
    alternate-background-color: #12171f;
    border: 1px solid #263041;
    border-radius: 10px;
    gridline-color: #222b38;
    selection-background-color: #1f6feb;
}
QHeaderView::section {
    background-color: #1b2230;
    color: #9da7b3;
    border: none;
    border-bottom: 1px solid #2b3646;
    padding: 9px 6px;
    font-size: 12px;
    font-weight: 600;
}
QTableWidget::item { padding: 4px; border: none; }
QPushButton {
    background-color: #212a37;
    border: 1px solid #334052;
    border-radius: 7px;
    padding: 7px 12px;
    color: #d7dee8;
}
QPushButton:hover { background-color: #2b3646; border-color: #435269; }
QPushButton:pressed { background-color: #1b2330; }
QPushButton:checked {
    background-color: #1f6feb;
    border-color: #1f6feb;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#apply { background-color: #238636; border-color: #238636; color: #ffffff; }
QPushButton#apply:hover { background-color: #2ea043; }
QPushButton#estop {
    background-color: #da3633; border: 1px solid #f85149;
    color: #ffffff; font-weight: 700; padding: 9px 18px; border-radius: 8px;
}
QPushButton#estop:hover { background-color: #f85149; }
QPushButton#estop:pressed { background-color: #b62324; }
QPushButton#enable {
    background-color: #238636; border: 1px solid #2ea043;
    color: #ffffff; font-weight: 600; padding: 9px 16px; border-radius: 8px;
}
QPushButton#enable:hover { background-color: #2ea043; }
QPushButton#home {
    background-color: #1f6feb; border: 1px solid #388bfd;
    color: #ffffff; font-weight: 600; padding: 9px 16px; border-radius: 8px;
}
QPushButton#home:hover { background-color: #388bfd; }
QSlider::groove:horizontal {
    height: 5px; background: #212a37; border-radius: 3px;
}
QSlider::sub-page:horizontal { background: #1f6feb; border-radius: 3px; }
QSlider::handle:horizontal {
    width: 16px; height: 16px; margin: -6px 0;
    background: #e6edf3; border-radius: 8px;
}
QFrame#hline { background-color: #263041; max-height: 1px; }
QPlainTextEdit#log {
    background-color: #0b0f14;
    border: 1px solid #263041;
    border-radius: 8px;
    color: #c9d1d9;
    font-family: "DejaVu Sans Mono", "Noto Sans Mono", monospace;
    font-size: 11px;
    padding: 6px;
}
"""


class DashboardNode(Node):
    def __init__(self):
        super().__init__("arm_dashboard")
        self.joint_positions = {}
        self.loop_rate = None
        self.last_rate_time = 0.0
        self.last_joint_time = 0.0
        self.waist_loop_rate = None
        self.last_waist_rate_time = 0.0
        self.gripper_pressure = None
        self.last_pressure_time = 0.0
        self.joy_events = deque(maxlen=100)
        self.js_count = 0
        self.js_rate = 0.0
        self.create_subscription(JointState, f"{NS}/joint_states", self._js_cb, 10)
        self.create_subscription(Int32, f"{NS}/teleop/loop_rate", self._rate_cb, 10)
        self.create_subscription(
            Int32, f"{NS}/teleop/waist_loop_rate", self._waist_rate_cb, 10)
        self.create_subscription(
            Int32, f"{NS}/teleop/gripper_pressure", self._pressure_cb, 10)
        self.create_subscription(
            ArmJoy, f"{NS}/commands/joy_processed", self._joy_cb, 10)
        self.rate_pub = self.create_publisher(Int32, f"{NS}/teleop/loop_rate_cmd", 10)
        self.waist_rate_pub = self.create_publisher(
            Int32, f"{NS}/teleop/waist_loop_rate_cmd", 10)
        self.client = self.create_client(RegisterValues, f"{NS}/get_motor_registers")
        self.torque_client = self.create_client(TorqueEnable, f"{NS}/torque_enable")
        self.armjoy_pub = self.create_publisher(
            ArmJoy, f"{NS}/commands/joy_processed", 10)

    def _js_cb(self, msg):
        self.joint_positions = dict(zip(msg.name, msg.position))
        self.last_joint_time = time.time()
        self.js_count += 1

    def _rate_cb(self, msg):
        self.loop_rate = int(msg.data)
        self.last_rate_time = time.time()

    def _waist_rate_cb(self, msg):
        self.waist_loop_rate = int(msg.data)
        self.last_waist_rate_time = time.time()

    def _pressure_cb(self, msg):
        self.gripper_pressure = int(msg.data)
        self.last_pressure_time = time.time()

    def _joy_cb(self, msg):
        """Translate ArmJoy messages into readable log entries."""
        mappings = [
            ("ee_x_cmd", "ee", {
                ArmJoy.EE_X_INC: "末端 X 前进",
                ArmJoy.EE_X_DEC: "末端 X 后退"}),
            ("ee_y_cmd", "ee", {
                ArmJoy.EE_Y_INC: "末端 Y 左移",
                ArmJoy.EE_Y_DEC: "末端 Y 右移"}),
            ("ee_z_cmd", "ee", {
                ArmJoy.EE_Z_INC: "末端 Z 上升",
                ArmJoy.EE_Z_DEC: "末端 Z 下降"}),
            ("ee_roll_cmd", "ee", {
                ArmJoy.EE_ROLL_CCW: "末端 roll 逆时针",
                ArmJoy.EE_ROLL_CW: "末端 roll 顺时针"}),
            ("ee_pitch_cmd", "ee", {
                ArmJoy.EE_PITCH_UP: "末端 pitch 上仰",
                ArmJoy.EE_PITCH_DOWN: "末端 pitch 下俯"}),
            ("waist_cmd", "waist", {
                ArmJoy.WAIST_CCW: "腰部逆时针",
                ArmJoy.WAIST_CW: "腰部顺时针"}),
            ("gripper_cmd", "gripper", {
                ArmJoy.GRIPPER_RELEASE: "夹爪张开",
                ArmJoy.GRIPPER_GRASP: "夹爪夹紧"}),
            ("pose_cmd", "pose", {
                ArmJoy.HOME_POSE: "Home 姿态",
                ArmJoy.SLEEP_POSE: "收臂姿态"}),
            ("speed_cmd", "speed", {
                ArmJoy.SPEED_INC: "手臂档位 +",
                ArmJoy.SPEED_DEC: "手臂档位 −"}),
            ("gripper_pwm_cmd", "pressure", {
                ArmJoy.GRIPPER_PWM_INC: "夹爪压力 +",
                ArmJoy.GRIPPER_PWM_DEC: "夹爪压力 −"}),
        ]
        for field, kind, mapping in mappings:
            value = getattr(msg, field, 0)
            if value in mapping:
                self.joy_events.append({
                    "label": mapping[value],
                    "kind": kind,
                    "value": value,
                })

    def set_loop_rate(self, hz):
        self.rate_pub.publish(Int32(data=int(hz)))

    def set_waist_loop_rate(self, hz):
        self.waist_rate_pub.publish(Int32(data=int(hz)))

    def set_torque(self, enable):
        """Request a torque change; return False if the service is unavailable.

        The TorqueEnable response has no success flag, so the caller must still
        confirm the result via the register poll.  Never claim success here.
        """
        if not self.torque_client.service_is_ready():
            self.get_logger().error(
                "torque_enable service is not ready; torque request NOT sent"
            )
            return False

        req = TorqueEnable.Request()
        req.cmd_type = "group"
        req.name = "all"
        req.enable = bool(enable)
        self.torque_client.call_async(req)

        msg = ArmJoy()
        msg.torque_cmd = ArmJoy.TORQUE_ON if enable else ArmJoy.TORQUE_OFF
        self.armjoy_pub.publish(msg)
        return True


class Dashboard(QWidget):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.data = {name: {} for name in ALL_NAMES}
        self.queue = deque()
        self.pending = None
        self.pending_key = None
        self.pending_start = 0.0
        self.last_ui = 0.0
        self.last_count_time = time.time()
        self.last_count = 0
        self.status_text = "等待数据..."
        self._status_override_until = 0.0
        self._last_synced_rate = None
        self._last_synced_waist_rate = None
        self._last_driver_ok = None
        self._last_teleop_ok = None
        self._last_torque_text = None
        self._last_logged_arm_rate = None
        self._last_logged_waist_rate = None
        self._last_logged_pressure = None
        self._hot_motors = set()
        self._error_motors = set()
        self.pending_cmds = []
        self._cmd_seq = 0
        self.last_torque_update = 0.0
        self._suppress_feedback = {}

        self._build_ui()
        self._apply_qss()
        self.log("面板已启动，等待遥操作节点...", "info")

        self.ros_timer = QTimer(self)
        self.ros_timer.timeout.connect(self._on_tick)
        self.ros_timer.start(50)

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._schedule_refresh)
        self.refresh_timer.start(2500)
        QTimer.singleShot(300, self._schedule_refresh)

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        self.setWindowTitle("WidowX 250s 状态面板")
        self.resize(1240, 960)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 14)
        root.setSpacing(14)

        # header
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("WidowX 250s 状态面板")
        title.setObjectName("title")
        subtitle = QLabel("9 × DYNAMIXEL · ROS 2 Humble · 实时遥测")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)
        self.lbl_conn = QLabel("● 连接中")
        self.lbl_conn.setStyleSheet(f"color: {C_AMBER}; font-size: 14px; font-weight: 600;")
        header.addWidget(self.lbl_conn)

        header.addSpacing(14)
        self.btn_estop = QPushButton("急停 / 卸力")
        self.btn_estop.setObjectName("estop")
        self.btn_estop.setToolTip("立即关闭全部舵机扭矩；机械臂会因重力下垂，请先扶住")
        self.btn_estop.clicked.connect(self._emergency_stop)
        header.addWidget(self.btn_estop)

        self.btn_enable = QPushButton("重新使能")
        self.btn_enable.setObjectName("enable")
        self.btn_enable.setToolTip("重新开启全部舵机扭矩")
        self.btn_enable.clicked.connect(self._enable_torque)
        header.addWidget(self.btn_enable)

        self.btn_home = QPushButton("准备姿态")
        self.btn_home.setObjectName("home")
        self.btn_home.setToolTip("展开到全零位，获得更大的活动范围（动作幅度大）")
        self.btn_home.clicked.connect(self._go_home)
        header.addWidget(self.btn_home)

        root.addLayout(header)

        # status cards
        cards = QHBoxLayout()
        cards.setSpacing(12)
        _, self.card_driver = self._add_card(cards, "驱动状态", "—")
        _, self.card_teleop = self._add_card(cards, "遥操作", "—")
        _, self.card_rate = self._add_card(cards, "手臂速度档位", "—")
        _, self.card_waist_rate = self._add_card(cards, "腰部速度档位", "—")
        _, self.card_torque = self._add_card(cards, "扭矩", "—")
        root.addLayout(cards)

        # body
        body = QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body, 1)

        self.table = QTableWidget(len(MOTORS), 8)
        self.table.setHorizontalHeaderLabels(
            ["ID", "关节", "位置", "温度", "电压", "扭矩", "模式", "状态"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.Fixed)
        hh.setSectionResizeMode(3, QHeaderView.Fixed)
        hh.setSectionResizeMode(4, QHeaderView.Fixed)
        hh.setSectionResizeMode(5, QHeaderView.Fixed)
        hh.setSectionResizeMode(6, QHeaderView.Fixed)
        hh.setSectionResizeMode(7, QHeaderView.Stretch)
        widths = [48, 0, 110, 100, 100, 80, 90, 140]
        for i, w in enumerate(widths):
            if w:
                self.table.setColumnWidth(i, w)
        self.table.verticalHeader().setDefaultSectionSize(38)

        log_card = QFrame()
        log_card.setObjectName("card")
        log_lay = QVBoxLayout(log_card)
        log_lay.setContentsMargins(14, 10, 14, 12)
        log_lay.setSpacing(6)
        log_head = QHBoxLayout()
        log_title = QLabel("操作与反馈日志")
        log_title.setObjectName("sectionTitle")
        clear_btn = QPushButton("清空")
        clear_btn.setFixedWidth(64)
        log_head.addWidget(log_title)
        log_head.addStretch(1)
        log_head.addWidget(clear_btn)
        log_lay.addLayout(log_head)
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("log")
        self.log_view.setReadOnly(True)
        self.log_view.document().setMaximumBlockCount(300)
        self.log_view.setMinimumHeight(130)
        log_lay.addWidget(self.log_view, 1)
        clear_btn.clicked.connect(self.log_view.clear)

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.table, 1)
        left.addWidget(log_card, 0)
        body.addLayout(left, 1)

        # right panel
        right = QVBoxLayout()
        right.setSpacing(12)
        body.addLayout(right, 0)

        speed_card, self.lbl_big_rate, self.preset_group, \
            self._preset_buttons, self.slider, self.lbl_slider = \
            self._make_rate_card(
                "手臂速度档位（臂 / 末端）", 10, 100, 25, self._apply_rate,
                "档位越高动作越快（命令频率 10–100 Hz）")
        right.addWidget(speed_card)

        waist_card, self.lbl_big_waist_rate, self.waist_preset_group, \
            self._waist_preset_buttons, self.waist_slider, self.lbl_waist_slider = \
            self._make_rate_card(
                "腰部速度档位", 1, 100, 45, self._apply_waist_rate,
                "仅影响腰部 L2 / R2 的速度（1–100 Hz）")
        right.addWidget(waist_card)

        info_card = QFrame()
        info_card.setObjectName("card")
        info_card.setFixedWidth(320)
        il = QGridLayout(info_card)
        il.setContentsMargins(16, 14, 16, 14)
        il.setHorizontalSpacing(10)
        il.setVerticalSpacing(10)
        self.info_values = {}
        rows = [
            ("arm_mode", "手臂模式"),
            ("gripper_mode", "夹爪模式"),
            ("gripper_open", "夹爪开口"),
            ("gripper_pressure", "夹爪压力"),
            ("control_update", "控制更新"),
            ("js_rate", "舵机数据率"),
            ("last_update", "最后更新"),
        ]
        for r, (key, label) in enumerate(rows):
            l = QLabel(label)
            l.setObjectName("hint")
            v = QLabel("—")
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            il.addWidget(l, r, 0)
            il.addWidget(v, r, 1)
            self.info_values[key] = v
        right.addWidget(info_card)
        right.addStretch(1)

        # footer
        self.lbl_status = QLabel("等待数据...")
        self.lbl_status.setObjectName("hint")
        root.addWidget(self.lbl_status)

    def _add_card(self, layout, title, value):
        frame = QFrame()
        frame.setObjectName("card")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(3)
        t = QLabel(title)
        t.setObjectName("cardTitle")
        v = QLabel(value)
        v.setObjectName("cardValue")
        lay.addWidget(t)
        lay.addWidget(v)
        layout.addWidget(frame, 1)
        return frame, v

    def _make_rate_card(self, title, min_hz, max_hz, default_hz, apply_cb,
                        hint_text):
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(320)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(10)

        st = QLabel(title)
        st.setObjectName("sectionTitle")
        lay.addWidget(st)

        big = QLabel("— 档")
        big.setStyleSheet("font-size: 32px; font-weight: 700; color: #58a6ff;")
        lay.addWidget(big)

        grid = QGridLayout()
        grid.setSpacing(6)
        group = QButtonGroup(self)
        group.setExclusive(True)
        buttons = []
        for i, (hz, label) in enumerate(PRESETS):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked, h=hz: apply_cb(h))
            group.addButton(btn)
            buttons.append(btn)
            grid.addWidget(btn, i // 3, i % 3)
        lay.addLayout(grid)

        slider_row = QHBoxLayout()
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_hz, max_hz)
        slider.setValue(default_hz)
        slider_label = QLabel(f"{default_hz} 档")
        slider_label.setFixedWidth(58)
        slider_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        slider.valueChanged.connect(
            lambda v: slider_label.setText(f"{v} 档"))
        slider_row.addWidget(slider, 1)
        slider_row.addWidget(slider_label)
        lay.addLayout(slider_row)

        apply_btn = QPushButton("应用自定义档位")
        apply_btn.setObjectName("apply")
        apply_btn.clicked.connect(lambda: apply_cb(slider.value()))
        lay.addWidget(apply_btn)

        hint = QLabel(hint_text)
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        return card, big, group, buttons, slider, slider_label

    def _apply_qss(self):
        app = QApplication.instance()
        if app:
            f = QFont("Noto Sans CJK SC", 10)
            app.setFont(f)
            app.setStyleSheet(QSS)

    def log(self, text, level="info"):
        colors = {"info": C_GRAY, "ok": C_GREEN, "warn": C_AMBER, "err": C_RED}
        ts = time.strftime("%H:%M:%S")
        self.log_view.appendHtml(
            f'<span style="color:{colors.get(level, C_GRAY)}">'
            f'[{ts}] {html.escape(text)}</span>')
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _check_motor_alarms(self):
        for name, data in self.data.items():
            temp = data.get("Present_Temperature")
            if temp is not None:
                if temp >= 55 and name not in self._hot_motors:
                    self._hot_motors.add(name)
                    self.log(f"警告：{name} 温度 {temp}°C（≥55°C）", "warn")
                elif temp < 50:
                    self._hot_motors.discard(name)
            err = data.get("Hardware_Error_Status")
            if err is not None:
                if err != 0 and name not in self._error_motors:
                    self._error_motors.add(name)
                    self.log(f"错误：{name} 硬件错误 0x{err:02X}", "err")
                elif err == 0:
                    self._error_motors.discard(name)

    # ------------------------------------------------------- command tracking
    def _add_pending(self, desc, kind, expected=None, timeout=1.5,
                     snapshot=None, source="面板", callback=None):
        self._cmd_seq += 1
        now = time.time()
        self.pending_cmds.append({
            "id": self._cmd_seq,
            "desc": desc,
            "kind": kind,
            "expected": expected,
            "deadline": now + timeout,
            "snapshot": snapshot or {},
            "sent_at": now,
            "callback": callback,
        })
        prefix = "发送" if source == "面板" else "手柄"
        self.log(f"{prefix}：{desc}（等待反馈）", "info")

    def _has_pending(self, *kinds):
        return any(c["kind"] in kinds for c in self.pending_cmds)

    def _handle_joy_event(self, ev):
        kind = ev["kind"]
        label = ev["label"]
        if kind == "waist":
            snap = {"waist": self.node.joint_positions.get("waist")}
            self._add_pending(label, "waist_motion", timeout=0.8,
                              snapshot=snap, source="手柄")
        elif kind == "ee":
            snap = {n: self.node.joint_positions.get(n) for n in ARM_GROUP}
            self._add_pending(label, "ee_motion", timeout=0.8,
                              snapshot=snap, source="手柄")
        elif kind == "gripper":
            snap = {"left_finger": self.node.joint_positions.get("left_finger")}
            self._add_pending(label, "gripper_motion", timeout=1.0,
                              snapshot=snap, source="手柄")
        elif kind == "pose":
            snap = {n: self.node.joint_positions.get(n) for n in ARM_GROUP}
            snap["left_finger"] = self.node.joint_positions.get("left_finger")
            self._add_pending(label, "pose", timeout=3.0,
                              snapshot=snap, source="手柄")
        elif kind == "speed":
            delta = 1 if ev["value"] == ArmJoy.SPEED_INC else -1
            cur = self.node.loop_rate
            if cur is None:
                self.log(f"[失败] {label} — 原因：遥操作离线，无法读取当前档位", "err")
                return
            expected = max(10, min(100, cur + delta))
            if expected == cur:
                boundary = "上限" if delta > 0 else "下限"
                self.log(f"[失败] {label} — 原因：已达档位{boundary}（{cur}）", "err")
                return
            self._add_pending(label, "rate", expected=expected,
                              timeout=1.5, source="手柄")
        elif kind == "pressure":
            delta = 1 if ev["value"] == ArmJoy.GRIPPER_PWM_INC else -1
            cur = self.node.gripper_pressure
            if cur is None:
                self.log(f"[失败] {label} — 原因：遥操作离线，无法读取压力", "err")
                return
            expected = int(max(0, min(100, cur + 12.5 * delta)))
            if expected == cur:
                boundary = "上限" if delta > 0 else "下限"
                self.log(f"[失败] {label} — 原因：已达压力{boundary}（{cur}%）", "err")
                return
            self._add_pending(label, "pressure", expected=expected,
                              timeout=1.5, source="手柄")

    def _notify_pending(self, cmd, ok, message):
        callback = cmd.get("callback")
        if callback is None:
            return
        try:
            callback(ok, message)
        except Exception:  # noqa: BLE001
            self.log(f"[失败] {cmd['desc']} — 回调执行异常", "err")

    def _check_pending(self):
        now = time.time()
        keep = []
        for cmd in self.pending_cmds:
            status = self._evaluate(cmd, now)
            if status is None:
                if now >= cmd["deadline"]:
                    reason = self._failure_reason(cmd)
                    self.log(
                        f"[失败] {cmd['desc']} — 原因：{reason}",
                        "err")
                    self._suppress_feedback[cmd["kind"]] = now
                    self._notify_pending(cmd, False, reason)
                else:
                    keep.append(cmd)
            elif status[0]:
                self.log(f"[成功] {cmd['desc']} — {status[1]}", "ok")
                self._suppress_feedback[cmd["kind"]] = now
                self._notify_pending(cmd, True, status[1])
            else:
                self.log(f"[失败] {cmd['desc']} — 原因：{status[1]}", "err")
                self._suppress_feedback[cmd["kind"]] = now
                self._notify_pending(cmd, False, status[1])
        self.pending_cmds = keep

    def _evaluate(self, cmd, now):
        kind = cmd["kind"]

        if kind == "rate":
            if self.node.loop_rate is None or now - self.node.last_rate_time > 1.0:
                return None
            if self.node.loop_rate == cmd["expected"]:
                return True, f"反馈档位 {self.node.loop_rate}"
            return None

        if kind == "waist_rate":
            if (self.node.waist_loop_rate is None or
                    now - self.node.last_waist_rate_time > 1.0):
                return None
            if self.node.waist_loop_rate == cmd["expected"]:
                return True, f"反馈档位 {self.node.waist_loop_rate}"
            return None

        if kind == "torque":
            vals = [self.data[n].get("Torque_Enable") for n in ALL_NAMES]
            if (any(v is None for v in vals) or
                    self.last_torque_update < cmd["sent_at"]):
                return None
            if all(v == cmd["expected"] for v in vals):
                state = "使能" if cmd["expected"] else "关闭"
                return True, f"9 个舵机扭矩已{state}"
            return None

        if kind == "pressure":
            if (self.node.gripper_pressure is None or
                    now - self.node.last_pressure_time > 1.0):
                return None
            if abs(self.node.gripper_pressure - cmd["expected"]) <= 1:
                return True, f"反馈 {self.node.gripper_pressure}%"
            return None

        if kind == "waist_motion":
            cur = self.node.joint_positions.get("waist")
            old = cmd["snapshot"].get("waist")
            if cur is None or old is None:
                return None
            delta = abs(cur - old)
            if delta > 0.002:
                return True, f"腰部变化 {math.degrees(delta):.1f}°"
            return None

        if kind == "ee_motion":
            deltas = []
            for name in ARM_GROUP:
                cur = self.node.joint_positions.get(name)
                old = cmd["snapshot"].get(name)
                if cur is not None and old is not None:
                    deltas.append(abs(cur - old))
            if not deltas:
                return None
            delta = max(deltas)
            if delta > 0.002:
                return True, f"关节变化 {math.degrees(delta):.1f}°"
            return None

        if kind == "gripper_motion":
            cur = self.node.joint_positions.get("left_finger")
            old = cmd["snapshot"].get("left_finger")
            if cur is None or old is None:
                return None
            delta = abs(cur - old)
            if delta > 0.0005:
                return True, f"开口变化 {delta * 2000:.1f} mm"
            return None

        if kind == "pose":
            deltas = []
            for name, old in cmd["snapshot"].items():
                cur = self.node.joint_positions.get(name)
                if cur is not None and old is not None:
                    deltas.append(abs(cur - old))
            if not deltas:
                return None
            delta = max(deltas)
            if delta > 0.005:
                return True, f"关节变化 {math.degrees(delta):.1f}°"
            return None

        return True, "已发送"

    def _failure_reason(self, cmd):
        kind = cmd["kind"]
        if not self.node.client.service_is_ready():
            return "驱动服务不可用（xs_sdk 可能未启动）"

        if kind in ("rate", "waist_rate"):
            rate = (self.node.loop_rate if kind == "rate"
                    else self.node.waist_loop_rate)
            last = (self.node.last_rate_time if kind == "rate"
                    else self.node.last_waist_rate_time)
            if rate is None or time.time() - last > 1.0:
                return "遥操作节点离线或未发布档位"
            return f"未达到目标档位（当前 {rate}）"

        if kind == "pressure":
            if (self.node.gripper_pressure is None or
                    time.time() - self.node.last_pressure_time > 1.0):
                return "遥操作节点离线或未发布压力"
            return f"压力未变化（当前 {self.node.gripper_pressure}%）"

        if kind == "torque":
            vals = [self.data[n].get("Torque_Enable") for n in ALL_NAMES]
            known = [v for v in vals if v is not None]
            on = sum(1 for v in known if v == 1)
            return f"部分舵机未响应（{on}/{len(ALL_NAMES)} 使能）"

        vals = [self.data[n].get("Torque_Enable") for n in ALL_NAMES]
        known = [v for v in vals if v is not None]
        if known and all(v == 0 for v in known):
            return "扭矩已关闭，机械臂不会动作"
        if kind == "gripper_motion":
            return "夹爪未动作（可能已到限位、被卡住或驱动离线）"
        if kind == "pose":
            return "姿态未变化（可能已在目标姿态、扭矩关闭或驱动离线）"
        return "关节未移动（可能已到限位、扭矩关闭或驱动离线）"

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _item(text, color=None, align=Qt.AlignCenter):
        it = QTableWidgetItem(text)
        it.setTextAlignment(align | Qt.AlignVCenter)
        if color:
            it.setForeground(QColor(color))
        return it

    def _position_deg(self, name, kind):
        if kind == "joint":
            v = self.node.joint_positions.get(name)
            return math.degrees(v) if v is not None else None
        raw = self.data[name].get("Present_Position")
        return (raw - 2048) * 360.0 / 4096.0 if raw is not None else None

    @staticmethod
    def _temp_color(t):
        if t is None:
            return C_GRAY
        if t >= 55:
            return C_RED
        if t >= 45:
            return C_AMBER
        return C_GREEN

    @staticmethod
    def _volt_color(v):
        if v is None:
            return C_GRAY
        return C_GREEN if 110 <= v <= 130 else C_RED

    # -------------------------------------------------------------- ROS
    def _on_tick(self):
        # Drain the callback queue so the 100 Hz joint_states stream is not
        # throttled down to the GUI tick rate.
        for _ in range(20):
            try:
                rclpy.spin_once(self.node, timeout_sec=0.0)
            except Exception:
                break
        self._service_step()

        while self.node.joy_events:
            self._handle_joy_event(self.node.joy_events.popleft())
        self._check_pending()

        now = time.time()
        if now - self.last_count_time >= 1.0:
            self.node.js_rate = (self.node.js_count - self.last_count) / (
                now - self.last_count_time
            )
            self.last_count = self.node.js_count
            self.last_count_time = now

        if now - self.last_ui >= 0.2:
            self._update_ui()
            self.last_ui = now

    def _schedule_refresh(self):
        if self.queue or self.pending is not None:
            return
        for reg in REGISTERS:
            self.queue.append((reg, "group", "arm", ARM_GROUP))
        for reg in REGISTERS:
            for name in EXTRA_SINGLE:
                self.queue.append((reg, "single", name, [name]))
        for name in ("shoulder_shadow", "elbow_shadow"):
            self.queue.append(("Present_Position", "single", name, [name]))

    def _service_step(self):
        if self.pending is not None:
            if self.pending.done():
                try:
                    resp = self.pending.result()
                except Exception:
                    resp = None
                self._store(self.pending_key, resp)
                self.pending = None
            elif time.time() - self.pending_start > 2.0:
                self.pending = None
            else:
                return
        if not self.queue:
            return
        if not self.node.client.service_is_ready():
            return
        reg, cmd_type, name, names = self.queue.popleft()
        req = RegisterValues.Request()
        req.cmd_type = cmd_type
        req.name = name
        req.reg = reg
        self.pending_key = (reg, cmd_type, name, names)
        self.pending = self.node.client.call_async(req)
        self.pending_start = time.time()

    def _store(self, key, resp):
        if key is None or resp is None:
            return
        values = list(resp.values)
        if not values:
            return
        reg, cmd_type, name, names = key
        if cmd_type == "group":
            for joint, value in zip(names, values):
                self.data[joint][reg] = value
        else:
            self.data[name][reg] = values[0]
        if reg == "Torque_Enable":
            self.last_torque_update = time.time()

    # --------------------------------------------------------------- UI
    def _update_ui(self):
        now = time.time()
        driver_ok = self.node.client.service_is_ready()
        teleop_ok = (
            self.node.loop_rate is not None and now - self.node.last_rate_time < 3.0
        )
        js_ok = now - self.node.last_joint_time < 1.0

        if self._last_driver_ok is None:
            self._last_driver_ok = driver_ok
            if driver_ok:
                self.log("反馈：驱动 在线", "ok")
        elif driver_ok != self._last_driver_ok:
            self._last_driver_ok = driver_ok
            self.log("反馈：驱动 " + ("在线" if driver_ok else "离线"),
                     "ok" if driver_ok else "err")
        if self._last_teleop_ok is None:
            self._last_teleop_ok = teleop_ok
            if teleop_ok:
                self.log("反馈：遥操作 在线", "ok")
        elif teleop_ok != self._last_teleop_ok:
            self._last_teleop_ok = teleop_ok
            self.log("反馈：遥操作 " + ("在线" if teleop_ok else "离线"),
                     "ok" if teleop_ok else "warn")

        if driver_ok and teleop_ok:
            self.lbl_conn.setText("● 系统在线")
            self.lbl_conn.setStyleSheet(f"color: {C_GREEN}; font-size: 14px; font-weight: 600;")
        elif driver_ok:
            self.lbl_conn.setText("● 驱动在线 / 遥操作离线")
            self.lbl_conn.setStyleSheet(f"color: {C_AMBER}; font-size: 14px; font-weight: 600;")
        else:
            self.lbl_conn.setText("● 驱动离线")
            self.lbl_conn.setStyleSheet(f"color: {C_RED}; font-size: 14px; font-weight: 600;")

        self.card_driver.setText(
            "在线" if driver_ok else "离线"
        )
        self.card_driver.setStyleSheet(
            f"color: {C_GREEN if driver_ok else C_RED}; font-size: 20px; font-weight: 600;"
        )
        self.card_teleop.setText("在线" if teleop_ok else "离线")
        self.card_teleop.setStyleSheet(
            f"color: {C_GREEN if teleop_ok else C_RED}; font-size: 20px; font-weight: 600;"
        )
        if teleop_ok:
            hz = self.node.loop_rate
            if hz != self._last_logged_arm_rate:
                self._last_logged_arm_rate = hz
                if (not self._has_pending("rate") and
                        now - self._suppress_feedback.get("rate", 0) > 1.0):
                    self.log(f"反馈：手臂档位 = {hz}", "ok")
            self.card_rate.setText(f"{hz} 档")
            self.card_rate.setStyleSheet(
                f"color: {C_BLUE}; font-size: 20px; font-weight: 600;"
            )
            self.lbl_big_rate.setText(f"{hz} 档")
            self._last_synced_rate = self._sync_controls(
                hz, self.slider, self.lbl_slider,
                self._preset_buttons, self.preset_group,
                self._last_synced_rate)

            waist_ok = (
                self.node.waist_loop_rate is not None and
                now - self.node.last_waist_rate_time < 3.0
            )
            if waist_ok:
                whz = self.node.waist_loop_rate
                if whz != self._last_logged_waist_rate:
                    self._last_logged_waist_rate = whz
                    if (not self._has_pending("waist_rate") and
                            now - self._suppress_feedback.get("waist_rate", 0) > 1.0):
                        self.log(f"反馈：腰部档位 = {whz}", "ok")
                self.card_waist_rate.setText(f"{whz} 档")
                self.card_waist_rate.setStyleSheet(
                    f"color: {C_BLUE}; font-size: 20px; font-weight: 600;"
                )
                self.lbl_big_waist_rate.setText(f"{whz} 档")
                self._last_synced_waist_rate = self._sync_controls(
                    whz, self.waist_slider, self.lbl_waist_slider,
                    self._waist_preset_buttons, self.waist_preset_group,
                    self._last_synced_waist_rate)
            else:
                self.card_waist_rate.setText("—")
                self.card_waist_rate.setStyleSheet(
                    f"color: {C_GRAY}; font-size: 20px; font-weight: 600;")
                self.lbl_big_waist_rate.setText("— 档")
        else:
            self.card_rate.setText("—")
            self.card_rate.setStyleSheet(f"color: {C_GRAY}; font-size: 20px; font-weight: 600;")
            self.lbl_big_rate.setText("— 档")
            self.card_waist_rate.setText("—")
            self.card_waist_rate.setStyleSheet(
                f"color: {C_GRAY}; font-size: 20px; font-weight: 600;")
            self.lbl_big_waist_rate.setText("— 档")

        torques = [self.data[n].get("Torque_Enable") for n in ALL_NAMES]
        known = [t for t in torques if t is not None]
        if not known or len(known) < len(torques):
            t_text, t_color = "—", C_GRAY
        elif all(t == 1 for t in known):
            t_text, t_color = "已使能", C_GREEN
        elif all(t == 0 for t in known):
            t_text, t_color = "已卸力", C_RED
        else:
            t_text, t_color = "部分使能", C_AMBER
        self.card_torque.setText(t_text)
        self.card_torque.setStyleSheet(f"color: {t_color}; font-size: 20px; font-weight: 600;")

        if t_text != "—" and t_text != self._last_torque_text:
            self._last_torque_text = t_text
            if (not self._has_pending("torque") and
                    now - self._suppress_feedback.get("torque", 0) > 1.0):
                level = "ok" if t_text == "已使能" else (
                    "err" if t_text == "已卸力" else "warn")
                self.log(f"反馈：扭矩 {t_text}", level)

        pressure_fresh = (
            self.node.gripper_pressure is not None and
            now - self.node.last_pressure_time < 3.0
        )
        if (pressure_fresh and
                self.node.gripper_pressure != self._last_logged_pressure):
            self._last_logged_pressure = self.node.gripper_pressure
            if (not self._has_pending("pressure") and
                    now - self._suppress_feedback.get("pressure", 0) > 1.0):
                self.log(f"反馈：夹爪压力 = {self.node.gripper_pressure}%", "ok")

        self._update_table()
        self._check_motor_alarms()
        self._update_info(teleop_ok, js_ok, now)

    def _sync_controls(self, hz, slider, slider_label, buttons, group, last):
        # Only touch the slider when the reported rate actually changes, so a
        # user dragging the slider is not overridden before pressing Apply.
        if hz == last:
            return last
        slider_label.setText(f"{hz} 档")
        if not slider.isSliderDown():
            slider.blockSignals(True)
            slider.setValue(hz)
            slider.blockSignals(False)

        matched = None
        for i, (preset, _label) in enumerate(PRESETS):
            if preset == hz:
                matched = i
        group.setExclusive(False)
        for i, btn in enumerate(buttons):
            btn.setChecked(i == matched)
        group.setExclusive(True)
        return hz

    def _update_table(self):
        for row, (mid, name, label, kind) in enumerate(MOTORS):
            d = self.data[name]
            pos = self._position_deg(name, kind)
            temp = d.get("Present_Temperature")
            volt = d.get("Present_Input_Voltage")
            torque = d.get("Torque_Enable")
            mode = d.get("Operating_Mode")
            err = d.get("Hardware_Error_Status")

            self.table.setItem(row, 0, self._item(str(mid), C_GRAY))
            name_item = self._item(label, "#c9d1d9",
                                   Qt.AlignLeft | Qt.AlignVCenter)
            name_item.setToolTip(f"{name}  (ID {mid})")
            self.table.setItem(row, 1, name_item)
            self.table.setItem(
                row, 2,
                self._item(f"{pos:+.1f}°" if pos is not None else "—", C_BLUE)
            )
            self.table.setItem(
                row, 3,
                self._item(f"{temp} °C" if temp is not None else "—",
                           self._temp_color(temp))
            )
            self.table.setItem(
                row, 4,
                self._item(f"{volt / 10.0:.1f} V" if volt is not None else "—",
                           self._volt_color(volt))
            )
            if torque is None:
                t_txt, t_col = "—", C_GRAY
            elif torque == 1:
                t_txt, t_col = "开", C_GREEN
            else:
                t_txt, t_col = "关", C_AMBER
            self.table.setItem(row, 5, self._item(t_txt, t_col))
            self.table.setItem(
                row, 6,
                self._item(MODE_NAMES.get(mode, str(mode)) if mode is not None else "—",
                           "#c9d1d9")
            )
            if err is None:
                e_txt, e_col = "—", C_GRAY
            elif err == 0:
                e_txt, e_col = "正常", C_GREEN
            else:
                e_txt, e_col = f"错误 0x{err:02X}", C_RED
            self.table.setItem(row, 7, self._item(e_txt, e_col))

    def _update_info(self, teleop_ok, js_ok, now):
        arm_mode = self.data["waist"].get("Operating_Mode")
        grip_mode = self.data["gripper"].get("Operating_Mode")
        self.info_values["arm_mode"].setText(
            MODE_NAMES.get(arm_mode, str(arm_mode)) if arm_mode is not None else "—"
        )
        self.info_values["gripper_mode"].setText(
            MODE_NAMES.get(grip_mode, str(grip_mode)) if grip_mode is not None else "—"
        )
        lf = self.node.joint_positions.get("left_finger")
        self.info_values["gripper_open"].setText(
            f"{abs(lf) * 2000:.1f} mm" if lf is not None else "—"
        )
        pressure_fresh = (
            self.node.gripper_pressure is not None and
            now - self.node.last_pressure_time < 3.0
        )
        self.info_values["gripper_pressure"].setText(
            f"{self.node.gripper_pressure}%" if pressure_fresh else "—"
        )
        hz = self.node.loop_rate
        self.info_values["control_update"].setText(
            f"{hz} Hz" if teleop_ok and hz is not None else "—")
        self.info_values["js_rate"].setText(
            f"{self.node.js_rate:.0f} Hz" if js_ok else "—"
        )
        self.info_values["last_update"].setText(time.strftime("%H:%M:%S"))

        # Critical messages (e-stop / torque changes) must not be overwritten
        # by the 5 Hz "data normal" refresh.
        if now >= self._status_override_until:
            if not teleop_ok:
                self.lbl_status.setText(
                    "遥操作节点未运行：请先执行 bash ~/widowx_tools/collection/start_arm_joy.sh"
                )
            elif not self.node.client.service_is_ready():
                self.lbl_status.setText("驱动服务不可用，请检查 xs_sdk 是否启动。")
            else:
                self.lbl_status.setText(
                    f"数据正常 · 9 个舵机 · 状态刷新 {self.node.js_rate:.0f} Hz"
                )

    def _apply_rate(self, hz):
        hz = max(10, min(100, int(hz)))
        self.node.set_loop_rate(hz)
        self.lbl_status.setText(f"已发送手臂档位指令：{hz}")
        self._add_pending(f"手臂档位 {hz}", "rate",
                          expected=hz, timeout=2.0)

    def _apply_waist_rate(self, hz):
        hz = max(1, min(100, int(hz)))
        self.node.set_waist_loop_rate(hz)
        self.lbl_status.setText(f"已发送腰部档位指令：{hz}")
        self._add_pending(f"腰部档位 {hz}", "waist_rate",
                          expected=hz, timeout=2.0)

    def _set_status_override(self, text, seconds=5.0, color=None):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(
            f"color:{color};font-weight:bold;" if color else ""
        )
        self._status_override_until = time.time() + seconds

    def _emergency_stop(self):
        if not self.node.set_torque(False):
            self._set_status_override(
                "急停失败：/torque_enable 服务不可用！请立即断电或使用物理急停",
                seconds=3600, color="#ff4444",
            )
            self.log("[失败] 急停：/torque_enable 服务不可用", "err")
            return

        self._set_status_override(
            "已发送急停请求，等待扭矩反馈确认…", seconds=3600, color="#ffaa00"
        )

        def on_torque(ok, message):
            if ok:
                self._set_status_override(
                    f"急停已确认：{message}", seconds=3600, color="#ff4444"
                )
            else:
                self._set_status_override(
                    f"急停未确认：{message}。请立即断电或使用物理急停",
                    seconds=3600, color="#ff4444",
                )

        self._add_pending("急停 / 卸力", "torque",
                          expected=0, timeout=5.0, callback=on_torque)

    def _go_home(self):
        reply = QMessageBox.question(
            self,
            "准备姿态（展开）",
            "机械臂将展开到全零位（Home）。\n\n"
            "肩、肘会移动约 90–100°，动作幅度较大。\n"
            "请确认周围 1 米内无人无物，并扶稳底座。\n\n"
            "是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        msg = ArmJoy()
        msg.pose_cmd = ArmJoy.HOME_POSE
        self.node.armjoy_pub.publish(msg)
        # Clear the sticky pose command shortly after it is accepted; the
        # controller blocks for the 1.5 s home trajectory and then sees zeros.
        QTimer.singleShot(
            250, lambda: self.node.armjoy_pub.publish(ArmJoy()))
        self.lbl_status.setText("已发送准备姿态（Home）指令")
        self.log("发送：准备姿态（Home）", "warn")

    def _enable_torque(self):
        reply = QMessageBox.question(
            self,
            "重新使能扭矩",
            "确认重新开启全部舵机扭矩？\n\n使能瞬间机械臂会保持当前位置，请确认周围安全。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            if not self.node.set_torque(True):
                self._set_status_override(
                    "重新使能失败：/torque_enable 服务不可用",
                    seconds=3600, color="#ff4444",
                )
                self.log("[失败] 重新使能：服务不可用", "err")
                return

            self._set_status_override(
                "已发送重新使能请求，等待扭矩反馈确认…",
                seconds=3600, color="#ffaa00",
            )

            def on_torque(ok, message):
                if ok:
                    self._set_status_override(
                        f"重新使能已确认：{message}", seconds=3.0
                    )
                else:
                    self._set_status_override(
                        f"重新使能未确认：{message}",
                        seconds=3600, color="#ff4444",
                    )

            self._add_pending("重新使能", "torque",
                              expected=1, timeout=5.0, callback=on_torque)


def main():
    global NS, ROBOT_NAME
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-name", default=ROBOT_NAME)
    args, _ = parser.parse_known_args()

    ROBOT_NAME = args.robot_name
    NS = f"/{ROBOT_NAME}"

    rclpy.init()
    node = DashboardNode()
    app = QApplication([])
    win = Dashboard(node)
    win.show()

    shot_path = os.environ.get("DASHBOARD_SCREENSHOT")
    if shot_path:
        def _save_shot():
            win.grab().save(shot_path)
            app.quit()
        delay_ms = int(os.environ.get("DASHBOARD_SCREENSHOT_DELAY_MS", "6000"))
        QTimer.singleShot(delay_ms, _save_shot)

    try:
        app.exec_()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
