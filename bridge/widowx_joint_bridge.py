#!/usr/bin/env python3
"""WidowX 250s ROS 2 -> LeRobot joint bridge.

This process MUST run under the system Python 3.10 that ROS 2 Humble uses
(``/usr/bin/python3``), because LeRobot 0.6.x itself requires Python >= 3.12
and cannot import rclpy in the same interpreter.

It subscribes to the Interbotix driver topics, keeps the latest 7-D state
(6 arm joints + gripper finger) and 7-D action (6 joint commands + binary
gripper), and serves them as newline-delimited JSON on a Unix socket.

Recording (passive):
    /usr/bin/python3 widowx_joint_bridge.py --socket /tmp/wx250s.sock --passive

Deployment (active):
    /usr/bin/python3 widowx_joint_bridge.py --socket /tmp/wx250s.sock --passive=false

Socket protocol:
    bridge -> client (about --rate Hz):
        {"t": float, "state": [7], "action": [7],
         "state_age": float, "action_age": float}
    client -> bridge (deployment only):
        {"action": [7]}

A client that stops draining the stream has its oldest buffered frames dropped
(newest kept) instead of stalling the broadcast loop, so one frozen UI cannot
slow down recording or inference for everyone else.

Gripper convention (Interbotix):
    JointSingleCommand(name='gripper', cmd < 0) = grasp/close
    JointSingleCommand(name='gripper', cmd > 0) = release/open
    cmd == 0 is the driver's "stop at limit" signal; the last binary state is kept.

Gripper deployment control:
    Only the 0/1 threshold controller is supported.  The raw model action is
    classified as open when it is <= the open threshold, close when it is
    >= the close threshold, and deadband in between.  Deadband values keep the
    current gripper state.  --gripper-hold-ms prevents direction flapping and
    --gripper-open-confirm-ms requires a sustained open request after a close.
    Every sent open/close command, the first blocked request for each
    direction/reason, and the first deadband entry are appended to
    --gripper-action-log.

Recording can capture the joystick gripper in three data-collection formats:

    target   : continuous target left_finger opening [m] from
               /wx250s/teleop/gripper_target (current collection format)
    velocity : continuous trigger velocity [-1, 1] from
               /wx250s/teleop/gripper_vel (legacy datasets)
    binary   : 0/1 derived from gripper PWM commands

These only affect passive recording; none of them enables continuous gripper
control during inference.  Convert legacy velocity datasets to 0/1 with
widowx_tools/finetune/relabel_gripper_binary.py before training a
threshold-only model, and never mix action[6] semantics across datasets.
"""

import argparse
import json
import math
import os
import queue
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32
from interbotix_xs_msgs.msg import JointGroupCommand, JointSingleCommand

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from common.units import (  # noqa: E402
    DATA_UNITS_CHOICES,
    DATA_UNITS_DEGREES_NORMALIZED,
    DATA_UNITS_RADIANS_MILLIMETERS,
    FINGER_MAX_M,
    FINGER_MIN_M,
    deg_to_rad,
    finger_to_mm,
    finger_to_norm,
    mm_to_finger,
    norm_to_finger,
    rad_to_deg,
)

ARM_JOINTS = (
    "waist",
    "shoulder",
    "elbow",
    "forearm_roll",
    "wrist_angle",
    "wrist_rotate",
)
ACTION_DIM = 7

# 每个客户端独立的发送队列长度（帧）。写满说明这个客户端已经不再读取数据，
# 此时丢弃它最旧的未发帧、只保留最新帧，广播线程绝不等待。
CLIENT_QUEUE_DEPTH = 64
# 单次 recv/send 的超时。没有超时的话，一个卡住的客户端会永久占住连接线程。
IO_TIMEOUT_S = 1.0
# 客户端上行数据的上限，超过说明对端协议异常。
MAX_INPUT_BYTES = 65536


def str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    # Never guess: an unrecognized value used to fall through to False,
    # silently turning a supposed read-only recording bridge into an
    # active command publisher.
    raise argparse.ArgumentTypeError(
        f"invalid boolean value: {value!r} (use true/false)"
    )


class JointBridge(Node):
    def __init__(self, args):
        super().__init__("widowx_joint_bridge")
        self.args = args
        self.ns = args.namespace.rstrip("/")

        self._bridge_lock = threading.Lock()
        self._bridge_state = [0.0] * ACTION_DIM
        self._bridge_action = [0.0] * ACTION_DIM
        self._bridge_state_t = 0.0
        self._bridge_action_t = 0.0
        self._bridge_state_ready = False
        self._bridge_action_ready = False
        # Raw measured left-finger position in metres, independent of the
        # dataset unit contract.
        self._bridge_finger_m = None
        # Raw 7-D action sent by the LeRobot client (post-processed model
        # action, before the bridge applies the gripper thresholds).
        self._bridge_model_action = [0.0] * ACTION_DIM
        self._bridge_model_action_t = 0.0
        self._bridge_model_action_ready = False
        # Median filter over the raw gripper action to suppress policy chatter.
        self._gripper_action_hist = deque()
        self._bridge_warned_missing_finger = False
        self._gripper_vel = 0.0
        self._gripper_vel_t = 0.0
        self._gripper_target = None
        self._gripper_target_t = 0.0
        self._bridge_last_gripper_binary = None
        self._bridge_last_gripper_cmd_t = None
        self._bridge_blocked_gripper_binary = None
        self._bridge_blocked_reason = None
        self._gripper_open_request_start = None
        # Threshold-mode contact protection: closing stops pressing when the
        # fingers stop moving, instead of driving to the target forever.
        self._threshold_close_since = None
        self._threshold_close_ref_pos = None
        self._threshold_close_latched = False
        self._deadband_logged = False
        # Target-position inference mode (action[6] is metres, not 0/1).
        self._target_cmd = None
        self._target_cmd_t = None
        self._target_last_sent = None
        self._target_guard_ref = None
        self._target_guard_t = 0.0
        self._target_latched = False
        self._target_latched_pos = None
        self._target_latched_dir = 0.0
        self._target_requested = None
        self._target_last_log_t = 0.0
        self._target_last_log_cmd = None
        self._smooth_arm = None
        self._last_action_t = 0.0
        self._action_log_path = (
            os.path.expanduser(args.gripper_action_log)
            if args.gripper_action_log
            else ""
        )
        self._action_log_lock = threading.Lock()
        self._action_log_fh = None
        if self._action_log_path:
            try:
                os.makedirs(os.path.dirname(self._action_log_path), exist_ok=True)
            except OSError as exc:
                self.get_logger().warn(
                    f"cannot create gripper action log directory: {exc}"
                )
                self._action_log_path = ""
        if not args.passive:
            self._write_action_log_session()

        # conn -> 该客户端的待发帧队列
        self._bridge_clients = {}
        self._bridge_clients_lock = threading.Lock()
        self._bridge_stop = threading.Event()
        self._bridge_server = None
        self._socket_bound = False
        # 部署侧的可变状态（平滑滤波、夹爪锁存、velocity 积分器）没有内部保护，
        # 多个客户端连接并发写 action 时必须串行下发，否则状态会互相踩。
        self._deploy_lock = threading.Lock()

        self.create_subscription(
            JointState, f"{self.ns}/joint_states", self._on_joint_state, 10
        )
        self.create_subscription(
            JointGroupCommand,
            f"{self.ns}/commands/joint_group",
            self._on_group_cmd,
            10,
        )
        self.create_subscription(
            JointSingleCommand,
            f"{self.ns}/commands/joint_single",
            self._on_single_cmd,
            10,
        )
        self._pub_group = self.create_publisher(
            JointGroupCommand, f"{self.ns}/commands/joint_group", 10
        )
        self._pub_single = self.create_publisher(
            JointSingleCommand, f"{self.ns}/commands/joint_single", 10
        )
        if args.gripper_action_source == "velocity":
            self.create_subscription(
                Float32,
                f"{self.ns}/{args.gripper_velocity_topic}",
                self._on_gripper_velocity,
                10,
            )
            self.get_logger().info(
                f"gripper action source=velocity "
                f"({self.ns}/{args.gripper_velocity_topic})"
            )
        if args.gripper_action_source == "target":
            self.create_subscription(
                Float32,
                f"{self.ns}/{args.gripper_target_topic}",
                self._on_gripper_target,
                10,
            )
            self.get_logger().info(
                f"gripper action source=target "
                f"({self.ns}/{args.gripper_target_topic})"
            )

        self.get_logger().info(
            f"joint bridge: ns={self.ns} socket={args.socket} "
            f"passive={args.passive} rate={args.rate} Hz "
            f"gripper_mode={args.gripper_mode} "
            f"data_units={args.data_units} "
            f"gripper_control={args.gripper_control} "
            f"open_threshold={args.gripper_open_threshold:.4f} "
            f"close_threshold={args.gripper_close_threshold:.4f} "
            f"open={args.gripper_open_pos:.4f}m close={args.gripper_close_pos:.4f}m "
            f"gripper_hold_ms={args.gripper_hold_ms:.0f} "
            f"gripper_open_confirm_ms={args.gripper_open_confirm_ms:.0f} "
            f"arm_smooth_alpha={args.smooth_alpha:.2f} "
            f"action_log={self._action_log_path or 'disabled'}"
        )
        if (
            not args.passive
            and args.gripper_action_source == "velocity"
            and args.gripper_close_threshold > 0.9
        ):
            # 连续采集数据（[-1,1] 速度）直接喂给 0/1 阈值控制时，绝大多数
            # 采样会落在死区，表现为夹爪完全不动。推理前应使用 0/1 模型。
            self.get_logger().warn(
                "gripper_action_source=velocity 但当前只有 0/1 阈值控制："
                f"落在 ({args.gripper_open_threshold:.3f}, "
                f"{args.gripper_close_threshold:.3f}) 的连续 action 会被当作死区。"
                "请使用 0/1 二值夹爪模型，或先用 finetune/relabel_gripper_binary.py "
                "把数据重标成 0/1。"
            )

    # ---------------------------------------------------------------- logging
    @staticmethod
    def _wall_stamp(now=None):
        now = time.time() if now is None else now
        return (
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
            + f".{int((now % 1) * 1000):03d}"
        )

    def _write_action_log_session(self):
        """Mark each bridge start so entries can be grouped by run."""
        if not self._action_log_path:
            return
        stamp = self._wall_stamp()
        lines = [
            "# gripper action log (open/close/hold)",
            "# format: timestamp event=open|close|hold|deadband sent=0|1 "
            "[desired=... actual=...] gripper_action=... "
            "open_threshold=... close_threshold=... "
            "[command|would_command]=... mode=... "
            "[left_finger_target|would_left_finger_target]=... "
            "reason=... since_prev_ms=... hold_remaining_ms=... "
            "open_confirm_elapsed_ms=... open_confirm_remaining_ms=... "
            "hold_ms=... open_confirm_ms=...",
            f"# session {stamp} mode={self.args.gripper_mode} "
            f"open_threshold={self.args.gripper_open_threshold:.4f} "
            f"close_threshold={self.args.gripper_close_threshold:.4f} "
            f"hold_ms={self.args.gripper_hold_ms:.0f} "
            f"open_confirm_ms={self.args.gripper_open_confirm_ms:.0f} "
            f"open={self.args.gripper_open_pos:.4f}m "
            f"close={self.args.gripper_close_pos:.4f}m",
        ]
        with self._action_log_lock:
            try:
                if self._action_log_fh is None:
                    self._action_log_fh = open(
                        self._action_log_path, "a", encoding="utf-8", buffering=1
                    )
                self._action_log_fh.write("\n".join(lines) + "\n")
            except OSError as exc:
                self.get_logger().warn(
                    f"cannot write gripper action log session header: {exc}"
                )
                self._action_log_fh = None
                self._action_log_path = ""

    # ----------------------------------------------------------------- units
    @property
    def _degrees_units(self) -> bool:
        return self.args.data_units == DATA_UNITS_DEGREES_NORMALIZED

    @property
    def _millimeter_gripper(self) -> bool:
        return self.args.data_units == DATA_UNITS_RADIANS_MILLIMETERS

    def _arm_record(self, value_rad: float) -> float:
        return rad_to_deg(value_rad) if self._degrees_units else float(value_rad)

    def _grip_record(self, finger_m: float) -> float:
        if self._degrees_units:
            return finger_to_norm(finger_m)
        if self._millimeter_gripper:
            return finger_to_mm(finger_m)
        return float(finger_m)

    def _arm_command(self, value: float) -> float:
        return deg_to_rad(value) if self._degrees_units else float(value)

    def _grip_command_to_m(self, value: float) -> float:
        if self._degrees_units:
            return norm_to_finger(value)
        if self._millimeter_gripper:
            return mm_to_finger(value)
        return float(value)

    # ----------------------------------------------------------------- ROS
    def _finger_binary(self, finger_m):
        # 1 = closed, 0 = open. URDF finger range is roughly 0.015..0.037 m.
        return 1.0 if finger_m <= self.args.finger_threshold else 0.0

    def _on_joint_state(self, msg):
        values = dict(zip(msg.name, msg.position))
        try:
            arm = [float(values[name]) for name in ARM_JOINTS]
        except KeyError:
            return

        finger = values.get("left_finger")
        if finger is None or not math.isfinite(float(finger)):
            if not self._bridge_warned_missing_finger:
                self.get_logger().warn(
                    "joint_states has no valid 'left_finger'; reusing the last "
                    "valid finger position instead of substituting the 'gripper' "
                    "motor angle (radians, wrong unit)"
                )
                self._bridge_warned_missing_finger = True
            with self._bridge_lock:
                if self._bridge_finger_m is None:
                    # Never fabricate a finger position: a wrong state[6]
                    # corrupts recordings and the continuous controllers.
                    return
                finger = float(self._bridge_finger_m)
        else:
            finger = float(finger)

        now = time.monotonic()
        with self._bridge_lock:
            self._bridge_finger_m = finger
            arm_record = [self._arm_record(v) for v in arm]
            finger_record = self._grip_record(finger)
            self._bridge_state = arm_record + [finger_record]
            self._bridge_state_t = now
            self._bridge_state_ready = True
            if not self._bridge_action_ready:
                # Start from the current pose so the first recorded action does
                # not jump from zero.
                if self.args.gripper_action_source == "target":
                    initial_grip = (
                        self._grip_record(self._gripper_target)
                        if self._gripper_target is not None
                        else finger_record
                    )
                elif self.args.gripper_action_source == "velocity":
                    initial_grip = self._gripper_vel
                else:
                    initial_grip = self._finger_binary(finger)
                self._bridge_action = list(arm_record) + [initial_grip]
                self._bridge_action_t = now
                self._bridge_action_ready = True

    def _on_gripper_velocity(self, msg):
        try:
            v = float(msg.data)
        except (TypeError, ValueError):
            return
        if not math.isfinite(v):
            return
        v = max(-1.0, min(1.0, v))
        with self._bridge_lock:
            self._gripper_vel = v
            self._gripper_vel_t = time.monotonic()
            if self._bridge_state_ready:
                # 还没收到 joint_states 时不能把 action 标成 ready：
                # 那样 _on_joint_state 的“用当前姿态初始化 6 个臂关节”分支会被跳过，
                # 录制到的首帧动作是 6 个 0，部署时会突然甩臂。
                self._bridge_action[6] = v
                self._bridge_action_t = self._gripper_vel_t
                self._bridge_action_ready = True

    def _on_gripper_target(self, msg):
        """Record the teleop's target left_finger opening (metres)."""
        try:
            target = float(msg.data)
        except (TypeError, ValueError):
            return
        if not math.isfinite(target):
            return
        # The teleop already clamps to its physical finger travel; this is a
        # defensive bound for any other publisher.
        target = max(FINGER_MIN_M, min(FINGER_MAX_M, target))
        with self._bridge_lock:
            self._gripper_target = target
            self._gripper_target_t = time.monotonic()
            if self._bridge_state_ready:
                self._bridge_action[6] = self._grip_record(target)
                self._bridge_action_t = self._gripper_target_t
                self._bridge_action_ready = True

    def _on_group_cmd(self, msg):
        if msg.name != "arm" or len(msg.cmd) < len(ARM_JOINTS):
            return
        with self._bridge_lock:
            self._bridge_action[0:6] = [
                self._arm_record(float(v)) for v in msg.cmd[:6]
            ]
            self._bridge_action_t = time.monotonic()
            self._bridge_action_ready = True

    def _on_single_cmd(self, msg):
        try:
            cmd = float(msg.cmd)
        except (TypeError, ValueError):
            return

        with self._bridge_lock:
            if msg.name == "waist":
                self._bridge_action[0] = self._arm_record(cmd)
            elif msg.name == "gripper":
                if self.args.gripper_action_source in ("velocity", "target"):
                    # 采集时夹爪动作来自 teleop/gripper_vel 或
                    # teleop/gripper_target；PWM 命令只用于物理驱动
                    return
                if cmd < -1.0:
                    self._bridge_action[6] = 1.0  # grasp / close
                elif cmd > 1.0:
                    self._bridge_action[6] = 0.0  # release / open
                # cmd == 0: driver stopped at a limit; keep the last state.
            else:
                return
            self._bridge_action_t = time.monotonic()
            self._bridge_action_ready = True

    # -------------------------------------------------------------- socket
    def start_server(self):
        path = self.args.socket
        if os.path.exists(path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(0.5)
            try:
                probe.connect(path)
            except OSError:
                pass
            else:
                probe.close()
                raise RuntimeError(
                    f"{path} 已被另一个进程监听（很可能是旧的 joint bridge），"
                    "请先停掉它再启动，否则会删掉它的 socket 并同时向驱动下发指令。"
                )
            probe.close()
            try:
                os.unlink(path)
            except OSError:
                pass

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path)
        os.chmod(path, 0o600)
        server.listen(4)
        server.settimeout(0.5)
        self._bridge_server = server
        self._socket_bound = True

        threading.Thread(target=self._accept_loop, daemon=True).start()
        threading.Thread(target=self._broadcast_loop, daemon=True).start()
        self.get_logger().info(f"listening on {path}")

    def _register_client(self, conn):
        out = queue.Queue(maxsize=CLIENT_QUEUE_DEPTH)
        with self._bridge_clients_lock:
            self._bridge_clients[conn] = out
        return out

    def _unregister_client(self, conn):
        with self._bridge_clients_lock:
            out = self._bridge_clients.pop(conn, None)
        if out is not None:
            # 唤醒发送线程；队列满时说明发送线程自己要退出，不必阻塞这里。
            try:
                out.put_nowait(None)
            except queue.Full:
                pass
        # 先 shutdown：另一个线程正卡在 sendall/recv 上时，close() 不保证唤醒它。
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            conn.close()
        except OSError:
            pass

    def _accept_loop(self):
        try:
            while not self._bridge_stop.is_set():
                try:
                    conn, _ = self._bridge_server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                conn.settimeout(IO_TIMEOUT_S)
                self.get_logger().info("LeRobot client connected")
                out = self._register_client(conn)
                threading.Thread(
                    target=self._client_loop, args=(conn,), daemon=True
                ).start()
                threading.Thread(
                    target=self._client_sender, args=(conn, out), daemon=True
                ).start()
        except Exception:
            self.get_logger().exception("accept loop crashed; clients can no longer connect")

    def _client_sender(self, conn, out):
        """独立线程发送：某个客户端卡住时只影响它自己，不阻塞广播线程。"""
        stalled_warned = False
        try:
            while not self._bridge_stop.is_set():
                try:
                    item = out.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                try:
                    conn.sendall(item)
                except socket.timeout:
                    # 客户端不再读取（界面卡死）。丢掉这一帧继续跑：内核接收缓冲
                    # 会被它自己排空，连接不能算断，不能因此把它踢掉。
                    if not stalled_warned:
                        stalled_warned = True
                        self.get_logger().warn(
                            "client 没有在读取数据，暂停向它投递帧（连接保留）"
                        )
                    continue
                except OSError:
                    self.get_logger().warn(
                        "向 client 发送失败（连接已断开），关闭该客户端"
                    )
                    break
                else:
                    stalled_warned = False
        except Exception:
            self.get_logger().exception("client sender crashed")
        finally:
            self._unregister_client(conn)

    def _client_loop(self, conn):
        buf = bytearray()
        try:
            while not self._bridge_stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > MAX_INPUT_BYTES:
                    self.get_logger().warn("client sent too much data without a newline; dropping")
                    break
                while True:
                    newline = buf.find(b"\n")
                    if newline < 0:
                        break
                    line = bytes(buf[:newline])
                    del buf[: newline + 1]
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    action = msg.get("action") if isinstance(msg, dict) else None
                    if not (isinstance(action, list) and len(action) == ACTION_DIM):
                        continue
                    try:
                        model_action = [float(v) for v in action]
                    except (TypeError, ValueError):
                        continue
                    if not all(math.isfinite(v) for v in model_action):
                        # Do not store/re-broadcast NaN/Inf: it would make the
                        # UI and JSON stream meaningless.
                        continue
                    # Record the raw client action in both modes so the panel
                    # can display the model output even during a passive
                    # Dry-run.  Never publish it in passive mode.
                    with self._bridge_lock:
                        self._bridge_model_action = model_action
                        self._bridge_model_action_t = time.monotonic()
                        self._bridge_model_action_ready = True
                    if not self.args.passive:
                        with self._deploy_lock:
                            self._publish_action(model_action)
        except Exception:
            self.get_logger().exception("client reader crashed")
        finally:
            self._unregister_client(conn)
            self.get_logger().info("LeRobot client disconnected")

    def _snapshot(self):
        now = time.monotonic()
        with self._bridge_lock:
            action = list(self._bridge_action)
            if (
                self.args.gripper_action_source == "velocity"
                and self._gripper_vel_t > 0.0
                and (now - self._gripper_vel_t) > 0.5
            ):
                action[6] = 0.0
            return {
                "t": now,
                "state": list(self._bridge_state),
                "action": action,
                "model_action": list(self._bridge_model_action),
                "state_age": (now - self._bridge_state_t) if self._bridge_state_ready else 1e9,
                "action_age": (now - self._bridge_action_t) if self._bridge_action_ready else 1e9,
                "model_action_age": (
                    (now - self._bridge_model_action_t)
                    if self._bridge_model_action_ready
                    else 1e9
                ),
            }

    def _broadcast_loop(self):
        period = 1.0 / max(1.0, float(self.args.rate))
        next_t = time.monotonic()
        while not self._bridge_stop.is_set():
            try:
                line = (
                    json.dumps(self._snapshot(), separators=(",", ":")) + "\n"
                ).encode()
            except Exception:
                self.get_logger().exception("snapshot/serialize failed")
                line = None
            if line is not None:
                with self._bridge_clients_lock:
                    clients = list(self._bridge_clients.items())
                for _conn, out in clients:
                    try:
                        out.put_nowait(line)
                    except queue.Full:
                        # 客户端排不动了：丢掉它队列里最旧的一帧、保留最新帧。
                        # 消费方（JointBridgeClient.latest / 面板）只取最新帧，
                        # 保留最新比丢新帧更正确，同时广播线程绝不因此等待。
                        try:
                            out.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            out.put_nowait(line)
                        except queue.Full:
                            pass
            # 按截止时间而不是“处理完再睡一个周期”，否则发送耗时会让实际频率低于 --rate。
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()

    # ----------------------------------------------------------- deployment
    def _send_gripper_position(self, target, action_value, now, reason):
        """Publish an absolute left_finger target as total finger separation."""
        target = float(target)
        single = JointSingleCommand()
        single.name = "gripper"
        single.cmd = 2.0 * target
        self._pub_single.publish(single)
        self._target_last_sent = target
        # Do not flood the log at 30 Hz: log on first send, every 0.5 s, or
        # when the target moves by more than 2 mm.
        if (
            self._target_last_log_cmd is None
            or abs(target - self._target_last_log_cmd) > 0.002
            or (now - self._target_last_log_t) > 0.5
        ):
            self._target_last_log_t = now
            self._target_last_log_cmd = target
            self._log_gripper_event(
                "target",
                action_value,
                None,
                2.0 * target,
                target,
                sent=True,
                reason=reason,
            )

    def _publish_gripper_target_action(self, action_value, now):
        """Continuous position control for target-position models.

        In ``degrees_normalized`` mode ``action[6]`` is [0,1] over the full
        finger travel; in legacy ``radians_meters`` mode it is metres.  The
        value is clamped, slew-limited, and sent as an absolute position.
        Out-of-range/padding values hold the measured position.  A
        contact/limit latch stops continuous pressure and is released only
        when the model asks to move away.
        """
        with self._bridge_lock:
            pos = (
                float(self._bridge_finger_m)
                if self._bridge_finger_m is not None
                else None
            )

        close_pos = float(self.args.gripper_close_pos)
        open_pos = float(self.args.gripper_open_pos)
        valid_action = True
        reason = "target"
        if self._degrees_units:
            # Normalized gripper over the full finger travel.
            if -0.05 <= float(action_value) <= 1.05:
                target = self._grip_command_to_m(action_value)
            else:
                target = pos if pos is not None else open_pos
                valid_action = False
        elif self._millimeter_gripper:
            # Native radians + millimetres contract.
            if (
                FINGER_MIN_M * 1000.0 - 1.0
                <= float(action_value)
                <= FINGER_MAX_M * 1000.0 + 1.0
            ):
                target = self._grip_command_to_m(action_value)
            else:
                target = pos if pos is not None else open_pos
                valid_action = False
        elif action_value < 0.005 or action_value > 0.08:
            # Legacy metres: padding / return-to-initial midpoint -> hold.
            target = pos if pos is not None else open_pos
            valid_action = False
        else:
            target = float(action_value)

        # Optional three-state hysteresis for continuous target models.  The
        # model often hovers near one threshold and alternates between 16 and
        # 37 mm; comparing every frame against a single threshold makes the
        # fingers chatter.  Open only above open_m, close only below close_m,
        # and hold the previous target in between.
        if self.args.gripper_hysteresis and valid_action:
            open_m = float(self.args.gripper_hysteresis_open_m)
            close_m = float(self.args.gripper_hysteresis_close_m)
            if target >= open_m:
                target = open_pos
                reason = "hysteresis_open"
            elif target <= close_m:
                target = close_pos
                reason = "hysteresis_close"
            else:
                target = (
                    self._target_requested
                    if self._target_requested is not None
                    else (pos if pos is not None else open_pos)
                )
                reason = "hysteresis_hold"
        target = min(open_pos, max(close_pos, target))

        # A new close/open request must get a fresh stall window.  Otherwise a
        # stale guard timestamp from a previous open target can latch
        # immediately when the policy first asks to close, before any close
        # command has had time to move the fingers.
        if pos is not None:
            previous = self._target_requested
            if (
                previous is None
                or abs(target - previous) > 0.005
                or (target > pos) != (previous > pos)
            ):
                self._target_guard_ref = pos
                self._target_guard_t = now
            self._target_requested = target

        gap = self._target_cmd_t is None or (now - self._target_cmd_t) > 0.5
        if gap:
            # Start from the measured opening, not the model target, so a new
            # episode cannot command an instantaneous full-travel jump.
            self._target_cmd = pos if pos is not None else target
            self._target_latched = False
            self._target_latched_pos = None
            self._target_latched_dir = 0.0
            self._target_guard_ref = pos
            self._target_guard_t = now
        else:
            max_delta = self.args.gripper_target_max_speed * max(
                0.0, now - self._target_cmd_t
            )
            prev = float(self._target_cmd)
            if target > prev:
                self._target_cmd = min(target, prev + max_delta)
            else:
                self._target_cmd = max(target, prev - max_delta)
        self._target_cmd_t = now
        cmd = float(self._target_cmd)

        if pos is not None:
            if self._target_latched:
                release = (
                    self._target_latched_dir < 0.0
                    and target > self._target_latched_pos + 0.002
                ) or (
                    self._target_latched_dir > 0.0
                    and target < self._target_latched_pos - 0.002
                )
                if not release:
                    # Keep the internal command at the contact position while
                    # latched; do not let the requested close target pull it
                    # back down and cause a brief extra squeeze on release.
                    self._target_cmd = float(self._target_latched_pos)
                    self._target_cmd_t = now
                    return
                self._target_latched = False
                self._target_latched_pos = None
                self._target_latched_dir = 0.0
                self._target_cmd = float(pos)
                self._target_cmd_t = now
                self._target_guard_ref = pos
                self._target_guard_t = now

            if self._target_guard_ref is None:
                self._target_guard_ref = pos
                self._target_guard_t = now
            elif abs(pos - self._target_guard_ref) > 0.0008:
                self._target_guard_ref = pos
                self._target_guard_t = now

            pushing = (cmd < pos - 0.0005) or (cmd > pos + 0.0005)
            if pushing and (now - self._target_guard_t) > 0.6:
                # Contact or mechanical limit: command the measured position
                # instead of the unreachable target, then latch.
                self._target_latched = True
                self._target_latched_pos = pos
                self._target_latched_dir = 1.0 if cmd > pos else -1.0
                self._target_cmd = pos
                self._target_cmd_t = now
                self._send_gripper_position(
                    pos, action_value, now, reason="contact_latch"
                )
                return
        else:
            self._target_guard_ref = None

        if (
            self._target_last_sent is None
            or abs(cmd - self._target_last_sent) > 0.00005
        ):
            self._send_gripper_position(cmd, action_value, now, reason=reason)

    def _gripper_command(self, binary):
        """Return (left_finger target or None, JointSingleCommand.cmd)."""
        if self.args.gripper_mode == "linear_position":
            # The user-facing targets are left_finger positions (the same
            # quantity as observation.state[6]).  Interbotix's linear_position
            # mode expects the distance between the two fingers, which is
            # 2 * left_finger.
            target = (
                self.args.gripper_open_pos
                if binary <= 0.0
                else self.args.gripper_close_pos
            )
            return target, 2.0 * target
        # Interbotix: negative PWM = grasp, positive PWM = release.
        return None, (
            -self.args.gripper_pwm if binary > 0.0 else self.args.gripper_pwm
        )

    def _gripper_band(self, action_value):
        """Map a raw action to 0=open, 1=close, or None=deadband."""
        if action_value <= self.args.gripper_open_threshold:
            return 0.0
        if action_value >= self.args.gripper_close_threshold:
            return 1.0
        return None

    def _log_gripper_event(
        self,
        event,
        action_value,
        binary,
        command,
        target,
        *,
        sent,
        actual=None,
        reason=None,
        since_prev_ms=None,
        remaining_ms=None,
        open_confirm_elapsed_ms=None,
        confirm_remaining_ms=None,
    ):
        """Append one line for every sent command or hold suppression."""
        stamp = self._wall_stamp()
        parts = [stamp, f"event={event}", f"sent={1 if sent else 0}"]
        if not sent:
            if binary is None:
                parts.append("desired=none")
            else:
                parts.append(f"desired={'close' if binary > 0.0 else 'open'}")
            if actual is None:
                parts.append("actual=none")
            else:
                parts.append(f"actual={'close' if actual > 0.0 else 'open'}")
        parts += [
            f"gripper_action={action_value:.6f}",
            f"open_threshold={self.args.gripper_open_threshold:.4f}",
            f"close_threshold={self.args.gripper_close_threshold:.4f}",
        ]
        if command is not None:
            if sent:
                parts.append(f"command={command:.6f}")
            else:
                parts.append(f"would_command={command:.6f}")
        parts.append(f"mode={self.args.gripper_mode}")
        if target is not None:
            key = "left_finger_target" if sent else "would_left_finger_target"
            parts.append(f"{key}={target:.4f}")
        if reason is not None:
            parts.append(f"reason={reason}")
        if since_prev_ms is not None:
            parts.append(f"since_prev_ms={since_prev_ms:.0f}")
        if remaining_ms is not None:
            parts.append(f"hold_remaining_ms={remaining_ms:.0f}")
        if open_confirm_elapsed_ms is not None:
            parts.append(
                f"open_confirm_elapsed_ms={open_confirm_elapsed_ms:.0f}"
            )
        if confirm_remaining_ms is not None:
            parts.append(
                f"open_confirm_remaining_ms={confirm_remaining_ms:.0f}"
            )
        parts.append(f"hold_ms={self.args.gripper_hold_ms:.0f}")
        parts.append(
            f"open_confirm_ms={self.args.gripper_open_confirm_ms:.0f}"
        )
        line = " ".join(parts)

        if self._action_log_path:
            with self._action_log_lock:
                try:
                    if self._action_log_fh is None:
                        self._action_log_fh = open(
                            self._action_log_path, "a", encoding="utf-8", buffering=1
                        )
                    self._action_log_fh.write(line + "\n")
                except OSError as exc:
                    self.get_logger().warn(
                        f"cannot write gripper action log: {exc}"
                    )
                    self._action_log_fh = None
                    self._action_log_path = ""
        self.get_logger().info(line)

    def _send_gripper_command(self, binary, action_value, target, command, now):
        single = JointSingleCommand()
        single.name = "gripper"
        single.cmd = command
        self._pub_single.publish(single)

        previous_t = self._bridge_last_gripper_cmd_t
        since_prev_ms = (
            (now - previous_t) * 1000.0 if previous_t is not None else None
        )
        self._log_gripper_event(
            "close" if binary > 0.0 else "open",
            action_value,
            binary,
            command,
            target,
            sent=True,
            reason="initial" if previous_t is None else "switch",
            since_prev_ms=since_prev_ms,
        )
        self._bridge_last_gripper_binary = binary
        self._bridge_last_gripper_cmd_t = now
        self._bridge_blocked_gripper_binary = None
        self._bridge_blocked_reason = None
        self._gripper_open_request_start = None
        if binary <= 0.0:
            self._threshold_close_latched = False
            self._threshold_close_since = None
            self._threshold_close_ref_pos = None

    def _filter_gripper_action(self, value, now):
        """Moving-average filter the raw gripper action over the window.

        A mean (not a median) is deliberate: a policy alternating between
        0 and 1 every frame averages to 0.5, which falls in the deadband and
        keeps the current state instead of flipping on every sample.
        """
        window_s = float(self.args.gripper_action_window_ms) / 1000.0
        if window_s <= 0.0:
            return value
        hist = self._gripper_action_hist
        if hist and (now - hist[-1][0]) > 2.0:
            # Episode/pause gap: do not mix old and new runs.
            hist.clear()
        cutoff = now - window_s
        while hist and hist[0][0] < cutoff:
            hist.popleft()
        hist.append((now, float(value)))
        return sum(v for _, v in hist) / len(hist)

    def _latest_finger_pos(self):
        with self._bridge_lock:
            if self._bridge_finger_m is None:
                return None
            return float(self._bridge_finger_m)

    def _threshold_contact_guard(self, binary, action_value, now):
        """Stop pressing when a close command has stalled against an object.

        Returns True when the close command should be suppressed: the gripper
        target has been snapped to the measured finger position and latched
        until an open command arrives.  This prevents ID9 from holding torque
        against a grasped object until it reports 0x20 overload.
        """
        if binary is None or binary <= 0.0:
            return False
        if self._threshold_close_latched:
            return True
        if self._bridge_last_gripper_binary != 1.0:
            return False
        pos = self._latest_finger_pos()
        if pos is None:
            return False
        if self._threshold_close_since is None:
            self._threshold_close_since = now
            self._threshold_close_ref_pos = pos
            return False
        if abs(pos - self._threshold_close_ref_pos) > 0.0008:
            # Still moving: restart the stall timer from this position.
            self._threshold_close_since = now
            self._threshold_close_ref_pos = pos
            return False
        if (now - self._threshold_close_since) < 0.6:
            return False

        # Stalled against an object or the mechanical limit: hold current
        # position instead of continuing toward the close target.
        self._threshold_close_latched = True
        hold_cmd = (
            2.0 * pos if self.args.gripper_mode == "linear_position" else 0.0
        )
        self._pub_single.publish(
            JointSingleCommand(name="gripper", cmd=hold_cmd)
        )
        self.get_logger().warn(
            "夹紧接触/堵转，停止加压并锁住 "
            f"(pos={pos:.4f}, hold_cmd={hold_cmd:.4f})"
        )
        self._log_gripper_event(
            "hold",
            action_value,
            1.0,
            hold_cmd,
            pos,
            sent=True,
            reason="contact_latch",
        )
        return True

    def _publish_action(self, action):
        try:
            vec = [float(v) for v in action]
        except (TypeError, ValueError):
            return
        # inf 也必须在下发前挡掉：它会一路传到驱动，把关节目标变成非法值。
        if not all(math.isfinite(v) for v in vec):
            return

        arm_cmd = [self._arm_command(v) for v in vec[0:6]]
        alpha = float(self.args.smooth_alpha)
        now = time.monotonic()
        if alpha < 1.0:
            # First-order low-pass on the six arm targets.  A long gap (new
            # episode, pause, return-to-initial) re-seeds the filter instead
            # of dragging the old target across the discontinuity.
            if self._smooth_arm is None or (now - self._last_action_t) > 0.5:
                self._smooth_arm = list(arm_cmd)
            else:
                self._smooth_arm = [
                    alpha * new + (1.0 - alpha) * old
                    for new, old in zip(arm_cmd, self._smooth_arm)
                ]
            arm_cmd = list(self._smooth_arm)
            self._last_action_t = now
        else:
            self._smooth_arm = list(arm_cmd)
            self._last_action_t = now

        group = JointGroupCommand()
        group.name = "arm"
        group.cmd = arm_cmd
        self._pub_group.publish(group)

        if self.args.gripper_control == "target":
            self._publish_gripper_target_action(vec[6], now)
            return

        grip = self._filter_gripper_action(vec[6], now)
        binary = self._gripper_band(grip)
        last_binary = self._bridge_last_gripper_binary
        if self._threshold_contact_guard(binary, grip, now):
            return
        if binary is None:
            # Keep the current gripper state for values outside both bands.
            # A deadband sample is not an open request, so it breaks the
            # continuous-open confirmation window.
            self._gripper_open_request_start = None
            if not self._deadband_logged:
                self._deadband_logged = True
                self._log_gripper_event(
                    "deadband",
                    grip,
                    None,
                    None,
                    None,
                    sent=False,
                    actual=last_binary,
                    reason="deadband",
                )
            return
        if binary != last_binary:
            self._deadband_logged = False
        target, command = self._gripper_command(binary)
        if last_binary is None:
            # First command after startup: no previous state to hold.
            self._send_gripper_command(binary, grip, target, command, now)
        elif binary == last_binary:
            # A single opposite frame breaks the sustained-open confirmation.
            self._gripper_open_request_start = None
        else:
            elapsed_ms = (
                (now - self._bridge_last_gripper_cmd_t) * 1000.0
                if self._bridge_last_gripper_cmd_t is not None
                else float("inf")
            )
            hold_ms = float(self.args.gripper_hold_ms)
            open_confirm_ms = float(self.args.gripper_open_confirm_ms)
            hold_elapsed = elapsed_ms >= hold_ms
            reason = None
            remaining_ms = None
            confirm_elapsed_ms = None
            confirm_remaining_ms = None

            if last_binary > 0.0 and binary <= 0.0:
                # Closed -> open: require a sustained open request.  This is
                # the closed latch that prevents a flapping policy action from
                # reopening the gripper every hold window.
                if self._gripper_open_request_start is None:
                    self._gripper_open_request_start = now
                confirm_elapsed_ms = (
                    (now - self._gripper_open_request_start) * 1000.0
                )
                if hold_elapsed and confirm_elapsed_ms >= open_confirm_ms:
                    self._send_gripper_command(
                        binary, grip, target, command, now
                    )
                else:
                    reason = "open_confirm" if hold_elapsed else "hold"
                    if hold_elapsed:
                        confirm_remaining_ms = max(
                            0.0, open_confirm_ms - confirm_elapsed_ms
                        )
                    else:
                        remaining_ms = max(0.0, hold_ms - elapsed_ms)
            else:
                # Open -> close: only the minimum hold applies.
                self._gripper_open_request_start = None
                if hold_elapsed:
                    self._send_gripper_command(
                        binary, grip, target, command, now
                    )
                else:
                    reason = "hold"
                    remaining_ms = max(0.0, hold_ms - elapsed_ms)

            if reason is not None and (
                binary != self._bridge_blocked_gripper_binary
                or reason != self._bridge_blocked_reason
            ):
                # Record only the first blocked attempt for each reason;
                # otherwise a 30 Hz action stream would flood the log.
                self._bridge_blocked_gripper_binary = binary
                self._bridge_blocked_reason = reason
                self._log_gripper_event(
                    "hold",
                    grip,
                    binary,
                    command,
                    target,
                    sent=False,
                    actual=last_binary,
                    reason=reason,
                    remaining_ms=remaining_ms,
                    open_confirm_elapsed_ms=confirm_elapsed_ms,
                    confirm_remaining_ms=confirm_remaining_ms,
                )

    def stop(self):
        self._bridge_stop.set()
        if self._bridge_server is not None:
            try:
                self._bridge_server.close()
            except OSError:
                pass
        with self._bridge_clients_lock:
            clients = list(self._bridge_clients)
            self._bridge_clients.clear()
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        if self._socket_bound:
            self._socket_bound = False
            try:
                os.unlink(self.args.socket)
            except OSError:
                pass
        with self._action_log_lock:
            if self._action_log_fh is not None:
                try:
                    self._action_log_fh.close()
                except OSError:
                    pass
                self._action_log_fh = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", default="/tmp/wx250s.sock")
    parser.add_argument("--namespace", default="/wx250s")
    parser.add_argument("--rate", type=float, default=100.0)
    parser.add_argument(
        "--passive",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="passive (recording) mode; use --passive=false for deployment",
    )
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.30,
        help=(
            "EMA low-pass coefficient for the six arm targets: "
            "1.0 disables smoothing; smaller values are smoother but add lag "
            "(default: 0.30 at 30 Hz)"
        ),
    )
    parser.add_argument(
        "--gripper-pwm",
        type=float,
        default=250.0,
        help="gripper effort magnitude (Interbotix default 250 = 50%% pressure)",
    )
    parser.add_argument(
        "--gripper-action-source",
        choices=("binary", "velocity", "target"),
        default="binary",
        help=(
            "binary: gripper action is 0/1 derived from PWM commands; "
            "velocity: continuous [-1,1] from teleop/gripper_vel; "
            "target: continuous left_finger target [m] from teleop/gripper_target "
            "(default: binary)"
        ),
    )
    parser.add_argument(
        "--gripper-velocity-topic",
        default="teleop/gripper_vel",
        help="Float32 topic (relative to namespace) publishing gripper velocity",
    )
    parser.add_argument(
        "--gripper-target-topic",
        default="teleop/gripper_target",
        help="Float32 topic (relative to namespace) publishing target left_finger opening [m]",
    )
    parser.add_argument(
        "--gripper-mode",
        choices=("pwm", "linear_position"),
        default=None,
        help=(
            "pwm: legacy effort command; linear_position: send a joint position "
            "command in metres (requires the driver's gripper mode to be "
            "linear_position). Required in active mode; passive mode defaults "
            "to pwm (no gripper command is sent)."
        ),
    )
    parser.add_argument(
        "--gripper-open-threshold",
        type=float,
        default=0.1,
        help="action <= this value means open (default: 0.1)",
    )
    parser.add_argument(
        "--gripper-close-threshold",
        type=float,
        default=0.5,
        help="action >= this value means close (default: 0.5 for 0/1 models)",
    )
    parser.add_argument(
        "--gripper-hold-ms",
        type=float,
        default=400.0,
        help=(
            "minimum time in milliseconds between two gripper direction "
            "changes; 0 disables the hold (default: 400)"
        ),
    )
    parser.add_argument(
        "--gripper-open-confirm-ms",
        type=float,
        default=800.0,
        help=(
            "after a close, the open request must remain continuously "
            "present for this many milliseconds before the gripper may "
            "reopen; 0 disables the closed latch (default: 800)"
        ),
    )
    parser.add_argument(
        "--gripper-action-window-ms",
        type=float,
        default=300.0,
        help=(
            "moving-average window for the raw gripper action (default 300 ms); "
            "0 disables the filter"
        ),
    )
    parser.add_argument(
        "--gripper-action-log",
        "--gripper-close-log",
        dest="gripper_action_log",
        default=os.path.expanduser(
            "~/.local/state/evo1/gripper_close_actions.log"
        ),
        help=(
            "append detailed open/close/hold lines to this file; set empty "
            "string to disable file logging"
        ),
    )
    parser.add_argument(
        "--data-units",
        choices=DATA_UNITS_CHOICES,
        default="radians_meters",
        help=(
            "Dataset/socket contract: radians_meters (legacy) or "
            "degrees_normalized (arm in degrees, gripper in [0,1]). "
            "The driver always receives radians and total finger gap."
        ),
    )
    parser.add_argument(
        "--gripper-control",
        choices=("threshold", "target"),
        default="threshold",
        help=(
            "threshold: 0/1 action -> open/close positions (legacy models); "
            "target: action[6] is an absolute left_finger target in metres "
            "(target-position models). Default: threshold"
        ),
    )
    parser.add_argument(
        "--gripper-target-max-speed",
        type=float,
        default=0.05,
        help=(
            "maximum left_finger slew rate in target mode [m/s] "
            "(default: 0.05; full 21 mm travel takes ~0.42 s)"
        ),
    )
    parser.add_argument(
        "--gripper-hysteresis",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help=(
            "target mode only: open above --gripper-hysteresis-open-m, "
            "close below --gripper-hysteresis-close-m, hold in between"
        ),
    )
    parser.add_argument(
        "--gripper-hysteresis-open-m",
        type=float,
        default=0.030,
        help="left_finger open threshold for hysteresis [m] (default 0.030)",
    )
    parser.add_argument(
        "--gripper-hysteresis-close-m",
        type=float,
        default=0.018,
        help="left_finger close threshold for hysteresis [m] (default 0.018)",
    )
    parser.add_argument(
        "--gripper-open-pos",
        type=float,
        default=FINGER_MAX_M,
        help="left_finger target [m] for open (linear_position mode)",
    )
    parser.add_argument(
        "--gripper-close-pos",
        type=float,
        default=FINGER_MIN_M,
        help="left_finger target [m] for close (linear_position mode)",
    )
    parser.add_argument(
        "--finger-threshold",
        type=float,
        default=0.026,
        help="left_finger threshold [m]; <= threshold means closed",
    )
    args = parser.parse_args()
    if args.gripper_mode is None:
        if args.passive:
            # No command is published in passive mode; this only affects logs.
            args.gripper_mode = "pwm"
        else:
            # Guessing here used to send PWM effort values into a driver that
            # was configured for linear_position, producing an invalid target.
            parser.error(
                "--gripper-mode is required when --passive=false "
                "(pwm|linear_position)"
            )
    if not (0.0 < args.smooth_alpha <= 1.0):
        parser.error("--smooth-alpha must satisfy 0 < alpha <= 1")
    if not (
        args.gripper_open_threshold < args.gripper_close_threshold
    ):
        parser.error(
            "--gripper-open-threshold must be less than "
            "--gripper-close-threshold"
        )
    if not (0.0 <= args.gripper_hold_ms <= 10000.0):
        parser.error("--gripper-hold-ms must satisfy 0 <= hold_ms <= 10000")
    if not (0.0 <= args.gripper_open_confirm_ms <= 10000.0):
        parser.error(
            "--gripper-open-confirm-ms must satisfy 0 <= confirm_ms <= 10000"
        )
    if not (0.0 <= args.gripper_action_window_ms <= 5000.0):
        parser.error(
            "--gripper-action-window-ms must satisfy 0 <= window_ms <= 5000"
        )
    if args.gripper_mode == "linear_position" and not (
        0.01 <= args.gripper_close_pos < args.gripper_open_pos <= 0.04
    ):
        parser.error(
            "linear_position requires 0.01 <= --gripper-close-pos "
            "< --gripper-open-pos <= 0.04 m (left-finger travel)"
        )
    if args.gripper_control == "target" and args.gripper_mode != "linear_position":
        parser.error(
            "--gripper-control=target requires --gripper-mode=linear_position"
        )
    if not (0.001 <= args.gripper_target_max_speed <= 0.5):
        parser.error(
            "--gripper-target-max-speed must satisfy 0.001 <= speed <= 0.5 m/s"
        )
    if args.gripper_hysteresis:
        if args.gripper_control != "target":
            parser.error(
                "--gripper-hysteresis requires --gripper-control=target"
            )
        if not (
            0.010
            <= args.gripper_hysteresis_close_m
            < args.gripper_hysteresis_open_m
            <= 0.040
        ):
            parser.error(
                "hysteresis requires 0.010 <= close_m < open_m <= 0.040"
            )
    rclpy.init()
    node = JointBridge(args)
    try:
        node.start_server()
    except (OSError, RuntimeError) as exc:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        parser.error(f"cannot start the socket server: {exc}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # 收到 SIGTERM 时 rclpy 的 wait set 会因 context 失效抛 RCLError，
        # 这是正常退出路径；context 仍然有效时才是真的异常，继续抛出。
        if rclpy.ok():
            raise
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

