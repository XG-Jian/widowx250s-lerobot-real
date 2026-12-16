#!/usr/bin/env python3
"""Standalone gripper test.

Sends PWM commands only when the gripper is actually in PWM mode (16).
If the driver is configured with Interbotix's linear_position mode (the
collection/inference configs in this repo), it sends position commands
instead: cmd is the total finger separation in metres, so 0.074 = open
(left_finger 0.037 m) and 0.032 = closed (left_finger 0.016 m).

Run only while the teleop/inference stacks are stopped.
"""
import time

import rclpy
from interbotix_xs_msgs.msg import JointSingleCommand
from interbotix_xs_msgs.srv import RegisterValues
from rclpy.node import Node
from sensor_msgs.msg import JointState

rclpy.init()
node = Node("gripper_test")
state = {}


def js_cb(msg):
    state.update(dict(zip(msg.name, msg.position)))


node.create_subscription(JointState, "/wx250s/joint_states", js_cb, 10)
cli = node.create_client(RegisterValues, "/wx250s/get_motor_registers")
pub = node.create_publisher(JointSingleCommand, "/wx250s/commands/joint_single", 10)


def spin(sec):
    end = time.time() + sec
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.02)


def read(reg):
    if not cli.wait_for_service(timeout_sec=2.0):
        print("错误：/wx250s/get_motor_registers 服务不可用（驱动没启动？）")
        return None
    req = RegisterValues.Request()
    req.cmd_type = "single"
    req.name = "gripper"
    req.reg = reg
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
    try:
        resp = fut.result()
    except Exception as exc:  # noqa: BLE001
        print(f"读取 {reg} 失败：{exc}")
        return None
    return list(resp.values) if resp is not None else None


def command(value, sec):
    pub.publish(JointSingleCommand(name="gripper", cmd=float(value)))
    spin(sec)
    return read("Present_PWM"), read("Present_Position")


spin(1.0)
if not cli.wait_for_service(timeout_sec=3.0):
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit("错误：/wx250s/get_motor_registers 服务不可用，请先启动驱动。")
mode_res = read("Operating_Mode")
mode = mode_res[0] if mode_res else None
print(
    "初始: finger =", state.get("left_finger"),
    "| Pos =", read("Present_Position"),
    "| PWM =", read("Present_PWM"),
    "| Torque =", read("Torque_Enable"),
    "| Mode =", mode,
)

if mode == 16:
    print("检测到 PWM 模式，发送 ±250（测试后回到 stop=0）")
    for value in (250.0, -250.0):
        pwm, pos = command(value, 1.0)
        print(f"命令 {value:+.0f}: 电机 Pos = {pos}, PWM = {pwm}, "
              f"finger = {state.get('left_finger')}")
    pub.publish(JointSingleCommand(name="gripper", cmd=0.0))
    spin(0.3)
else:
    print(
        f"当前不是 PWM 模式（Operating_Mode={mode}），改用位置命令："
        "0.074 m 张开 / 0.032 m 夹紧（总指距），最后回到张开"
    )
    for value in (0.074, 0.032, 0.074):
        pwm, pos = command(value, 1.0)
        print(f"命令 {value:.3f} m: 电机 Pos = {pos}, PWM = {pwm}, "
              f"finger = {state.get('left_finger')}")

node.destroy_node()
rclpy.shutdown()
print("完成")
