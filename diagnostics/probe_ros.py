#!/usr/bin/env python3
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from interbotix_xs_msgs.srv import RegisterValues

rclpy.init()
node = Node("probe")
state = {"count": 0, "last": None}


def cb(msg):
    state["count"] += 1
    state["last"] = (msg.header.stamp.sec, msg.header.stamp.nanosec)


node.create_subscription(JointState, "/wx250s/joint_states", cb, 10)
t0 = time.time()
while time.time() - t0 < 3.0:
    rclpy.spin_once(node, timeout_sec=0.05)
print(f"3 秒收到 joint_states: {state['count']} 条 (~{state['count']/3:.0f} Hz)")

cli = node.create_client(RegisterValues, "/wx250s/get_motor_registers")
print("服务可用:", cli.wait_for_service(timeout_sec=3.0))
req = RegisterValues.Request()
req.cmd_type = "single"
req.name = "waist"
req.reg = "Present_Temperature"
t0 = time.time()
fut = cli.call_async(req)
rclpy.spin_until_future_complete(node, fut, timeout_sec=8.0)
print(f"服务耗时: {time.time()-t0:.2f}s")
print("响应:", fut.result() if fut.done() else "超时无响应")
node.destroy_node()
rclpy.shutdown()
