#!/usr/bin/env python3

# Copyright 2022 Trossen Robotics
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#    * Redistributions of source code must retain the above copyright
#      notice, this list of conditions and the following disclaimer.
#
#    * Redistributions in binary form must reproduce the above copyright
#      notice, this list of conditions and the following disclaimer in the
#      documentation and/or other materials provided with the distribution.
#
#    * Neither the name of the copyright holder nor the names of its
#      contributors may be used to endorse or promote products derived from
#      this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import argparse
import copy
import sys
from threading import Lock
import time

from interbotix_common_modules.common_robot.robot import (robot_shutdown, robot_startup)
from interbotix_common_modules.angle_manipulation import angle_manipulation as ang
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from interbotix_xs_msgs.msg import ArmJoy
from sensor_msgs.msg import Joy as JoyMsg
from std_msgs.msg import Float32, Int32
import numpy as np
import rclpy
from rclpy.utilities import remove_ros_args


class XSArmRobot(InterbotixManipulatorXS):
    """
    Processes incoming ArmJoy messages and outputs robot commands.

    The XSArmRobot class is responsible for reading in ArmJoy messages and sending
    joint and gripper commands to the xs_sdk node; while the `waist` joint can be
    directly controlled via the PS3/PS4 joystick, other buttons allow position-ik to be
    performed using all the arm joints.
    """

    waist_step = 0.01
    rotate_step = 0.02
    translate_step = 0.005
    gripper_pressure_step = 0.125
    # --- 方案3：Y/A 按键 -> 夹爪位置控制 ---
    # Y（PS4 △ / Xbox Y，button 3）= 张开到 gripper_pos_max，
    # A（PS4 × / Xbox A，button 0）= 闭合到 gripper_pos_min。
    # 按一次直接下发绝对目标位置，松开后保持；堵转时锁存到实测位置。
    gripper_open_button = 3
    gripper_close_button = 0
    gripper_pos_min = 0.0160        # 闭合极限（与推理侧 16 mm 对齐）
    gripper_pos_max = 0.0370        # 张开极限（left_finger）
    gripper_stall_time = 0.5        # 堵转判定时间 s
    gripper_stall_eps = 0.0002      # 位置变化阈值 m
    gripper_pwm_min = 150           # 旧 PWM 模式回退用
    gripper_pwm_max = 350
    current_loop_rate = 30
    waist_loop_rate = 30
    current_torque_status = True
    current_gripper_pressure = 0.5
    loop_rates = {'coarse': 30, 'fine': 30}
    joy_msg = ArmJoy()
    joy_mutex = Lock()

    def __init__(self, pargs, args=None):
        InterbotixManipulatorXS.__init__(
            self,
            robot_model=pargs.robot_model,
            robot_name=pargs.robot_name,
            moving_time=0.2,
            accel_time=0.1,
            args=args,
        )
        self.rate = self.core.get_node().create_rate(self._base_loop_rate())
        self.num_joints = self.arm.group_info.num_joints
        self.waist_index = self.arm.group_info.joint_names.index('waist')
        self.waist_ll = self.arm.group_info.joint_lower_limits[self.waist_index]
        self.waist_ul = self.arm.group_info.joint_upper_limits[self.waist_index]
        self.T_sy = np.identity(4)
        self.T_yb = np.identity(4)
        self.ee_blocked = False
        self.waist_target = None
        self.waist_active = False
        self.update_T_yb()
        self.core.get_node().create_subscription(
            ArmJoy,
            'commands/joy_processed',
            self.joy_control_cb,
            10,
        )
        self.pub_loop_rate = self.core.get_node().create_publisher(
            Int32,
            'teleop/loop_rate',
            10,
        )
        self.sub_loop_rate_cmd = self.core.get_node().create_subscription(
            Int32,
            'teleop/loop_rate_cmd',
            self.loop_rate_cmd_cb,
            10,
        )
        self.pub_waist_loop_rate = self.core.get_node().create_publisher(
            Int32,
            'teleop/waist_loop_rate',
            10,
        )
        self.pub_gripper_pressure = self.core.get_node().create_publisher(
            Int32,
            'teleop/gripper_pressure',
            10,
        )
        self.sub_waist_loop_rate_cmd = self.core.get_node().create_subscription(
            Int32,
            'teleop/waist_loop_rate_cmd',
            self.waist_loop_rate_cmd_cb,
            10,
        )
        # Y/A 夹爪位置：订阅原始 /joy 按键，发布目标开度给关节桥
        self.gripper_vel = 0.0
        self._gripper_pwm_cmd = 0.0
        self._gripper_target = None      # 目标 left_finger 位置（米）
        self._gripper_sent = None        # 已下发的位置
        self._gripper_last_pos = None    # 上一帧实测位置
        self._gripper_last_pos_t = 0.0   # 上一次位置变化时刻
        self._gripper_last_t = None      # 上一帧积分时刻
        # 堵转/限位后锁存，直到松开按键或反向，避免持续顶住 ID9 过载。
        self._gripper_stall_latched = False
        self._gripper_stall_dir = 0.0
        # 上一帧 Y/A 按键状态，用于检测按下沿（位置控制：按一次到端点）。
        self._gripper_btn_prev = (False, False)
        self.pub_gripper_vel = self.core.get_node().create_publisher(
            Float32,
            'teleop/gripper_vel',
            10,
        )
        # Target left_finger opening (metres).  This is the value recorded as
        # action[6] when the bridge runs with --gripper-action-source target.
        self.pub_gripper_target = self.core.get_node().create_publisher(
            Float32,
            'teleop/gripper_target',
            10,
        )
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        joy_qos = QoSProfile(
            depth=20,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self._joy_msg_count = 0
        self.sub_joy_raw = self.core.get_node().create_subscription(
            JoyMsg,
            'commands/joy_raw',
            self.joy_raw_cb,
            joy_qos,
        )
        self.tmr_loop_rate = self.core.get_node().create_timer(
            0.5,
            self.publish_loop_rate,
        )
        time.sleep(0.5)
        self.core.get_node().loginfo('Ready to receive processed joystick commands.')

    def _base_loop_rate(self) -> float:
        """The driver loop must be fast enough for both the arm and the waist."""
        return max(float(self.current_loop_rate), float(self.waist_loop_rate))

    def publish_loop_rate(self) -> None:
        """Publish the current control loop rates and gripper pressure."""
        self.pub_loop_rate.publish(Int32(data=int(self.current_loop_rate)))
        self.pub_waist_loop_rate.publish(Int32(data=int(self.waist_loop_rate)))
        self.pub_gripper_pressure.publish(
            Int32(data=int(round(self.current_gripper_pressure * 100))))

    def loop_rate_cmd_cb(self, msg: Int32) -> None:
        """Set the arm speed level from a dashboard command (1-100)."""
        rate = max(1, min(100, int(msg.data)))
        if rate != int(self.current_loop_rate):
            self.update_speed(rate)
            self.core.get_node().loginfo(f'Arm speed level set to {rate}.')

    def waist_loop_rate_cmd_cb(self, msg: Int32) -> None:
        """Set the waist speed level from a dashboard command (1-100)."""
        rate = max(1, min(100, int(msg.data)))
        if rate != int(self.waist_loop_rate):
            self.waist_loop_rate = rate
            self.rate = self.core.get_node().create_rate(self._base_loop_rate())
            self.core.get_node().loginfo(f'Waist speed level set to {rate}.')

    def start_robot(self) -> None:
        try:
            robot_startup()
            last_arm = 0.0
            last_waist = 0.0
            while rclpy.ok():
                now = time.monotonic()
                arm_due = (now - last_arm) >= (1.0 / float(self.current_loop_rate))
                waist_due = (now - last_waist) >= (1.0 / float(self.waist_loop_rate))
                if arm_due or waist_due:
                    self.controller(arm_due=arm_due, waist_due=waist_due)
                    if arm_due:
                        last_arm = now
                    if waist_due:
                        last_waist = now
                self.rate.sleep()
        except KeyboardInterrupt:
            robot_shutdown()

    def update_speed(self, loop_rate: float) -> None:
        """
        Update the arm command rate / speed level.

        :param loop_rate: desired command rate (1-100)
        """
        self.current_loop_rate = loop_rate
        self.rate = self.core.get_node().create_rate(self._base_loop_rate())
        self.core.get_node().loginfo(f'Current arm speed level is {self.current_loop_rate}.')

    def update_T_yb(self) -> None:
        """Calculate the pose of the end-effector w.r.t. T_y."""
        T_sb = self.arm.get_ee_pose_command()
        rpy = ang.rotation_matrix_to_euler_angles(T_sb[:3, :3])
        self.T_sy[:2, :2] = ang.yaw_to_rotation_matrix(rpy[2])
        self.T_yb = np.dot(ang.trans_inv(self.T_sy), T_sb)

    def update_gripper_pressure(self, gripper_pressure: float) -> None:
        """
        Update gripper pressure.

        :param gripper_pressure: desired gripper pressure from 0 - 1
        """
        self.current_gripper_pressure = gripper_pressure
        self.gripper.set_pressure(self.current_gripper_pressure)
        self.core.get_node().loginfo(
            f'Gripper pressure is at {self.current_gripper_pressure * 100.0:.2f}%.'
        )

    def joy_raw_cb(self, msg: JoyMsg) -> None:
        """Y/A 位置控制：按下沿直接命令夹爪到张开/闭合目标位置。"""
        axes = list(msg.axes)
        buttons = list(msg.buttons)

        def pressed(index: int) -> bool:
            return index < len(buttons) and bool(buttons[index])

        self._joy_msg_count = getattr(self, '_joy_msg_count', 0) + 1
        open_pressed = pressed(self.gripper_open_button)
        close_pressed = pressed(self.gripper_close_button)
        prev_open, prev_close = self._gripper_btn_prev

        # 位置控制：只在按下的瞬间下发端点目标；松开后保持当前位置。
        if open_pressed and not prev_open:
            self._set_gripper_target(self.gripper_pos_max, reason='Y/△')
        if close_pressed and not prev_close:
            self._set_gripper_target(self.gripper_pos_min, reason='A/×')
        self._gripper_btn_prev = (open_pressed, close_pressed)

        # 速度接口保留为 0，实际动作由 target 位置决定。
        self.gripper_vel = 0.0
        # 每秒写一条到调试文件：确认消息在持续到达、按键在变
        now_t = time.monotonic()
        if now_t - getattr(self, '_joy_dbg_t', 0.0) > 1.0:
            self._joy_dbg_t = now_t
            self._dbg(
                f'JOY count={self._joy_msg_count} '
                f'buttons={[i for i, b in enumerate(buttons) if b]} '
                f'axes={[round(float(a), 2) for a in axes]} '
                f'target={self._gripper_target}')
            self._joy_msg_count = 0

        # 前 3 条打印一次原始按键，确认订阅与键号
        if getattr(self, '_joy_raw_seen', 0) < 3:
            self._joy_raw_seen = getattr(self, '_joy_raw_seen', 0) + 1
            self.core.get_node().loginfo(
                f'joy_raw buttons={[i for i, b in enumerate(buttons) if b]} '
                f'axes={[round(float(a), 2) for a in axes]} '
                f'open_button={self.gripper_open_button} '
                f'close_button={self.gripper_close_button} '
                f'target={self._gripper_target}')

    def _dbg(self, text: str) -> None:
        """把夹爪调试信息直接写文件，避免终端刷屏找不到。"""
        try:
            with open('/tmp/xsarm_gripper_debug.log', 'a') as fp:
                fp.write(time.strftime('%H:%M:%S') + ' ' + text + '\n')
        except Exception:
            pass

    def _finger_pos(self):
        """读取当前 left_finger 位置（米）；取不到返回 None。"""
        try:
            idx = self.core.js_index_map.get('left_finger')
            if idx is None or self.core.joint_states is None:
                return None
            return float(self.core.joint_states.position[idx])
        except Exception:
            return None

    def _send_gripper_target(self) -> None:
        """按两指间距下发位置指令（Interbotix 接口要求总间距 = 2×left_finger）。"""
        if self._gripper_sent is not None and abs(
                self._gripper_target - self._gripper_sent) < 0.0001:
            self._dbg(f'skip send target={self._gripper_target:.4f} '
                      f'sent={self._gripper_sent:.4f}')
            return
        self.core.robot_write_joint_command(
            'gripper', 2.0 * float(self._gripper_target))
        self._gripper_sent = float(self._gripper_target)
        self._publish_gripper_target()
        self._dbg(f'SEND separation={2.0 * self._gripper_target:.4f} '
                  f'left={self._gripper_target:.4f}')
        now = time.monotonic()
        if now - getattr(self, '_gripper_cmd_dbg_t', 0.0) > 0.5:
            self._gripper_cmd_dbg_t = now
            self.core.get_node().loginfo(
                f'gripper cmd sent: separation={2.0 * self._gripper_target:.4f} '
                f'(left_finger={self._gripper_target:.4f})')

    def _publish_gripper_target(self) -> None:
        """Publish the current target opening (left_finger, metres)."""
        if self._gripper_target is None:
            return
        self.pub_gripper_target.publish(
            Float32(data=float(self._gripper_target)))

    def _set_gripper_target(self, target: float, reason: str = '') -> None:
        """Set an absolute left_finger target (metres) and send it once."""
        if not self.current_torque_status:
            return
        target = min(self.gripper_pos_max,
                     max(self.gripper_pos_min, float(target)))
        self._gripper_target = target
        self._gripper_stall_latched = False
        self._gripper_stall_dir = 0.0
        self._gripper_last_pos = None
        self._gripper_last_pos_t = time.monotonic()
        # Force the command even if it equals the previous target (e.g. after
        # a reboot or after the stall latch moved the target to measured).
        self._gripper_sent = None
        self._send_gripper_target()
        self.core.get_node().loginfo(
            f"gripper position target={target:.4f} m "
            f"(separation={2.0 * target:.4f} m) from {reason or 'button'}"
        )

    def apply_gripper_position(self) -> None:
        """Hold the absolute gripper target and stop pushing at contact."""
        now = time.monotonic()
        pos = self._finger_pos()
        self.pub_gripper_vel.publish(Float32(data=0.0))

        if self._gripper_target is None:
            # Startup / after torque re-enable: hold the measured opening.
            seed = pos if pos is not None else self.gripper_pos_max
            self._gripper_target = min(
                self.gripper_pos_max, max(self.gripper_pos_min, seed))
            self._gripper_last_pos = pos
            self._gripper_last_pos_t = now
            self._gripper_sent = None
            self._send_gripper_target()

        if self._gripper_stall_latched:
            return
        if pos is None:
            return

        target = float(self._gripper_target)
        margin = 0.0005
        pushing_past = (target > pos + margin) or (target < pos - margin)
        if not pushing_past:
            # Target reached (or within margin): no pressure, reset timer.
            self._gripper_last_pos = pos
            self._gripper_last_pos_t = now
        elif self._gripper_last_pos is None or (
            abs(pos - self._gripper_last_pos) > self.gripper_stall_eps
        ):
            # Still moving: reset the stall timer.
            self._gripper_last_pos = pos
            self._gripper_last_pos_t = now

        stalled = pushing_past and (
            (now - self._gripper_last_pos_t) > self.gripper_stall_time)
        if stalled:
            # Object/limit reached: command the measured position instead of
            # the unreachable target, then latch until the next Y/A press.
            self._gripper_target = min(
                self.gripper_pos_max, max(self.gripper_pos_min, pos))
            self._gripper_sent = None
            self._send_gripper_target()
            self._gripper_stall_latched = True
            self._gripper_stall_dir = 1.0 if target > pos else -1.0
            self.core.get_node().loginfo(
                f"gripper stall: target={target:.4f} pos={pos:.4f} "
                f"-> holding measured position"
            )

        if now - getattr(self, '_gripper_dbg_t', 0.0) > 1.0:
            self._gripper_dbg_t = now
            self._dbg(
                f'POS target={target:.4f} pos={pos:.4f} '
                f'sent={self._gripper_sent if self._gripper_sent is None else round(self._gripper_sent, 4)} '
                f'latched={self._gripper_stall_latched}'
            )

    def joy_control_cb(self, msg: ArmJoy) -> None:
        """
        Process ArmJoy messages from ROS Subscription callback.

        :param msg: ArmJoy ROS message
        """
        with self.joy_mutex:
            self.joy_msg = copy.deepcopy(msg)

        # Check the speed_cmd
        if (msg.speed_cmd == ArmJoy.SPEED_INC and self.current_loop_rate < 100):
            self.update_speed(loop_rate=self.current_loop_rate + 1)
        elif (msg.speed_cmd == ArmJoy.SPEED_DEC and self.current_loop_rate > 1):
            self.update_speed(loop_rate=self.current_loop_rate - 1)

        # Check the speed_toggle_cmd
        if (msg.speed_toggle_cmd == ArmJoy.SPEED_COARSE):
            self.loop_rates['fine'] = self.current_loop_rate
            self.core.get_node().loginfo('Switched to Coarse Control')
            self.update_speed(loop_rate=self.loop_rates['coarse'])
        elif (msg.speed_toggle_cmd == ArmJoy.SPEED_FINE):
            self.loop_rates['coarse'] = self.current_loop_rate
            self.core.get_node().loginfo('Switched to Fine Control')
            self.update_speed(loop_rate=self.loop_rates['fine'])

        # 夹爪改由 Y/A 位置控制（见 joy_raw_cb / apply_gripper_position）；
        # 压力调节不再绑定 A 键，位置模式下也不需要。

        # Check the torque_cmd
        if (msg.torque_cmd == ArmJoy.TORQUE_ON):
            self.core.robot_torque_enable(cmd_type='group', name='arm', enable=True)
            self.arm.capture_joint_positions()
            self.update_T_yb()
            self.current_torque_status = True
        elif (msg.torque_cmd == ArmJoy.TORQUE_OFF):
            self.core.robot_torque_enable(cmd_type='group', name='arm', enable=False)
            self.current_torque_status = False

    def controller(self, arm_due: bool = True, waist_due: bool = True) -> None:
        """Run main arm manipulation control loop."""
        if not self.current_torque_status:
            # 卸力时不驱动夹爪，同时把速度归零，避免桥沿用旧值
            self.gripper_vel = 0.0
            self._gripper_target = None
            self.pub_gripper_vel.publish(Float32(data=0.0))
            return

        self.apply_gripper_position()

        with self.joy_mutex:
            msg = copy.deepcopy(self.joy_msg)

        # Check the pose_cmd
        if arm_due and (msg.pose_cmd != 0):
            if (msg.pose_cmd == ArmJoy.HOME_POSE):
                self.arm.go_to_home_pose(moving_time=3.0, accel_time=1.5)
            elif (msg.pose_cmd == ArmJoy.SLEEP_POSE):
                self.arm.go_to_sleep_pose(moving_time=3.0, accel_time=1.5)
            self.update_T_yb()
            arm_move = 0.2
            self.arm.set_trajectory_time(
                moving_time=arm_move, accel_time=arm_move / 2.0)

        # Y/A 已用于夹爪开/闭；腰部回到 C++ xsarm_joy 的 L2/R2 映射。
        waist_cmd = msg.waist_cmd

        # Direct goal streaming (no trajectory) keeps the motion continuous
        # instead of stopping at every waypoint.
        if waist_due and (waist_cmd != 0):
            if (not self.waist_active) or (self.waist_target is None):
                # Direct commands do not update the core's last-command cache,
                # so seed from the real joint state instead.
                idx = self.core.js_index_map['waist']
                self.waist_target = float(self.core.joint_states.position[idx])
                self.waist_active = True
            if waist_cmd == ArmJoy.WAIST_CCW:
                self.waist_target = min(
                    self.waist_ul, self.waist_target + self.waist_step)
            elif waist_cmd == ArmJoy.WAIST_CW:
                self.waist_target = max(
                    self.waist_ll, self.waist_target - self.waist_step)
            self.core.robot_write_joint_command('waist', self.waist_target)
            # Direct writes bypass the arm module's command cache. Keep it in
            # sync so the IK joint/speed-limit check and the yaw frame use the
            # commanded waist instead of the pose captured at startup.
            self.arm.joint_commands[self.waist_index] = self.waist_target
            self.arm._update_Tsb()
            self.update_T_yb()
        elif waist_cmd == 0:
            self.waist_active = False

        if not arm_due:
            return

        position_changed = msg.ee_x_cmd + msg.ee_z_cmd
        if (self.num_joints >= 6):
            position_changed += msg.ee_y_cmd
        orientation_changed = msg.ee_roll_cmd + msg.ee_pitch_cmd

        if (position_changed + orientation_changed == 0):
            # Stick released: allow the next command to be attempted again.
            self.ee_blocked = False
            return

        # After an unreachable target, stop retrying the same command until the
        # stick is released. This prevents 50-100 Hz IK spam and boundary jitter.
        if self.ee_blocked:
            return

        # Copy the most recent T_yb transform into a temporary variable
        T_yb = np.array(self.T_yb)

        if (position_changed):
            # check ee_x_cmd
            if (msg.ee_x_cmd == ArmJoy.EE_X_INC):
                T_yb[0, 3] += self.translate_step
            elif (msg.ee_x_cmd == ArmJoy.EE_X_DEC):
                T_yb[0, 3] -= self.translate_step

            # check ee_y_cmd
            if (msg.ee_y_cmd == ArmJoy.EE_Y_INC and self.num_joints >= 6 and T_yb[0, 3] > 0.3):
                T_yb[1, 3] += self.translate_step
            elif (msg.ee_y_cmd == ArmJoy.EE_Y_DEC and self.num_joints >= 6 and T_yb[0, 3] > 0.3):
                T_yb[1, 3] -= self.translate_step

            # check ee_z_cmd
            if (msg.ee_z_cmd == ArmJoy.EE_Z_INC):
                T_yb[2, 3] += self.translate_step
            elif (msg.ee_z_cmd == ArmJoy.EE_Z_DEC):
                T_yb[2, 3] -= self.translate_step

        # check end-effector orientation related commands
        if (orientation_changed != 0):
            rpy = ang.rotation_matrix_to_euler_angles(T_yb[:3, :3])

            # check ee_roll_cmd
            if (msg.ee_roll_cmd == ArmJoy.EE_ROLL_CCW):
                rpy[0] += self.rotate_step
            elif (msg.ee_roll_cmd == ArmJoy.EE_ROLL_CW):
                rpy[0] -= self.rotate_step

            # check ee_pitch_cmd
            if (msg.ee_pitch_cmd == ArmJoy.EE_PITCH_DOWN):
                rpy[1] += self.rotate_step
            elif (msg.ee_pitch_cmd == ArmJoy.EE_PITCH_UP):
                rpy[1] -= self.rotate_step

            T_yb[:3, :3] = ang.euler_angles_to_rotation_matrix(rpy)

        # Get desired transformation matrix of the end-effector w.r.t. the base frame
        T_sd = np.dot(self.T_sy, T_yb)
        current_joints = [
            float(self.core.joint_states.position[self.core.js_index_map[name]])
            for name in self.arm.group_info.joint_names
        ]
        theta_list, success = self.arm.set_ee_pose_matrix(
            T_sd=T_sd,
            custom_guess=current_joints,
            execute=False)
        if success:
            if self.waist_active and self.waist_target is not None:
                theta_list[self.waist_index] = self.waist_target
            # Stream goal positions directly. The servo profile interpolates
            # continuously; there is no per-command stop at a trajectory end.
            self.core.robot_write_commands(
                self.arm.group_name, list(theta_list))
            # Same as above: update the cache the IK limit checks read, and
            # recompute T_sb from the joints actually commanded (including the
            # waist override) instead of assuming the IK target was reached.
            self.arm.joint_commands = list(theta_list)
            self.arm._update_Tsb()
            self.T_yb = np.array(T_yb)
        else:
            # Target is unreachable; hold the last valid target and wait for
            # the user to release the stick before attempting again.
            self.ee_blocked = True


def main(args=None):
    p = argparse.ArgumentParser()
    p.add_argument('--robot_model')
    p.add_argument('--robot_name', default=None)
    p.add_argument('args', nargs=argparse.REMAINDER)

    command_line_args = remove_ros_args(args=sys.argv)[1:]
    ros_args = p.parse_args(command_line_args)

    bot = XSArmRobot(ros_args, args=args)
    bot.start_robot()


if __name__ == '__main__':
    main()
